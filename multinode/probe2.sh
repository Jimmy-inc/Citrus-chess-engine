#!/bin/bash
# probe2.sh ROLE RUN: round two of the two-node test (see probe.sh). Same
# rendezvous, no network probe; compares ways to hide the cross-node gradient
# traffic: bf16 gradient compression and a larger batch per GPU.
#   A: single-node references (2 GPUs) at batch 1024 and with the bf16 hook
#   both: 2 nodes x 2 GPUs for each variant
ROLE=$1 RUN=$2
D=~/chessbot/multinode/rdv/$RUN; mkdir -p "$D"
cd ~/chessbot || exit 1
PY=./.venv/bin/python
DDPPORT=$((29000 + ${RUN//[!0-9]/} % 1000))
MYIP=$(hostname -I | awk '{print $1}')
echo "== $ROLE on $(hostname) ($MYIP), job $SLURM_JOB_ID, $(date)"
F="OMP_NUM_THREADS|\*\*\*|detach|loss=round|return func|ibvwrap"
if [ "$ROLE" = A ]; then
  for v in "512 bf16" "1024 none"; do set -- $v
    BENCH_BATCH=$1 BENCH_HOOK=$([ $2 = none ] || echo $2) BENCH_TAG=2gpu NCCL_IB_DISABLE=1 \
      $PY -m torch.distributed.run --standalone --nproc_per_node 2 multinode/ddp_bench.py 2>&1 | grep -vE "$F"
  done
  BENCH_BATCH=1024 BENCH_TAG=1gpu $PY multinode/ddp_bench.py 2>&1 | grep -vE "$F"
fi
echo "$MYIP $(hostname)" > "$D/$ROLE.ready"
PEER=$([ "$ROLE" = A ] && echo B || echo A)
for i in $(seq 1 420); do [ -f "$D/$PEER.ready" ] && break; sleep 5; done
[ -f "$D/$PEER.ready" ] || { echo "== peer never started"; exit 0; }
PEERIP=$(awk '{print $1}' "$D/$PEER.ready")
IFACE=$(ip -o -4 route get "$PEERIP" | sed 's/.* dev \([^ ]*\).*/\1/')
MASTER=$([ "$ROLE" = A ] && echo "$MYIP" || echo "$PEERIP")
RANKN=$([ "$ROLE" = A ] && echo 0 || echo 1)
export NCCL_SOCKET_IFNAME=$IFACE GLOO_SOCKET_IFNAME=$IFACE NCCL_IB_DISABLE=1
i=0
for v in "512 bf16" "1024 none" "1024 bf16"; do set -- $v; i=$((i + 1))
  echo "== cross-node: batch $1, hook $2"
  BENCH_BATCH=$1 BENCH_HOOK=$([ $2 = none ] || echo $2) BENCH_TAG=2node timeout 600 \
    $PY -m torch.distributed.run --nnodes 2 --nproc_per_node 2 --node_rank $RANKN \
    --master_addr "$MASTER" --master_port $((DDPPORT + i)) multinode/ddp_bench.py 2>&1 | grep -vE "$F"
done
echo "== done $(date)"
