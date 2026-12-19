#!/bin/bash
# cf_probe.sh ROLE RUN: benchmark ChessFormerV2 batch sizes on 1, 2, and 4 GPUs.
ROLE=$1 RUN=$2
D=~/chessbot/multinode/rdv/$RUN; mkdir -p "$D"
cd ~/chessbot || exit 1
PY=./.venv/bin/python
DDPPORT=$((29200 + ${RUN//[!0-9]/} % 800))
MYIP=$(hostname -I | awk '{print $1}')
echo "== $ROLE on $(hostname) ($MYIP), job $SLURM_JOB_ID, $(date)"
F="OMP_NUM_THREADS|\*\*\*|detach|loss=round|return func|ibvwrap"

if [ "$ROLE" = A ]; then
  echo "== 1 GPU baseline"
  BENCH_TAG=1gpu $PY multinode/cf_batch_bench.py 2>&1 | grep -vE "$F"
  echo "== 2 GPU single-node baseline"
  BENCH_TAG=2gpu NCCL_IB_DISABLE=1 $PY -m torch.distributed.run --standalone --nproc_per_node 2 \
    multinode/cf_batch_bench.py 2>&1 | grep -vE "$F"
fi

echo "$MYIP $(hostname)" > "$D/$ROLE.ready"
PEER=$([ "$ROLE" = A ] && echo B || echo A)
for i in $(seq 1 180); do [ -f "$D/$PEER.ready" ] && break; sleep 5; done
[ -f "$D/$PEER.ready" ] || { echo "== peer never started"; exit 0; }
PEERIP=$(awk '{print $1}' "$D/$PEER.ready")
IFACE=$(ip -o -4 route get "$PEERIP" | sed 's/.* dev \([^ ]*\).*/\1/')
MASTER=$([ "$ROLE" = A ] && echo "$MYIP" || echo "$PEERIP")
RANKN=$([ "$ROLE" = A ] && echo 0 || echo 1)
export NCCL_SOCKET_IFNAME=$IFACE GLOO_SOCKET_IFNAME=$IFACE NCCL_IB_DISABLE=1

echo "== 4 GPU cross-node (2x2)"
BENCH_TAG=4gpu timeout 600 $PY -m torch.distributed.run --nnodes 2 --nproc_per_node 2 \
  --node_rank $RANKN --master_addr "$MASTER" --master_port $DDPPORT \
  multinode/cf_batch_bench.py 2>&1 | grep -vE "$F"
echo "== done $(date)"
