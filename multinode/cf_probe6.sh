#!/bin/bash
# cf_probe6.sh ROLE RUN: benchmark final ChessFormerV2 on 1, 2, and 6 GPUs (3 nodes x 2).
ROLE=$1 RUN=$2
D=~/chessbot/multinode/rdv/$RUN; mkdir -p "$D"
cd ~/chessbot || exit 1
PY=./.venv/bin/python
DDPPORT=$((29400 + ${RUN//[!0-9]/} % 500))
MYIP=$(hostname -I | awk '{print $1}')
echo "== $ROLE on $(hostname) ($MYIP), job $SLURM_JOB_ID, $(date)"
F="OMP_NUM_THREADS|\*\*\*|detach|loss=round|return func|ibvwrap"
export BENCH_BATCHES="512,1024"

if [ "$ROLE" = A ]; then
  echo "== 1 GPU baseline"
  BENCH_TAG=1gpu $PY multinode/cf_batch_bench.py 2>&1 | grep -vE "$F"
  echo "== 2 GPU single-node baseline"
  BENCH_TAG=2gpu NCCL_IB_DISABLE=1 $PY -m torch.distributed.run --standalone --nproc_per_node 2 \
    multinode/cf_batch_bench.py 2>&1 | grep -vE "$F"
fi

echo "$MYIP $(hostname)" > "$D/$ROLE.ready"
for r in A B C; do
  for i in $(seq 1 120); do [ -f "$D/$r.ready" ] && break; sleep 3; done
  [ -f "$D/$r.ready" ] || { echo "== peer $r never started"; exit 0; }
done

MASTER=$(awk '{print $1}' "$D/A.ready")
IFACE=$(ip -o -4 route get "$MASTER" 2>/dev/null | sed 's/.* dev \([^ ]*\).*/\1/')
[ -z "$IFACE" ] || [ "$IFACE" = "lo" ] && IFACE=eth0
case "$ROLE" in
  A) RANKN=0 ;;
  B) RANKN=1 ;;
  C) RANKN=2 ;;
esac
export NCCL_SOCKET_IFNAME=$IFACE GLOO_SOCKET_IFNAME=$IFACE NCCL_IB_DISABLE=1

echo "== 6 GPU cross-node (3x2)"
BENCH_TAG=6gpu timeout 300 $PY -m torch.distributed.run --nnodes 3 --nproc_per_node 2 \
  --node_rank $RANKN --master_addr "$MASTER" --master_port $DDPPORT \
  multinode/cf_batch_bench.py 2>&1 | grep -vE "$F"
echo "== done $(date)"
