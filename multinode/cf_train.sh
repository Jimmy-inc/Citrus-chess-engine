#!/bin/bash
# multinode/cf_train.sh ROLE RUN: launch 6-GPU (3 nodes x 2 GPUs) ChessFormerV2
# training via Slurm rendezvous in ~/chessbot/multinode/rdv/RUN.
ROLE=$1 RUN=$2
D=~/chessbot/multinode/rdv/$RUN; mkdir -p "$D"
cd ~/chessbot || exit 1
PY=./.venv/bin/python
DDPPORT=$((29500 + ${RUN//[!0-9]/} % 400))
MYIP=$(hostname -I | awk '{print $1}')
echo "== $ROLE on $(hostname) ($MYIP), job $SLURM_JOB_ID, $(date)"

echo "$MYIP $(hostname)" > "$D/$ROLE.ready"
for r in A B C; do
  for i in $(seq 1 360); do [ -f "$D/$r.ready" ] && break; sleep 5; done
  [ -f "$D/$r.ready" ] || { echo "== peer $r never started"; exit 1; }
done

MASTER=$(awk '{print $1}' "$D/A.ready")
IFACE=$(ip -o -4 route get "$MASTER" 2>/dev/null | sed 's/.* dev \([^ ]*\).*/\1/')
[ -z "$IFACE" ] || [ "$IFACE" = "lo" ] && IFACE=eth0
case "$ROLE" in
  A) RANKN=0 ;;
  B) RANKN=1 ;;
  C) RANKN=2 ;;
esac
export NCCL_SOCKET_IFNAME=$IFACE GLOO_SOCKET_IFNAME=$IFACE NCCL_IB_DISABLE=1 OMP_NUM_THREADS=2

$PY -m torch.distributed.run \
  --nnodes 3 --nproc_per_node 2 --node_rank $RANKN \
  --master_addr "$MASTER" --master_port $DDPPORT \
  train_v2.py \
  --arch cf6m --blocks 8 --channels 256 \
  --value-channels 16 --value-hidden 256 \
  --data data/evals_new.bin,data/evals_d22.bin \
  --val data/evals_d22_valtail.bin \
  --out checkpoints/cf6m \
  --batch 1024 --steps 456667 \
  --lr 1e-3 --warmup 3000 --lr-schedule cosine --decay-from 3000 --lr-min 1e-5 \
  --swa-from 365000 --swa-every 500 \
  --keep-steps 100000,200000,300000,400000 \
  --ddp-bf16
