#!/bin/bash
# bucket_heads.sh smoke|train - cf6m's three piece-count value heads (Dec 3).
#   smoke: 300 steps into node /tmp, then the fused export and its check
#   train: the real run, checkpoints/cf6m_bucket_{best,final}.pt, then the export
cd ~/chessbot
PY=./.venv/bin/python
DATA=data/evals_d22_third.bin,data/evals_new.bin
if [ "$1" = smoke ]; then
  OUT=/tmp/UTORID/bk_smoke; mkdir -p /tmp/UTORID
  $PY -u train_bucket_heads_cf.py --ckpt checkpoints/cf6m_swa.pt --data $DATA --weights 0.69,0.31 \
      --out $OUT --steps 300 --warmup 50 --eval-every 300 --hold 4096 --yard-n 20480 || exit 1
  $PY -u chessformer_fast.py --buckets ${OUT}_final.pt --fused --out ${OUT}_fused.ts
  rm -f ${OUT}_*
else
  $PY -u train_bucket_heads_cf.py --ckpt checkpoints/cf6m_swa.pt --data $DATA --weights 0.69,0.31 \
      --out checkpoints/cf6m_bucket --steps 100000 --lr 1e-4 --warmup 1000 --eval-every 10000 \
      --hold 100000 --yard-n 200000 || exit 1
  $PY -u chessformer_fast.py --buckets checkpoints/cf6m_bucket_final.pt --fused
  $PY -u chessformer_fast.py --buckets checkpoints/cf6m_bucket_best.pt --fused
fi
