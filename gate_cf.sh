#!/bin/bash
# gate_cf.sh: train_gate_cf.py on one GPU. Makes a second BT4 set with game
# results first (featdump --val, 1.5M positions every 10th from the first
# 150 MB of test80-2022-07-jul) if missing.
#   sbatch -p general --gres gpu:1 -c 4 --mem=32G --time=4:00:00 -o logs/gate_cf.out gate_cf.sh [ARGS]
set -e
cd ~/chessbot
echo "== $(hostname) $(date)"
F=nnue/data/gate_bt4_jul22.txt
if [ ! -s $F ]; then
  H=/tmp/UTORID/gate_head.binpack; mkdir -p /tmp/UTORID
  curl -sL -r 0-157286399 -o $H https://huggingface.co/datasets/vondele/linrock_relabel_1/resolve/main/test80-2022-07-jul-16tb7p.v6-dd.min.relabel-BT4-tf13tune.binpack
  nnue/bin/featdump --val $H 1500000 10 > $F
  rm -f $H
fi
echo "second BT4 set: $(wc -l < $F) positions"
exec ./.venv/bin/python -u train_gate_cf.py --ckpt checkpoints/cf6m_bt4h_final.pt \
  --bt4 nnue/data/val_aug23.txt,$F --out checkpoints/cf6m_gate "$@"
