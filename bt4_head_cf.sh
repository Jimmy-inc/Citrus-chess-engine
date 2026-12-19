#!/bin/bash
# bt4_head_cf.sh: train_bt4_head_cf.py on one GPU. Builds the BT4 streamer
# (nnue/, Rust; installed into the node's /tmp as the Nov 17-18 jobs did) into
# nnue/bin/, makes the unseen BT4 validation set (nnue/data/val_aug23.txt, as
# make_val.sh) if missing, then trains.
#   sbatch -p general --gres gpu:1 -c 4 --mem=16G --time=12:00:00 -o logs/bt4_head_cf.out bt4_head_cf.sh [ARGS]
set -e
mkdir -p /tmp/UTORID
export RUSTUP_HOME=/tmp/UTORID/rustup CARGO_HOME=/tmp/UTORID/cargo CARGO_TARGET_DIR=/tmp/UTORID/nnue_target_bt4
export PATH=/tmp/UTORID/cargo/bin:$PATH
echo "== $(hostname) $(date)"
[ -x $CARGO_HOME/bin/cargo ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal > /tmp/UTORID/rustup.log 2>&1
cd ~/chessbot/nnue
cargo build -q --release --bin stream_records --bin featdump
mkdir -p bin && cp $CARGO_TARGET_DIR/release/stream_records $CARGO_TARGET_DIR/release/featdump bin/
if [ ! -s data/val_aug23.txt ]; then
  H=/tmp/UTORID/val_head.binpack
  curl -sL -r 0-157286399 -o $H https://huggingface.co/datasets/vondele/linrock_relabel_2/resolve/main/test80-2023-08-aug-2tb7p.v6.min.relabel-BT4-tf13tune.binpack
  bin/featdump --val $H 500000 10 > data/val_aug23.txt
  rm -f $H
fi
echo "BT4 validation: $(wc -l < data/val_aug23.txt) positions"
cd ~/chessbot
exec ./.venv/bin/python -u train_bt4_head_cf.py "$@" --ckpt checkpoints/cf6m_swa.pt --out checkpoints/cf6m_bt4h \
  --stream nnue/bin/stream_records --steps 150000
