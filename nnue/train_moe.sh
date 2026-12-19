#!/bin/bash
# train_moe.sh NAME [train_moe args...]: one c2-moe run on a GPU node, with the
# shared validation set and its source file kept out of training.
#   sbatch -p general --gres=gpu:1 -c 8 --mem=48G --time=8:00:00 \
#     -o ~/chessbot/logs/moe_R1.out ~/chessbot/nnue/train_moe.sh R1 --superbatches 40
set -x
mkdir -p /tmp/UTORID
NAME=$1; shift
export RUSTUP_HOME=/tmp/UTORID/rustup CARGO_HOME=/tmp/UTORID/cargo CARGO_TARGET_DIR=/tmp/UTORID/nnue_target_moe
export CUDA_PATH=/usr/local/cuda-13.2 PATH=/tmp/UTORID/cargo/bin:/usr/local/cuda-13.2/bin:$PATH
[ -x $CARGO_HOME/bin/cargo ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal > /tmp/UTORID/rustup.log 2>&1
cd ~/chessbot/nnue || exit 1
cargo build -q --release --features cuda --bin train_moe || exit 1
RUN=~/chessbot/nnue/runs/$NAME; mkdir -p $RUN
nvidia-smi --query-gpu=name --format=csv,noheader; hostname
exec $CARGO_TARGET_DIR/release/train_moe --name $NAME --out $RUN \
  --val ~/chessbot/nnue/data/val_aug23.txt --exclude test80-2023-08-aug "$@"
