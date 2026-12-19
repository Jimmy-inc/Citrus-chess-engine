#!/bin/bash
# screen.sh NAME [train_moe args...]: one 4B-position screening run (as R0-R3),
# with checkpoints on the node's local disk to spare the home quota. At the
# end: final validation and gate statistics, the quantised net and the log
# lines copied to ~/chessbot/nnue/runs/NAME/, the local checkpoint deleted.
#   sbatch -p general --gres=gpu:1 -c 8 --mem=48G --time=8:00:00 \
#     -o ~/chessbot/logs/moe_R4.out ~/chessbot/nnue/screen.sh R4 --experts 1 --l2 128 --l3 64 --aux 0
set -x
mkdir -p /tmp/UTORID
NAME=$1; shift
export RUSTUP_HOME=/tmp/UTORID/rustup CARGO_HOME=/tmp/UTORID/cargo CARGO_TARGET_DIR=/tmp/UTORID/nnue_target_moe
export CUDA_PATH=/usr/local/cuda-13.2 PATH=/tmp/UTORID/cargo/bin:/usr/local/cuda-13.2/bin:$PATH
[ -x $CARGO_HOME/bin/cargo ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal > /tmp/UTORID/rustup.log 2>&1
cd ~/chessbot/nnue || exit 1
cargo build -q --release --features cuda --bin train_moe || exit 1
T=/tmp/UTORID/screen/$NAME; rm -rf $T; mkdir -p $T ~/chessbot/nnue/runs/$NAME
hostname; nvidia-smi --query-gpu=name --format=csv,noheader
V="--val ~/chessbot/nnue/data/val_aug23.txt --exclude test80-2023-08-aug"
$CARGO_TARGET_DIR/release/train_moe --name $NAME --out $T --val $HOME/chessbot/nnue/data/val_aug23.txt \
  --exclude test80-2023-08-aug --superbatches 40 --save-every 40 --val-every 5 "$@" || exit 1
cp $T/$NAME-sb40/quantised.bin ~/chessbot/nnue/runs/$NAME/$NAME-sb40.bin
rm -rf $T
