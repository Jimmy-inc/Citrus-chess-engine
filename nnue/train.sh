#!/bin/bash
# train.sh NAME [train args...]: one training run on a GPU node, resuming by
# itself. Full checkpoints (~2 GB, only the latest kept) and a quantised copy
# of every save (~217 MB) go to ~/chessbot/nnue/runs/NAME/. Resubmitting the
# same command continues from the latest checkpoint.
#   sbatch -p general --gres=gpu:1 -c 8 --mem=48G --time=30:00:00 \
#     -o ~/chessbot/logs/nnue_c1.out ~/chessbot/nnue/train.sh c1 --superbatches 400
set -x
mkdir -p /tmp/UTORID
NAME=$1; shift
export RUSTUP_HOME=/tmp/UTORID/rustup CARGO_HOME=/tmp/UTORID/cargo CARGO_TARGET_DIR=/tmp/UTORID/nnue_target
export CUDA_PATH=/usr/local/cuda-13.2 PATH=/tmp/UTORID/cargo/bin:/usr/local/cuda-13.2/bin:$PATH
[ -x $CARGO_HOME/bin/cargo ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal > /tmp/UTORID/rustup.log 2>&1
cd ~/chessbot/nnue || exit 1
cargo build -q --release --features cuda --bin train || exit 1
RUN=~/chessbot/nnue/runs/$NAME; mkdir -p $RUN
LAST=$(ls -d $RUN/$NAME-sb* 2>/dev/null | grep -v "\.bin$" | sed "s/.*-sb//" | sort -n | tail -1)
RES=""
[ -n "$LAST" ] && RES="--resume $RUN/$NAME-sb$LAST --start-sb $((LAST + 1))"
nvidia-smi --query-gpu=name --format=csv,noheader; hostname
exec $CARGO_TARGET_DIR/release/train --name $NAME --out $RUN --keep-dir $RUN/nets $RES "$@"
