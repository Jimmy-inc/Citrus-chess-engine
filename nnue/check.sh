#!/bin/bash
# check.sh: builds the crate on a GPU node and runs the checks in order.
#   sbatch -p general --gres=gpu:1 -c 8 --mem=48G --time=2:00:00 \
#     -o ~/chessbot/logs/nnue_check.out ~/chessbot/nnue/check.sh
#  1. streaming resume: the first 3M positions of one HF file hash the same
#     with and without a dropped connection every 7 chunks
#  2. streaming throughput from all sources, 4 streams, 3 minutes
#  3. a 1-superbatch (20M positions) training smoke test
set -x
mkdir -p /tmp/UTORID
export RUSTUP_HOME=/tmp/UTORID/rustup CARGO_HOME=/tmp/UTORID/cargo CARGO_TARGET_DIR=/tmp/UTORID/nnue_target
export CUDA_PATH=/usr/local/cuda-13.2 PATH=/tmp/UTORID/cargo/bin:/usr/local/cuda-13.2/bin:$PATH
[ -x $CARGO_HOME/bin/cargo ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal > /tmp/UTORID/rustup.log 2>&1
cd ~/chessbot/nnue || exit 1
cargo build -q --release --bin streamcheck --bin featdump || exit 1
cargo build -q --release --features cuda --bin train 2> /tmp/UTORID/train_build.log || { grep -E "^error" -A12 /tmp/UTORID/train_build.log | head -80; exit 1; }
B=$CARGO_TARGET_DIR/release
U=$(grep -m1 "fishpack32" data/sources.txt | cut -d" " -f1)
echo "=== 1. resume"
$B/streamcheck --file $U --positions 3000000
$B/streamcheck --file $U --positions 3000000 --break-every 7
echo "=== 2. throughput"
$B/streamcheck --sources data/sources.txt --seconds 180
echo "=== 3. training smoke test"
nvidia-smi --query-gpu=name --format=csv,noheader
timeout 1800 $B/train --name smoke --out /tmp/UTORID/nnue_runs --superbatches 2 --sb-positions 20000000 --save-every 2 --warmup 100 2>&1 | tr "\r" "\n" | grep -v "Estimated time" | tail -n 40
ls -la /tmp/UTORID/nnue_runs/smoke-sb2 2>/dev/null
