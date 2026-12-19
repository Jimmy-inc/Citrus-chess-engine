#!/bin/bash
# wsdtest.sh: checks the open-ended machinery on tiny superbatches (2M positions).
set -x
mkdir -p /tmp/UTORID
export RUSTUP_HOME=/tmp/UTORID/rustup CARGO_HOME=/tmp/UTORID/cargo CARGO_TARGET_DIR=/tmp/UTORID/nnue_target_moe
export CUDA_PATH=/usr/local/cuda-13.2 PATH=/tmp/UTORID/cargo/bin:/usr/local/cuda-13.2/bin:$PATH
[ -x $CARGO_HOME/bin/cargo ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal > /tmp/UTORID/rustup.log 2>&1
cd ~/chessbot/nnue || exit 1
cargo build -q --release --features cuda --bin train_moe 2>&1 | grep -E "^error" -A8 | head -40
T=$CARGO_TARGET_DIR/release/train_moe; O=/tmp/UTORID/wsdtest; rm -rf $O
C="--out $O --val data/val_aug23.txt --val-max 2000 --exclude test80-2023-08-aug --experts 4 --l2 32 --l3 64 --gate-shared --sb-positions 2000000 --save-every 3 --keep-every 3 --val-every 3 --warmup 20"
echo "=== 1. fresh start, stop by --max-hours"
$T --name t $C --schedule wsd --max-hours 0.04 2>&1 | tr "\r" "\n" | grep -a -E "schedule|resumed|saved|kept|validation|stopping|panicked|error" 
ls $O $O/nets
L=$(ls -d $O/t-sb* | sed "s/.*-sb//" | sort -n | tail -1)
echo "=== 2. resume from sb$L"
$T --name t $C --schedule wsd --max-hours 0.03 --resume $O/t-sb$L --start-sb $((L + 1)) 2>&1 | tr "\r" "\n" | grep -a -E "schedule|resumed|saved|kept|validation|stopping|panicked|error"
ls $O
L=$(ls -d $O/t-sb* | sed "s/.*-sb//" | sort -n | tail -1)
echo "=== 3. cool-down over 3 superbatches from sb$L"
$T --name t-final $C --schedule wsd --decay 3 --lr-end 1e-5 --resume $O/t-sb$L --start-sb $((L + 1)) 2>&1 | tr "\r" "\n" | grep -a -E "schedule|resumed|saved|kept|validation|stopping|panicked|error"
ls $O $O/nets
rm -rf $O
