#!/bin/bash
# make_val.sh: the shared validation set for the c2-moe runs - 500,000
# positions passing the training filter, every 10th, from the first 150 MB of
# test80-2023-08-aug (linrock_relabel_2), a file those runs never train on.
set -x
mkdir -p /tmp/UTORID
export RUSTUP_HOME=/tmp/UTORID/rustup CARGO_HOME=/tmp/UTORID/cargo CARGO_TARGET_DIR=/tmp/UTORID/nnue_target_moe
export PATH=/tmp/UTORID/cargo/bin:$PATH
[ -x $CARGO_HOME/bin/cargo ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal > /tmp/UTORID/rustup.log 2>&1
cd ~/chessbot/nnue || exit 1
cargo build -q --release --bin featdump || exit 1
H=/tmp/UTORID/val_head.binpack
curl -sL -r 0-157286399 -o $H https://huggingface.co/datasets/vondele/linrock_relabel_2/resolve/main/test80-2023-08-aug-2tb7p.v6.min.relabel-BT4-tf13tune.binpack || exit 1
$CARGO_TARGET_DIR/release/featdump --val $H 500000 10 > data/val_aug23.txt || exit 1
rm -f $H
wc -l data/val_aug23.txt; head -3 data/val_aug23.txt
