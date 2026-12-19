#!/bin/bash
# loop/build.sh: builds the Gumbel loop's binaries on a compute node.
#   v2cpp_gl/v2cpp           the engine with `glabel` (a copy of v2cpp_bot plus
#                            the Gumbel root; the bot's own binary is untouched)
#   loop/bin/stream_records  the BT4 binpack stream as 72-byte records
set -x
mkdir -p /tmp/UTORID ~/chessbot/loop/bin
cd ~/chessbot/v2cpp_gl || exit 1
make 2>&1 | tail -5
[ -x v2cpp ] || exit 1
export RUSTUP_HOME=/tmp/UTORID/rustup CARGO_HOME=/tmp/UTORID/cargo CARGO_TARGET_DIR=/tmp/UTORID/nnue_target_rec
export PATH=/tmp/UTORID/cargo/bin:$PATH
[ -x $CARGO_HOME/bin/cargo ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal > /tmp/UTORID/rustup.log 2>&1
cd ~/chessbot/nnue || exit 1
cargo build -q --release --bin stream_records || exit 1
cp $CARGO_TARGET_DIR/release/stream_records ~/chessbot/loop/bin/
ls -la ~/chessbot/loop/bin/ ~/chessbot/v2cpp_gl/v2cpp
