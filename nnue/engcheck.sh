#!/bin/bash
# engcheck.sh feat|net: the engine side of the frontier NNUE against the trainer.
#   feat (CPU): 20,000 positions sampled from a Leela binpack; the engine's
#        features (citrus_ab cfeat) must equal featdump's (= Stockfish's)
#   net  (GPU): on c1's latest checkpoint, incremental vs refresh over perft
#        trees (citrus_ab ccheck), and the engine's evaluation against
#        bullet's own float network on the same 20,000 positions
set -x
mkdir -p /tmp/UTORID
MODE=$1
export RUSTUP_HOME=/tmp/UTORID/rustup CARGO_HOME=/tmp/UTORID/cargo CARGO_TARGET_DIR=/tmp/UTORID/nnue_target_check
export CUDA_PATH=/usr/local/cuda-13.2 PATH=/tmp/UTORID/cargo/bin:/usr/local/cuda-13.2/bin:$PATH
[ -x $CARGO_HOME/bin/cargo ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal > /tmp/UTORID/rustup.log 2>&1
W=/tmp/UTORID/engcheck; mkdir -p $W
cd ~/chessbot/nnue || exit 1
cargo build -q --release --bin featdump || exit 1
make -s -C ~/chessbot/abengine || exit 1
E=~/chessbot/abengine/citrus_ab B=$CARGO_TARGET_DIR/release
if [ ! -s $W/fens.txt ]; then
  curl -sL -r 0-104857599 -o $W/head.binpack https://huggingface.co/datasets/vondele/linrock_relabel_1/resolve/main/test80-2022-08-aug-16tb7p.v6-dd.min.relabel-BT4-tf13tune.binpack
  $B/featdump --fens $W/head.binpack 20000 37 > $W/fens.txt
  rm -f $W/head.binpack
fi
wc -l $W/fens.txt
if [ "$MODE" = feat ]; then
  $B/featdump --fen-file $W/fens.txt > $W/rust.txt
  $E cfeat $W/fens.txt > $W/cpp.txt
  wc -l $W/rust.txt $W/cpp.txt
  cmp -s $W/rust.txt $W/cpp.txt && echo "FEATURES IDENTICAL" || { echo "FEATURES DIFFER"; diff $W/rust.txt $W/cpp.txt | head -10; }
  exit 0
fi
cargo build -q --release --features cuda --bin train || exit 1
CKPT=$(ls -d ~/chessbot/nnue/runs/c1/c1-sb* | sort -V | tail -1); echo "checkpoint $CKPT"
cp $CKPT/quantised.bin $W/net.cnue
$B/train --eval-fens $W/fens.txt --resume $CKPT 2> $W/float.err | grep -E "^-?[0-9]+\.[0-9]+$" > $W/float.txt || { tail $W/float.err; exit 1; }
wc -l $W/float.txt
$E ceval $W/net.cnue $W/fens.txt > $W/engine.txt
paste -d" " $W/float.txt $W/engine.txt | awk '{d = ($1 - $2) * 400; if (d < 0) d = -d; s += d; if (d > m) m = d; n++; if (d > 20) big++; a = $1 * 400; if (a < 0) a = -a; if (a < 300) {sq += d; nq++}} END {printf "engine vs float net: %d positions, mean |diff| %.2f cp, max %.1f cp, %d over 20 cp; within +-300 cp: %d positions, mean |diff| %.2f cp\n", n, s / n, m, big, nq, sq / nq}'
paste -d" " $W/float.txt $W/engine.txt | sort -t" " -k1,1 -g | awk 'NR % 4000 == 1'
$E ccheck $W/net.cnue $W/fens.txt
