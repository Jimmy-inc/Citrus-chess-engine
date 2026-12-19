#!/bin/bash
# featcheck.sh [MAX]: our Rust features against nnue-pytorch's C++ on the same
# binpack positions. CPU job on a coral node; everything builds in /tmp.
#   sbatch -p general -c 4 --mem=8G --time=1:00:00 -o ~/chessbot/logs/featcheck.out ~/chessbot/nnue/featcheck.sh 2000000
set -x
mkdir -p /tmp/UTORID
MAX=${1:-2000000}
W=/tmp/UTORID/featcheck; mkdir -p $W; cd $W || exit 1
export RUSTUP_HOME=/tmp/UTORID/rustup CARGO_HOME=/tmp/UTORID/cargo CARGO_TARGET_DIR=$W/target
export PATH=$CARGO_HOME/bin:$PATH
[ -x $CARGO_HOME/bin/cargo ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal > rustup.log 2>&1
NPT=/tmp/UTORID/nnue-pytorch
[ -d $NPT ] || git clone -q --depth 1 https://github.com/official-stockfish/nnue-pytorch.git $NPT
( cd ~/chessbot/nnue && cargo build -q --release --bin featdump ) || exit 1
g++ -std=c++20 -O2 -march=native -w -I$NPT/data_loader/cpp \
  -DNPT_SRC="\"$NPT/data_loader/cpp/training_data_loader.cpp\"" \
  ~/chessbot/nnue/ref/npt_featdump.cpp -o npt_featdump -lpthread || exit 1
# data: nnue-pytorch's small sample, then the first 400 MB of a Leela binpack
D=$W/test80_head.binpack
[ -s $D ] || curl -sL -r 0-419430399 -o $D https://huggingface.co/datasets/official-stockfish/master-binpacks/resolve/main/test80-2022-08-aug-16tb7p.v6-dd.min.binpack
for f in $NPT/.pgo/small.binpack $D; do
  echo "=== $f"
  ./npt_featdump $f $MAX > ref.txt
  $CARGO_TARGET_DIR/release/featdump $f $MAX > ours.txt
  wc -l ref.txt ours.txt
  if cmp -s ref.txt ours.txt; then echo "IDENTICAL"; else
    echo "DIFFER"; diff ref.txt ours.txt | head -20
    diff <(cut -d" " -f2,3 ref.txt | sort | uniq -c) <(cut -d" " -f2,3 ours.txt | sort | uniq -c)
  fi
done
rm -f ref.txt ours.txt
