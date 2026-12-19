#!/bin/bash
# overnight_verify.sh: before any committee net plays a game, the engine must
# match bullet's float network on 10,000 validation positions, for nets
# covering every engine code path (R0: 1 expert; R1: 4, per-stack gate; R2: 4,
# gate with a hidden layer; R3: 4, shared gate), output and gate weights both.
# Exits non-zero on any mismatch, so the matches (afterok) never start.
set -x
mkdir -p /tmp/UTORID
export RUSTUP_HOME=/tmp/UTORID/rustup CARGO_HOME=/tmp/UTORID/cargo CARGO_TARGET_DIR=/tmp/UTORID/nnue_target_moe
export CUDA_PATH=/usr/local/cuda-13.2 PATH=/tmp/UTORID/cargo/bin:/usr/local/cuda-13.2/bin:$PATH
[ -x $CARGO_HOME/bin/cargo ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal > /tmp/UTORID/rustup.log 2>&1
cd ~/chessbot/nnue || exit 1
cargo build -q --release --features cuda --bin train_moe || exit 1
make -s -C ~/chessbot/abengine 2>&1 | grep -E "error" && exit 1
T=$CARGO_TARGET_DIR/release/train_moe; E=~/chessbot/abengine/citrus_ab; A=~/chessbot/abengine; R=~/chessbot/nnue/runs
W=/tmp/UTORID/verify; mkdir -p $W
head -10000 ~/chessbot/nnue/data/val_aug23.txt > $W/fens.txt
declare -A ARCH=(
  [R0]="experts 1 l2 16 l3 32 gate per-stack hidden 0"
  [R1]="experts 4 l2 16 l3 32 gate per-stack hidden 0"
  [R2]="experts 4 l2 8 l3 16 gate per-stack hidden 64"
  [R3]="experts 4 l2 32 l3 64 gate shared hidden 0"
  [R4]="experts 1 l2 128 l3 64 gate per-stack hidden 0")
declare -A ARGS=(
  [R0]="--experts 1" [R1]="--experts 4"
  [R2]="--experts 4 --l2 8 --l3 16 --gate-hidden 64" [R3]="--experts 4 --l2 32 --l3 64 --gate-shared")
for n in R0 R1 R2 R3 R4; do echo "${ARCH[$n]}" > $A/$n.cnue.arch; done
for n in R0 R1 R2 R3; do cp $R/$n/$n-sb40/quantised.bin $A/$n.cnue; done
cp $R/R4/R4-sb40.bin $A/R4.cnue || exit 1
OK=1
for n in R0 R1 R2 R3; do
  $T --name $n --out $W/o --resume $R/$n/$n-sb40 --start-sb 41 --eval-fens $W/fens.txt ${ARGS[$n]} 2>/dev/null | grep "^EVAL" | cut -d" " -f2- > $W/$n.float
  $E ceval $A/$n.cnue $W/fens.txt > $W/$n.engine || { echo "$n: engine failed"; OK=0; continue; }
  paste -d" " $W/$n.float $W/$n.engine > $W/$n.both
  K=$(echo ${ARCH[$n]} | cut -d" " -f2)
  # columns: float output, k gate weights | engine raw output, cp, k gate weights (k > 1)
  awk -v n=$n -v k=$K '{d=($1-$(k+2))*400; if(d<0)d=-d; s+=d; if(d>m)m=d; c++;
       if (k>1) for(x=0;x<k;x++){g=$(2+x)-$(k+4+x); if(g<0)g=-g; if(g>gm)gm=g}}
       END{printf "%s: %d positions, mean |diff| %.2f cp, max %.1f cp, max gate diff %.4f\n", n, c, s/c, m, gm;
           exit !(c==10000 && s/c<15 && m<150 && gm<0.05)}' $W/$n.both || OK=0
done
$E ccheck $A/R3.cnue $W/fens.txt | tail -3 | grep -q PASS || { echo "ccheck R3 FAILED"; OK=0; }
$E ntactics $A/R4.cnue 1 | tail -1
[ $OK = 1 ] && echo "VERIFIED" || { echo "VERIFICATION FAILED"; exit 1; }
