#!/bin/bash
# Tests the Nov 9 engine code (built in v2cpp_new/) on a cluster GPU against
# the live binary (v2cpp/v2cpp), without touching the live one.
#   sbatch -p general --gres gpu -c 4 --mem=16G --time=2:00:00 \
#     -o logs/v2cpp_newtest.out v2cpp_newtest.sh
cd ~/chessbot || exit 1
N=v2cpp_new/v2cpp O=v2cpp/v2cpp P=v2cpp_new/check_positions.txt
C=checkpoints/l12wk_cos_final.pt
D=logs/newtest; mkdir -p $D
nvidia-smi --query-gpu=name --format=csv,noheader; nproc

echo "== perft (move generator; expected counts are the standard ones)"
perft() { got=$($N perft $1 "$2" 2>&1 | grep positions | awk '{print $1}'); echo "$3 depth $1: $got (expected $4) $([ "$got" = "$4" ] && echo OK || echo MISMATCH)"; }
perft 5 "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" start 4865609
perft 6 "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" start 119060324
perft 4 "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1" kiwipete 4085603
perft 5 "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1" kiwipete 193690690
perft 6 "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1" pos3 11030083
perft 5 "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1" pos4 15833292
perft 4 "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8" pos5 2103487

echo "== search trees on $(wc -l < $P) positions (stderr: speed)"
for s in 800 1600; do
  $O tree $P $s --ckpt $C > $D/old_$s.txt 2> $D/old_$s.err
  $O tree $P $s --ckpt $C > $D/old2_$s.txt 2> $D/old2_$s.err
  V2CPP_DEVICE_PRIORS=0 V2CPP_TORCH_SOFTMAX=1 $N tree $P $s --ckpt $C > $D/compat_$s.txt 2> $D/compat_$s.err
  $N tree $P $s --ckpt $C > $D/new_$s.txt 2> $D/new_$s.err
  $N tree $P $s --ckpt $C --backend torch > $D/torch_$s.txt 2> $D/torch_$s.err
  $N tree $P $s --ckpt $C --backend torch > $D/torch2_$s.txt 2> $D/torch2_$s.err
  $N tree $P $s --ckpt $C --backend torch+torch > $D/tt_$s.txt 2> $D/tt_$s.err
done
./.venv/bin/python - $D <<'EOF'
import sys
d = sys.argv[1]
def load(n):
    return [l.split() for l in open(f"{d}/{n}.txt")]
def same(a, b):
    a, b = load(a), load(b)
    exact = sum(x == y for x, y in zip(a, b))
    move = sum(x[0] == y[0] for x, y in zip(a, b))
    return f"{exact}/{len(a)} trees identical, {move}/{len(a)} same move"
for s in (800, 1600):
    print(f"-- {s} sims")
    print("  old vs old (run twice)          ", same(f"old_{s}", f"old2_{s}"))
    print("  new, old arithmetic vs old      ", same(f"compat_{s}", f"old_{s}"))
    print("  new default (device priors) vs old", same(f"new_{s}", f"old_{s}"))
    print("  torch vs torch (run twice)      ", same(f"torch_{s}", f"torch2_{s}"))
    print("  torch vs old                    ", same(f"torch_{s}", f"old_{s}"))
    print("  torch+torch vs old              ", same(f"tt_{s}", f"old_{s}"))
EOF
for f in $D/*_1600.err; do echo "$(basename $f .err): $(grep -h 'simulations a second' $f)"; done

echo "== speed at 20,000 sims on the first 10 positions"
head -10 $P > $D/ten.txt
$O tree $D/ten.txt 20000 --ckpt $C 2>&1 >/dev/null | sed 's/^/old:          /'
$N tree $D/ten.txt 20000 --ckpt $C 2>&1 >/dev/null | sed 's/^/new default:  /'
$N tree $D/ten.txt 20000 --ckpt $C --backend torch 2>&1 >/dev/null | sed 's/^/torch:        /'
$N tree $D/ten.txt 20000 --ckpt $C --backend torch+torch 2>&1 >/dev/null | sed 's/^/torch+torch:  /'

echo "== UCI smoke test: 10 games at 0.5 s a move, new torch+torch and default vs old"
for be in torch+torch mps; do
  ./.venv/bin/python -u uci_match.py --a "$N" --a-name new_$be --a-opt "Checkpoint=$C,Backend=$be" \
    --b "$O" --b-name old --b-opt "Checkpoint=$C" --time 0.5 --games 10 --seed 77 \
    --restart-every 2 --net-evals ab --pgn $D/smoke_$be.pgn 2>&1 | tail -2
done
echo "== done"
