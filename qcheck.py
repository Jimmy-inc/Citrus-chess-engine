"""qcheck.py - the C++ quiescence moves against quiescence.py (Dec 10).

Takes FENs from the yardstick (positions with a capture, plus positions in
check), runs `v2cpp qcheck` on them and compares, for each, the tactical moves
in order and each move's SEE with quiescence.tactical_moves / quiescence.see.

    python qcheck.py BINARY [N]
"""
import subprocess, sys, tempfile
import numpy as np
import chess
sys.path.insert(0, ".")
from mine_hard import board_of
from quiescence import tactical_moves, see
from train_v2 import EVAL_RECORD

binary, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20000
recs = np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")
fens, want = [], {}
for r in recs:
    b = board_of(r)
    if not b.is_valid():
        continue
    tm = tactical_moves(b)
    if not tm:
        continue
    fen = b.fen()
    fens.append(fen)
    want[fen] = [(m.uci(), 0 if b.is_check() else see(b, m)) for m in tm]
    if len(fens) >= n:
        break
with tempfile.NamedTemporaryFile("w", suffix=".fen", delete=False) as f:
    f.write("\n".join(fens) + "\n")
out = subprocess.run([binary, "qcheck", f.name], capture_output=True, text=True).stdout.splitlines()
bad = 0
checks = sum(chess.Board(x).is_check() for x in fens)
for line in out:
    fen, _, rest = line.partition(" | ")
    got = [(t.split(":")[0], int(t.split(":")[1])) for t in rest.split()]
    if got != want.get(fen):
        bad += 1
        if bad <= 10:
            print("MISMATCH", fen, "\n  c++   ", got, "\n  python", want.get(fen))
print(f"{len(out)} positions ({checks} in check, {sum(len(v) for v in want.values())} moves): "
      f"{len(out) - bad} identical, {bad} differ -> {'PASS' if bad == 0 and len(out) == len(fens) else 'FAIL'}")
