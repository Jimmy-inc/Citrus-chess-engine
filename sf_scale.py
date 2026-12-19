"""
sf_scale.py - how do the Lichess database's evals compare with today's
Stockfish on the same positions?

Both datasets are labelled in centipawns, but a centipawn is whatever the
Stockfish of the day printed: the Lichess evals come from a mix of older
versions, the fishtest evals from 2026 versions, whose printed score is
calibrated to win probability. To merge the two, one needs the curve from
one scale to the other. This measures it directly: positions from an eval
file are searched again by one Stockfish at a fixed depth, and the stored
eval is compared with the new one, position by position.

It reports, by band of the stored eval, the median new eval and the ratio,
how often a stored mate is still a mate, and two odd, non-decreasing curves
in tanh space (v = tanh(cp / 400), as the nets are trained): stored -> new
and new -> stored. The second is what converts fishtest labels onto the
Lichess scale. Curves and the raw pairs go to --out (JSON).

Usage:
    python sf_scale.py --data data/evals_d22_valtail.bin --n 4000 --depth 22 \\
        --workers 8 --stockfish ./stockfish19

Options:
    --data      eval records                                    (required)
    --n         positions, spread evenly through the file     (default 4000)
    --depth     Stockfish depth                                 (default 22)
    --workers   Stockfish processes, one thread each            (default 8)
    --hash      MB of hash per process                         (default 128)
    --stockfish engine binary                       (default ./stockfish19)
    --out       results                       (default data/sf_scale.json)
"""

import json
import multiprocessing as mp
import sys
import time

import chess
import chess.engine
import numpy as np

from mine_hard import board_of
from scale_check import isotonic, GRID
from train_v2 import EVAL_RECORD

MATE = 3000
_engine = None


def arg(name, default=None, cast=str):
    if name in sys.argv:
        return cast(sys.argv[sys.argv.index(name) + 1])
    return default


def start(binary, hash_mb):
    global _engine
    _engine = chess.engine.SimpleEngine.popen_uci(binary)
    _engine.configure({"Threads": 1, "Hash": hash_mb})


def search(job):
    fen, depth = job
    board = chess.Board(fen)
    if board.is_game_over():
        return None
    _engine.configure({"Clear Hash": None})
    info = _engine.analyse(board, chess.engine.Limit(depth=depth))
    score = info["score"].pov(board.turn)
    if score.is_mate():
        return MATE if score.mate() > 0 else -MATE
    return max(-MATE, min(MATE, score.score()))


def odd_curve(x, y):
    """Odd, non-decreasing curve of y on x, both in tanh space."""
    return isotonic(np.abs(x), np.sign(x) * y)


def main():
    data = arg("--data")
    if not data:
        print(__doc__)
        sys.exit(1)
    n = arg("--n", 4000, int)
    depth = arg("--depth", 22, int)
    workers = arg("--workers", 8, int)
    hash_mb = arg("--hash", 128, int)
    binary = arg("--stockfish", "./stockfish19")
    out = arg("--out", "data/sf_scale.json")

    recs = np.memmap(data, dtype=EVAL_RECORD, mode="r")
    rows = np.linspace(0, len(recs) - 1, n).astype(np.int64)
    fens, stored = [], []
    for r in rows:
        board = board_of(recs[r])
        if board.is_valid():
            fens.append(board.fen())
            stored.append(int(recs[r]["cp"]))
    print(f"{len(fens):,} valid positions from {data}, Stockfish depth {depth}, "
          f"{workers} processes", flush=True)

    t0 = time.time()
    new = []
    with mp.Pool(workers, initializer=start, initargs=(binary, hash_mb)) as pool:
        for i, cp in enumerate(pool.imap(search, [(f, depth) for f in fens], chunksize=4)):
            new.append(cp)
            if (i + 1) % 500 == 0:
                print(f"  {i + 1:,} searched, {time.time() - t0:.0f}s", flush=True)
    keep = [i for i, c in enumerate(new) if c is not None]
    old = np.array([stored[i] for i in keep], dtype=np.float64)
    now = np.array([new[i] for i in keep], dtype=np.float64)

    print(f"\n{len(keep):,} positions compared (stored eval vs Stockfish now), cp from the side to move")
    stored_mate = np.abs(old) >= MATE
    print(f"stored mate: {stored_mate.mean():.1%} of positions; "
          f"Stockfish now also sees mate in {np.mean(np.abs(now[stored_mate]) >= MATE):.1%} of them, "
          f"same side winning in {np.mean(np.sign(now[stored_mate]) == np.sign(old[stored_mate])):.1%}")
    plain = ~stored_mate & (np.abs(now) < MATE)
    print(f"{'stored |cp|':>14} {'positions':>10} {'median now':>11} {'median ratio':>13} {'same sign':>10}")
    for lo, hi in [(0, 25), (25, 75), (75, 150), (150, 300), (300, 600), (600, 1000), (1000, 3000)]:
        m = plain & (np.abs(old) >= lo) & (np.abs(old) < hi)
        if m.sum() < 20:
            continue
        s = np.sign(old[m])
        s[s == 0] = 1
        oriented = now[m] * s           # positive when the stored favourite is still ahead
        ratio = oriented[np.abs(old[m]) >= 25] / np.abs(old[m][np.abs(old[m]) >= 25])
        print(f"{lo:>6}-{hi:<7} {m.sum():>10,} {np.median(oriented):>+11.0f} "
              f"{(np.median(ratio) if len(ratio) else float('nan')):>13.2f} {np.mean(oriented > 0):>10.1%}")
    m = plain & (np.abs(old) > 0)
    fit = np.polyfit(old[m & (np.abs(old) < 1000)], now[m & (np.abs(old) < 1000)], 1)
    print(f"straight-line fit, |stored| < 1000: now = {fit[0]:.2f} x stored {fit[1]:+.0f}")

    v_old, v_now = np.tanh(old / 400), np.tanh(now / 400)
    to_now = odd_curve(v_old, v_now)
    to_old = odd_curve(v_now, v_old)
    print("\nin tanh space (v = tanh(cp/400)), averaged:")
    print("  stored -> now:  " + "  ".join(f"{g:.1f}->{to_now[int(round(g * 100))]:.2f}" for g in np.arange(0.1, 1.0, 0.1)))
    print("  now -> stored:  " + "  ".join(f"{g:.1f}->{to_old[int(round(g * 100))]:.2f}" for g in np.arange(0.1, 1.0, 0.1)))
    print("  (the second converts a 2026 eval onto the stored file's scale)")
    with open(out, "w") as f:
        json.dump({"data": data, "depth": depth, "stockfish": binary,
                   "grid": [round(float(g), 2) for g in GRID],
                   "stored_to_now": [round(float(c), 4) for c in to_now],
                   "now_to_stored": [round(float(c), 4) for c in to_old],
                   "fens": [fens[i] for i in keep], "stored": old.tolist(), "now": now.tolist()}, f)
    print(f"\nsaved to {out}  ({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    main()
