"""
scale_drift.py - is the fishtest data on one eval scale, or does the scale
shift from one Stockfish version to the next?

The fishtest files are a concatenation of ~108 tests, each from one day and
one pair of Stockfish development versions (Jan - Oct 2026). If one
version printed +1.00 where another printed +1.30 for the same position, the
training target would jump between tests and the net would learn a blur.

Two measurements, test by test:

  re-search  --per-file positions from each test are searched again by ONE
             fixed Stockfish (--stockfish, --depth), and the stored eval is
             compared with the new one position by position. Positions are
             the same on both sides of the comparison, so differences in
             openings, time control or game length between tests cannot
             leak in. The statistic is the median of |stored| / |new| over
             positions where both agree on who is better and neither is a
             mate, with a bootstrap 95% interval. Only positions whose
             stored |cp| is 50..1500 are drawn (near-zero ones carry no
             scale information); that selection inflates the ratio a little
             (regression to the mean), but equally for every test, so it
             cannot fake a drift. If the scale is stable, every test's ratio
             sits at the same value within its interval.
  outcomes   from every record (no Stockfish needed): how often the side to
             move went on to win, at a stored eval of +0.75..+1.25, as an
             expected score. Stockfish normalises its printed eval so that
             +1.00 means a fixed win chance in its own long games, so a
             version whose scale had drifted would show up here too. But
             this one also moves with time control and opening book (longer
             games and drawish books score closer to 50%), so read it as a
             second opinion, not proof.

Then a heterogeneity test: if the tests differed only by sampling noise,
the spread of their ratios would match their own intervals (chi-square
against the pooled median, about 1 per test). A spread several times that
means the scale really moves.

Record ranges come from the conversion logs (logs/<name>.out, one line per
test, in file order) and dates from data/fishtest/lists/<name>.txt.

Usage:
    python scale_drift.py --data 'data/fishtest/ft_b*_?.bin' --per-file 150 \\
        --depth 18 --workers 8 --stockfish ./stockfish19

Options:
    --data       glob of fishtest .bin files (quote it)               (required)
    --per-file   positions re-searched per test                    (default 150)
    --depth      Stockfish depth                                    (default 18)
    --cap        seconds per search at most                         (default 15)
    --workers    Stockfish processes, one thread each                (default 8)
    --stockfish  engine binary                         (default ./stockfish19)
    --logs       conversion logs                                (default logs)
    --lists      test lists                         (default data/fishtest/lists)
    --out        results, JSON                     (default data/scale_drift.json)
"""

import glob
import json
import multiprocessing as mp
import os
import re
import sys
import time

import chess
import chess.engine
import numpy as np

from mine_hard import board_of
from train_v2 import EVAL_RECORD

MATE = 3000
LINE = re.compile(r"^\s+([0-9a-f]{24}): [\d,]+ games .* -> ([\d,]+) positions")
_engine = None


def arg(name, default=None, cast=str):
    if name in sys.argv:
        return cast(sys.argv[sys.argv.index(name) + 1])
    return default


def start(binary):
    global _engine
    _engine = chess.engine.SimpleEngine.popen_uci(binary)
    _engine.configure({"Threads": 1, "Hash": 64})


def search(job):
    fen, depth, cap = job
    board = chess.Board(fen)
    if board.is_game_over():
        return None
    _engine.configure({"Clear Hash": None})
    # The time cap stops a rare position from stalling the whole pool.
    info = _engine.analyse(board, chess.engine.Limit(depth=depth, time=cap))
    score = info["score"].pov(board.turn)
    if score.is_mate():
        return MATE if score.mate() > 0 else -MATE
    return max(-MATE, min(MATE, score.score()))


def tests_of(bin_path, logs, lists):
    """[(test id, date, first record, end record)] for one .bin, in file order."""
    name = os.path.basename(bin_path)[:-4]
    dates = {}
    for line in open(os.path.join(lists, name + ".txt")):
        if line.strip():
            day, tid = line.strip().rstrip("/").split("/")[-2:]
            dates[tid] = "20" + day
    out, pos = [], 0
    for line in open(os.path.join(logs, name + ".out")):
        m = LINE.match(line)
        if m:
            n = int(m.group(2).replace(",", ""))
            out.append((m.group(1), dates.get(m.group(1), "?"), pos, pos + n))
            pos += n
    size = os.path.getsize(bin_path) // EVAL_RECORD.itemsize
    if pos != size:
        sys.exit(f"{bin_path}: the log accounts for {pos:,} records, the file holds {size:,}")
    return out


def median_ci(x, rng, reps=2000):
    if len(x) < 10:
        return float("nan"), float("nan"), float("nan")
    boots = np.median(rng.choice(x, (reps, len(x))), axis=1)
    return float(np.median(x)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    pattern = arg("--data")
    if not pattern:
        print(__doc__)
        sys.exit(1)
    per_file = arg("--per-file", 150, int)
    depth = arg("--depth", 18, int)
    cap = arg("--cap", 15.0, float)
    workers = arg("--workers", 8, int)
    binary = arg("--stockfish", "./stockfish19")
    logs = arg("--logs", "logs")
    lists = arg("--lists", "data/fishtest/lists")
    out = arg("--out", "data/scale_drift.json")
    rng = np.random.default_rng(0)

    tests, jobs = [], []
    for path in sorted(glob.glob(pattern)):
        recs = np.memmap(path, dtype=EVAL_RECORD, mode="r")
        res = np.memmap(path[:-4] + ".result", dtype=np.int8, mode="r")
        for tid, date, lo, hi in tests_of(path, logs, lists):
            cp = np.asarray(recs["cp"][lo:hi]).astype(np.int32)
            r = np.asarray(res[lo:hi]).astype(np.float64)
            # Outcomes: expected score of the side to move at +0.75..+1.25,
            # and the mirror image at -1.25..-0.75 folded in.
            up, down = (cp >= 75) & (cp <= 125), (cp >= -125) & (cp <= -75)
            score = np.concatenate([(r[up] + 1) / 2, (1 - r[down]) / 2])
            draws = float(np.mean(r == 0))
            # Re-search sample: evenly spread over the test's records.
            pool = np.flatnonzero((np.abs(cp) >= 50) & (np.abs(cp) <= 1500))
            pick = pool[np.linspace(0, len(pool) - 1, min(per_file, len(pool))).astype(np.int64)]
            fens = []
            for i in pick:
                board = board_of(recs[lo + i])
                if board.is_valid():
                    fens.append(board.fen())
                    jobs.append((len(tests), int(cp[i]), board.fen()))
            tests.append({"file": os.path.basename(path), "test": tid, "date": date,
                          "records": hi - lo, "draw_share": draws,
                          "score_at_1": float(score.mean()), "score_n": int(len(score))})
    print(f"{len(tests)} tests, {len(jobs):,} positions to search at depth {depth}, "
          f"{workers} processes", flush=True)

    t0 = time.time()
    found = []
    with mp.Pool(workers, initializer=start, initargs=(binary,)) as pool:
        for i, cp in enumerate(pool.imap(search, [(f, depth, cap) for _, _, f in jobs], chunksize=4)):
            found.append(cp)
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1:,} searched, {time.time() - t0:.0f}s", flush=True)

    stored_all, new_all, owner = [], [], []
    for (t, old, _), new in zip(jobs, found):
        if new is not None:
            stored_all.append(old)
            new_all.append(new)
            owner.append(t)
    stored_all, new_all, owner = map(np.array, (stored_all, new_all, owner))
    ok = (np.sign(stored_all) == np.sign(new_all)) & (np.abs(new_all) >= 25) & (np.abs(new_all) < MATE)
    ratio_all = np.abs(stored_all) / np.maximum(np.abs(new_all), 1)
    pooled = float(np.median(ratio_all[ok]))

    chi = []
    for t, info in enumerate(tests):
        m = ok & (owner == t)
        med, lo, hi = median_ci(ratio_all[m], rng)
        info.update(ratio=med, ratio_lo=lo, ratio_hi=hi, ratio_n=int(m.sum()),
                    flipped=float(np.mean(np.sign(stored_all[owner == t]) != np.sign(new_all[owner == t]))))
        if np.isfinite(med) and hi > lo:
            se = (hi - lo) / (2 * 1.96)
            chi.append(((med - pooled) / se) ** 2)

    tests.sort(key=lambda d: d["date"])
    print(f"\nstored |cp| / Stockfish-now |cp|, by test (one Stockfish, depth {depth}, "
          f"same positions); pooled median {pooled:.3f}")
    print(f"{'date':>10} {'test':>9} {'records':>11} {'ratio':>6} {'95% interval':>14} {'n':>4} "
          f"{'score@+1':>9} {'draws':>6}")
    for d in tests:
        print(f"{d['date']:>10} {d['test'][-8:]:>9} {d['records']:>11,} {d['ratio']:>6.3f} "
              f"{d['ratio_lo']:>6.3f}-{d['ratio_hi']:<7.3f} {d['ratio_n']:>4} "
              f"{d['score_at_1']:>9.3f} {d['draw_share']:>6.1%}")

    ratios = np.array([d["ratio"] for d in tests if np.isfinite(d["ratio"])])
    weights = np.array([d["records"] for d in tests if np.isfinite(d["ratio"])], dtype=np.float64)
    print(f"\nheterogeneity: chi-square {sum(chi):.0f} over {len(chi)} tests "
          f"({sum(chi) / max(len(chi) - 1, 1):.2f} per degree of freedom; about 1 if the tests "
          f"differ only by noise)")
    print(f"ratios across tests: 10th-90th percentile {np.percentile(ratios, 10):.3f}-"
          f"{np.percentile(ratios, 90):.3f}, min {ratios.min():.3f}, max {ratios.max():.3f}")
    # Weighted by records: what share of the training data sits more than
    # 10% off the pooled scale.
    off = np.abs(ratios / pooled - 1) > 0.10
    print(f"share of records in tests more than 10% off the pooled scale: "
          f"{weights[off].sum() / weights.sum():.1%}")
    by_month = {}
    for d in tests:
        if np.isfinite(d["ratio"]):
            by_month.setdefault(d["date"][:7], []).append(d["ratio"])
    print("by month (median of test ratios): " + "  ".join(
        f"{k}: {np.median(v):.3f} ({len(v)})" for k, v in sorted(by_month.items())))
    corr = np.corrcoef([d["ratio"] for d in tests if np.isfinite(d["ratio"])],
                       [d["score_at_1"] for d in tests if np.isfinite(d["ratio"])])[0, 1]
    print(f"correlation between a test's ratio and its score at +1: {corr:+.2f}")

    with open(out, "w") as f:
        json.dump({"depth": depth, "stockfish": binary, "pooled": pooled, "tests": tests,
                   "stored": stored_all.tolist(), "new": new_all.tolist(),
                   "owner": owner.tolist()}, f)
    print(f"\nsaved to {out}  ({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    main()
