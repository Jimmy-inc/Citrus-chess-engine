"""
scale_check.py - are a net's values on the same scale as Stockfish's, and as
another net's?

The search treats the value head's output as a number in -1..1 and weighs it
against the exploration term, so a net whose values are stretched (more
extreme for the same position) behaves as if cpuct were lower. A net trained
on evals from a newer Stockfish, which prints larger centipawn numbers for
the same position, would learn exactly that stretch. This measures it.

For each net and each set of positions it reports:

  bins     the net's median |cp| against Stockfish's, in bands of Stockfish
           |cp| (both through cp = scale * atanh(v)); a ratio above 1 means
           the net calls positions more decisive than Stockfish does
  best k   the factor k that minimises the value error of tanh(k * atanh(v))
           against the Stockfish target, with the error at k = 1 and at the
           best k. k below 1 means the net's values should be shrunk; it is
           the number a value temperature in the search would use
  vs ref   the same fit of this net's v against the first net's v on the
           same positions: how much more spread out its values are than the
           reference net's, which is what changes the search's behaviour
  curve    a calibration curve f: what Stockfish says on average when the
           net says v. Positions are grouped by the NET's value (grouping by
           Stockfish's would make any noisy net look squashed at the ends),
           f is odd (f(-v) = -f(v): the net always sees the side to move, so
           -0.3 means 0.3 for the other side) and never decreasing (isotonic
           regression). Fitted on even-numbered positions, scored on odd
           ones, so a gain cannot come from fitting the test positions. If
           the curve is close to the diagonal, the net is honest but unsure
           and no curve can help; if it bends, the bend is recoverable.
           Saved as 101 points on |v| = 0, 0.01, ... 1 in --out

Usage:
    python scale_check.py --ckpts checkpoints/mix_best.pt,checkpoints/ft12_latest.pt \\
        --data data/evals_d22_valtail.bin --data2 data/fishtest/ft_b3_3.bin

Options:
    --ckpts   comma-separated nets; the first is the reference     (required)
    --data    eval records                                         (required)
    --data2   a second set (its last --n records are used)          (optional)
    --n       positions taken from each set                  (default 200000)
    --scale   centipawns per unit of tanh input                  (default 400)
    --out     where the curves go, as JSON              (default data/calib.json)
"""

import json
import sys

import numpy as np
import torch

from train_v2 import EVAL_RECORD, expand
from search_v2 import load


def arg(name, default=None, cast=str):
    if name in sys.argv:
        return cast(sys.argv[sys.argv.index(name) + 1])
    return default


@torch.no_grad()
def values(model, recs, device, scale, batch=2048):
    out = []
    for i in range(0, len(recs), batch):
        x, _, _, _ = expand(recs[i:i + batch], scale)
        _, v = model(torch.from_numpy(x).to(device))
        out.append(v.float().view(-1).cpu().numpy())
    return np.concatenate(out)


def best_k(v, target):
    """k minimising mean |tanh(k atanh(v)) - target|, by grid search."""
    z = np.arctanh(np.clip(v, -0.999, 0.999))
    ks = np.arange(0.40, 1.61, 0.01)
    errs = [np.abs(np.tanh(k * z) - target).mean() for k in ks]
    i = int(np.argmin(errs))
    return ks[i], np.abs(v - target).mean(), errs[i]


GRID = np.linspace(0.0, 1.0, 101)


def isotonic(x, y, chunks=400):
    """Non-decreasing fit of y on x (pool adjacent violators), on GRID."""
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    # Equal-count chunks first, so the pooling runs over a few hundred
    # points rather than every position.
    parts = np.array_split(np.arange(len(xs)), min(chunks, len(xs)))
    blocks = [[xs[p].mean(), ys[p].mean(), len(p)] for p in parts if len(p)]
    pooled = []
    for bx, by, bw in blocks:
        pooled.append([bx * bw, by * bw, bw])
        while len(pooled) > 1 and pooled[-2][1] / pooled[-2][2] > pooled[-1][1] / pooled[-1][2]:
            sx, sy, sw = pooled.pop()
            pooled[-1] = [pooled[-1][0] + sx, pooled[-1][1] + sy, pooled[-1][2] + sw]
    px = np.array([p[0] / p[2] for p in pooled])
    py = np.array([p[1] / p[2] for p in pooled])
    # Anchor f(0) = 0, as the curve is odd.
    px, py = np.concatenate([[0.0], px]), np.concatenate([[0.0], py])
    return np.maximum.accumulate(np.interp(GRID, px, py))


def apply_curve(curve, v):
    return np.sign(v) * np.interp(np.abs(v), GRID, curve)


def fit_curve(v, target):
    """Odd, non-decreasing curve fitted on even positions; scored on odd."""
    fit, test = slice(0, None, 2), slice(1, None, 2)
    # Fold onto |v|: a negative value is a positive one for the other side.
    curve = isotonic(np.abs(v[fit]), np.sign(v[fit]) * target[fit])
    before = np.abs(v[test] - target[test]).mean()
    after = np.abs(apply_curve(curve, v[test]) - target[test]).mean()
    return curve, before, after


def report(name, v, ref_v, sf_cp, scale, curves, set_name):
    target = np.tanh(sf_cp / scale)
    net_cp = scale * np.arctanh(np.clip(v, -0.999, 0.999))
    print(f"  {name}")
    print(f"    mean |v| {np.abs(v).mean():.3f}   (Stockfish's {np.abs(target).mean():.3f})")
    line = "    net |cp| / SF |cp| by SF |cp| band:"
    for lo, hi in [(25, 75), (75, 150), (150, 300), (300, 600), (600, 1200)]:
        m = (np.abs(sf_cp) >= lo) & (np.abs(sf_cp) < hi)
        # Only positions where the net agrees on who is better, or the ratio
        # mixes scale with sign errors.
        m &= np.sign(net_cp) == np.sign(sf_cp)
        if m.sum() > 100:
            line += f"  {lo}-{hi}: {np.median(np.abs(net_cp[m]) / np.abs(sf_cp[m])):.2f}"
    print(line)
    k, e1, ek = best_k(v, target)
    print(f"    vs Stockfish: best k {k:.2f}   value error {e1:.4f} at k=1, {ek:.4f} at best k")
    if ref_v is not None:
        k, e1, ek = best_k(v, ref_v)
        print(f"    vs reference net: best k {k:.2f}   mean |dv| {e1:.4f} at k=1, {ek:.4f} at best k")
    curve, before, after = fit_curve(v, target)
    print(f"    curve vs Stockfish: value error {before:.4f} raw, {after:.4f} through the curve "
          f"(positions the curve was not fitted on)")
    print("    net |v| -> Stockfish:  " + "  ".join(
        f"{g:.1f}->{curve[int(round(g * 100))]:.2f}" for g in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)))
    curves.setdefault(name, {})[set_name] = [round(float(c), 4) for c in curve]


def main():
    ckpts = arg("--ckpts")
    data = arg("--data")
    if not ckpts or not data:
        print(__doc__)
        sys.exit(1)
    n = arg("--n", 200000, int)
    scale = arg("--scale", 400.0, float)
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")

    sets = [(data, np.memmap(data, dtype=EVAL_RECORD, mode="r")[:n])]
    if arg("--data2"):
        d2 = arg("--data2")
        sets.append((d2, np.memmap(d2, dtype=EVAL_RECORD, mode="r")[-n:]))
    sets = [(p, np.array(r)) for p, r in sets]

    paths = ckpts.split(",")
    vals = {}
    for p in paths:
        model, ckpt = load(p)
        model.to(device)
        for d, recs in sets:
            vals[p, d] = values(model, recs, device, scale)
        print(f"evaluated {p} (step {ckpt.get('step', '?')})", flush=True)

    print(f"\ndevice {device}, scale {scale}cp, cp = scale * atanh(v)")
    curves = {"grid": [round(float(g), 2) for g in GRID]}
    for d, recs in sets:
        sf_cp = recs["cp"].astype(np.float32)
        print(f"\n{d}: {len(recs):,} positions")
        for p in paths:
            ref = None if p == paths[0] else vals[paths[0], d]
            report(p, vals[p, d], ref, sf_cp, scale, curves, d)
    out = arg("--out", "data/calib.json")
    with open(out, "w") as f:
        json.dump(curves, f)
    print(f"\ncurves saved to {out}")


if __name__ == "__main__":
    main()
