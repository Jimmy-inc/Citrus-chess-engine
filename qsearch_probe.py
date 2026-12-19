"""qsearch_probe.py - does quiescence make the net's leaf values more accurate? (Dec 10)

The static half of the quiescence test. On the Lichess yardstick (evals_d22_valtail,
never trained on), compare the net's raw value with the quiescence value
(quiescence.qsearch: captures and check evasions, stand pat, the search's own
recursion) against Stockfish's depth-22 eval, tanh(cp/400). If resolving captures
first gives a better value, quiescence has something to offer the search; if not,
the net already prices exchanges in.

    python qsearch_probe.py [--ckpt checkpoints/cf6m_swa.pt] [--n 50000] [--depths 1,2]
"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
import search_v2
from mine_hard import board_of
from quiescence import qsearch, terminal_value, tactical_moves
from train_v2 import EVAL_RECORD, arg


def main():
    ckpt = arg("--ckpt", "checkpoints/cf6m_swa.pt")
    n = arg("--n", 50_000, int)
    depths = [int(d) for d in arg("--depths", "1,2").split(",")]
    chunk = arg("--chunk", 2048, int)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = search_v2.load(ckpt)
    model.to(device).eval()
    recs = np.array(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:n])
    target = np.tanh(recs["cp"].astype(np.float64) / 400.0)
    boards = [board_of(r) for r in recs]
    calls = [0]

    @torch.no_grad()
    def evaluate(bs):
        out = []
        for i in range(0, len(bs), 4096):
            calls[0] += len(bs[i:i + 4096])
            out += search_v2.evaluate_batch(model, bs[i:i + 4096], device)[1]
        return out

    t0 = time.time()
    raw = np.array(evaluate(boards))
    print(f"{ckpt}, {n} yardstick positions, raw pass {time.time() - t0:.0f} s", flush=True)
    tactical = np.array([bool(tactical_moves(b)) and terminal_value(b, 0.0) is None for b in boards])
    in_check = np.array([b.is_check() for b in boards])

    def line(name, v, mask=None):
        m = np.ones(len(v), bool) if mask is None else mask
        e = v[m] - target[m]
        return f"{name:<14} n {m.sum():>6}  MSE {np.mean(e ** 2):.5f}  mean |err| {np.mean(np.abs(e)):.4f}"

    print(f"positions with a tactical move (capture/promotion or check evasion): "
          f"{tactical.mean():.1%}, in check {in_check.mean():.1%}")
    print(line("raw", raw))
    print(line("raw tactical", raw, tactical))
    for d in depths:
        calls[0] = 0
        t0 = time.time()
        q = np.empty(n)
        for i in range(0, n, chunk):
            q[i:i + chunk] = qsearch(evaluate, boards[i:i + chunk], depth=d, stand_pat=list(raw[i:i + chunk]))
        changed = np.abs(q - raw) > 1e-6
        print(f"\ndepth {d}: {time.time() - t0:.0f} s, {calls[0] / n:.2f} extra evaluations a position, "
              f"value changed in {changed.mean():.1%}", flush=True)
        print(line(f"q{d}", q))
        print(line(f"q{d} tactical", q, tactical))
        print(line(f"raw changed", raw, changed))
        print(line(f"q{d} changed", q, changed))
        better = np.abs(q - target) < np.abs(raw - target) - 1e-9
        worse = np.abs(q - target) > np.abs(raw - target) + 1e-9
        print(f"where changed: closer to Stockfish {better[changed].mean():.1%}, "
              f"further {worse[changed].mean():.1%}; mean shift {np.mean((q - raw)[changed]):+.4f}")


if __name__ == "__main__":
    main()
