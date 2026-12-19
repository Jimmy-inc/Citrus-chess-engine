"""
err_probe.py - does cf6m's auxiliary value-error head know where the value is
wrong? (Dec 8, for Jimmy's uncertainty-scaled cpuct idea.)

The head (val_err_fc, trained detached throughout cf6m's main run) predicts
(value - tanh(cp/400))^2 for the value head's own output. On the Lichess
yardstick (never trained on) this compares its prediction with the actual
squared error: correlations, a table by decile of the prediction, and the spread
of sqrt(prediction) relative to its median - the factor a cpuct scaled by
(err / median)^k would apply.
    python err_probe.py [--ckpt checkpoints/cf6m_swa.pt] [--n 50000]
"""
import numpy as np
import torch

import search_v2
from train_v2 import EVAL_RECORD, arg, to_device


def ranks(a):
    r = np.empty(len(a))
    r[np.argsort(a)] = np.arange(len(a))
    return r


@torch.no_grad()
def main():
    ckpt = arg("--ckpt", "checkpoints/cf6m_swa.pt")
    n = arg("--n", 50_000, int)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m, ck = search_v2.load(ckpt)
    assert ck.get("arch") == "cf6m"
    m.to(device).train()          # train mode returns the auxiliaries; no dropout or BN in cf6m
    yard = np.array(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:n])
    V, E, T = [], [], []
    for i in range(0, n, 2048):
        x, _, t, _ = to_device(yard[i:i + 2048], device, 400.0)
        _, v, _, e = m(x.float())
        V.append(v.float().cpu()); E.append(e.float().cpu()); T.append(t.float().cpu())
    v, e, t = (torch.cat(a).numpy() for a in (V, E, T))
    actual = (v - t) ** 2
    print(f"{ckpt}, {n} yardstick positions")
    print(f"mean actual squared error {actual.mean():.5f}, mean predicted {e.mean():.5f}, "
          f"predicted < 0: {(e < 0).mean():.2%}")
    print(f"Pearson(pred, actual) {np.corrcoef(e, actual)[0, 1]:.3f}; "
          f"Spearman {np.corrcoef(ranks(e), ranks(actual))[0, 1]:.3f}; "
          f"Spearman(sqrt pred, |v - t|) same by construction")
    # how much of the error the prediction explains, against a baseline that knows only |v|
    av = np.abs(v)
    print(f"Spearman(|v|, actual) {np.corrcoef(ranks(av), ranks(actual))[0, 1]:.3f} "
          f"(a free uncertainty signal: the value's own size)")
    q = np.quantile(e, np.linspace(0, 1, 11))
    print(" decile  pred range              mean pred   mean actual  mean |v-t|   mean |v|")
    for k in range(10):
        s = (e >= q[k]) & (e <= q[k + 1])
        print(f"  {k + 1:2d}   {q[k]:9.5f} .. {q[k + 1]:9.5f}   {e[s].mean():9.5f}   {actual[s].mean():9.5f}"
              f"   {np.sqrt(actual[s]).mean():9.4f}   {av[s].mean():8.3f}")
    se = np.sqrt(np.clip(e, 1e-6, None))
    r = se / np.median(se)
    print("sqrt(pred) / median, percentiles 1 5 10 25 50 75 90 95 99: " +
          " ".join(f"{x:.2f}" for x in np.percentile(r, [1, 5, 10, 25, 50, 75, 90, 95, 99])))
    print(f"median predicted squared error {np.median(e):.5f} (sqrt {np.median(se):.4f})")


if __name__ == "__main__":
    main()
