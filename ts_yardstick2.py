"""ts_yardstick2.py N A.ts B.ts ...: value error AND policy on the first N Lichess
yardstick positions: top move = Stockfish's best move, policy cross-entropy on it,
value MSE / mean |err|, all split by piece count (<=10, 11-20, 21+)."""
import sys, numpy as np, torch
sys.path.insert(0, ".")
from train_v2 import EVAL_RECORD, to_device
torch.set_num_threads(8)
n = int(sys.argv[1])
recs = np.asarray(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:n])
x, tgt, val, ok = to_device(recs, torch.device("cpu"), 400.0)
pcs = torch.from_numpy((recs["pieces"] != 0).sum(1))
buckets = [("all", torch.ones(n, dtype=torch.bool)), ("<=10", pcs <= 10),
           ("11-20", (pcs > 10) & (pcs <= 20)), ("21+", pcs > 20)]
for path in sys.argv[2:]:
    m = torch.jit.load(path, map_location="cpu").eval()
    top, ce, vs = [], [], []
    with torch.no_grad():
        for i in range(0, n, 1024):
            p, v = m(x[i:i + 1024])[:2]
            p = p.float(); t = tgt[i:i + 1024]
            top.append(p.argmax(1) == t)
            ce.append(-torch.log_softmax(p, 1).gather(1, t[:, None])[:, 0])
            vs.append(v.float().reshape(-1))
    top, ce, v = torch.cat(top), torch.cat(ce), torch.cat(vs)
    e = v - val
    print(path, flush=True)
    for name, b in buckets:
        b = b & ok
        print(f"  {name:6s} {int(b.sum()):7d}  top {top[b].float().mean():.4f}  CE {ce[b].mean():.4f}  "
              f"MSE {(e[b] ** 2).mean():.5f}  |err| {e[b].abs().mean():.4f}", flush=True)
