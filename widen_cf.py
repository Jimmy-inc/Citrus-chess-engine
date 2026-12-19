"""widen_cf.py - grow a ChessFormer's feed-forward layers, function-preserving
(Dec 14; Net2Net, Chen et al. 2016, in its simplest form).

Each block's FFN is Linear(d, ff) -> Mish -> Linear(ff, d). The new hidden units
get input weights drawn like the old ones' (same per-layer std), bias 0, and
output weights exactly 0, so the widened net computes the same function as the
original (checked here on real positions) while every new unit already has a
gradient (Mish(0) = 0 but its slope there is 0.6, and the input weights are not
zero). Training then decides what the new units learn.

Why the FFN: on the A4000 at the engine's batch of 48, ff 256 -> 1024 costs
+21% a forward pass, while a wider d_model or more layers cost 60-125%
(width_bench.py).

    python widen_cf.py --ckpt checkpoints/cf6m_swa.pt --d-ff 1024 --out checkpoints/cf6m_ff1024_init.pt
"""
import sys
import numpy as np
import torch
import search_v2
from train_v2 import EVAL_RECORD, to_device


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


src, ff, out = arg("--ckpt"), int(arg("--d-ff", 1024)), arg("--out")
torch.manual_seed(int(arg("--seed", 1)))
ck = torch.load(src, map_location="cpu")
assert ck.get("arch") == "cf6m"
old_ff = ck.get("d_ff", 256)
assert ff > old_ff, f"--d-ff {ff} must exceed the net's {old_ff}"
sd = {k: v.clone() for k, v in ck["model"].items()}
n_blocks = 0
for k in list(sd):
    if not k.endswith("ffn.0.weight"):
        continue
    pre = k[: -len("0.weight")]
    w1, b1, w2 = sd[pre + "0.weight"], sd[pre + "0.bias"], sd[pre + "2.weight"]
    d = w1.shape[1]
    extra = ff - old_ff
    new_w1 = torch.randn(extra, d, dtype=w1.dtype) * w1.std()
    sd[pre + "0.weight"] = torch.cat([w1, new_w1], 0)
    sd[pre + "0.bias"] = torch.cat([b1, torch.zeros(extra, dtype=b1.dtype)], 0)
    sd[pre + "2.weight"] = torch.cat([w2, torch.zeros(w2.shape[0], extra, dtype=w2.dtype)], 1)
    n_blocks += 1
blob = {k: v for k, v in ck.items() if k not in ("opt", "scaler", "swa")}
blob.update(model=sd, d_ff=ff, step=0, best_error=float("inf"), widened_from=src)
torch.save(blob, out)

# check: same outputs as the original
a, _ = search_v2.load(src)
b, _ = search_v2.load(out)
recs = np.asarray(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:2048])
x = to_device(recs, torch.device("cpu"), 400.0)[0]
with torch.no_grad():
    pa, va = a(x)[:2]
    pb, vb = b(x)[:2]
pa_n = sum(p.numel() for p in a.parameters())
pb_n = sum(p.numel() for p in b.parameters())
print(f"{out}: {n_blocks} blocks, d_ff {old_ff} -> {ff}, parameters {pa_n/1e6:.2f}M -> {pb_n/1e6:.2f}M; "
      f"on 2,048 positions max |policy diff| {(pa - pb).abs().max().item():.2e}, "
      f"max |value diff| {(va - vb).abs().max().item():.2e}")
