"""
train_bucket_gate_cf.py - a gate over the three piece-count value heads of
cf6m_bucket (train_bucket_heads_cf.py; heads for <= 10, 11-20 and 21+ pieces),
Jimmy, Dec 3. Instead of the hard switch by piece count, a softmax gate
(train_gate3_cf.Soft3: mean trunk token + the three values and their
differences -> three weights) mixes all three heads for every position:

    value = w0 v_b0 + w1 v_b1 + w2 v_b2,   w = softmax(MLP(...))

Fitted exactly as the SF + BT4 eval gate (train_gate_cf.py --target eval,
cf6m_gate_eval.pt): the same 4M SF19 positions (same seed and draw), the same
last 180,813 held out, target Stockfish 19's eval tanh(cp / 400), MSE, 6 epochs,
batch 8,192, AdamW lr 3e-3 cosine, weight decay 1e-4. Trunk, policy and heads
frozen: features are computed once per position and the gate trains in memory.

Report, for the routed heads (what cf6m_bucket plays), each head alone, the
original cf6m head and the gate: SF19 held-out MSE and mean |error|, and the
Lichess yardstick (evals_d22_valtail, all 200k, never trained on): the honest
check, which has predicted play for every gate so far. Mean weights by piece
count.

Saves OUT.pt (design sf3, weights, heads checkpoint); export
chessformer_fast.py --bgate OUT.pt --fused.
    python -u train_bucket_gate_cf.py --ckpt checkpoints/cf6m_bucket_final.pt \\
        --out checkpoints/cf6m_bgate
"""

import copy
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from chessformer import ChessFormerV2
from train_gate3_cf import Soft3
from train_gate_cf import trunk
from train_v2 import EVAL_RECORD, arg, to_device


def load_bucket(path, device):
    ck = torch.load(path, map_location="cpu")
    m = ChessFormerV2(layers=ck.get("blocks") or 8, d_model=ck.get("channels") or 256,
                      value_channels=ck.get("value_channels") or 16, value_hidden=ck.get("value_hidden") or 256)
    for i in range(3):
        setattr(m, f"value_proj_b{i}", copy.deepcopy(m.value_proj))
        setattr(m, f"value_fc_b{i}", copy.deepcopy(m.value_fc))
    missing, unexpected = m.load_state_dict(ck["model"], strict=False)
    if missing or unexpected or "buckets" not in ck:
        sys.exit(f"{path} is not a bucket-head checkpoint: missing {missing[:4]}, unexpected {unexpected[:4]}")
    m.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, ck


def bucket_values(m, t):
    """(original head, bucket heads 0/1/2) for trunk tokens t."""
    v0 = m.value_fc(m.value_proj(t).flatten(1)).squeeze(1)
    vb = [getattr(m, f"value_fc_b{i}")(getattr(m, f"value_proj_b{i}")(t).flatten(1)).squeeze(1) for i in range(3)]
    return v0, vb


@torch.no_grad()
def features(m, recs, device, bs=4096):
    P, V, O = [], [], []
    for i in range(0, len(recs), bs):
        x = to_device(recs[i:i + bs], device, 400.0)[0]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            t = trunk(m, x)
            v0, vb = bucket_values(m, t)
        P.append(t.float().mean(1).half().cpu())
        V.append(torch.stack([v.float() for v in vb], 1).cpu())
        O.append(v0.float().cpu())
    pieces = torch.from_numpy((recs["pieces"] != 0).sum(1).astype(np.int64))
    tgt = torch.from_numpy(np.tanh(recs["cp"].astype(np.float32) / 400.0))
    return {"P": torch.cat(P), "V": torch.cat(V), "O": torch.cat(O), "N": pieces, "T": tgt}


def main():
    ckpt = arg("--ckpt", "checkpoints/cf6m_bucket_final.pt")
    out = arg("--out", "checkpoints/cf6m_bgate")
    sf19_path = arg("--sf19", "data/sf19/sf19_base.bin")
    sf19_n = arg("--sf19-n", 4_000_000, int)
    epochs = arg("--epochs", 6, int)
    batch = arg("--batch", 8192, int)
    lr = arg("--lr", 3e-3, float)
    yard_n = arg("--yard-n", 200_000, int)
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
    rng = np.random.default_rng(1)
    torch.manual_seed(1)
    m, ck = load_bucket(ckpt, device)
    e0, e1 = ck["buckets"]
    print(f"{ckpt}: cf6m step {ck.get('step')}, bucket heads (<= {e0}, {e0 + 1}-{e1}, > {e1}), head step "
          f"{ck.get('head_step')}", flush=True)

    t0 = time.time()
    allsf = np.memmap(sf19_path, dtype=EVAL_RECORD, mode="r")
    n_hold = min(200_000, len(allsf) // 100)
    pick = np.sort(rng.choice(len(allsf) - n_hold, size=min(sf19_n, len(allsf) - n_hold), replace=False))
    recs = {"SF19 train": np.asarray(allsf[pick]), "SF19 held-out": np.asarray(allsf[-n_hold:]),
            "yardstick": np.asarray(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:yard_n])}
    for k, r in recs.items():
        print(f"  {k}: {len(r):,} positions", flush=True)
    D = {k: features(m, r, device) for k, r in recs.items()}
    print(f"features in {time.time() - t0:.0f} s", flush=True)

    gate = Soft3().to(device)
    opt = torch.optim.AdamW(gate.parameters(), lr=lr, weight_decay=1e-4)
    tr = D["SF19 train"]
    n = len(tr["T"])
    steps = epochs * ((n + batch - 1) // batch)
    t0 = time.time()
    for step in range(1, steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr * 0.5 * (1 + np.cos(np.pi * step / steps))
        idx = torch.from_numpy(rng.integers(0, n, batch))
        P, V, T = tr["P"][idx].float().to(device), tr["V"][idx].to(device), tr["T"][idx].to(device)
        loss = F.mse_loss(gate(P, V[:, 0], V[:, 1], V[:, 2]), T)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    gate.eval()
    print(f"gate: {steps:,} steps in {time.time() - t0:.0f} s, last loss {loss.item():.5f}", flush=True)

    @torch.no_grad()
    def mixed(d):
        vals, ws = [], []
        for i in range(0, len(d["T"]), 65536):
            P, V = d["P"][i:i + 65536].float().to(device), d["V"][i:i + 65536].to(device)
            w = gate.weights(P, V[:, 0], V[:, 1], V[:, 2])
            ws.append(w.cpu())
            vals.append((w * V).sum(1).cpu())
        return torch.cat(vals), torch.cat(ws)

    print("\nheld-out MSE / mean |error| against tanh(cp/400)")
    rows = {}
    for k in ("SF19 held-out", "yardstick"):
        d = D[k]
        b = (d["N"] > e0).long() + (d["N"] > e1).long()
        routed = d["V"].gather(1, b[:, None]).squeeze(1)
        g, w = mixed(d)
        cont = {"original cf6m head": d["O"], "routed buckets (cf6m_bucket)": routed,
                "head <=10 alone": d["V"][:, 0], "head 11-20 alone": d["V"][:, 1], "head 21+ alone": d["V"][:, 2],
                "gate": g}
        for name, v in cont.items():
            rows.setdefault(name, []).append(f"{((v - d['T']) ** 2).mean():.5f} / {(v - d['T']).abs().mean():.4f}")
        if k == "SF19 held-out":
            ws_sf = (w, d["N"])
        else:
            ws_y = (w, d["N"])
    print(f"  {'':32s} {'SF19 held-out':>20s}   {'Lichess yardstick':>20s}")
    for name, r in rows.items():
        print(f"  {name:32s} {r[0]:>20s}   {r[1]:>20s}")

    print("\ngate weights (<=10 / 11-20 / 21+ head) by piece count")
    for tag, (w, N) in (("SF19 held-out", ws_sf), ("yardstick", ws_y)):
        parts = []
        for lo, hi in ((2, 8), (9, 10), (11, 12), (13, 18), (19, 20), (21, 22), (23, 32)):
            s = (N >= lo) & (N <= hi)
            if s.sum() > 50:
                mw = w[s].mean(0)
                parts.append(f"{lo}-{hi}: {mw[0]:.2f}/{mw[1]:.2f}/{mw[2]:.2f}")
        print(f"  {tag}: " + ", ".join(parts))

    torch.save({"design": "sf3", "state": {k: v.cpu() for k, v in gate.state_dict().items()},
                "heads_ckpt": ckpt, "buckets": [e0, e1],
                "note": "Soft3 gate over cf6m_bucket's three piece-count heads, fitted to SF19's eval"},
               out + ".pt")
    print(f"\nsaved {out}.pt; export: chessformer_fast.py --bgate {out}.pt --fused", flush=True)


if __name__ == "__main__":
    main()
