"""
train_pawn_gate_cf.py - gate the pawn-structure-only net (pawn_head.py) with
the bot's two value heads (Jimmy, Dec 16).

Two designs, both fitted exactly as the SF + BT4 eval gate (train_gate_cf.py
--target eval, cf6m_gate_eval.pt): the same 4M SF19 positions (same seed and
draw), the same last 180,813 held out, target Stockfish 19's tanh(cp / 400),
MSE, 6 epochs, batch 8,192, AdamW lr 3e-3 cosine, weight decay 1e-4; trunk,
heads and pawn net frozen, features computed once.

  soft3  value = w0 v_sf + w1 v_bt4 + w2 v_pawn, w = softmax(MLP(mean trunk
         token, the three values and their differences))  (train_gate3_cf.Soft3)
  ontop  value = v_live + w (v_pawn - v_live), v_live = the shipped eval gate's
         value, w = sigmoid(MLP(mean trunk token, v_live, v_pawn, difference))
         (train_gate_cf.Gate): the pawn net as a correction to what plays now

Report on SF19 held-out and the Lichess yardstick (all 200k, never trained on;
the check that has predicted play for every gate so far): each head alone, the
live eval gate, both designs. Mean pawn weight by piece count.

    python -u train_pawn_gate_cf.py --pawn checkpoints/pawnnet_best.pt --out checkpoints/cf6m_pgate
"""

import time

import numpy as np
import torch
import torch.nn.functional as F

from pawn_head import load_pawn
from train_gate3_cf import Soft3
from train_gate_cf import Gate, load_two_head, trunk
from train_v2 import EVAL_RECORD, arg, to_device


@torch.no_grad()
def features(m, live, pawn, recs, device, bs=4096):
    P, V = [], []
    for i in range(0, len(recs), bs):
        x = to_device(recs[i:i + bs], device, 400.0)[0]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            t = trunk(m, x)
            vs = m.value_fc(m.value_proj(t).flatten(1)).squeeze(1).float()
            vb = m.value_fc_bt4(m.value_proj_bt4(t).flatten(1)).squeeze(1).float()
            vp = pawn(x.float()).float()
        pooled = t.float().mean(1)
        w = live(pooled, vs, vb)
        vl = vs + w * (vb - vs)
        P.append(pooled.half().cpu())
        V.append(torch.stack([vs, vb, vp, vl], 1).cpu())
    return {"P": torch.cat(P), "V": torch.cat(V),
            "N": torch.from_numpy((recs["pieces"] != 0).sum(1).astype(np.int64)),
            "T": torch.from_numpy(np.tanh(recs["cp"].astype(np.float32) / 400.0))}


def fit(model, call, tr, device, epochs, batch, lr, rng):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(tr["T"])
    steps = epochs * ((n + batch - 1) // batch)
    for step in range(1, steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr * 0.5 * (1 + np.cos(np.pi * step / steps))
        idx = torch.from_numpy(rng.integers(0, n, batch))
        P, V, T = tr["P"][idx].float().to(device), tr["V"][idx].to(device), tr["T"][idx].to(device)
        loss = F.mse_loss(call(P, V)[0], T)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    return steps, loss.item()


def main():
    heads = arg("--heads", "checkpoints/cf6m_bt4h_final.pt")
    live_path = arg("--live", "checkpoints/cf6m_gate_eval.pt")
    pawn_path = arg("--pawn", "checkpoints/pawnnet_best.pt")
    out = arg("--out", "checkpoints/cf6m_pgate")
    sf19_path = arg("--sf19", "data/sf19/sf19_base.bin")
    sf19_n = arg("--sf19-n", 4_000_000, int)
    epochs = arg("--epochs", 6, int)
    batch = arg("--batch", 8192, int)
    lr = arg("--lr", 3e-3, float)
    yard_n = arg("--yard-n", 200_000, int)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(1)
    torch.manual_seed(1)

    m, _ = load_two_head(heads, device)
    g = torch.load(live_path, map_location="cpu")
    if g.get("heads_ckpt") != heads or float(g.get("bt4_rescale", 1.0)) != 1.0:
        raise SystemExit(f"{live_path} was fitted on {g.get('heads_ckpt')} (rescale {g.get('bt4_rescale')})")
    live = Gate()
    live.load_state_dict(g["gate"])
    live.to(device).eval()
    for p in live.parameters():
        p.requires_grad_(False)
    pawn, pck = load_pawn(pawn_path, device)
    print(f"heads {heads}, live gate {live_path}, pawn net {pawn_path} (step {pck['step']}, "
          f"{pck['channels']} x {pck['blocks']})", flush=True)

    t0 = time.time()
    allsf = np.memmap(sf19_path, dtype=EVAL_RECORD, mode="r")
    n_hold = min(200_000, len(allsf) // 100)
    pick = np.sort(rng.choice(len(allsf) - n_hold, size=min(sf19_n, len(allsf) - n_hold), replace=False))
    recs = {"SF19 train": np.asarray(allsf[pick]), "SF19 held-out": np.asarray(allsf[-n_hold:]),
            "yardstick": np.asarray(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:yard_n])}
    for k, r in recs.items():
        print(f"  {k}: {len(r):,} positions", flush=True)
    D = {k: features(m, live, pawn, r, device) for k, r in recs.items()}
    print(f"features in {time.time() - t0:.0f} s", flush=True)

    soft3 = Soft3().to(device)

    def call_soft3(P, V):
        w = soft3.weights(P, V[:, 0], V[:, 1], V[:, 2])
        return (w * V[:, :3]).sum(1), w[:, 2]

    ontop = Gate().to(device)

    def call_ontop(P, V):
        w = ontop(P, V[:, 3], V[:, 2])
        return V[:, 3] + w * (V[:, 2] - V[:, 3]), w

    for name, model, call in (("soft3", soft3, call_soft3), ("ontop", ontop, call_ontop)):
        t0 = time.time()
        steps, last = fit(model, call, D["SF19 train"], device, epochs, batch, lr, rng)
        print(f"{name}: {steps:,} steps in {time.time() - t0:.0f} s, last loss {last:.5f}", flush=True)

    @torch.no_grad()
    def run(call, d):
        vals, ws = [], []
        for i in range(0, len(d["T"]), 65536):
            v, w = call(d["P"][i:i + 65536].float().to(device), d["V"][i:i + 65536].to(device))
            vals.append(v.cpu())
            ws.append(w.cpu())
        return torch.cat(vals), torch.cat(ws)

    print("\nheld-out MSE / mean |error| against tanh(cp/400)")
    rows, wts = {}, {}
    for k in ("SF19 held-out", "yardstick"):
        d = D[k]
        s3, w3 = run(call_soft3, d)
        ot, wo = run(call_ontop, d)
        wts[k] = (w3, wo, d["N"])
        cont = {"SF head alone (cf6m_swa)": d["V"][:, 0], "BT4 head alone": d["V"][:, 1],
                "pawn net alone": d["V"][:, 2], "live eval gate (the bot)": d["V"][:, 3],
                "soft3: SF + BT4 + pawn": s3, "ontop: live gate + pawn": ot}
        for name, v in cont.items():
            rows.setdefault(name, []).append(f"{((v - d['T']) ** 2).mean():.5f} / {(v - d['T']).abs().mean():.4f}")
    print(f"  {'':30s} {'SF19 held-out':>20s}   {'Lichess yardstick':>20s}")
    for name, r in rows.items():
        print(f"  {name:30s} {r[0]:>20s}   {r[1]:>20s}")

    print("\nmean weight on the pawn net by piece count (soft3 / ontop)")
    for k, (w3, wo, N) in wts.items():
        parts = []
        for lo, hi in ((2, 8), (9, 12), (13, 18), (19, 24), (25, 32)):
            s = (N >= lo) & (N <= hi)
            if s.sum() > 50:
                parts.append(f"{lo}-{hi}: {w3[s].mean():.3f} / {wo[s].mean():.3f}")
        print(f"  {k}: " + ", ".join(parts))

    torch.save({"design": "sf3", "state": {k: v.cpu() for k, v in soft3.state_dict().items()},
                "heads_ckpt": heads, "pawn_ckpt": pawn_path,
                "note": "Soft3 over SF, BT4 and pawn-net values, fitted to SF19's eval"}, out + "_soft3.pt")
    torch.save({"design": "ontop", "gate": {k: v.cpu() for k, v in ontop.state_dict().items()},
                "live_gate": live_path, "heads_ckpt": heads, "pawn_ckpt": pawn_path,
                "note": "v_live + w (v_pawn - v_live), w = Gate(mean token, v_live, v_pawn), fitted to SF19's eval"},
               out + "_ontop.pt")
    print(f"\nsaved {out}_soft3.pt, {out}_ontop.pt", flush=True)


if __name__ == "__main__":
    main()
