"""
train_gate3_cf.py - three ways of mixing cf6m's three value heads (original =
Lichess Stockfish evals, BT4, Incipit; train_inc_head_cf.py), Nov 26. Every
head, the trunk and the policy stay frozen; trunk features and the three head
values are computed once per position and the mixers train on them in memory.

  hier    Jimmy's three-layer design. g1 mixes SF and BT4, fitted to SF19's
          eval on SF19 positions; g2 mixes BT4 and Incipit, fitted to BT4's eval
          on BT4 positions; g3 mixes g1's and g2's outputs, fitted to SF19's eval
          on SF19 positions (g1, g2 frozen by then). Each g is train_gate_cf's
          Gate (mean trunk token + the two values in, w in (0, 1) out):
          m = a + w (b - a).
  res3    one gate, softmax over the three heads (value = sum w_i v_i), fitted to
          game results on thirds SF19 / BT4 / Incipit positions, with its own
          calibration result ~ tanh(a atanh(value)) (as train_gate_cf.py).
  sf3     the same softmax gate fitted to SF19's eval on SF19 positions, no
          calibration.

Targets: SF19 tanh(cp / 400) (the scale the original head learned); BT4
tanh(score / S_bt4) and Incipit tanh(score / S_inc), the S each head was
trained with (stored in the heads checkpoint). Results side to move.

Report, held out, for each head alone and each design (the raw mix, as the
engine would play it): mean |error| against each source's eval and the Lichess
yardstick (evals_d22_valtail, tanh(cp/400)); MSE against each source's results
after a calibration a fitted on that source's training positions; mean weights,
and by material.

Saves checkpoints/cf6m_g3_{hier,res3,sf3}.pt (design, weights, heads checkpoint);
chessformer_fast.py --gate3 FILE --fused exports one.
    python -u train_gate3_cf.py --ckpt checkpoints/cf6m_inch_final.pt \\
        --inc data/incipit/inc_gate.bin --inc-hold data/incipit/inc_val.bin
"""

import copy
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chessformer import ChessFormerV2
from train_gate_cf import Gate, trunk, val_file
from train_v2 import EVAL_RECORD, arg, to_device


def load_three_head(path, device):
    ck = torch.load(path, map_location="cpu")
    m = ChessFormerV2(layers=ck.get("blocks") or 8, d_model=ck.get("channels") or 256,
                      value_channels=ck.get("value_channels") or 16, value_hidden=ck.get("value_hidden") or 256)
    for suf in ("bt4", "inc"):
        setattr(m, f"value_proj_{suf}", copy.deepcopy(m.value_proj))
        setattr(m, f"value_fc_{suf}", copy.deepcopy(m.value_fc))
    missing, unexpected = m.load_state_dict(ck["model"], strict=False)
    if missing or unexpected:
        sys.exit(f"{path} does not have all three heads: missing {missing[:4]}, unexpected {unexpected[:4]}")
    m.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, ck


def head_values(m, t):
    vs = m.value_fc(m.value_proj(t).flatten(1)).squeeze(1)
    vb = m.value_fc_bt4(m.value_proj_bt4(t).flatten(1)).squeeze(1)
    vi = m.value_fc_inc(m.value_proj_inc(t).flatten(1)).squeeze(1)
    return vs, vb, vi


@torch.no_grad()
def features3(m, recs, device, bs=4096):
    P, V = [], []
    for i in range(0, len(recs), bs):
        x = to_device(recs[i:i + bs], device, 400.0)[0]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            t = trunk(m, x)
            vs, vb, vi = head_values(m, t)
        P.append(t.float().mean(1).half().cpu())
        V.append(torch.stack([vs.float(), vb.float(), vi.float()], 1).cpu())
    return torch.cat(P), torch.cat(V)


class Soft3(nn.Module):
    """Softmax weights over the three heads from the mean trunk token and the values."""

    def __init__(self, d=256, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + 6, hidden), nn.ReLU(), nn.Linear(hidden, 3))
        nn.init.zeros_(self.net[2].weight)            # starts at 1/3 each
        nn.init.zeros_(self.net[2].bias)

    def weights(self, pooled, vs, vb, vi):
        z = torch.cat([pooled, vs[:, None], vb[:, None], vi[:, None],
                       (vb - vs)[:, None], (vi - vs)[:, None], (vi - vb)[:, None]], 1)
        return torch.softmax(self.net(z), 1)

    def forward(self, pooled, vs, vb, vi):
        w = self.weights(pooled, vs, vb, vi)
        return w[:, 0] * vs + w[:, 1] * vb + w[:, 2] * vi


class Hier(nn.Module):
    """g1(SF, BT4), g2(BT4, Incipit), g3(g1's mix, g2's mix)."""

    def __init__(self):
        super().__init__()
        self.g1, self.g2, self.g3 = Gate(), Gate(), Gate()

    def parts(self, pooled, vs, vb, vi):
        w1 = self.g1(pooled, vs, vb)
        m1 = vs + w1 * (vb - vs)
        w2 = self.g2(pooled, vb, vi)
        m2 = vb + w2 * (vi - vb)
        w3 = self.g3(pooled, m1, m2)
        return m1 + w3 * (m2 - m1), m1, m2, w1, w2, w3

    def forward(self, pooled, vs, vb, vi):
        return self.parts(pooled, vs, vb, vi)[0]


def make_mixer(design):
    return Hier() if design == "hier" else Soft3()


def calibrated(v, a):
    return torch.tanh(a * torch.atanh(v.clamp(-0.999, 0.999)))


def main():
    ckpt = arg("--ckpt", "checkpoints/cf6m_inch_final.pt")
    sf19_path = arg("--sf19", "data/sf19/sf19_base.bin")
    sf19_n = arg("--sf19-n", 4_000_000, int)
    bt4_paths = arg("--bt4", "nnue/data/val_aug23.txt,nnue/data/gate_bt4_jul22.txt").split(",")
    bt4_hold = arg("--bt4-hold", 50_000, int)
    inc_path = arg("--inc", "data/incipit/inc_gate.bin")
    inc_hold_path = arg("--inc-hold", "data/incipit/inc_val.bin")
    epochs = arg("--epochs", 6, int)
    batch = arg("--batch", 8192, int)
    lr = arg("--lr", 3e-3, float)
    out = arg("--out", "checkpoints/cf6m_g3")
    limit = arg("--limit", 0, int)                    # smoke tests: cap every set
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
    rng = np.random.default_rng(1)
    torch.manual_seed(1)
    m, ck = load_three_head(ckpt, device)
    S_bt4, S_inc = float(ck.get("bt4_scale_S") or 2110.0), float(ck.get("inc_scale_S") or 2230.0)
    print(f"{ckpt}: three heads; BT4 S {S_bt4:.0f}, Incipit S {S_inc:.0f}; device {device}", flush=True)

    cap = (lambda r, s: (r[:limit], s[:limit])) if limit else (lambda r, s: (r, s))
    t0 = time.time()
    allsf = np.memmap(sf19_path, dtype=EVAL_RECORD, mode="r")
    allres = np.memmap(sf19_path[:-4] + ".result", dtype=np.int8, mode="r")
    n_hold = min(200_000, len(allsf) // 100)
    pick = np.sort(rng.choice(len(allsf) - n_hold, size=min(sf19_n, len(allsf) - n_hold), replace=False))
    raw = {"SF19": {"train": cap(np.asarray(allsf[pick]), np.asarray(allres[pick], dtype=np.float32)),
                    "hold": cap(np.asarray(allsf[-n_hold:]), np.asarray(allres[-n_hold:], dtype=np.float32))}}
    b_recs, b_res = [], []
    for k, p in enumerate(bt4_paths):
        r, s = val_file(p)
        if k == 0:
            hold = (r[:bt4_hold], s[:bt4_hold])
            r, s = r[bt4_hold:], s[bt4_hold:]
        b_recs.append(r); b_res.append(s)
    raw["BT4"] = {"train": cap(np.concatenate(b_recs), np.concatenate(b_res)), "hold": cap(*hold)}
    for part, path in (("train", inc_path), ("hold", inc_hold_path)):
        r = np.array(np.memmap(path, dtype=EVAL_RECORD, mode="r"))
        s = np.fromfile(path[:-4] + ".result", dtype=np.int8).astype(np.float32)
        assert len(r) == len(s), path
        raw.setdefault("INC", {})[part] = cap(r, s)
    yard = np.array(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r"))
    if limit:
        yard = yard[:limit]
    scale = {"SF19": 400.0, "BT4": S_bt4, "INC": S_inc}
    for src, d in raw.items():
        for part, (r, s) in d.items():
            print(f"  {src} {part}: {len(r):,} positions, results +{(s > 0).mean():.1%} ={(s == 0).mean():.1%} "
                  f"-{(s < 0).mean():.1%}", flush=True)
    print(f"  Lichess yardstick: {len(yard):,}; data loaded in {time.time() - t0:.0f} s", flush=True)

    t0 = time.time()
    D = {}
    for src, d in raw.items():
        for part, (r, s) in d.items():
            P, V = features3(m, r, device)
            ev = torch.from_numpy(np.tanh(r["cp"].astype(np.float32) / scale[src]))
            npieces = torch.from_numpy((r["pieces"] != 0).sum(1).astype(np.float32))
            D[(src, part)] = dict(P=P, V=V, EV=ev, R=torch.from_numpy(s), N=npieces)
    P, V = features3(m, yard, device)
    D[("LICHESS", "hold")] = dict(P=P, V=V, EV=torch.from_numpy(np.tanh(yard["cp"].astype(np.float32) / 400.0)),
                                  R=None, N=torch.from_numpy((yard["pieces"] != 0).sum(1).astype(np.float32)))
    print(f"trunk features and three heads for all positions in {time.time() - t0:.0f} s", flush=True)
    for src in ("SF19", "BT4", "INC", "LICHESS"):
        V = D[(src, "hold")]["V"].numpy()
        c = np.corrcoef(V.T)
        print(f"  {src} held-out head correlations: SF-BT4 {c[0, 1]:.3f}, SF-Inc {c[0, 2]:.3f}, BT4-Inc {c[1, 2]:.3f}",
              flush=True)

    def batch_of(src, n):
        d = D[(src, "train")]
        idx = torch.from_numpy(rng.integers(0, len(d["R"]), n))
        P, V = d["P"][idx].float().to(device), d["V"][idx].to(device)
        return P, V[:, 0], V[:, 1], V[:, 2], d["EV"][idx].to(device), d["R"][idx].to(device)

    def train(params, sources, loss_fn, tag):
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        n = sum(len(D[(s, "train")]["R"]) for s in sources)
        steps = epochs * max(1, (n + batch - 1) // batch)
        t0 = time.time()
        for step in range(1, steps + 1):
            for g in opt.param_groups:
                g["lr"] = lr * 0.5 * (1 + np.cos(np.pi * step / steps))
            loss = 0.0
            for s in sources:
                loss = loss + loss_fn(*batch_of(s, batch // len(sources)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        print(f"  {tag}: {steps:,} steps in {time.time() - t0:.0f} s, last loss {loss.item():.5f}", flush=True)

    # --- hier: g1 on SF19 eval, g2 on BT4 eval, g3 on SF19 eval
    hier = Hier().to(device)
    print("training hier", flush=True)
    train(list(hier.g1.parameters()), ["SF19"],
          lambda P, vs, vb, vi, ev, r: F.mse_loss(vs + hier.g1(P, vs, vb) * (vb - vs), ev), "g1 (SF/BT4 -> SF19 eval)")
    train(list(hier.g2.parameters()), ["BT4"],
          lambda P, vs, vb, vi, ev, r: F.mse_loss(vb + hier.g2(P, vb, vi) * (vi - vb), ev), "g2 (BT4/Inc -> BT4 eval)")
    for p in list(hier.g1.parameters()) + list(hier.g2.parameters()):
        p.requires_grad_(False)
    train(list(hier.g3.parameters()), ["SF19"],
          lambda P, vs, vb, vi, ev, r: F.mse_loss(hier(P, vs, vb, vi), ev), "g3 (g1/g2 -> SF19 eval)")

    # --- res3: softmax gate on results, thirds of each source, with calibration a
    res3 = Soft3().to(device)
    raw_a = nn.Parameter(torch.tensor(0.5413, device=device))      # softplus -> 1.0
    print("training res3", flush=True)
    train(list(res3.parameters()) + [raw_a], ["SF19", "BT4", "INC"],
          lambda P, vs, vb, vi, ev, r: F.mse_loss(calibrated(res3(P, vs, vb, vi), F.softplus(raw_a)), r),
          "res3 (softmax -> results)")

    # --- sf3: softmax gate on SF19 eval
    sf3 = Soft3().to(device)
    print("training sf3", flush=True)
    train(list(sf3.parameters()), ["SF19"],
          lambda P, vs, vb, vi, ev, r: F.mse_loss(sf3(P, vs, vb, vi), ev), "sf3 (softmax -> SF19 eval)")

    # --- report
    for mod in (hier, res3, sf3):
        mod.eval()
    contenders = {
        "SF head": lambda P, vs, vb, vi: vs,
        "BT4 head": lambda P, vs, vb, vi: vb,
        "Incipit head": lambda P, vs, vb, vi: vi,
        "hier": lambda P, vs, vb, vi: hier(P, vs, vb, vi),
        "res3": lambda P, vs, vb, vi: res3(P, vs, vb, vi),
        "sf3": lambda P, vs, vb, vi: sf3(P, vs, vb, vi),
    }

    @torch.no_grad()
    def values(fn, d):
        out = []
        for i in range(0, len(d["EV"]), 65536):
            P = d["P"][i:i + 65536].float().to(device)
            V = d["V"][i:i + 65536].to(device)
            out.append(fn(P, V[:, 0], V[:, 1], V[:, 2]).cpu())
        return torch.cat(out)

    a_grid = torch.arange(0.5, 6.01, 0.05)

    def fit_a(v, r):
        return float(a_grid[int(torch.stack([((calibrated(v, a) - r) ** 2).mean() for a in a_grid]).argmin())])

    print("\nheld-out results (raw mix, as the engine plays it); lower is better")
    print(f"  {'':14s}{'Lichess':>9s}{'SF19 ev':>9s}{'BT4 ev':>9s}{'Inc ev':>9s}"
          f"{'SF19 res':>10s}{'BT4 res':>10s}{'Inc res':>10s}   (eval: mean |error|; results: MSE after a)")
    summary = {}
    for name, fn in contenders.items():
        row = []
        for src in ("LICHESS", "SF19", "BT4", "INC"):
            d = D[(src, "hold")]
            row.append((values(fn, d) - d["EV"]).abs().mean().item())
        for src in ("SF19", "BT4", "INC"):
            tr = D[(src, "train")]
            sub = {k: (v[:300_000] if v is not None else None) for k, v in tr.items()}
            a = fit_a(values(fn, sub), sub["R"])
            d = D[(src, "hold")]
            row.append(((calibrated(values(fn, d), a) - d["R"]) ** 2).mean().item())
        summary[name] = row
        print(f"  {name:14s}" + "".join(f"{x:9.4f}" for x in row[:4]) + "".join(f"{x:10.5f}" for x in row[4:]))

    @torch.no_grad()
    def weight_report(name, wfn):
        for src in ("LICHESS", "SF19", "BT4", "INC"):
            d = D[(src, "hold")]
            P, V = d["P"][:200_000].float().to(device), d["V"][:200_000].to(device)
            W = wfn(P, V[:, 0], V[:, 1], V[:, 2]).cpu()
            N = d["N"][:200_000]
            by = []
            for lo, hi in [(2, 10), (11, 20), (21, 32)]:
                k = (N >= lo) & (N <= hi)
                if k.any():
                    by.append(f"{lo}-{hi} pieces " + "/".join(f"{x:.2f}" for x in W[k].mean(0).tolist()))
            print(f"  {name} weights on {src}: mean " + "/".join(f"{x:.2f}" for x in W.mean(0).tolist())
                  + "; " + ", ".join(by))

    print("\nweights (hier: w1 SF->BT4, w2 BT4->Inc, w3 g1->g2; res3/sf3: SF/BT4/Inc)")
    weight_report("hier", lambda P, vs, vb, vi: torch.stack(hier.parts(P, vs, vb, vi)[3:], 1))
    weight_report("res3", lambda P, vs, vb, vi: res3.weights(P, vs, vb, vi))
    weight_report("sf3", lambda P, vs, vb, vi: sf3.weights(P, vs, vb, vi))

    for design, mod, extra in (("hier", hier, {}), ("res3", res3, {"a": F.softplus(raw_a).item()}), ("sf3", sf3, {})):
        torch.save(dict(design=design, state={k: v.cpu() for k, v in mod.state_dict().items()}, heads_ckpt=ckpt,
                        held_out=dict(zip(["lichess", "sf19_ev", "bt4_ev", "inc_ev", "sf19_res", "bt4_res", "inc_res"],
                                          summary[design])), **extra), f"{out}_{design}.pt")
        print(f"saved {out}_{design}.pt", flush=True)


if __name__ == "__main__":
    main()
