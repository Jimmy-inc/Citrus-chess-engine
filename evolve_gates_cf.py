"""
evolve_gates_cf.py - evolution of six-gate arrangements over cf6m's value heads
(Jimmy, Nov 27; after the NASA evolved antenna), fitted to Stockfish 19's eval (or, with --pool lichess, to the Lichess
evals: target tanh(cp / 400) either way).

Heads (all frozen, on the frozen trunk): the original (Lichess Stockfish
evals), BT4, and the WDL head (train_wdl_head_cf.py), whose win - loss is
mapped back to the tanh scale through its eval -> WDL fit (score_to_cp, then
tanh(cp / 400)) so all three speak the same units.

A genome is six gates in order. Gate k reads a PRIMARY and a CORRECTION input,
each one of the three heads or the output of an earlier gate, and outputs
    primary + w * (correction - primary),
w from a small MLP (hidden 32) over primary, correction, their difference and
the CONTEXT signals the gate's genome switches on; its RANGE gene makes w
sigmoid (0, 1), a pure blend, or tanh (-1, 1), which may push away from the
correction (Jimmy's "add or subtract the difference"). The genome's value is
gate 6's output (gates nothing feeds are dead genes), clamped to (-1, 1).

Context signals, each one gene bit per gate:
  last   mean of the last trunk layer's 64 tokens (256)
  mid    mean of layer 4's tokens (256)
  pieces piece count / 32
  draw   the WDL head's draw probability
  ent    policy entropy (over the 4,672 outputs, legal or not) / log(4672)
  pmax   the policy's largest probability

Every genome is trained from scratch, end to end (all six gates at once), on
the same SF19 training positions (--train-n, Adam, --epochs), and scored by
MSE against tanh(cp / 400) on a separate SF19 validation set (fitness). The
best genomes are then scored once on the held-out SF19 tail (never used for
selection) and the Lichess yardstick. Baselines in the same harness: each head
alone, and one softmax gate over the three heads with every context signal
(sf3 with more inputs): if evolution cannot beat that, the arrangement is not
what matters.

Evolution: --pop genomes, --gens generations; keep the --elite best; the rest
are children of tournament-picked parents (gate-wise crossover, then each gene
mutated with probability --mut: a new primary or correction source, a context
bit flipped, the range switched). Seeded with random genomes plus three
hand-made ones (SF alone corrected by BT4, by WDL, and a chain of both).

    python -u evolve_gates_cf.py --ckpt checkpoints/cf6m_wdlh_final.pt --out checkpoints/cf6m_evo
"""

import copy
import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chessformer import ChessFormerV2
from train_v2 import EVAL_RECORD, arg, score_to_cp, to_device

HEADS = ["sf", "bt4", "wdl"]
CTX = ["last", "mid", "pieces", "draw", "ent", "pmax"]
CTX_DIM = {"last": 256, "mid": 256, "pieces": 1, "draw": 1, "ent": 1, "pmax": 1}
N_GATES = 6


def load_wdl_three(path, device):
    ck = torch.load(path, map_location="cpu")
    m = ChessFormerV2(layers=ck.get("blocks") or 8, d_model=ck.get("channels") or 256,
                      value_channels=ck.get("value_channels") or 16, value_hidden=ck.get("value_hidden") or 256)
    m.value_proj_bt4, m.value_fc_bt4 = copy.deepcopy(m.value_proj), copy.deepcopy(m.value_fc)
    m.value_proj_wdl = copy.deepcopy(m.value_proj)
    h = m.value_fc[0].out_features
    m.value_fc_wdl = nn.Sequential(copy.deepcopy(m.value_fc[0]), nn.ReLU(), nn.Linear(h, 3))
    missing, unexpected = m.load_state_dict(ck["model"], strict=False)
    if missing or unexpected:
        sys.exit(f"{path}: missing {missing[:4]}, unexpected {unexpected[:4]}")
    m.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, ck


@torch.no_grad()
def signals(m, recs, fit, device, bs=4096, scale=400.0, precise=False):
    """Per position: the three head values (tanh scale) and every context signal."""
    out = {k: [] for k in HEADS + CTX if k != "pieces"}
    amp = device.type == "cuda"
    for i in range(0, len(recs), bs):
        x = to_device(recs[i:i + bs], device, 400.0)[0]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            t = m.in_proj(x.flatten(2).transpose(1, 2)) * m.pos_mul + m.pos_add
            for j, blk in enumerate(m.blocks):
                t = blk(t)
                if j == 3:
                    mid = t.float().mean(1)
            vs = m.value_fc(m.value_proj(t).flatten(1)).squeeze(1).float()
            vb = m.value_fc_bt4(m.value_proj_bt4(t).flatten(1)).squeeze(1).float()
            lgw = m.value_fc_wdl(m.value_proj_wdl(t.float()).flatten(1)).float()
            p = torch.softmax(lgw, 1)
            pol = m(x)[0].float()
        lp = F.log_softmax(pol, 1)
        ent = -(lp.exp() * lp).sum(1) / math.log(pol.shape[1])
        score = (p[:, 0] - p[:, 2]).cpu().numpy()
        vw = torch.from_numpy(np.tanh(score_to_cp(score, fit) / 400.0).astype(np.float32))
        if precise:
            vw = wdl_logits_to_value(lgw, fit).cpu()
        out["sf"].append(vs.cpu()); out["bt4"].append(vb.cpu()); out["wdl"].append(vw)
        out["last"].append(t.float().mean(1).half().cpu()); out["mid"].append(mid.half().cpu())
        out["draw"].append(p[:, 1].cpu()); out["ent"].append(ent.cpu()); out["pmax"].append(lp.exp().max(1).values.cpu())
    d = {k: torch.cat(v) for k, v in out.items()}
    d["pieces"] = torch.from_numpy((recs["pieces"] != 0).sum(1).astype(np.float32) / 32)
    d["target"] = torch.from_numpy(np.tanh(recs["cp"].astype(np.float32) / scale))
    return d


def wdl_logits_to_value(lg, fit):
    """WDL logits -> tanh(cp / 400), cp the eval whose fitted WDL has the same win - loss,
    in float64 and log space: the same closed form as export_evo.EvoFast.wdl_to_value,
    so a gate trained on these values sees what the engine's net computes. (signals()
    instead takes win - loss in float32 and looks it up on a grid; with b ~ 18 that
    saturates from about +4 pawns, Dec 2.)"""
    a, b = float(fit[0]), float(fit[1])
    lg = lg.double()
    lw, ld, ll = lg[:, 0], lg[:, 1], lg[:, 2]
    lse = torch.logsumexp(lg, 1)
    win_side = lw >= ll
    l2 = math.log(2.0)
    u = torch.where(win_side, torch.logaddexp(ld, ll + l2), torch.logaddexp(ld, lw + l2)) - lse
    sabs = 1 - torch.exp(u)
    inv_k2 = math.exp(-2 * a / b)
    q = 1 + inv_k2
    num = sabs * q + torch.sqrt((sabs * q) ** 2 + 4 * torch.exp(u) * (1 + sabs) * inv_k2)
    c = (b * (torch.log(num) + a / b - l2 - u)).clamp(0.0, 3000.0)
    return torch.tanh(torch.where(win_side, c, -c) / 400.0).float()


def random_gene(k, rng):
    n_src = len(HEADS) + k
    prim = int(rng.integers(n_src))
    corr = int(rng.integers(n_src - 1))
    corr += corr >= prim
    return {"p": prim, "c": corr, "ctx": [bool(rng.random() < 0.3) for _ in CTX], "range": str(rng.choice(["blend", "signed"]))}


def random_genome(rng):
    return [random_gene(k, rng) for k in range(N_GATES)]


def describe(g):
    names = HEADS + [f"g{k + 1}" for k in range(N_GATES)]
    used = set()
    stack = [len(g) - 1]
    while stack:
        k = stack.pop()
        if k in used:
            continue
        used.add(k)
        for s in (g[k]["p"], g[k]["c"]):
            if s >= len(HEADS):
                stack.append(s - len(HEADS))
    parts = []
    for k in sorted(used):
        ctx = ",".join(c for c, on in zip(CTX, g[k]["ctx"]) if on) or "-"
        parts.append(f"g{k + 1}={names[g[k]['p']]}+{'w' if g[k]['range'] == 'blend' else 's'}({names[g[k]['c']]}) [{ctx}]")
    return "; ".join(parts)


class Net(nn.Module):
    def __init__(self, genome, hidden=32):
        super().__init__()
        self.genome = genome
        self.mlps = nn.ModuleList()
        for gene in genome:
            dim = 3 + sum(CTX_DIM[c] for c, on in zip(CTX, gene["ctx"]) if on)
            mlp = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))
            nn.init.zeros_(mlp[2].weight)
            nn.init.constant_(mlp[2].bias, -2.0 if gene["range"] == "blend" else 0.0)   # start near w = 0.12 / 0
            self.mlps.append(mlp)

    def forward(self, b):
        vals = [b["sf"], b["bt4"], b["wdl"]]
        for gene, mlp in zip(self.genome, self.mlps):
            p, c = vals[gene["p"]], vals[gene["c"]]
            z = [p[:, None], c[:, None], (c - p)[:, None]] + \
                [b[name].float() if CTX_DIM[name] > 1 else b[name].float()[:, None]
                 for name, on in zip(CTX, gene["ctx"]) if on]
            h = mlp(torch.cat(z, 1)).squeeze(1)
            w = torch.sigmoid(h) if gene["range"] == "blend" else torch.tanh(h)
            vals.append(p + w * (c - p))
        return vals[-1].clamp(-0.999, 0.999)


class Soft3All(nn.Module):
    """Baseline: one softmax gate over the three heads reading every context signal."""

    def __init__(self, hidden=64):
        super().__init__()
        dim = 6 + sum(CTX_DIM.values())
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, 3))
        nn.init.zeros_(self.net[2].weight)
        with torch.no_grad():                           # start mostly on the SF head (0.79 / 0.11 / 0.11), as
            self.net[2].bias.copy_(torch.tensor([2.0, 0.0, 0.0]))   # the gates start near their primary

    def forward(self, b):
        vs, vb, vw = b["sf"], b["bt4"], b["wdl"]
        z = torch.cat([vs[:, None], vb[:, None], vw[:, None], (vb - vs)[:, None], (vw - vs)[:, None], (vw - vb)[:, None]]
                      + [b[n].float() if CTX_DIM[n] > 1 else b[n].float()[:, None] for n in CTX], 1)
        w = torch.softmax(self.net(z), 1)
        return w[:, 0] * vs + w[:, 1] * vb + w[:, 2] * vw


def to_dev(d, idx, device):
    return {k: v[idx].to(device, non_blocking=True) for k, v in d.items()}


def train_eval(model, tr, va, device, epochs, batch, lr, seed):
    torch.manual_seed(seed)
    model.to(device)
    n = len(tr["target"])
    steps = epochs * ((n + batch - 1) // batch)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for step in range(steps):
        for pg in opt.param_groups:
            pg["lr"] = lr * 0.5 * (1 + math.cos(math.pi * step / steps))
        idx = torch.randint(0, n, (batch,), generator=g)
        b = to_dev(tr, idx, device)
        loss = F.mse_loss(model(b), b["target"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return mse(model, va, device)


@torch.no_grad()
def mse(model, d, device, bs=65536):
    model.eval()
    se = ae = 0.0
    n = len(d["target"])
    for i in range(0, n, bs):
        b = to_dev(d, torch.arange(i, min(n, i + bs)), device)
        e = model(b) - b["target"]
        se += (e ** 2).sum().item()
        ae += e.abs().sum().item()
    model.train()
    return se / n, ae / n


def mutate(g, rng, rate):
    g = copy.deepcopy(g)
    for k, gene in enumerate(g):
        n_src = len(HEADS) + k
        if rng.random() < rate:
            gene["p"] = int(rng.integers(n_src))
        if rng.random() < rate or gene["c"] == gene["p"]:
            c = int(rng.integers(n_src - 1))
            gene["c"] = c + (c >= gene["p"])
        gene["ctx"] = [(not on) if rng.random() < rate else on for on in gene["ctx"]]
        if rng.random() < rate:
            gene["range"] = "signed" if gene["range"] == "blend" else "blend"
    return g


def crossover(a, b, rng):
    return [copy.deepcopy(a[k] if rng.random() < 0.5 else b[k]) for k in range(N_GATES)]


def hand_made():
    off = [False] * len(CTX)
    last = [c == "last" for c in CTX]
    # g1..g5 copies of SF corrected by BT4 (dead genes except where used); g6 = the design
    sf_bt4 = {"p": 0, "c": 1, "ctx": last, "range": "blend"}
    sf_wdl = {"p": 0, "c": 2, "ctx": last, "range": "blend"}
    fill = [dict(sf_bt4) for _ in range(N_GATES - 1)]
    a = fill + [dict(sf_bt4)]
    b = fill + [dict(sf_wdl)]
    c = [dict(sf_bt4) for _ in range(N_GATES - 2)] + [dict(sf_bt4), {"p": len(HEADS) + 4, "c": 2, "ctx": last, "range": "signed"}]
    del off
    return [a, b, c]


def main():
    ckpt = arg("--ckpt", "checkpoints/cf6m_wdlh_final.pt")
    out = arg("--out", "checkpoints/cf6m_evo")
    sf19_path = arg("--sf19", "data/sf19/sf19_base.bin")
    train_n = arg("--train-n", 2_000_000, int)
    val_n = arg("--val-n", 200_000, int)
    pop_n = arg("--pop", 32, int)
    gens = arg("--gens", 25, int)
    elite = arg("--elite", 8, int)
    rate = arg("--mut", 0.15, float)
    epochs = arg("--epochs", 2, int)
    batch = arg("--batch", 8192, int)
    lr = arg("--lr", 3e-3, float)
    limit = arg("--limit", 0, int)
    seed_from = arg("--seed-from", "")            # continue from an earlier run's saved genomes
    gen0 = arg("--gen-offset", 0, int)            # generation numbers in the log continue from here
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    rng = np.random.default_rng(1)

    m, ck = load_wdl_three(ckpt, device)
    fit = tuple(ck["wdl_fit"])
    allsf = np.memmap(sf19_path, dtype=EVAL_RECORD, mode="r")
    n_hold = min(200_000, len(allsf) // 100)
    hold = np.array(allsf[-n_hold:])
    # --pool: where training and validation positions come from. Default the SF19 file
    # minus its held-out tail; "lichess" (Jimmy, Nov 27) is the 288.7M Lichess evals cf6m
    # trained on (evals_new + evals_d22, whose held-out tail is the yardstick), train and
    # validation drawn uniformly at random from all of them, disjoint.
    # "bt4" (Jimmy, Dec 1): Leela BT4's evals as the target, tanh(score / S) with S the
    # BT4 head's own scale (heads checkpoint, 2110). Positions: nnue/data/val_aug23.txt
    # (test80-2023-08-aug, never in the BT4 head's training stream) and
    # gate_bt4_jul22.txt; the first 50,000 of val_aug23 are a BT4 held-out set never
    # used for selection, train / validation drawn at random from the rest.
    pool_arg = arg("--pool", "sf19")
    tscale = 400.0
    bt4_hold = None
    if pool_arg == "bt4":
        from train_gate_cf import val_file
        tscale = float(ck.get("bt4_scale_S") or 2110.0)
        a, _ = val_file("nnue/data/val_aug23.txt")
        b, _ = val_file("nnue/data/gate_bt4_jul22.txt")
        bt4_hold = a[:50_000]
        files = [a[50_000:], b]
    elif pool_arg == "lichess":
        files = [np.memmap(f, dtype=EVAL_RECORD, mode="r") for f in ("data/evals_new.bin", "data/evals_d22.bin")]
    else:
        files = [allsf[:len(allsf) - n_hold]]
    sizes = np.array([len(f) for f in files])
    pool = int(sizes.sum())
    pick = rng.choice(pool, size=min(train_n + val_n, pool), replace=False)
    if limit:
        pick = pick[:limit]
    vn = len(pick) // 11 if limit else val_n
    starts = np.concatenate([[0], np.cumsum(sizes)])

    def gather(idx):
        idx = np.sort(idx)
        parts = []
        for k, f in enumerate(files):
            sel = idx[(idx >= starts[k]) & (idx < starts[k + 1])] - starts[k]
            parts.append(np.asarray(f[sel]))
        return np.concatenate(parts)
    tr_recs, va_recs = gather(pick[vn:]), gather(pick[:vn])
    tr_idx, va_idx = tr_recs, va_recs        # (lengths only, below)
    print(f"pool {pool_arg}: {pool:,} positions; train {len(tr_recs):,}, validation {len(va_recs):,}, "
          f"uniform at random, disjoint", flush=True)
    yard = np.array(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r"))
    if limit:
        hold, yard = hold[:limit // 10], yard[:limit // 10]
    t0 = time.time()
    tr = signals(m, tr_recs, fit, device, scale=tscale)
    va = signals(m, va_recs, fit, device, scale=tscale)
    bh = signals(m, bt4_hold[:limit // 10] if limit else bt4_hold, fit, device, scale=tscale) \
        if bt4_hold is not None else None
    ho = signals(m, hold, fit, device)
    ya = signals(m, yard, fit, device)
    print(f"{ckpt}: WDL fit a {fit[0]:.1f} b {fit[1]:.1f}; signals for train {len(tr_idx):,}, val {len(va_idx):,}, "
          f"SF19 held-out {len(hold):,}, Lichess {len(yard):,} in {time.time() - t0:.0f} s", flush=True)
    for name, d in (("val", va), ("Lichess", ya)):
        c = np.corrcoef(torch.stack([d["sf"], d["bt4"], d["wdl"]]).numpy())
        print(f"  {name}: head correlations SF-BT4 {c[0, 1]:.3f}, SF-WDL {c[0, 2]:.3f}, BT4-WDL {c[1, 2]:.3f}; "
              + ", ".join(f"{h} alone MSE {((d[h] - d['target']) ** 2).mean():.5f}" for h in HEADS), flush=True)

    t0 = time.time()
    base = Soft3All()
    base_val = train_eval(base, tr, va, device, epochs, batch, lr, 0)
    print(f"baseline softmax gate, all signals: val MSE {base_val[0]:.5f} ({time.time() - t0:.0f} s to train)", flush=True)

    if seed_from:
        prev = torch.load(seed_from, map_location="cpu", weights_only=False)
        seeds = prev.get("population") or prev["genomes"]
        pop = [copy.deepcopy(g) for g in seeds[:pop_n]]
        while len(pop) < pop_n:                      # fill with children of the seeds
            a, b = rng.choice(len(seeds), 2, replace=len(seeds) < 2)
            pop.append(mutate(crossover(seeds[a], seeds[b], rng), rng, rate))
        print(f"seeded from {seed_from}: {len(seeds)} genomes, population filled to {pop_n} with their children",
              flush=True)
    else:
        pop = hand_made() + [random_genome(rng) for _ in range(pop_n - 3)]
    scored = {}
    history = []
    for gen in range(gens):
        t0 = time.time()
        for i, g in enumerate(pop):
            key = json.dumps(g, sort_keys=True)
            if key not in scored:
                scored[key] = train_eval(Net(g), tr, va, device, epochs, batch, lr, gen * 1000 + i)
        ranked = sorted(pop, key=lambda g: scored[json.dumps(g, sort_keys=True)][0])
        best = ranked[0]
        bv = scored[json.dumps(best, sort_keys=True)][0]
        med = np.median([scored[json.dumps(g, sort_keys=True)][0] for g in pop])
        history.append((gen, bv, med))
        print(f"gen {gen0 + gen + 1:>2}: best val MSE {bv:.5f}, median {med:.5f} ({time.time() - t0:.0f} s) | {describe(best)}",
              flush=True)
        if (gen + 1) % 25 == 0:            # resumable: --seed-from OUT_pop.pt --gen-offset N
            torch.save({"population": ranked, "gen": gen0 + gen + 1, "history": history,
                        "heads_ckpt": ckpt}, out + "_pop.pt")
        if gen == gens - 1:
            break

        def tourney():
            a, b = rng.choice(len(ranked), 2, replace=False)
            return ranked[min(a, b)]
        children = [crossover(tourney(), tourney(), rng) for _ in range(pop_n - elite)]
        pop = ranked[:elite] + [mutate(c, rng, rate) for c in children]

    cols = [("val", va)] + ([("BT4 held-out", bh)] if bh is not None else []) + \
        [("SF19 held-out", ho), ("Lichess", ya)]
    print("\nfinal (val = selection set; the other sets never used for selection), MSE / mean |error|:")
    print(f"  {'':34s}" + "".join(f"{c:>20s}" for c, _ in cols))
    for h in HEADS:
        row = [((d[h] - d["target"]) ** 2).mean().item() for _, d in cols]
        row_a = [(d[h] - d["target"]).abs().mean().item() for _, d in cols]
        print(f"  {h + ' head alone':34s}" + "".join(f"{a:10.5f} /{b:.4f}" for a, b in zip(row, row_a)))
    results = []
    for name, model in [("softmax gate, all signals", base)] + \
            [(f"evolved #{i + 1}", None) for i in range(3)]:
        if model is None:
            g = ranked[int(name.split("#")[1]) - 1]
            model = Net(g)
            train_eval(model, tr, va, device, epochs, batch, lr, 777)
            results.append((name, g, model))
        r = [mse(model, d, device) for _, d in cols]
        print(f"  {name:34s}" + "".join(f"{a:10.5f} /{b:.4f}" for a, b in r), flush=True)
    for name, g, model in results:
        print(f"  {name}: {describe(g)}")
    torch.save({"genomes": [g for _, g, _ in results], "states": [mdl.state_dict() for _, _, mdl in results],
                "baseline": base.state_dict(), "heads_ckpt": ckpt, "history": history,
                "population": ranked,
                "ctx": CTX, "heads": HEADS}, out + ".pt")
    print(f"saved {out}.pt", flush=True)


if __name__ == "__main__":
    main()
