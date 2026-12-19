"""
train_bucket_heads_cf.py - three value heads on cf6m's frozen trunk, one per
material phase (Jimmy, Dec 3): positions with <= 10 pieces, 11-20, and 21+
(kings and pawns counted). The engine picks the head by the position's piece
count, as Stockfish's NNUE picks a layer stack.

    python -u train_bucket_heads_cf.py --ckpt checkpoints/cf6m_swa.pt \\
        --out checkpoints/cf6m_bucket [--steps 100000] [--lr 1e-4] \\
        [--data data/evals_d22_third.bin,data/evals_new.bin --weights 0.69,0.31]

Heads: value_proj_b{0,1,2} + value_fc_b{0,1,2}, each a copy of cf6m's own
value head (256 -> 16 + RMSNorm per square, 1,024 -> 256 -> 1, tanh), so at
step 0 every bucket head equals the original and anything they do afterwards
is specialisation. Trunk, policy and the original head stay frozen.

Data: the Lichess evals the original head was trained on, in the same
proportions (cf6m saw evals_d22 : evals_new = 200M : 88.9M, so 0.69 : 0.31):
--data A.bin,B.bin --weights 0.69,0.31. Training on evals_new alone was tried
first (Mac smoke, Dec 3): it improved evals_new's own tail 4% in 300 steps
but made the yardstick's 21+ bucket worse - its style, not better values.
Target tanh(cp / 400) as train_v2.py, squared error. Each batch is drawn at
random; every position trains only its own bucket's head, so each head sees
its bucket in its natural share (~20% / 35% / 45%). The last --hold records
of each file are held out for choosing the best step. The honest score is the Lichess yardstick
(data/evals_d22_valtail.bin, never trained on by anything here), reported per
bucket: mean |value - tanh(cp / 400)| for the original head and the routed
bucket heads.

Also reported: the jump at each boundary. A capture that moves a position
from 11 to 10 pieces switches heads, so where two neighbouring heads disagree
the search sees a step in the value that is not about the position. Measured
as mean |head_a - head_b| on yardstick positions with 10-11 (resp. 20-21)
pieces.

Saves OUT_{best,final}.pt: cf6m's checkpoint plus the three bucket heads and
"buckets": [10, 20]. Export: chessformer_fast.py --buckets OUT_final.pt --fused.

Dec 8: --router pieces|kzone|random (kzone.py) chooses what splits the positions.
pieces (default) is the Dec 3 run exactly. kzone is Jimmy's king-zone balance
(--kzone-n N: the block width around each king) and random a meaningless split,
the control; for both the edges are the 1/3 and 2/3 quantiles of 200k training
positions, so each head gets a third of the data. The report adds each bucket's
bias (mean value - target) and, for these routers, the boundary disagreement on
the 5% of yardstick positions nearest each edge.
Dec 8, later: --router attack (kzone.attack_score), Jimmy's second rule: each
side's attack coverage of the other king's n x n zone (--kzone-n), weighted by
the attacker's value, the square's distance to the king and the pawns the ray
crosses; score log(1 + mine) - log(1 + theirs). low = they attack more.
"""

import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn

import kzone
import search_v2
from train_gate_cf import trunk
from train_v2 import EVAL_RECORD, arg, to_device

EDGES = (10, 20)          # bucket 0: <= 10 pieces, 1: 11-20, 2: >= 21


def bucket_of(pieces):
    """pieces: int tensor or array -> bucket index 0/1/2."""
    return (pieces > EDGES[0]).long() + (pieces > EDGES[1]).long() if torch.is_tensor(pieces) else \
        (pieces > EDGES[0]).astype(np.int64) + (pieces > EDGES[1]).astype(np.int64)


def main():
    ckpt_path = arg("--ckpt", "checkpoints/cf6m_swa.pt")
    out = arg("--out", "checkpoints/cf6m_bucket")
    data = arg("--data", "data/evals_d22_third.bin,data/evals_new.bin")
    weights = [float(w) for w in arg("--weights", "0.69,0.31").split(",")]
    steps = arg("--steps", 100_000, int)
    batch = arg("--batch", 1024, int)
    lr_max = arg("--lr", 1e-4, float)
    lr_end = arg("--lr-end", 1e-5, float)
    warmup = arg("--warmup", 1000, int)
    n_hold = arg("--hold", 200_000, int)
    eval_every = arg("--eval-every", 10_000, int)
    yard_n = arg("--yard-n", 200_000, int)
    router = arg("--router", "pieces")
    kn = arg("--kzone-n", 5, int)
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
    amp = device.type == "cuda"
    rng = np.random.default_rng(1)
    torch.manual_seed(1)

    m, ck = search_v2.load(ckpt_path)
    assert ck.get("arch") == "cf6m", "a ChessFormer checkpoint is needed"
    m.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    projs = nn.ModuleList([copy.deepcopy(m.value_proj) for _ in range(3)])
    fcs = nn.ModuleList([copy.deepcopy(m.value_fc) for _ in range(3)])
    for i in range(3):
        setattr(m, f"value_proj_b{i}", projs[i])
        setattr(m, f"value_fc_b{i}", fcs[i])
    params = list(projs.parameters()) + list(fcs.parameters())
    for p in params:
        p.requires_grad_(True)

    files = [np.memmap(f, dtype=EVAL_RECORD, mode="r") for f in data.split(",")]
    assert len(weights) == len(files), "one --weights entry per --data file"
    weights = np.array(weights) / sum(weights)
    n_trains = [len(f) - n_hold for f in files]
    hold = np.concatenate([np.array(f[n:]) for f, n in zip(files, n_trains)])
    yard = np.array(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:yard_n])

    @torch.no_grad()
    def route_scores(recs, bs=8192):
        return torch.cat([kzone.score(to_device(recs[i:i + bs], device, 400.0)[0], router, kn).cpu()
                          for i in range(0, len(recs), bs)])

    if router == "pieces":
        edges = torch.tensor([float(EDGES[0]), float(EDGES[1])])
    else:
        counts0 = rng.multinomial(200_000, weights)
        samp = np.concatenate([np.array(f[np.sort(rng.integers(0, n, c))])
                               for f, n, c in zip(files, n_trains, counts0) if c])
        edges = torch.quantile(route_scores(samp), torch.tensor([1 / 3, 2 / 3]))
    labels = ("<=10", "11-20", "21+") if router == "pieces" else ("low", "mid", "high")
    print(f"router {router}" + (f" n={kn}" if router in ("kzone", "attack") else "") +
          f", edges {edges[0]:.4f} / {edges[1]:.4f}", flush=True)
    for name, r in (("train sample", np.array(files[-1][:200_000])), ("yardstick", yard)):
        b = kzone.bucket(route_scores(r), edges)
        print(f"{name}: buckets {' / '.join(labels)} = " +
              " / ".join(f"{(b == k).float().mean():.1%}" for k in range(3)), flush=True)
    print(f"{ckpt_path}: cf6m step {ck.get('step')}; three bucket heads, trainable "
          f"{sum(p.numel() for p in params):,}; {data} (weights {', '.join(f'{w:.2f}' for w in weights)}): "
          f"train {', '.join(f'{n:,}' for n in n_trains)}, held out {n_hold:,} each; "
          f"lr {lr_max} -> {lr_end}, {steps:,} steps x {batch}", flush=True)

    def heads(t):
        """(original, bucket 0, 1, 2) values for trunk tokens t."""
        v0 = m.value_fc(m.value_proj(t).flatten(1)).squeeze(1)
        vb = [fcs[i](projs[i](t).flatten(1)).squeeze(1) for i in range(3)]
        return v0, torch.stack(vb, 1)

    @torch.no_grad()
    def predict(recs, bs=4096):
        V0, VB, T, PC = [], [], [], []
        for i in range(0, len(recs), bs):
            r = recs[i:i + bs]
            x, _, value, _ = to_device(r, device, 400.0)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                v0, vb = heads(trunk(m, x))
            V0.append(v0.float().cpu())
            VB.append(vb.float().cpu())
            T.append(value.float().cpu())
            PC.append(kzone.score(x, router, kn).cpu())
        return torch.cat(V0), torch.cat(VB), torch.cat(T), torch.cat(PC)

    def report(tag):
        out_line = [tag]
        scores = {}
        for name, recs in (("held-out", hold), ("yardstick", yard)):
            v0, vb, tgt, pc = predict(recs)
            b = kzone.bucket(pc, edges)
            routed = vb.gather(1, b[:, None]).squeeze(1)
            e0, e1 = (v0 - tgt).abs(), (routed - tgt).abs()
            parts = [f"all {e0.mean():.4f} -> {e1.mean():.4f}"]
            for k, lab in enumerate(labels):
                s = b == k
                parts.append(f"{lab} {e0[s].mean():.4f} -> {e1[s].mean():.4f} "
                             f"(bias {(v0 - tgt)[s].mean():+.4f} -> {(routed - tgt)[s].mean():+.4f})")
            out_line.append(f"{name} (original -> buckets) " + ", ".join(parts))
            scores[name] = e1.mean().item()
            if name == "yardstick":
                j = []
                for a, lo, hi in ((0, 10, 11), (1, 20, 21)):
                    if router == "pieces":
                        s = (pc >= lo) & (pc <= hi)
                    else:
                        d = (pc - edges[a]).abs()
                        s = d <= torch.quantile(d, 0.05)
                    where = f"{lo}/{hi} pieces" if router == "pieces" else f"nearest 5% to edge {a}"
                    j.append(f"{where}: |head{a} - head{a + 1}| {(vb[s, a] - vb[s, a + 1]).abs().mean():.4f} "
                             f"(mean diff {(vb[s, a] - vb[s, a + 1]).mean():+.4f})")
                out_line.append("boundary: " + "; ".join(j))
        print(" | ".join(out_line), flush=True)
        return scores["held-out"]

    report("step 0 (bucket heads = original)")
    opt = torch.optim.AdamW(params, lr=lr_max, weight_decay=1e-4)

    def save(tag, step):
        sd = {k: v.detach().cpu() for k, v in m.state_dict().items()}
        meta = {k: ck.get(k) for k in ("blocks", "channels", "arch", "value_channels", "value_hidden", "encoding")}
        meta.update(scale=400.0, step=ck.get("step"), head_step=step, init=ckpt_path,
                    buckets=[float(e) for e in edges], router=router, kzone_n=kn,
                    data=data, weights=weights.tolist())
        torch.save(dict(meta, model=sd, note="cf6m + three value heads by piece count (value_proj_b0..2, "
                        "value_fc_b0..2: <=10, 11-20, 21+); original head and all else frozen"), f"{out}_{tag}.pt")

    best, t0, run = float("inf"), time.time(), 0.0
    for step in range(1, steps + 1):
        lr = lr_max * min(1.0, step / warmup)
        if step > warmup:
            lr = lr_end + (lr_max - lr_end) * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
        for g in opt.param_groups:
            g["lr"] = lr
        counts = rng.multinomial(batch, weights)
        recs = np.concatenate([np.array(f[np.sort(rng.integers(0, n, c))])
                               for f, n, c in zip(files, n_trains, counts) if c])
        x, _, value, _ = to_device(recs, device, 400.0)
        b = kzone.bucket(kzone.score(x, router, kn), edges.to(device))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            t = trunk(m, x)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            vb = torch.stack([fcs[i](projs[i](t.float()).flatten(1)).squeeze(1) for i in range(3)], 1)
        routed = vb.float().gather(1, b[:, None]).squeeze(1)
        loss = ((routed - value.float()) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        run += loss.item()
        if step % 1000 == 0:
            print(f"step {step:>7,} | loss {run / 1000:.5f} | lr {lr:.2e} | "
                  f"{1000 * batch / (time.time() - t0):,.0f} positions/s", flush=True)
            run, t0 = 0.0, time.time()
        if step % eval_every == 0 or step == steps:
            score = report(f"step {step:,}")
            if score < best:
                best = score
                save("best", step)
            save("final", step)
            t0 = time.time()
    print(f"done: best held-out error {best:.4f}; {out}_best.pt, {out}_final.pt", flush=True)


if __name__ == "__main__":
    main()
