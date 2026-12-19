"""
pawn_head.py - a value net that sees only the pawn structure (Jimmy, Dec 16).

Input: the two pawn planes of the canonical 17-plane encoding (plane 0 = my
pawns, plane 6 = their pawns; side to move at the bottom). Nothing else: no
pieces, kings, castling or en passant. Target: Stockfish's eval tanh(cp / 400)
on the same Lichess data and mix as cf6m's own value head (evals_d22_third :
evals_new = 0.69 : 0.31, the last 100k of each held out), so it learns
E[eval | pawn structure]. The yardstick (evals_d22_valtail, all 200k) is the
honest score. The point is not to be good alone but to give a gate
(train_pawn_gate_cf.py) an opinion the trunk's heads may lack.

Net: 3x3 conv stem 2 -> C, B residual blocks (conv-BN-ReLU-conv-BN + skip),
value head 1x1 conv C -> 8, 512 -> 128 -> 1, tanh.

    python -u pawn_head.py --out checkpoints/pawnnet --steps 60000
"""

import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_v2 import EVAL_RECORD, arg, to_device

PAWN_PLANES = (0, 6)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
        self.c2, self.b2 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        return F.relu(x + self.b2(self.c2(y)))


class PawnNet(nn.Module):
    """Value from the pawn planes only. forward takes the full (B, 17, 8, 8) planes."""

    def __init__(self, channels=64, blocks=6):
        super().__init__()
        self.channels, self.nblocks = channels, blocks
        self.stem = nn.Sequential(nn.Conv2d(2, channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(channels), nn.ReLU())
        self.blocks = nn.Sequential(*[Block(channels) for _ in range(blocks)])
        self.vconv = nn.Sequential(nn.Conv2d(channels, 8, 1, bias=False), nn.BatchNorm2d(8), nn.ReLU())
        self.fc = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, x):
        p = x[:, PAWN_PLANES[0]:PAWN_PLANES[0] + 1]
        q = x[:, PAWN_PLANES[1]:PAWN_PLANES[1] + 1]
        h = self.blocks(self.stem(torch.cat([p, q], 1)))
        return torch.tanh(self.fc(self.vconv(h).flatten(1))).squeeze(1)


def load_pawn(path, device):
    ck = torch.load(path, map_location="cpu")
    net = PawnNet(ck["channels"], ck["blocks"])
    net.load_state_dict(ck["model"])
    return net.to(device).eval(), ck


@torch.no_grad()
def score(net, recs, device, bs=8192):
    net.eval()
    se = ae = 0.0
    for i in range(0, len(recs), bs):
        x, _, v, _ = to_device(recs[i:i + bs], device, 400.0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p = net(x.float()).float()
        se += ((p - v) ** 2).sum().item()
        ae += (p - v).abs().sum().item()
    net.train()
    return se / len(recs), ae / len(recs)


def main():
    out = arg("--out", "checkpoints/pawnnet")
    data = arg("--data", "data/evals_d22_third.bin,data/evals_new.bin")
    weights = np.array([float(w) for w in arg("--weights", "0.69,0.31").split(",")])
    steps = arg("--steps", 60000, int)
    batch = arg("--batch", 1024, int)
    lr = arg("--lr", 1e-3, float)
    warmup = arg("--warmup", 1000, int)
    channels = arg("--channels", 64, int)
    nblocks = arg("--blocks", 6, int)
    every = arg("--every", 5000, int)
    n_hold = arg("--hold", 100_000, int)
    smoke = "--smoke" in sys.argv
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(1)
    torch.manual_seed(1)

    files = [np.memmap(f, dtype=EVAL_RECORD, mode="r") for f in data.split(",")]
    n_trains = [len(f) - n_hold for f in files]
    weights = weights / weights.sum()
    hold = np.concatenate([np.array(f[-n_hold:]) for f in files])
    yard = np.array(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:20_000 if smoke else 200_000])
    if smoke:
        hold = hold[::20]
    net = PawnNet(channels, nblocks).to(device)
    print(f"pawn net {channels} x {nblocks}: {sum(p.numel() for p in net.parameters()):,} parameters; "
          f"train {', '.join(f'{n:,}' for n in n_trains)} (weights {weights.round(3).tolist()}), held out "
          f"{len(hold):,}, yardstick {len(yard):,}; {steps:,} steps x {batch}, lr {lr} warmup {warmup} cosine "
          f"to 1e-5", flush=True)
    for name, r in (("held-out", hold), ("yardstick", yard)):
        v = np.tanh(r["cp"].astype(np.float64) / 400.0)
        print(f"  {name}: constant-0 predictor MSE {np.mean(v ** 2):.5f} / |err| {np.mean(np.abs(v)):.4f}", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    best, t0 = 9.0, time.time()
    for step in range(1, steps + 1):
        f = lr * min(1.0, step / warmup) if step <= warmup else \
            1e-5 + (lr - 1e-5) * 0.5 * (1 + np.cos(np.pi * (step - warmup) / max(1, steps - warmup)))
        for g in opt.param_groups:
            g["lr"] = f
        counts = rng.multinomial(batch, weights)
        recs = np.concatenate([np.array(fl[np.sort(rng.integers(0, n, c))])
                               for fl, n, c in zip(files, n_trains, counts)])
        x, _, v, _ = to_device(recs, device, 400.0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p = net(x.float()).float()
        loss = F.mse_loss(p, v)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % every == 0 or step == steps:
            h = score(net, hold, device)
            y = score(net, yard, device)
            ck = {"model": net.state_dict(), "channels": channels, "blocks": nblocks, "step": step,
                  "planes": list(PAWN_PLANES), "note": "pawn-structure-only value net (pawn_head.py)"}
            tag = ""
            if h[0] < best:
                best = h[0]
                torch.save(ck, out + "_best.pt")
                tag = "  (best)"
            torch.save(ck, out + "_final.pt")
            print(f"step {step:,}: lr {f:.2e}, loss {loss.item():.5f}; held-out MSE {h[0]:.5f} / |err| {h[1]:.4f}; "
                  f"yardstick {y[0]:.5f} / {y[1]:.4f}; {step * batch / (time.time() - t0):,.0f} pos/s{tag}",
                  flush=True)
    print(f"done: best held-out MSE {best:.5f}; {out}_best.pt, {out}_final.pt", flush=True)


if __name__ == "__main__":
    main()
