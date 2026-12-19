"""
train_gate_cf.py - the gate between cf6m's two value heads (Jimmy's design,
Nov 25): a small network that reads the trunk and both heads and says how
far to move from the original (Stockfish/Lichess-trained) head toward the
BT4-trained one:

    w     = gate(mean of the 64 trunk tokens, v_sf, v_bt4, v_bt4 - v_sf)  in (0, 1)
    value = v_sf + w * (v_bt4 - v_sf)

w = 0 is the original head, w = 1 the BT4 head; the value stays in [-1, 1].
Everything else is frozen (trunk, policy, both heads), so the trunk features
and the two head values are computed once per position and the gate trains
on them in memory.

The target is the game's result from the side to move (+1 / 0 / -1): the
referee neither head was trained on (a Stockfish target would teach w = 0,
a BT4 target w = 1). Neither head speaks win probability, so each contender
gets its own calibration, result ~ tanh(a * atanh(value)) with a learned
a > 0, so a gate earns nothing for matching the results' scale, only for
choosing the better head. Four contenders, trained and scored the same way:
the original head alone (w = 0), the BT4 head alone (w = 1), the best
constant w, and the gate. Score: mean squared error against the results on
held-out positions, per source.

Data, with results:
  SF19   data/sf19/sf19_base.bin + .result (Stockfish 19's positions from the
         four fishtest tests; result already side-to-move): --sf19-n drawn at
         random from all but the last 1%, which is held out (the same tail
         the fine-tune held out)
  BT4    "fen | score | result" files from featdump --val (result from
         White's side): the first --bt4-hold of the first file are held out
  Each batch is half SF19, half BT4.

--target eval (Jimmy, Nov 26): SF19 positions only, and the target is
Stockfish 19's own eval, tanh(cp / 400) as the heads were trained, instead of
the game result; no calibration (a fixed at 1), so the gate is asked to make
the mixed value match SF19's eval as closely as it can. Scored by held-out
MSE and mean |error| against that eval.

--second wdl (Jimmy, Dec 2): the second head is the WDL head
(train_wdl_head_cf.py, --ckpt checkpoints/cf6m_wdlh_final.pt) instead of the
BT4 head, its win - loss mapped to tanh(cp / 400) through the checkpoint's
eval -> WDL fit in log space (evolve_gates_cf.wdl_logits_to_value, the
engine export's formula; the grid lookup in signals() saturates near +-4 pawns). Everything else is
unchanged ("bt4" in the code and output then means that second head). Also
saves OUT_evo.pt, the same gate as a one-gate evolve_gates_cf design (input
columns reordered, hidden 64), so export_evo.py --evo OUT_evo.pt --rank 1
--fused builds the engine's net with the WDL inversion it already has.

Saves OUT.pt: the gate's weights and calibration, the constant blend, the
held-out scores, and the head checkpoint it sits on (--ckpt, from
train_bt4_head_cf.py).
    python -u train_gate_cf.py --ckpt checkpoints/cf6m_bt4h_final.pt \\
        --bt4 nnue/data/val_aug23.txt,nnue/data/gate_bt4_jul22.txt --out checkpoints/cf6m_gate
"""

import copy
import sys
import time

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chessformer import ChessFormerV2
from extract import PIECE_ID
from train_v2 import EVAL_RECORD, arg, to_device


def load_two_head(path, device):
    ck = torch.load(path, map_location="cpu")
    m = ChessFormerV2(layers=ck.get("blocks", 8), d_model=ck.get("channels", 256),
                      value_channels=ck.get("value_channels", 16), value_hidden=ck.get("value_hidden", 256))
    m.value_proj_bt4 = copy.deepcopy(m.value_proj)
    m.value_fc_bt4 = copy.deepcopy(m.value_fc)
    missing, unexpected = m.load_state_dict(ck["model"], strict=False)
    if missing or unexpected:
        sys.exit(f"{path} does not have both heads: missing {missing[:4]}, unexpected {unexpected[:4]}")
    m.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, ck


def trunk(m, x):
    t = m.in_proj(x.flatten(2).transpose(1, 2)) * m.pos_mul + m.pos_add
    for blk in m.blocks:
        t = blk(t)
    return t


def val_file(path):
    """records (score side-to-move) and results (side-to-move, -1/0/+1) of a featdump --val file."""
    lines = open(path).read().splitlines()
    recs = np.zeros(len(lines), dtype=EVAL_RECORD)
    res = np.zeros(len(lines), dtype=np.float32)
    for i, line in enumerate(lines):
        fen, score, result = [x.strip() for x in line.split("|")]
        b = chess.Board(fen)
        for sq, pc in b.piece_map().items():
            recs["pieces"][i][sq] = PIECE_ID[(pc.piece_type, pc.color)]
        c = (1 if b.has_kingside_castling_rights(chess.WHITE) else 0) | \
            (2 if b.has_queenside_castling_rights(chess.WHITE) else 0) | \
            (4 if b.has_kingside_castling_rights(chess.BLACK) else 0) | \
            (8 if b.has_queenside_castling_rights(chess.BLACK) else 0)
        white = b.turn == chess.WHITE
        recs["stm"][i] = 1 if white else 0
        recs["castling"][i] = c
        recs["ep"][i] = b.ep_square if b.ep_square is not None else -1
        recs["cp"][i] = int(score) if white else -int(score)
        r = 2.0 * float(result) - 1.0                     # +1 White won, 0 draw, -1 Black won
        res[i] = r if white else -r
    return recs, res


@torch.no_grad()
def features(m, recs, device, bs=4096, second="bt4", fit=None):
    """(mean trunk token, v_sf, v_second, piece count) for every record, on the CPU."""
    P, VS, VB = [], [], []
    for i in range(0, len(recs), bs):
        x, _, _, _ = to_device(recs[i:i + bs], device, 400.0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            t = trunk(m, x)
            vs = m.value_fc(m.value_proj(t).flatten(1)).squeeze(1)
            if second == "wdl":                 # as evolve_gates_cf.signals(precise=True)
                lgw = m.value_fc_wdl(m.value_proj_wdl(t.float()).flatten(1)).float()
            else:
                vb = m.value_fc_bt4(m.value_proj_bt4(t).flatten(1)).squeeze(1)
        if second == "wdl":
            from evolve_gates_cf import wdl_logits_to_value
            vb = wdl_logits_to_value(lgw, fit)
        P.append(t.float().mean(1).half().cpu())
        VS.append(vs.float().cpu())
        VB.append(vb.float().cpu())
    pieces = torch.from_numpy((recs["pieces"] != 0).sum(1).astype(np.float32))
    return torch.cat(P), torch.cat(VS), torch.cat(VB), pieces


class Gate(nn.Module):
    def __init__(self, d=256, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + 3, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[2].weight)              # starts at w = 0.5 everywhere
        nn.init.zeros_(self.net[2].bias)

    def forward(self, pooled, vs, vb):
        z = torch.cat([pooled, vs[:, None], vb[:, None], (vb - vs)[:, None]], 1)
        return torch.sigmoid(self.net(z)).squeeze(1)


class Contender(nn.Module):
    """One way of combining the heads, with its own calibration a."""

    def __init__(self, kind, calibrate=True):
        super().__init__()
        self.kind = kind
        self.calibrate = calibrate
        self.raw_a = nn.Parameter(torch.tensor(0.5413), requires_grad=calibrate)  # softplus -> 1.0
        if kind == "const":
            self.logit_w = nn.Parameter(torch.tensor(0.0))
        if kind == "gate":
            self.gate = Gate()

    def w(self, pooled, vs, vb):
        if self.kind == "sf":
            return torch.zeros_like(vs)
        if self.kind == "bt4":
            return torch.ones_like(vs)
        if self.kind == "const":
            return torch.sigmoid(self.logit_w).expand_as(vs)
        return self.gate(pooled, vs, vb)

    def forward(self, pooled, vs, vb):
        w = self.w(pooled, vs, vb)
        value = vs + w * (vb - vs)
        if not self.calibrate:
            return value, w, value
        a = F.softplus(self.raw_a)
        return torch.tanh(a * torch.atanh(value.clamp(-0.999, 0.999))), w, value


def main():
    ckpt = arg("--ckpt", "checkpoints/cf6m_bt4h_final.pt")
    out = arg("--out", "checkpoints/cf6m_gate")
    sf19_path = arg("--sf19", "data/sf19/sf19_base.bin")
    sf19_n = arg("--sf19-n", 4_000_000, int)
    bt4_paths = arg("--bt4", "nnue/data/val_aug23.txt").split(",")
    bt4_hold = arg("--bt4-hold", 50_000, int)
    epochs = arg("--epochs", 6, int)
    batch = arg("--batch", 8192, int)
    lr = arg("--lr", 3e-3, float)
    second = arg("--second", "bt4")             # bt4 | wdl: the head the gate moves toward
    if second not in ("bt4", "wdl"):
        sys.exit("--second is bt4 or wdl")
    rescale = "--rescale-bt4" in sys.argv     # put the BT4 head on the original's scale first
    target = arg("--target", "result")         # result | eval (SF19's eval, SF19 positions only)
    if target not in ("result", "eval"):
        sys.exit("--target is result or eval")
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
    rng = np.random.default_rng(1)
    torch.manual_seed(1)
    fit = None
    if second == "wdl":
        import evolve_gates_cf as ev
        m, ck = ev.load_wdl_three(ckpt, device)
        fit = tuple(ck["wdl_fit"])
        print(f"{ckpt}: cf6m step {ck.get('step')}, second head = WDL, fit a {fit[0]:.1f} b {fit[1]:.1f}", flush=True)
    else:
        m, ck = load_two_head(ckpt, device)
        print(f"{ckpt}: cf6m step {ck.get('step')}, two value heads, BT4 scale S = {ck.get('bt4_scale_S')}", flush=True)

    t0 = time.time()
    allsf = np.memmap(sf19_path, dtype=EVAL_RECORD, mode="r")
    allres = np.memmap(sf19_path[:-4] + ".result", dtype=np.int8, mode="r")
    n_hold = min(200_000, len(allsf) // 100)
    pick = np.sort(rng.choice(len(allsf) - n_hold, size=min(sf19_n, len(allsf) - n_hold), replace=False))
    sets = {"SF19": {"train": (np.asarray(allsf[pick]), np.asarray(allres[pick], dtype=np.float32)),
                     "hold": (np.asarray(allsf[-n_hold:]), np.asarray(allres[-n_hold:], dtype=np.float32))}}
    if target == "eval":
        for part, (r, s) in sets["SF19"].items():          # replace the results by SF19's own eval
            sets["SF19"][part] = (r, np.tanh(r["cp"].astype(np.float32) / 400.0))
        bt4_paths = []
    b_recs, b_res = [], []
    for k, p in enumerate(bt4_paths):
        r, s = val_file(p)
        if k == 0:
            hold = (r[:bt4_hold], s[:bt4_hold])
            r, s = r[bt4_hold:], s[bt4_hold:]
        b_recs.append(r); b_res.append(s)
    if bt4_paths:
        sets["BT4"] = {"train": (np.concatenate(b_recs), np.concatenate(b_res)), "hold": hold}
    for src, d in sets.items():
        for part, (r, s) in d.items():
            if target == "eval":
                print(f"  {src} {part}: {len(r):,} positions, target SF19 eval: mean |tanh(cp/400)| "
                      f"{np.abs(s).mean():.3f}, beyond +-0.9 {(np.abs(s) > 0.9).mean():.1%}", flush=True)
                continue
            print(f"  {src} {part}: {len(r):,} positions, results +{(s > 0).mean():.1%} ={(s == 0).mean():.1%} "
                  f"-{(s < 0).mean():.1%}", flush=True)
    print(f"data loaded in {time.time() - t0:.0f} s", flush=True)

    t0 = time.time()
    feats = {}
    for src, d in sets.items():
        for part, (r, s) in d.items():
            P, VS, VB, NP = features(m, r, device, second=second, fit=fit)
            feats[(src, part)] = (P, VS, VB, NP, torch.from_numpy(s))
    print(f"trunk features and both heads for all positions in {time.time() - t0:.0f} s", flush=True)
    for src in sets:
        P, VS, VB, NP, R = feats[(src, "hold")]
        print(f"  {src} held-out: heads' correlation {np.corrcoef(VS, VB)[0, 1]:.3f}, "
              f"mean |v_bt4 - v_sf| {(VB - VS).abs().mean():.4f}", flush=True)

    k = 1.0
    if rescale:
        # The BT4 head learned BT4's more cautious scale: on typical positions
        # its eval is ~0.7 of the original's (Nov 26). Fit k on the training
        # positions only (median atanh ratio where both heads are clearly
        # non-zero, not saturated and agree in sign; mean of the two
        # sources'), then v_bt4 -> tanh(k * atanh(v_bt4)), so the gate can
        # only win by choosing the more accurate head, not the smaller one.
        ratios = []
        for src in sets:
            P, VS, VB, NP, R = feats[(src, "train")]
            vs, vb = VS.numpy(), VB.numpy()
            mid = (np.abs(vs) > 0.1) & (np.abs(vs) < 0.9) & (np.abs(vb) > 0.1) & (np.abs(vb) < 0.9) \
                & (np.sign(vs) == np.sign(vb))
            ratios.append(float(np.median(np.arctanh(vb[mid]) / np.arctanh(vs[mid]))))
        k = 1.0 / float(np.mean(ratios))
        for key, (P, VS, VB, NP, R) in feats.items():
            VB = torch.tanh(k * torch.atanh(VB.clamp(-0.999, 0.999)))
            feats[key] = (P, VS, VB, NP, R)
        print(f"rescaled the BT4 head by k = {k:.3f} (median BT4/SF ratio on training positions: "
              + ", ".join(f"{s_} {r:.3f}" for s_, r in zip(sets, ratios)) + ")", flush=True)
        for src in sets:
            P, VS, VB, NP, R = feats[(src, "hold")]
            vs, vb = VS.numpy(), VB.numpy()
            mid = (np.abs(vs) > 0.1) & (np.abs(vs) < 0.9) & (np.abs(vb) > 0.1) & (np.abs(vb) < 0.9) \
                & (np.sign(vs) == np.sign(vb))
            print(f"  {src} held-out after rescaling: mean |v| SF {np.abs(vs).mean():.3f} BT4 {np.abs(vb).mean():.3f}, "
                  f"median ratio {np.median(np.arctanh(vb[mid]) / np.arctanh(vs[mid])):.3f}", flush=True)

    kinds = ["sf", "bt4", "const", "gate"]
    models = {k: Contender(k, calibrate=(target == "result")).to(device) for k in kinds}
    opt = torch.optim.AdamW([p for c in models.values() for p in c.parameters()], lr=lr, weight_decay=1e-4)

    def to_dev(t, idx):
        P, VS, VB, NP, R = t
        return P[idx].float().to(device), VS[idx].to(device), VB[idx].to(device), R[idx].to(device)

    @torch.no_grad()
    def evaluate():
        rows = {}
        for src in sets:
            P, VS, VB, NP, R = feats[(src, "hold")]
            n = len(R)
            for k, c in models.items():
                se, ae, ws = 0.0, 0.0, []
                for i in range(0, n, 65536):
                    idx = torch.arange(i, min(n, i + 65536))
                    p, vs, vb, r = to_dev(feats[(src, "hold")], idx)
                    pred, w, _ = c(p, vs, vb)
                    se += ((pred - r) ** 2).sum().item()
                    ae += (pred - r).abs().sum().item()
                    ws.append(w.cpu())
                rows[(src, k)] = (se / n, torch.cat(ws), ae / n)
        return rows

    tr = {src: feats[(src, "train")] for src in sets}
    n_tr = {src: len(tr[src][4]) for src in sets}
    steps_per_epoch = (sum(n_tr.values()) + batch - 1) // batch
    total = epochs * steps_per_epoch
    step = 0
    t0 = time.time()
    for ep in range(1, epochs + 1):
        for _ in range(steps_per_epoch):
            step += 1
            for g in opt.param_groups:
                g["lr"] = lr * 0.5 * (1 + np.cos(np.pi * step / total))
            loss = 0.0
            for src in sets:                                         # half the batch from each source
                idx = torch.from_numpy(rng.integers(0, n_tr[src], batch // 2))
                p, vs, vb, r = to_dev(tr[src], idx)
                for c in models.values():
                    pred, _, _ = c(p, vs, vb)
                    loss = loss + F.mse_loss(pred, r)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        rows = evaluate()
        line = f"epoch {ep} ({time.time() - t0:.0f} s) held-out MSE vs {target}:"
        for src in sets:
            line += f"  {src}: " + " ".join(f"{k} {rows[(src, k)][0]:.5f}" for k in kinds)
        print(line, flush=True)

    rows = evaluate()
    what = "the game result" if target == "result" else "Stockfish 19's eval, tanh(cp/400)"
    print(f"\nfinal, held-out mean squared error against {what} (lower is better):")
    print(f"  {'':10s}" + "".join(f"{k:>12s}" for k in ["SF head", second.upper() + " head", "constant w", "gate"]))
    for src in sets:
        base = rows[(src, "sf")][0]
        print(f"  {src:10s}" + "".join(f"{rows[(src, k)][0]:12.5f}" for k in kinds)
              + f"   (gate vs SF head {100 * (rows[(src, 'gate')][0] / base - 1):+.2f}%, "
                f"vs best single {100 * (rows[(src, 'gate')][0] / min(base, rows[(src, 'bt4')][0]) - 1):+.2f}%)")
    if target == "eval":
        print("  mean |error|: " + "; ".join(f"{s}: " + " ".join(f"{k} {rows[(s, k)][2]:.4f}" for k in kinds)
                                           for s in sets))
    cw = torch.sigmoid(models["const"].logit_w).item()
    print(f"  best constant w = {cw:.3f}; calibration a: " +
          ", ".join(f"{k} {F.softplus(models[k].raw_a).item():.3f}" for k in kinds))
    for src in sets:
        w = rows[(src, "gate")][1].numpy()
        NP = feats[(src, "hold")][3].numpy()
        q = np.quantile(w, [0.1, 0.25, 0.5, 0.75, 0.9])
        by = [f"{lo}-{hi} pieces {w[(NP >= lo) & (NP <= hi)].mean():.2f}" for lo, hi in [(2, 10), (11, 20), (21, 32)]
              if ((NP >= lo) & (NP <= hi)).any()]
        print(f"  {src} gate w: mean {w.mean():.3f}, quantiles 10/25/50/75/90% "
              + " / ".join(f"{x:.2f}" for x in q) + "; by material: " + ", ".join(by))
    g = models["gate"]
    torch.save({"gate": g.gate.state_dict(), "gate_a": F.softplus(g.raw_a).item(), "const_w": cw,
                "heads_ckpt": ckpt, "inputs": "mean trunk token (256), v_sf, v_bt4, v_bt4 - v_sf",
                "formula": "v_sf + w * (v_bt4 - v_sf), v_bt4 = tanh(bt4_rescale * atanh(raw BT4 head))",
                "bt4_rescale": k, "target": target, "second": second, "wdl_fit": fit,
                "held_out_mse": {f"{s}/{k}": rows[(s, k)][0] for s in sets for k in kinds}}, out + ".pt")
    print(f"saved {out}.pt", flush=True)

    if second == "wdl":
        # The same gate as a one-gate evolve design: evolve's MLP input is [p, c, c - p, last],
        # the gate's [pooled, vs, vb, vb - vs], so move the three value columns to the front.
        import evolve_gates_cf as ev
        genome = [{"p": 0, "c": 2, "ctx": [c == "last" for c in ev.CTX], "range": "blend"}]
        net = ev.Net(genome, hidden=64)
        sd = {k_: v.detach().cpu().clone() for k_, v in g.gate.net.state_dict().items()}
        sd["0.weight"] = torch.cat([sd["0.weight"][:, 256:259], sd["0.weight"][:, :256]], 1)
        net.mlps[0].load_state_dict(sd)
        net.eval()
        P, VS, VB, NP, R = feats[("SF19", "hold")]
        n = min(65536, len(R))
        with torch.no_grad():
            p_, vs_, vb_, _ = to_dev(feats[("SF19", "hold")], torch.arange(n))
            mine = g(p_, vs_, vb_)[2].clamp(-0.999, 0.999).cpu()
            zero = torch.zeros(n)
            theirs = net({"sf": VS[:n], "bt4": zero, "wdl": VB[:n], "last": P[:n]})
        print(f"  one-gate evolve form vs the gate on {n:,} held-out positions: max |diff| "
              f"{(mine - theirs).abs().max().item():.1e}", flush=True)
        torch.save({"genomes": [genome], "states": [net.state_dict()], "hidden": 64, "heads_ckpt": ckpt,
                    "wdl_map": "logspace",
                    "ctx": ev.CTX, "heads": ev.HEADS, "source": out + ".pt"}, out + "_evo.pt")
        print(f"saved {out}_evo.pt (export: python export_evo.py --evo {out}_evo.pt --rank 1 --fused)", flush=True)


if __name__ == "__main__":
    main()
