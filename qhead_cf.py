"""qhead_cf.py - quiescence without extra network calls (Dec 11).

Depth-1 quiescence (quiescence.py) scores a leaf as max(stand pat, -v(child))
over its captures (in check: over its evasions, no stand pat). In v2cpp_q every
child is one more forward pass of the net, and the leaf and its children share
the fixed batch of 48, so the search loses ~35% of its nodes.

The children's values are a function of the parent position, so the net can be
asked for them directly: a capture-value head Q(s, a), read off the trunk's
square tokens the way the policy head reads its move logits (multi-head
bilinear scores between the from- and to-square tokens, mixed through a small
nonlinearity, plus a term in the parent's own value), trained to reproduce
-v(child) of the engine's own net. Quiescence then needs no extra positions:
max over the legal captures of numbers that come back with the policy.

Data: the targets are the bot's net exactly as the engine runs it
(cf6m_gate_eval_fused.ts, float16, CUDA). The trunk under the head is the same
cf6m_swa trunk (train_gate_cf.load_two_head, frozen).

    python qhead_cf.py gen  --data FILE --start A --n N --out data/qhead/X  [--see]
    python qhead_cf.py train --sets data/qhead/A,... --out checkpoints/cf6m_qhead
    python qhead_cf.py eval  --set data/qhead/val --head checkpoints/cf6m_qhead.pt

gen writes X.npz: per parent its record index, in-check flag and raw value;
per selected move (all legal captures; in check all legal moves) its parent
row, policy index, target -v(child) (exact for mates and draws on the board)
and flags (1 capture, 2 parent in check, 4 terminal child, 8 in quiescence.py's
own move list, SEE >= 0 top 4 / first 6 evasions; that one only with --see).
"""
import math
import sys
import time
from multiprocessing import Pool

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, ".")
from encoding_v2 import encode_boards, policy_indices
from mine_hard import board_of
from train_v2 import EVAL_RECORD, arg, to_device

GATE = "checkpoints/cf6m_gate_eval.pt"
GATE_TS = "checkpoints/cf6m_gate_eval_fused.ts"
F_CAPTURE, F_CHECK, F_TERMINAL, F_QLIST = 1, 2, 4, 8


# ------------------------------------------------------------------ data

def _children(args):
    recs, with_see = args
    if with_see:
        from quiescence import tactical_moves
    rows, check, pol, flags, term, planes = [], [], [], [], [], []
    for i, r in enumerate(recs):
        b = board_of(r)
        if not b.is_valid():
            continue
        legal = list(b.legal_moves)
        if not legal:
            continue
        in_check = b.is_check()
        sel = legal if in_check else [m for m in legal if b.is_capture(m)]
        if not sel:
            continue
        qlist = set(tactical_moves(b)) if with_see else set()
        sel, idx = policy_indices(b, sel)
        kids = []
        for m, ix in zip(sel, idx):
            c = b.copy(stack=False)
            c.push(m)
            f = (F_CAPTURE if b.is_capture(m) else 0) | (F_CHECK if in_check else 0) \
                | (F_QLIST if m in qlist else 0)
            t = np.nan
            if c.is_checkmate():
                t, f = 1.0, f | F_TERMINAL
            elif c.is_stalemate() or c.is_insufficient_material():
                t, f = 0.0, f | F_TERMINAL
            else:
                kids.append(c)
            rows.append(i)
            pol.append(ix)
            flags.append(f)
            term.append(t)
        check.append((i, in_check))
        if kids:
            planes.append(encode_boards(kids, np.uint8).numpy())
    planes = np.concatenate(planes) if planes else np.zeros((0, 17, 8, 8), np.uint8)
    return (np.array(rows, np.int32), np.array(pol, np.int16), np.array(flags, np.int8),
            np.array(term, np.float32), planes, check)


def gen():
    path = arg("--data", "data/evals_new.bin")
    start, n = arg("--start", 0, int), arg("--n", 100_000, int)
    out, with_see = arg("--out", "data/qhead/x"), "--see" in sys.argv
    workers, chunk = arg("--workers", 6, int), arg("--chunk", 2000, int)
    dev = torch.device("cuda")
    net = torch.jit.load(GATE_TS, map_location=dev).half().eval()
    recs = np.array(np.memmap(path, dtype=EVAL_RECORD, mode="r")[start:start + n])

    @torch.no_grad()
    def values(planes):
        out = []
        for i in range(0, len(planes), 4096):
            x = torch.from_numpy(planes[i:i + 4096]).to(dev).half()
            out.append(net(x)[1].float().cpu())
        return torch.cat(out).numpy() if out else np.zeros(0, np.float32)

    P_rec, P_chk, M_row, M_pol, M_flag, M_t = [], [], [], [], [], []
    t0, done = time.time(), 0
    tasks = [(recs[a:a + chunk], with_see) for a in range(0, n, chunk)]
    with Pool(workers) as pool:
        for ci, (rows, pol, flags, term, planes, check) in enumerate(pool.imap(_children, tasks)):
            base = ci * chunk
            parent_row = {}
            for i, c in check:
                parent_row[i] = len(P_rec)
                P_rec.append(start + base + i)
                P_chk.append(c)
            kv = -values(planes)
            t = term.copy()
            t[np.isnan(t)] = kv
            M_row.append(np.array([parent_row[i] for i in rows], np.int32))
            M_pol.append(pol)
            M_flag.append(flags)
            M_t.append(t)
            done += len(tasks[ci][0])
            if ci % 20 == 0:
                print(f"  {done:,} records, {len(P_rec):,} parents, {sum(map(len, M_t)):,} moves, "
                      f"{time.time() - t0:.0f} s", flush=True)
    P_rec = np.array(P_rec, np.int64)
    # the parents' own values (the stand pat)
    pr = np.array(np.memmap(path, dtype=EVAL_RECORD, mode="r")[P_rec])
    pv = []
    with torch.no_grad():
        for i in range(0, len(pr), 4096):
            x = to_device(pr[i:i + 4096], dev, 400.0)[0].half()
            pv.append(net(x)[1].float().cpu())
    np.savez(out, data=np.array(path), start=start, n=len(recs), rec=P_rec, check=np.array(P_chk, bool),
             value=torch.cat(pv).numpy(), cp=pr["cp"].astype(np.float32),
             row=np.concatenate(M_row), pol=np.concatenate(M_pol), flag=np.concatenate(M_flag),
             target=np.concatenate(M_t))
    print(f"{out}.npz: {len(P_rec):,} parents, {sum(map(len, M_t)):,} moves, {time.time() - t0:.0f} s")


# ------------------------------------------------------------------ head

class QHead(nn.Module):
    """Q(s, a) for every (from, to) pair of canonical squares, (B, 4096), in
    [-1, 1] from the side to move's view: the value of the position after the
    move, negated (i.e. what the move is worth to the mover).

    R heads of bilinear scores q_i . k_j between the from- and to-square tokens
    (as the policy head's attention, at width dk), each shifted by a bias from
    the mean token, through Mish and a weighted sum over heads, plus a gain on
    atanh of the parent's own value: z_ij = sum_r w_r mish(s_ij^r + c^r) + b
    + g atanh(v); Q = tanh(z). The (B, R, 64, 64) tensor is the costly part.
    """

    def __init__(self, d=256, h=128, R=16, dk=16):
        super().__init__()
        self.R, self.dk = R, dk
        self.dense = nn.Linear(d, h)
        self.q = nn.Linear(h, R * dk)
        self.k = nn.Linear(h, R * dk)
        self.ctx = nn.Linear(d, R)
        self.mix = nn.Linear(R, 1)
        self.vgain = nn.Parameter(torch.tensor(0.0))

    def forward(self, tokens, v):
        B = tokens.shape[0]
        hh = F.mish(self.dense(tokens))
        q = self.q(hh).view(B, 64, self.R, self.dk).transpose(1, 2)
        k = self.k(hh).view(B, 64, self.R, self.dk).transpose(1, 2)
        s = torch.matmul(q, k.transpose(2, 3)) * (1.0 / math.sqrt(self.dk))
        s = s + self.ctx(tokens.mean(1))[:, :, None, None]
        z = torch.einsum("brij,r->bij", F.mish(s), self.mix.weight[0]) + self.mix.bias
        z = z + self.vgain * torch.atanh(v.clamp(-0.995, 0.995))[:, None, None]
        return torch.tanh(z).reshape(B, 4096)


def load_gate(dev):
    import train_gate_cf as tg
    g = torch.load(GATE, map_location="cpu")
    m, _ = tg.load_two_head(g["heads_ckpt"], dev)
    gate = tg.Gate()
    gate.load_state_dict(g["gate"])
    gate.to(dev).eval()
    for p in gate.parameters():
        p.requires_grad_(False)
    return m, gate, tg.trunk


def gated(m, gate, t):
    vs = m.value_fc(m.value_proj(t).flatten(1)).squeeze(1)
    vb = m.value_fc_bt4(m.value_proj_bt4(t).flatten(1)).squeeze(1)
    w = gate(t.mean(1).float(), vs.float(), vb.float())
    return vs.float() + w * (vb.float() - vs.float())


class Set:
    """One gen output, with per-parent move ranges."""

    def __init__(self, path):
        z = np.load(path if path.endswith(".npz") else path + ".npz")
        self.data = str(z["data"])
        self.start, self.n = int(z["start"]), int(z["n"])
        self.rec, self.check, self.value, self.cp = z["rec"], z["check"], z["value"], z["cp"]
        self.row, self.pol, self.flag, self.target = z["row"], z["pol"].astype(np.int64), z["flag"], z["target"]
        self.offs = np.searchsorted(self.row, np.arange(len(self.rec) + 1))
        self.recs = np.array(np.memmap(self.data, dtype=EVAL_RECORD, mode="r")[self.rec])

    def batch(self, parents):
        lo, hi = self.offs[parents], self.offs[parents + 1]
        sel = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)])
        local = np.repeat(np.arange(len(parents)), hi - lo)
        return self.recs[parents], local, self.pol[sel], self.target[sel], sel


def train():
    sets = [Set(p) for p in arg("--sets", "data/qhead/train0").split(",")]
    out = arg("--out", "checkpoints/cf6m_qhead")
    steps, bs, lr = arg("--steps", 30_000, int), arg("--batch", 512, int), arg("--lr", 1e-3, float)
    R, dk, h = arg("--R", 16, int), arg("--dk", 16, int), arg("--h", 128, int)
    # --w-near W: moves whose exact value is within 0.1 of the parent's stand pat
    # or above it (the ones that can change the max) count W times in the loss
    w_near = arg("--w-near", 1.0, float)
    val = Set(arg("--val", "data/qhead/val"))
    dev = torch.device("cuda")
    m, gate, trunk = load_gate(dev)
    head = QHead(256, h, R, dk).to(dev)
    pair_idx = (m.pol_from_idx * 64 + m.pol_to_idx).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 500) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))))
    rng = np.random.default_rng(1)
    sizes = np.array([len(s.rec) for s in sets], np.float64)
    print(f"QHead R {R} dk {dk} h {h}: {sum(p.numel() for p in head.parameters()):,} parameters; "
          f"{int(sizes.sum()):,} training parents, {sum(len(s.target) for s in sets):,} moves", flush=True)

    def forward(st, parents, grad, with_v=False):
        recs, local, pol, target, sel = st.batch(parents)
        x = to_device(recs, dev, 400.0)[0]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            t = trunk(m, x)
            v = gated(m, gate, t)
        with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16):
            qp = head(t.float(), v)
        local_t = torch.from_numpy(local).to(dev)
        pred = qp.float()[local_t, pair_idx[torch.from_numpy(pol).to(dev)]]
        if with_v:
            return pred, torch.from_numpy(target).to(dev), v.float()[local_t]
        return pred, torch.from_numpy(target).to(dev), sel

    def validate(n=20_000):
        head.eval()
        P, T = [], []
        with torch.no_grad():
            for a in range(0, min(n, len(val.rec)), 1024):
                p, t, _ = forward(val, np.arange(a, min(a + 1024, n, len(val.rec))), False)
                P.append(p)
                T.append(t)
        head.train()
        p, t = torch.cat(P), torch.cat(T)
        return ((p - t) ** 2).mean().item(), (p - t).abs().mean().item(), torch.corrcoef(torch.stack([p, t]))[0, 1].item()

    t0, run = time.time(), []
    for step in range(steps + 1):
        if step % 2000 == 0:
            mse, mae, r = validate()
            tr = f"train MSE {np.mean(run):.5f}  " if run else ""
            run = []
            print(f"[{step:>6}] {tr}val (yardstick moves) MSE {mse:.5f} |err| {mae:.4f} r {r:.4f}  "
                  f"lr {sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f} s", flush=True)
        if step == steps:
            break
        si = rng.choice(len(sets), p=sizes / sizes.sum())
        parents = rng.integers(0, len(sets[si].rec), bs)
        pred, target, vpar = forward(sets[si], parents, True, with_v=True)
        err2 = (pred - target) ** 2
        run.append(err2.mean().item())
        if w_near != 1.0:
            wt = torch.where(target > vpar - 0.1, w_near, 1.0)
            loss = (wt * err2).sum() / wt.sum()
        else:
            loss = err2.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        sched.step()
    torch.save({"head": head.state_dict(), "R": R, "dk": dk, "h": h, "gate": GATE, "steps": steps,
                "w_near": w_near}, out + ".pt")
    print(f"saved {out}.pt")


def head_pred(st, m, gate, trunk, head, pair_idx, dev):
    pred = np.zeros(len(st.target), np.float32)
    with torch.no_grad():
        for a in range(0, len(st.rec), 1024):
            parents = np.arange(a, min(a + 1024, len(st.rec)))
            recs, local, pol, target, sel = st.batch(parents)
            x = to_device(recs, dev, 400.0)[0]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                t = trunk(m, x)
                v = gated(m, gate, t)
                qp = head(t.float(), v).float()
            pred[sel] = qp[torch.from_numpy(local).to(dev),
                           pair_idx[torch.from_numpy(pol).to(dev)]].cpu().numpy()
    return pred


def evaluate():
    """On a gen --see set (the yardstick): raw value, exact quiescence in two
    variants, and the head's quiescence, against Stockfish's tanh(cp/400)."""
    st = Set(arg("--set", "data/qhead/val"))
    dev = torch.device("cuda")
    sf = np.tanh(st.cp.astype(np.float64) / 400.0)
    raw = st.value.astype(np.float64)
    pred = None
    if "--head" in sys.argv:
        ck = torch.load(arg("--head", ""), map_location="cpu")
        m, gate, trunk = load_gate(dev)
        head = QHead(256, ck["h"], ck["R"], ck["dk"]).to(dev)
        head.load_state_dict(ck["head"])
        head.eval()
        pair_idx = (m.pol_from_idx * 64 + m.pol_to_idx).to(dev)
        pred = head_pred(st, m, gate, trunk, head, pair_idx, dev)
        e = pred - st.target
        print(f"head vs exact child values, {len(e):,} moves: MSE {np.mean(e ** 2):.5f} |err| {np.mean(np.abs(e)):.4f} "
              f"r {np.corrcoef(pred, st.target)[0, 1]:.4f}; exact targets: sd {st.target.std():.4f}")
        near = st.target > st.value[st.row] - 0.1
        print(f"  on the {near.mean():.1%} of moves within 0.1 of the stand pat or above it: "
              f"MSE {np.mean(e[near] ** 2):.5f}, mean error {np.mean(e[near]):+.4f}")
    delta = 0.0
    if pred is not None and "--tune" in sys.argv:
        # the margin against the max's optimism, chosen on training-side positions
        tst = Set(arg("--tune", ""))
        tp = head_pred(tst, m, gate, trunk, head, pair_idx, dev)
        tsf, traw = np.tanh(tst.cp.astype(np.float64) / 400.0), tst.value.astype(np.float64)
        res = []
        for d in np.arange(0.0, 0.151, 0.01):
            best = np.full(len(traw), -np.inf)
            np.maximum.at(best, tst.row, tp.astype(np.float64) - d)
            qv = np.where(tst.check, best, np.maximum(traw, best))
            res.append((np.mean((qv - tsf) ** 2), d))
        ex = np.full(len(traw), -np.inf)
        np.maximum.at(ex, tst.row, tst.target.astype(np.float64))
        exq = np.where(tst.check, ex, np.maximum(traw, ex))
        print(f"tune set {len(tst.rec):,} parents: raw MSE {np.mean((traw - tsf) ** 2):.5f}, exact "
              f"{np.mean((exq - tsf) ** 2):.5f}; head by margin: "
              + " ".join(f"{d:.2f}:{e:.5f}" for e, d in res))
        delta = min(res)[1]
        print(f"  chosen margin {delta:.2f}")

    def qvalue(q, mask):
        out = raw.copy()
        best = np.full(len(raw), -np.inf)
        np.maximum.at(best, st.row[mask], q[mask].astype(np.float64))
        has = np.isfinite(best)
        out[has & st.check] = best[has & st.check]
        out[has & ~st.check] = np.maximum(raw, best)[has & ~st.check]
        return out

    def line(name, v):
        e = v - sf
        full = allv.copy()
        full[pos] += v - raw                        # the quiescence change, on the engine's own raw value
        ef = full - allsf
        print(f"  {name:<34} MSE {np.mean(e ** 2):.5f} / {np.mean(ef ** 2):.5f}  |err| {np.mean(np.abs(e)):.4f}"
              f" / {np.mean(np.abs(ef)):.4f}  changed {np.mean(np.abs(v - raw) > 1e-6):.1%}  "
              f"mean shift {np.mean(v - raw):+.4f}")

    # every record of the range, for totals over all positions (no capture: stand pat)
    allr = np.array(np.memmap(st.data, dtype=EVAL_RECORD, mode="r")[st.start:st.start + st.n])
    net = torch.jit.load(GATE_TS, map_location=dev).half().eval()
    with torch.no_grad():
        allv = torch.cat([net(to_device(allr[i:i + 4096], dev, 400.0)[0].half())[1].float().cpu()
                          for i in range(0, len(allr), 4096)]).numpy().astype(np.float64)
    allsf = np.tanh(allr["cp"].astype(np.float64) / 400.0)
    pos = st.rec - st.start
    print(f"{st.n:,} records; {len(st.rec):,} with a selected move, {len(st.target):,} moves, "
          f"in check {st.check.mean():.1%}. Against SF d22 tanh(cp/400), over those / over all {st.n:,}:")
    qa = (st.flag & F_QLIST) != 0
    line("raw (stand pat only)", raw)
    line("exact, quiescence.py moves", qvalue(st.target, qa))
    line("exact, all captures / evasions", qvalue(st.target, np.ones(len(qa), bool)))
    if pred is not None:
        line("head, quiescence.py moves", qvalue(pred, qa))
        line("head, all captures / evasions", qvalue(pred, np.ones(len(qa), bool)))
        if delta:
            line(f"head - {delta:.2f}, all captures", qvalue(pred - delta, np.ones(len(qa), bool)))


def screen():
    """The head as a screen for exact quiescence: for each leaf, the head's best
    counted move a*; only if Q(a*) > v + tau is a* evaluated exactly (one extra
    position), and the value becomes max(v, exact Q(a*)) (in check: the exact
    values of the head's top K evasions, no stand pat). Exact values cannot add
    the head's noise; the cost is the share of leaves verified. Reported over
    all the set's records, against SF d22, beside full exact quiescence."""
    st = Set(arg("--set", "data/qhead/val"))
    dev = torch.device(arg("--device", "cuda"))
    ck = torch.load(arg("--head", "checkpoints/cf6m_qhead.pt"), map_location="cpu")
    m, gate, trunk = load_gate(dev)
    head = QHead(256, ck["h"], ck["R"], ck["dk"]).to(dev)
    head.load_state_dict(ck["head"])
    head.eval()
    pair_idx = (m.pol_from_idx * 64 + m.pol_to_idx).to(dev)
    pred = head_pred(st, m, gate, trunk, head, pair_idx, dev).astype(np.float64)
    ex, raw, n = st.target.astype(np.float64), st.value.astype(np.float64), st.n
    allr = np.array(np.memmap(st.data, dtype=EVAL_RECORD, mode="r")[st.start:st.start + n])
    sf = np.tanh(st.cp.astype(np.float64) / 400.0)
    others = np.tanh(allr["cp"].astype(np.float64) / 400.0)
    # positions without a selected move keep their raw value: their squared error is
    # the same in every variant, so it is added once (raw value from the set's net,
    # recomputed only for those)
    net = torch.jit.load(GATE_TS, map_location=dev).half().eval()
    mask = np.ones(n, bool)
    mask[st.rec - st.start] = False
    with torch.no_grad():
        rest = allr[mask]
        rv = torch.cat([net(to_device(rest[i:i + 4096], dev, 400.0)[0].half())[1].float().cpu()
                        for i in range(0, len(rest), 4096)]).numpy() if len(rest) else np.zeros(0)
    base = np.sum((rv - others[mask]) ** 2)
    terminal = (st.flag & F_TERMINAL) != 0
    offs = st.offs

    def mse(v):
        return (np.sum((v - sf) ** 2) + base) / n

    def full():
        best = np.full(len(raw), -np.inf)
        np.maximum.at(best, st.row, ex)
        return np.where(st.check, best, np.maximum(raw, best)), (~terminal).sum() / n

    print(f"{n:,} records ({len(st.rec):,} with a counted move). Value MSE against SF d22, and extra "
          f"positions evaluated a leaf:")
    print(f"  raw                       MSE {mse(raw):.5f}  extra 0.000")
    v, c = full()
    print(f"  exact, every counted move MSE {mse(v):.5f}  extra {c:.3f}")
    for K in (1, 2, 3):
        for tau in (-0.10, -0.05, 0.0, 0.02, 0.05, 0.1, 0.2):
            val = raw.copy()
            cost = 0
            for i in range(len(raw)):
                a, b = offs[i], offs[i + 1]
                order = a + np.argsort(-pred[a:b])
                if st.check[i]:
                    top = order[:K]
                    val[i] = ex[top].max()
                    cost += (~terminal[top]).sum()
                elif pred[order[0]] > raw[i] + tau:
                    top = order[:K]
                    val[i] = max(raw[i], ex[top].max())
                    cost += (~terminal[top]).sum()
            print(f"  screen K {K} tau {tau:+.2f}     MSE {mse(val):.5f}  extra {cost / n:.3f}", flush=True)


def shrink():
    """Zero-cost use of the head, shrunk against its noise: out of check
    v' = v + a * relu(maxQ - v - tau); in check v' = v + b * (maxQ - v).
    a, tau, b fitted on the even parents of the set, reported on the odd ones
    (3 numbers, so the fit cannot overfit 21k positions), beside raw and exact."""
    st = Set(arg("--set", "data/qhead/val"))
    dev = torch.device(arg("--device", "cuda"))
    ck = torch.load(arg("--head", "checkpoints/cf6m_qhead.pt"), map_location="cpu")
    m, gate, trunk = load_gate(dev)
    head = QHead(256, ck["h"], ck["R"], ck["dk"]).to(dev)
    head.load_state_dict(ck["head"])
    head.eval()
    pair_idx = (m.pol_from_idx * 64 + m.pol_to_idx).to(dev)
    pred = head_pred(st, m, gate, trunk, head, pair_idx, dev).astype(np.float64)
    raw, sf, chk = st.value.astype(np.float64), np.tanh(st.cp.astype(np.float64) / 400.0), st.check
    hq = np.full(len(raw), -np.inf); np.maximum.at(hq, st.row, pred)
    eq = np.full(len(raw), -np.inf); np.maximum.at(eq, st.row, st.target.astype(np.float64))
    exact = np.where(chk, eq, np.maximum(raw, eq))
    fit, test = np.arange(len(raw)) % 2 == 0, np.arange(len(raw)) % 2 == 1

    def mse(v, sel):
        return np.mean((v[sel] - sf[sel]) ** 2)

    def val(a, tau, b):
        return np.where(chk, raw + b * (hq - raw), raw + a * np.maximum(hq - raw - tau, 0.0))

    best = min((mse(val(a, t, 0.0), fit & ~chk), a, t) for a in np.arange(0, 1.01, 0.05)
               for t in np.arange(-0.2, 0.31, 0.02))
    bb = min((mse(val(0, 0, b), fit & chk), b) for b in np.arange(0, 1.01, 0.05))
    a, t, b = best[1], best[2], bb[1]
    print(f"fitted on {fit.sum():,} even parents: a {a:.2f} tau {t:+.2f} b {b:.2f}")
    for name, sel in (("all", test), ("not in check", test & ~chk), ("in check", test & chk)):
        print(f"  odd parents, {name:<13} n {sel.sum():>6,}: raw {mse(raw, sel):.5f}  exact {mse(exact, sel):.5f}  "
              f"head shrunk {mse(val(a, t, b), sel):.5f}  head unshrunk {mse(val(1, 0, 1), sel):.5f}")
    g = mse(raw, test) - mse(val(a, t, b), test)
    print(f"  share of exact quiescence's gain kept at zero extra positions: "
          f"{g / (mse(raw, test) - mse(exact, test)):.1%}")


if __name__ == "__main__":
    {"gen": gen, "train": train, "eval": evaluate, "screen": screen, "shrink": shrink}[sys.argv[1]]()
