"""
train_wdl_head_cf.py - a third value head for cf6m, this one win/draw/loss
(Jimmy, Nov 27), on the frozen trunk beside the original and BT4 heads.

    python -u train_wdl_head_cf.py --ckpt checkpoints/cf6m_bt4h_final.pt \\
        --out checkpoints/cf6m_wdlh [--steps 100000] [--result-weight 0.5]

Head: value_proj_wdl (a copy of the original's 256 -> 16 + RMSNorm + ReLU per
square) and value_fc_wdl (1,024 -> 256, ReLU, 256 -> 3 logits; the first layer
copied from the original head, the last started at zero, i.e. 1/3 each).

Data: Stockfish 19's positions (data/sf19/sf19_base.bin + .result, one eval
scale, real results), all but the last 1%, which is held out (the same tail
as everywhere else). Target, as train_v2.py --wdl: (1 - R) x the WDL the eval
implies + R x the game result, R = --result-weight; the eval -> WDL map
win = sigmoid((cp - a) / b), loss = sigmoid((-cp - a) / b) fitted by maximum
likelihood on the training records' results first.

Reports on held-out positions: the result's log loss for the new head and for
the fitted eval's own WDL; draw calibration (predicted vs actual draw rate by
bucket); value error of win - loss mapped back through the fit (score_to_cp,
then tanh(cp / 400)) on the SF19 tail and the Lichess yardstick, beside the
original head's.

Saves OUT_{best,final}.pt: the two-head checkpoint plus value_proj_wdl /
value_fc_wdl and wdl_fit (best = held-out result log loss).
"""

import copy
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_gate_cf import load_two_head, trunk
from train_v2 import EVAL_RECORD, NO_RESULT, arg, fit_wdl, score_to_cp, to_device, wdl_from_cp, wdl_target


def main():
    ckpt_path = arg("--ckpt", "checkpoints/cf6m_bt4h_final.pt")
    out = arg("--out", "checkpoints/cf6m_wdlh")
    steps = arg("--steps", 100_000, int)
    batch = arg("--batch", 1024, int)
    lr_max = arg("--lr", 1e-3, float)
    lr_end = arg("--lr-end", 1e-5, float)
    warmup = arg("--warmup", 1000, int)
    R = arg("--result-weight", 0.5, float)
    eval_every = arg("--eval-every", 10_000, int)
    sf19_path = arg("--sf19", "data/sf19/sf19_base.bin")
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
    amp = device.type == "cuda"
    rng = np.random.default_rng(1)
    torch.manual_seed(1)

    m, ck = load_two_head(ckpt_path, device)
    m.value_proj_wdl = copy.deepcopy(m.value_proj)
    hidden = m.value_fc[0].out_features
    m.value_fc_wdl = nn.Sequential(copy.deepcopy(m.value_fc[0]), nn.ReLU(), nn.Linear(hidden, 3)).to(device)
    nn.init.zeros_(m.value_fc_wdl[2].weight)
    nn.init.zeros_(m.value_fc_wdl[2].bias)
    params = list(m.value_proj_wdl.parameters()) + list(m.value_fc_wdl.parameters())
    for p in params:
        p.requires_grad_(True)
    print(f"{ckpt_path}: cf6m step {ck.get('step')}; new WDL head, trainable "
          f"{sum(p.numel() for p in params):,}; result weight R = {R}", flush=True)

    allsf = np.memmap(sf19_path, dtype=EVAL_RECORD, mode="r")
    allres = np.memmap(sf19_path[:-4] + ".result", dtype=np.int8, mode="r")
    n_hold = min(200_000, len(allsf) // 100)
    n_train = len(allsf) - n_hold
    hold, hold_res = np.array(allsf[n_train:]), np.array(allres[n_train:])
    a, b, n_fit = fit_wdl(allsf[:n_train], allres[:n_train])
    fit = (a, b)
    p = wdl_from_cp([0, 100, 200, 400], fit)
    print(f"SF19: train {n_train:,}, held-out {n_hold:,}; eval -> WDL fit on {n_fit:,} records: a {a:.1f}, b {b:.1f} "
          f"(0 cp draws {p[0, 1]:.0%}; +100 wins {p[1, 0]:.0%}, +200 {p[2, 0]:.0%}, +400 {p[3, 0]:.0%})", flush=True)
    yard = np.array(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r"))

    def wdl_logits(t):
        return m.value_fc_wdl(m.value_proj_wdl(t).flatten(1))

    @torch.no_grad()
    def predict(recs, bs=4096):
        P, V = [], []
        for i in range(0, len(recs), bs):
            x = to_device(recs[i:i + bs], device, 400.0)[0]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                t = trunk(m, x)
                v0 = m.value_fc(m.value_proj(t).flatten(1)).squeeze(1)
                lg = wdl_logits(t.float())
            P.append(torch.softmax(lg.float(), 1).cpu().numpy())
            V.append(v0.float().cpu().numpy())
        return np.concatenate(P), np.concatenate(V)

    def value_error(prob, v0, recs):
        target = np.tanh(recs["cp"].astype(np.float64) / 400.0)
        v_wdl = np.tanh(score_to_cp(prob[:, 0] - prob[:, 2], fit) / 400.0)
        return np.abs(v0 - target).mean(), np.abs(v_wdl - target).mean()

    def report(tag):
        prob, v0 = predict(hold)
        has = hold_res != NO_RESULT
        idx = (1 - hold_res[has].astype(np.int64))
        ll = -np.log(np.clip(prob[has][np.arange(has.sum()), idx], 1e-12, 1)).mean()
        pe = wdl_from_cp(hold["cp"][has], fit)
        ll_eval = -np.log(np.clip(pe[np.arange(has.sum()), idx], 1e-12, 1)).mean()
        e0, e1 = value_error(prob, v0, hold)
        yp, yv0 = predict(yard)
        y0, y1 = value_error(yp, yv0, yard)
        drawn = (hold_res[has] == 0)
        cal = []
        for lo, hi in [(0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]:
            k = (prob[has][:, 1] >= lo) & (prob[has][:, 1] < hi)
            if k.sum() > 100:
                cal.append(f"{lo:.1f}-{hi:.1f}: {prob[has][k, 1].mean():.2f}/{drawn[k].mean():.2f}")
        print(f"{tag}: result log loss WDL head {ll:.4f} (eval's own WDL {ll_eval:.4f}) | value error "
              f"(original / WDL head as score) SF19 {e0:.4f} / {e1:.4f}, Lichess yardstick {y0:.4f} / {y1:.4f} | "
              f"draw predicted/actual " + ", ".join(cal), flush=True)
        return ll

    report("step 0 (WDL head starts at 1/3 each)")
    opt = torch.optim.AdamW(params, lr=lr_max, weight_decay=1e-4)

    def save(tag, step):
        sd = {k: v.detach().cpu() for k, v in m.state_dict().items()}
        meta = {k: ck.get(k) for k in ("blocks", "channels", "arch", "value_channels", "value_hidden",
                                         "encoding", "bt4_scale_S")}
        meta.update(scale=400.0, step=step, init=ckpt_path, wdl_fit=fit, wdl_result_weight=R)
        torch.save(dict(meta, model=sd, note="cf6m + BT4 head + a WDL head (value_proj_wdl, value_fc_wdl: "
                        "logits win/draw/loss, side to move), all else frozen"), f"{out}_{tag}.pt")

    best, t0, run = float("inf"), time.time(), 0.0
    for step in range(1, steps + 1):
        lr = lr_max * min(1.0, step / warmup)
        if step > warmup:
            lr = lr_end + (lr_max - lr_end) * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
        for g in opt.param_groups:
            g["lr"] = lr
        idx = np.sort(rng.integers(0, n_train, batch))
        recs, res = np.array(allsf[idx]), np.array(allres[idx])
        x = to_device(recs, device, 400.0)[0]
        tgt = torch.from_numpy(wdl_target(recs["cp"], res, fit, R)).to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            t = trunk(m, x)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            lg = wdl_logits(t.float())
        loss = -(tgt * F.log_softmax(lg.float(), 1)).sum(1).mean()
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
            ll = report(f"step {step:,}")
            if ll < best:
                best = ll
                save("best", step)
            save("final", step)
            t0 = time.time()
    print(f"done: best held-out result log loss {best:.4f}; {out}_best.pt, {out}_final.pt", flush=True)


if __name__ == "__main__":
    main()
