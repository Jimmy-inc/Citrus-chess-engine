"""
train_inc_head_cf.py - a third tanh value head for cf6m, trained on Incipit's
self-play evals (convert_incipit.py records), everything else frozen. The
same recipe as train_bt4_head_cf.py (the second head), but from a file
instead of a stream, and on top of the two-head checkpoint, so the result
carries all three heads for a three-way gate.

    python -u train_inc_head_cf.py --ckpt checkpoints/cf6m_bt4h_final.pt \\
        --data /tmp/.../inc_train.bin --val data/incipit/inc_val.bin \\
        --out checkpoints/cf6m_inch [--steps 150000] [--calib-only]

The new head (value_proj_inc, value_fc_inc) starts as a copy of the original
head; target tanh(score / S), S fitted by least squares against cf6m's own
head on --calib positions (or --scale S). --calib-only stops after the fit,
reporting how Incipit's scores relate to the original and BT4 heads.

Reports original / BT4 / new head every --eval-every steps on the Lichess
yardstick (tanh(cp/400)), Incipit held-out (tanh(score/S)), BT4 unseen
(tanh(score/2110)) and SF19 held-out (tanh(cp/400)).

Saves OUT_{best,final}.pt (all three heads; best = Incipit held-out) and
OUT_inconly_{best,final}.pt (a plain cf6m whose value head is the new one).
"""

import copy
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from train_gate_cf import load_two_head, trunk
from train_v2 import EVAL_RECORD, arg, to_device
from train_value_head import records_from_val


def main():
    ckpt_path = arg("--ckpt", "checkpoints/cf6m_bt4h_final.pt")
    data = arg("--data", "")
    val_path = arg("--val", "data/incipit/inc_val.bin")
    out = arg("--out", "checkpoints/cf6m_inch")
    steps = arg("--steps", 150_000, int)
    batch = arg("--batch", 1024, int)
    lr_max = arg("--lr", 1e-3, float)
    lr_end = arg("--lr-end", 1e-5, float)
    warmup = arg("--warmup", 1000, int)
    n_calib = arg("--calib", 200_000, int)
    eval_every = arg("--eval-every", 10_000, int)
    calib_only = "--calib-only" in sys.argv
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
    amp = device.type == "cuda"
    rng = np.random.default_rng(1)
    torch.manual_seed(1)

    m, ck = load_two_head(ckpt_path, device)
    m.value_proj_inc = copy.deepcopy(m.value_proj)
    m.value_fc_inc = copy.deepcopy(m.value_fc)
    params = list(m.value_proj_inc.parameters()) + list(m.value_fc_inc.parameters())
    for p in params:
        p.requires_grad_(True)
    print(f"{ckpt_path}: cf6m step {ck.get('step')}, BT4 S {ck.get('bt4_scale_S')}; trainable "
          f"{sum(p.numel() for p in params):,} (the new head only)", flush=True)

    def heads(t):
        v0 = m.value_fc(m.value_proj(t).flatten(1)).squeeze(1)
        v1 = m.value_fc_bt4(m.value_proj_bt4(t).flatten(1)).squeeze(1)
        v2 = m.value_fc_inc(m.value_proj_inc(t).flatten(1)).squeeze(1)
        return v0, v1, v2

    train = np.memmap(data, dtype=EVAL_RECORD, mode="r")
    val = np.array(np.memmap(val_path, dtype=EVAL_RECORD, mode="r"))
    print(f"Incipit: train {len(train):,} records ({data}), held-out {len(val):,} ({val_path})", flush=True)

    # calibration: Incipit's score against cf6m's own head, and against the BT4 head
    t0 = time.time()
    calib = np.array(train[np.sort(rng.choice(len(train), size=min(n_calib, len(train)), replace=False))])
    score = calib["cp"].astype(np.float64)
    V0, V1 = [], []
    with torch.no_grad():
        for i in range(0, len(calib), 4096):
            x = to_device(calib[i:i + 4096], device, 400.0)[0]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                v0, v1, _ = heads(trunk(m, x))
            V0.append(v0.float().cpu().numpy()); V1.append(v1.float().cpu().numpy())
    v0, v1 = np.concatenate(V0).astype(np.float64), np.concatenate(V1).astype(np.float64)
    grid = np.arange(100, 8001, 10)
    mse = [np.mean((np.tanh(score / s) - v0) ** 2) for s in grid]
    S = float(grid[int(np.argmin(mse))])
    forced = arg("--scale", 0.0, float)
    if forced > 0:
        print(f"--scale {forced:.0f} given (least squares would be {S:.0f})")
        S = forced
    elif S >= grid[-1] - 10:
        sys.exit(f"calibration hit the grid's edge (S = {S:.0f})")
    target = np.tanh(score / S)
    mid = (np.abs(v0) > 0.1) & (np.abs(v0) < 0.9) & (np.sign(score) == np.sign(v0)) & (np.abs(score) > 0)
    S2 = float(np.median(score[mid] / np.arctanh(v0[mid])))
    print(f"calibration on {len(calib):,} positions ({time.time() - t0:.0f} s): S = {S:.0f} (least squares, "
          f"mse {min(mse):.4f}); median-ratio cross-check S = {S2:.0f}; median |score| {np.median(np.abs(score)):.0f}",
          flush=True)
    print(f"  correlation with tanh(score/S): original head {np.corrcoef(target, v0)[0, 1]:.3f}, "
          f"BT4 head {np.corrcoef(target, v1)[0, 1]:.3f}; original vs BT4 {np.corrcoef(v0, v1)[0, 1]:.3f}", flush=True)
    print(f"  mean |tanh(score/S) - head|: original {np.abs(target - v0).mean():.4f}, "
          f"BT4 {np.abs(target - v1).mean():.4f}", flush=True)
    for lo, hi in [(0.0, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.01)]:
        k = (np.abs(v0) >= lo) & (np.abs(v0) < hi)
        print(f"  |original head| {lo:.1f}-{hi:.1f}: n {k.sum():,}, mean |head| {np.abs(v0[k]).mean():.3f}, "
              f"mean |tanh(score/S)| {np.abs(target[k]).mean():.3f}, sign agreement "
              f"{(np.sign(target[k]) == np.sign(v0[k])).mean():.1%}", flush=True)

    yard = np.array(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r"))
    bt4 = records_from_val("nnue/data/val_aug23.txt", 50_000) if os.path.exists("nnue/data/val_aug23.txt") else None
    sf19 = None
    if os.path.exists("data/sf19/sf19_base.bin"):
        allsf = np.memmap("data/sf19/sf19_base.bin", dtype=EVAL_RECORD, mode="r")
        sf19 = np.array(allsf[len(allsf) - min(200_000, len(allsf) // 100):])
    sets = [("yardstick", yard, 400.0), ("Incipit held-out", val, S)]
    if bt4 is not None:
        sets.append(("BT4 unseen", bt4, float(ck.get("bt4_scale_S") or 2110.0)))
    if sf19 is not None:
        sets.append(("SF19 held-out", sf19, 400.0))

    @torch.no_grad()
    def report(tag):
        line, inc = f"{tag}: value error (original / BT4 / new head)", None
        for name, recs, scale in sets:
            e = np.zeros(3)
            for i in range(0, len(recs), 2048):
                x, _, tgt, _ = to_device(recs[i:i + 2048], device, scale)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    vs = heads(trunk(m, x))
                e += [(v.float() - tgt).abs().sum().item() for v in vs]
            e /= len(recs)
            line += f" | {name} {e[0]:.4f} / {e[1]:.4f} / {e[2]:.4f}"
            if name == "Incipit held-out":
                inc = e[2]
        print(line, flush=True)
        return inc

    report("step 0 (new head = copy of the original)")
    if calib_only:
        print("--calib-only: stopping before training", flush=True)
        return

    opt = torch.optim.AdamW(params, lr=lr_max, weight_decay=1e-4)

    def save(tag, step):
        sd = {k: v.detach().cpu() for k, v in m.state_dict().items()}
        meta = {k: ck.get(k) for k in ("blocks", "channels", "arch", "value_channels", "value_hidden",
                                         "encoding", "bt4_scale_S")}
        meta.update(scale=400.0, step=step, init=ckpt_path, inc_scale_S=S)
        torch.save(dict(meta, model=sd, note="cf6m + BT4 head + an Incipit-trained head "
                        "(value_proj_inc, value_fc_inc), all else frozen"), f"{out}_{tag}.pt")
        plain = {k: v for k, v in sd.items() if "_bt4" not in k and "_inc" not in k}
        for k, v in sd.items():
            if k.startswith("value_proj_inc.") or k.startswith("value_fc_inc."):
                plain[k.replace("_inc", "")] = v
        torch.save(dict(meta, model=plain, note=f"cf6m with its value head replaced by the Incipit head of "
                        f"{out}_{tag}.pt"), f"{out}_inconly_{tag}.pt")

    best, t0, run = float("inf"), time.time(), 0.0
    for step in range(1, steps + 1):
        lr = lr_max * min(1.0, step / warmup)
        if step > warmup:
            lr = lr_end + (lr_max - lr_end) * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
        for g in opt.param_groups:
            g["lr"] = lr
        idx = np.sort(rng.integers(0, len(train), batch))
        x, _, tgt, _ = to_device(np.array(train[idx]), device, S)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            t = trunk(m, x)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            v = m.value_fc_inc(m.value_proj_inc(t.float()).flatten(1)).squeeze(1)
        loss = F.mse_loss(v.float(), tgt)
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
            e = report(f"step {step:,}")
            if e < best:
                best = e
                save("best", step)
            save("final", step)
            t0 = time.time()
    print(f"done: best Incipit held-out error (new head) {best:.4f}; {out}_best.pt, {out}_final.pt, "
          f"{out}_inconly_best.pt, {out}_inconly_final.pt", flush=True)


if __name__ == "__main__":
    main()
