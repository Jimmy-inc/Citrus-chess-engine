"""
train_bt4_head_cf.py - a second tanh value head for the ChessFormer (cf6m),
trained on Leela BT4's evaluations, with everything else frozen.

    python -u train_bt4_head_cf.py --ckpt checkpoints/cf6m_swa.pt \\
        --out checkpoints/cf6m_bt4h --stream nnue/bin/stream_records --steps 150000

The transformer counterpart of train_value_head.py (which *replaced* a CNN's
value head; Nov 18), with one difference: the original value head stays. The
new head sits beside it, reading the same trunk output (64 tokens of d_model),
with the same shape (Linear d_model -> 16, RMSNorm, ReLU per square; 1,024 ->
256 -> 1, tanh) and starts as a copy of the original, so step 0 answers what
cf6m answers and training moves it toward BT4. Frozen and run without
gradients: the input projection, every encoder layer, the policy head and the
original value head (and its two training-only auxiliaries). For the gate
Jimmy planned (Nov 22): a later, tiny model mixing the two heads.

Data, as train_value_head.py: nnue/bin/stream_records (Rust, nnue/src/bin/
stream_records.rs) streams the relabelled Leela binpacks of
nnue/data/sources.txt from HuggingFace as 72-byte records, excluding
test80-2023-08-aug, whose first 150 MB give the unseen BT4 validation set
(nnue/data/val_aug23.txt, make_val.sh). The scores are in Stockfish's internal
units; the target is tanh(score / S), S fitted by least squares against cf6m's
own value head over --calib streamed positions (or --scale S).

Reports both heads every --eval-every steps on: the Lichess yardstick
(evals_d22_valtail.bin, tanh(cp / 400)), unseen BT4 (tanh(score / S), first
--bt4-val-n), and the Stockfish 19 held-out tail (the last 1% of
data/sf19/sf19_base.bin, tanh(cp / 400), as cf_sf19_ft.sh held it out).

Saves, at the best BT4 validation and at the end:
  OUT_{best,final}.pt         the original checkpoint plus the new head
                              (keys value_proj_bt4.*, value_fc_bt4.*): for the gate
  OUT_bt4only_{best,final}.pt a plain cf6m checkpoint whose value head *is*
                              the new head: search_v2.load, chessformer_fast.py
                              and the engines take it unchanged, so a match
                              against the original isolates the head
"""

import copy
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import search_v2
from train_v2 import EVAL_RECORD, arg, to_device
from train_value_head import Stream, records_from_val


def trunk(m, x):
    """The trunk's output tokens, as ChessFormerV2.forward computes them."""
    tokens = m.in_proj(x.flatten(2).transpose(1, 2)) * m.pos_mul + m.pos_add
    for blk in m.blocks:
        tokens = blk(tokens)
    return tokens


def main_head(m, tokens):
    return m.value_fc(m.value_proj(tokens).flatten(1)).squeeze(1)


def bt4_head(m, tokens):
    return m.value_fc_bt4(m.value_proj_bt4(tokens).flatten(1)).squeeze(1)


def main():
    ckpt_path = arg("--ckpt", "checkpoints/cf6m_swa.pt")
    out = arg("--out", "checkpoints/cf6m_bt4h")
    steps = arg("--steps", 150_000, int)
    batch = arg("--batch", 1024, int)
    lr_max = arg("--lr", 1e-3, float)
    lr_end = arg("--lr-end", 1e-5, float)
    warmup = arg("--warmup", 1000, int)
    n_calib = arg("--calib", 200_000, int)
    eval_every = arg("--eval-every", 10_000, int)
    stream_bin = arg("--stream", "nnue/bin/stream_records")
    bt4_val = arg("--bt4-val", "nnue/data/val_aug23.txt")
    n_bt4_val = arg("--bt4-val-n", 50_000, int)
    seed = arg("--seed", 1, int)
    scratch = "--scratch" in sys.argv
    cat_aux = "--cat-aux" in sys.argv
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
    amp = device.type == "cuda"
    torch.manual_seed(seed)

    model, ck = search_v2.load(ckpt_path)
    if ck.get("arch") != "cf6m":
        sys.exit(f"{ckpt_path} is not a ChessFormer checkpoint (use train_value_head.py for the CNNs)")
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if scratch:
        from chessformer import RMSNorm
        d_model = ck.get("channels", 256)
        v_ch = ck.get("value_channels", 16)
        v_hid = ck.get("value_hidden", 256)
        model.value_proj_bt4 = torch.nn.Sequential(
            torch.nn.Linear(d_model, v_ch, bias=False),
            RMSNorm(v_ch),
            torch.nn.ReLU(),
        ).to(device)
        model.value_fc_bt4 = torch.nn.Sequential(
            torch.nn.Linear(64 * v_ch, v_hid),
            torch.nn.ReLU(),
            torch.nn.Linear(v_hid, 1),
            torch.nn.Tanh(),
        ).to(device)
    else:
        model.value_proj_bt4 = copy.deepcopy(model.value_proj)     # starts as the original head
        model.value_fc_bt4 = copy.deepcopy(model.value_fc)
    params = list(model.value_proj_bt4.parameters()) + list(model.value_fc_bt4.parameters())
    val_cat_bt4 = None
    if cat_aux:
        v_ch = ck.get("value_channels", 16)
        v_hid = ck.get("value_hidden", 256)
        v_bins = getattr(model, "value_bins", 64)
        val_cat_bt4 = torch.nn.Sequential(
            torch.nn.Linear(64 * v_ch, v_hid),
            torch.nn.ReLU(),
            torch.nn.Linear(v_hid, v_bins),
        ).to(device)
        params += list(val_cat_bt4.parameters())
    for p in params:
        p.requires_grad_(True)
    n_all = sum(p.numel() for p in model.parameters())
    mode_desc = ("scratch" if scratch else "from SF head") + (" + cat_aux" if cat_aux else "")
    print(f"{ckpt_path}: cf6m {ck.get('blocks')} x {ck.get('channels')}, step {ck.get('step')}; "
          f"trainable {sum(p.numel() for p in params):,} of {n_all:,} parameters ({mode_desc})", flush=True)

    nnue_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nnue")
    stream = Stream([stream_bin, "--sources", os.path.join(nnue_dir, "data/sources.txt"),
                     "--exclude", "test80-2023-08-aug", "--seed", str(seed)])

    @torch.no_grad()
    def heads(recs, scale, bs=2048):
        """Mean |value - tanh(cp / scale)| of (original head, new head) over recs."""
        e0 = e1 = 0.0
        for i in range(0, len(recs), bs):
            x, _, target, _ = to_device(recs[i:i + bs], device, scale)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                t = trunk(model, x)
                v0, v1 = main_head(model, t).float(), bt4_head(model, t).float()
            e0 += (v0 - target).abs().sum().item()
            e1 += (v1 - target).abs().sum().item()
        return e0 / len(recs), e1 / len(recs)

    # calibration of BT4's scale against cf6m's own value head
    t0 = time.time()
    calib = stream.take(n_calib)
    scores = calib["cp"].astype(np.float64)
    olds = []
    with torch.no_grad():
        for i in range(0, n_calib, 4096):
            x, _, _, _ = to_device(calib[i:i + 4096], device, 400.0)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                olds.append(main_head(model, trunk(model, x)).float().cpu().numpy())
    old = np.concatenate(olds).astype(np.float64)
    grid = np.arange(100, 8001, 10)
    mse = [np.mean((np.tanh(scores / s) - old) ** 2) for s in grid]
    S = float(grid[int(np.argmin(mse))])
    forced = arg("--scale", 0.0, float)
    if forced > 0:
        print(f"--scale {forced:.0f} given (least-squares fit would be {S:.0f})")
        S = forced
    elif S >= grid[-1] - 10:
        sys.exit(f"calibration hit the grid's edge (S = {S:.0f}): widen the grid")
    corr = np.corrcoef(np.tanh(scores / S), old)[0, 1]
    mid = (np.abs(old) > 0.1) & (np.abs(old) < 0.9) & (np.sign(scores) == np.sign(old))
    S2 = float(np.median(scores[mid] / np.arctanh(old[mid])))
    print(f"calibration on {n_calib:,} stream positions ({time.time() - t0:.0f} s): S = {S:.0f} "
          f"(least squares; mse {min(mse):.4f}, correlation {corr:.3f}); cross-check median ratio "
          f"S = {S2:.0f} over {mid.sum():,} positions; median |score| {np.median(np.abs(scores)):.0f}", flush=True)

    yard = np.array(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r"))
    bt4 = records_from_val(bt4_val, n_bt4_val)
    sf19 = None
    if os.path.exists("data/sf19/sf19_base.bin"):
        allsf = np.memmap("data/sf19/sf19_base.bin", dtype=EVAL_RECORD, mode="r")
        sf19 = np.array(allsf[len(allsf) - min(200_000, len(allsf) // 100):])
    print(f"validation: Lichess yardstick {len(yard):,}, BT4 unseen {len(bt4):,}"
          + (f", Stockfish 19 held-out {len(sf19):,}" if sf19 is not None else ""), flush=True)

    def report(tag):
        y = heads(yard, 400.0)
        b = heads(bt4, S)
        line = (f"{tag}: value error (original head / new head)  yardstick {y[0]:.4f} / {y[1]:.4f}"
                f" | BT4 unseen {b[0]:.4f} / {b[1]:.4f}")
        if sf19 is not None:
            s = heads(sf19, 400.0)
            line += f" | SF19 held-out {s[0]:.4f} / {s[1]:.4f}"
        print(line, flush=True)
        return b[1]

    report("step 0 (new head = copy of the original)")
    opt = torch.optim.AdamW(params, lr=lr_max, weight_decay=1e-4)

    def save(tag, step):
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        meta = {"blocks": ck.get("blocks"), "channels": ck.get("channels"), "arch": "cf6m",
                "value_channels": ck.get("value_channels", 16), "value_hidden": ck.get("value_hidden", 256),
                "encoding": "v2", "scale": 400.0, "step": step, "init": ckpt_path,
                "bt4_scale_S": S}
        torch.save(dict(meta, model=sd, note="cf6m + a second tanh value head (value_proj_bt4, "
                        "value_fc_bt4) trained on BT4 evals, all else frozen"), f"{out}_{tag}.pt")
        plain = {k: v for k, v in sd.items() if "_bt4" not in k}
        for k, v in sd.items():
            if k.startswith("value_proj_bt4.") or k.startswith("value_fc_bt4."):
                plain[k.replace("_bt4", "")] = v
        torch.save(dict(meta, model=plain, note="cf6m with its value head replaced by the BT4-trained "
                        "head of " + f"{out}_{tag}.pt"), f"{out}_bt4only_{tag}.pt")

    best, t0, run_loss = float("inf"), time.time(), 0.0
    for step in range(1, steps + 1):
        lr = lr_max * min(1.0, step / warmup)
        if step > warmup:
            t = (step - warmup) / max(1, steps - warmup)
            lr = lr_end + (lr_max - lr_end) * 0.5 * (1 + math.cos(math.pi * t))
        for g in opt.param_groups:
            g["lr"] = lr
        x, _, target, _ = to_device(stream.take(batch), device, S)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            t_out = trunk(model, x)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            v_feat = model.value_proj_bt4(t_out.float()).flatten(1)
            v = model.value_fc_bt4(v_feat).squeeze(1)
            loss = F.mse_loss(v.float(), target)
            if val_cat_bt4 is not None:
                bins = torch.clamp(((target + 1.0) * 0.5 * model.value_bins).long(), 0, model.value_bins - 1)
                loss = loss + 0.1 * F.cross_entropy(val_cat_bt4(v_feat).float(), bins)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        run_loss += loss.item()
        if step % 1000 == 0:
            print(f"step {step:>7,} | loss {run_loss / 1000:.5f} | lr {lr:.2e} | "
                  f"{1000 * batch / (time.time() - t0):,.0f} positions/s", flush=True)
            run_loss, t0 = 0.0, time.time()
        if step % eval_every == 0 or step == steps:
            b = report(f"step {step:,}")
            if b < best:
                best = b
                save("best", step)
            save("final", step)
            t0 = time.time()
    stream.close()
    print(f"done: best BT4 value error (new head) {best:.4f}; {out}_best.pt, {out}_final.pt, "
          f"{out}_bt4only_best.pt, {out}_bt4only_final.pt", flush=True)


if __name__ == "__main__":
    main()
