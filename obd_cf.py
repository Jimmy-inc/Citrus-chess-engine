"""obd_cf.py - Optimal Brain Damage on the transformer, for generalization (Dec 10).

LeCun, Denker & Solla (1990) pruned weights by saliency s = 1/2 h w^2 (h the
diagonal of the Hessian, here the empirical Fisher of the training loss) and
retrained, and reported better generalization, not only a smaller net. This
asks that question of cf6m_swa: prune a fraction of every play-path Linear layer's
weights, fine-tune with the mask held at zero, and compare the Lichess yardstick
(never trained on) with an identically fine-tuned unpruned control. The
fine-tune itself moves the yardstick, so the control is what any gain is
measured against, not cf6m_swa.

    --score obd|magnitude|random|none   --frac F   (none = the control, F ignored)

Per layer, the same fraction everywhere (one global ranking emptied the value
head on l10h5, Nov 16). Not pruned: aux heads (val_cat_fc, val_err_fc; unused in
play), biases, norms, the Shaw relative-position tables, the square offsets.
Reported at each check: yardstick (all 200k) and 200k random training records
("seen"), top move and mean |v - tanh(cp/400)|, and the gap between them.
Saves OUT_final.pt (a normal cf6m checkpoint; zeros are just weights), no best:
nothing is selected on the yardstick.
"""
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, ".")
import search_v2
from train_v2 import EVAL_RECORD, arg, to_device

SKIP = ("val_cat_fc", "val_err_fc")


def prunable(model):
    return [(name, mod) for name, mod in model.named_modules()
            if isinstance(mod, nn.Linear) and not name.startswith(SKIP)]


def loss_terms(model, out, target, value, valid):
    policy, predicted, val_cat, val_err = out
    pl = (F.cross_entropy(policy[valid].float(), target[valid]) if bool(valid.any())
          else policy.sum() * 0.0)
    vl = F.mse_loss(predicted.float(), value)
    bins = torch.clamp(((value + 1.0) * 0.5 * model.value_bins).long(), 0, model.value_bins - 1)
    cl = 0.1 * F.cross_entropy(val_cat.float(), bins)
    et = (value.float() - predicted.float().detach()).pow(2)
    el = 0.5 * F.mse_loss(val_err.float(), et)
    return pl + vl + cl + el, pl, vl


def fisher(model, layers, recs, device):
    """Diagonal empirical Fisher: the mean over positions of each weight's squared
    per-position gradient (one position a backward pass, as obd.py)."""
    acc = {n: torch.zeros_like(m.weight) for n, m in layers}
    model.train()
    for i in range(len(recs)):
        x, target, value, valid = to_device(recs[i:i + 1], device, 400.0)
        model.zero_grad(set_to_none=True)
        loss, _, _ = loss_terms(model, model(x), target, value, valid)
        loss.backward()
        for n, m in layers:
            acc[n] += m.weight.grad.float() ** 2
    return {n: a / len(recs) for n, a in acc.items()}


@torch.no_grad()
def assess(model, recs, device, bs=4096):
    model.eval()
    correct = seen = 0
    err = 0.0
    for i in range(0, len(recs), bs):
        x, target, value, valid = to_device(recs[i:i + bs], device, 400.0)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            policy, v = model(x)[:2]
        correct += ((policy.argmax(1) == target) & valid).sum().item()
        err += (v.float() - value).abs().sum().item()
        seen += len(recs[i:i + bs])
    model.train()
    return correct / seen, err / seen


def main():
    ckpt_path = arg("--ckpt", "checkpoints/cf6m_swa.pt")
    out = arg("--out", "checkpoints/cf6m_obd")
    score = arg("--score", "obd")
    frac = arg("--frac", 0.3, float)
    data = arg("--data", "data/evals_d22_third.bin,data/evals_new.bin")
    weights = np.array([float(w) for w in arg("--weights", "0.69,0.31").split(",")])
    steps = arg("--steps", 30_000, int)
    batch = arg("--batch", 1024, int)
    lr_max = arg("--lr", 5e-5, float)
    lr_end = arg("--lr-end", 1e-6, float)
    warmup = arg("--warmup", 500, int)
    fisher_n = arg("--fisher-n", 8192, int)
    eval_every = arg("--eval-every", 5000, int)
    eval_n = arg("--eval-n", 200_000, int)
    seed = arg("--seed", 1, int)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    print(f"obd_cf: {ckpt_path} score {score} frac {frac} | {steps} steps x {batch}, "
          f"lr {lr_max:g} -> {lr_end:g} (warmup {warmup}) | data {data} {weights.tolist()} | "
          f"fisher {fisher_n} | out {out}", flush=True)

    model, ck = search_v2.load(ckpt_path)
    model.to(device)
    files = [np.memmap(f, dtype=EVAL_RECORD, mode="r") for f in data.split(",")]
    weights = weights / weights.sum()
    sizes = [len(f) for f in files]
    yard = np.array(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:eval_n])
    # a fixed "seen" sample: records cf6m trained on (both files are its training data)
    srng = np.random.default_rng(12345)
    counts = srng.multinomial(eval_n, weights)
    seen = np.concatenate([np.array(f[np.sort(srng.choice(n, c, replace=False))])
                           for f, n, c in zip(files, sizes, counts)])

    def report(tag):
        ya, ye = assess(model, yard, device)
        sa, se = assess(model, seen, device)
        print(f"[{tag}] yardstick top {ya:.2%} err {ye:.4f} | seen top {sa:.2%} err {se:.4f} | "
              f"gap top {sa - ya:+.2%} err {ye - se:+.4f}", flush=True)
        return ye

    report("start")
    layers = prunable(model)
    total = sum(m.weight.numel() for _, m in layers)
    masks = {}
    if score != "none":
        t0 = time.time()
        if score == "obd":
            counts = rng.multinomial(fisher_n, weights)
            frecs = np.concatenate([np.array(f[np.sort(rng.integers(0, n, c))])
                                    for f, n, c in zip(files, sizes, counts) if c])
            fish = fisher(model, layers, frecs, device)
        for name, m in layers:
            w = m.weight.detach().float()
            if score == "obd":
                s = 0.5 * fish[name] * w ** 2
            elif score == "magnitude":
                s = w.abs()
            elif score == "random":
                s = torch.rand_like(w)
            else:
                raise SystemExit(f"unknown --score {score}")
            k = int(round(frac * w.numel()))
            mask = torch.ones_like(w, dtype=torch.bool)
            if k:
                idx = torch.argsort(s.flatten())[:k]
                mask.view(-1)[idx] = False
            masks[name] = mask
            with torch.no_grad():
                m.weight.mul_(mask.to(m.weight.dtype))
        zeroed = sum((~mk).sum().item() for mk in masks.values())
        print(f"pruned {zeroed:,} of {total:,} weights in {len(layers)} layers "
              f"({zeroed / total:.1%}) by {score} in {time.time() - t0:.0f} s", flush=True)
        report("pruned, before fine-tune")

    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=1e-4)
    mods = dict(layers)
    model.train()
    t0, run_p, run_v = time.time(), 0.0, 0.0
    for step in range(1, steps + 1):
        lr = lr_max * min(1.0, step / warmup)
        if step > warmup:
            lr = lr_end + (lr_max - lr_end) * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
        for g in opt.param_groups:
            g["lr"] = lr
        counts = rng.multinomial(batch, weights)
        recs = np.concatenate([np.array(f[np.sort(rng.integers(0, n, c))])
                               for f, n, c in zip(files, sizes, counts) if c])
        x, target, value, valid = to_device(recs, device, 400.0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out_ = model(x)
            loss, pl, vl = loss_terms(model, out_, target, value, valid)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if masks:
            with torch.no_grad():
                for name, mk in masks.items():
                    mods[name].weight.mul_(mk.to(mods[name].weight.dtype))
        run_p += pl.item()
        run_v += vl.item()
        if step % 1000 == 0:
            print(f"step {step:>7,} | policy {run_p / 1000:.4f} value {run_v / 1000:.5f} | lr {lr:.2e} | "
                  f"{1000 * batch / (time.time() - t0):,.0f} positions/s", flush=True)
            run_p = run_v = 0.0
            t0 = time.time()
        if step % eval_every == 0 or step == steps:
            report(f"step {step:,}")
            t0 = time.time()

    if masks:
        left = sum((mods[n].weight != 0).sum().item() for n in masks)
        print(f"check: {total - left:,} zero weights in the pruned layers after fine-tuning", flush=True)
    sd = {k: v.contiguous() for k, v in model.state_dict().items()}
    blob = {k: v for k, v in ck.items() if k not in ("model", "opt", "scaler", "swa")}
    blob.update(model=sd, step=steps, obd=dict(score=score, frac=frac if score != "none" else 0.0,
                lr=lr_max, steps=steps, batch=batch, data=data, base=ckpt_path))
    torch.save(blob, f"{out}_final.pt")
    print(f"saved {out}_final.pt", flush=True)


if __name__ == "__main__":
    main()
