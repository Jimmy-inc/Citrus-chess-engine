"""
value_probe.py - is the value head too small to read what the trunk knows?

Freezes a trained net's trunk and trains several fresh value heads on top of
it, side by side: the same batches, the same trunk features, only the head
differs. If a wider head reaches clearly lower value error than one shaped
like the current head, the head is a bottleneck and the full net would gain
from a wider one. If they finish level, the limit is elsewhere (the trunk,
the labels, the scalar output) and widening the head would not help.

The heads:

  orig   the checkpoint's own value head, trained on further - a reference
         for what the current shape reaches with full training behind it
  w8     a fresh head shaped exactly like the current one: a 1x1 conv down
         to 8 channels, 8 x 64 -> 256 -> 1. The fair comparison for the
         wider ones, since it starts from scratch just as they do
  w32    the same with 32 channels, as Lc0 uses
  w64    64 channels

If fresh w8 does not get close to orig by the end, the run was too short to
say anything; run longer.

Every head is scored on the same held-out positions, and the difference
between two heads is reported with its standard error from the paired
per-position errors, so "w32 beats w8 by 0.004 +/- 0.0003" can be read
directly.

Usage:
    python value_probe.py --ckpt checkpoints/mix_best.pt \\
        --data data/evals_d22.bin --hard data/weak_v3_old.bin

Options:
    --ckpt      net whose trunk is frozen                 (required)
    --data      eval records to train the heads on        (required)
    --hard      a second validation set, e.g. self-play weakness positions
                the net never trained on                    (default none)
    --widths    fresh heads to train, channels after the 1x1 conv
                                                         (default 8,32,64)
    --hidden    width of the hidden layer in every fresh head (default 256)
    --steps     training steps                              (default 30000)
    --batch     positions per step                            (default 512)
    --lr        peak learning rate, cosine down to lr/100    (default 1e-3)
    --val       validation positions per set              (default 200000)
    --eval-every  steps between validation checks             (default 3000)
    --seed      sampling and initialisation seed                (default 0)

Validation on --data is its last --val records, which train_v2.py also held
out, and training never samples from them. --hard is scored on its last
--val records and never trained on.
"""

import copy
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_v2 import (ChessNetV2, head_sizes, EVAL_RECORD, amp_dtype, arg,
                      device_supports_amp, pick_device, to_device)


class ValueHead(nn.Module):
    """The current head's shape, with the squeeze width as a parameter."""

    def __init__(self, channels, width, hidden):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, width, 1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
        )
        self.fc = nn.Sequential(
            nn.Linear(width * 64, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Tanh(),
        )

    def forward(self, features):
        return self.fc(self.conv(features).flatten(1)).squeeze(1)


class OriginalHead(nn.Module):
    """The checkpoint's own value head, copied so the trunk stays untouched."""

    def __init__(self, model):
        super().__init__()
        self.conv = copy.deepcopy(model.value_conv)
        self.fc = copy.deepcopy(model.value_fc)

    def forward(self, features):
        return self.fc(self.conv(features).flatten(1)).squeeze(1)


@torch.no_grad()
def errors(trunk, heads, val, device, batch, use_amp, dtype):
    """Per-position absolute value error of every head on one set."""
    for head in heads.values():
        head.eval()
    out = {name: [] for name in heads}
    for i in range(0, len(val), batch):
        x, _, value, _ = to_device(val[i:i + batch], device, 400.0)
        with torch.autocast("cuda", dtype=dtype, enabled=use_amp):
            features = trunk(x)
            for name, head in heads.items():
                out[name].append((head(features).float() - value).abs().cpu())
    for head in heads.values():
        head.train()
    return {name: torch.cat(e).numpy().astype(np.float64)
            for name, e in out.items()}


def report(label, errs, reference="w8"):
    names = list(errs)
    print(f"  {label}: " + "  ".join(f"{n} {errs[n].mean():.4f}"
                                     for n in names))
    if reference in errs:
        for n in names:
            if n == reference:
                continue
            diff = errs[reference] - errs[n]        # positive: n is better
            se = diff.std() / np.sqrt(len(diff))
            print(f"      {n} vs {reference}: {diff.mean():+.4f} "
                  f"(+/- {se:.4f}){'   better' if diff.mean() > 2 * se else ''}")


def main():
    ckpt_path = arg("--ckpt")
    data_path = arg("--data")
    if not ckpt_path or not data_path:
        print(__doc__)
        sys.exit(1)
    hard_path = arg("--hard")
    widths = [int(w) for w in arg("--widths", "8,32,64").split(",") if w]
    hidden = arg("--hidden", 256, int)
    steps = arg("--steps", 30_000, int)
    batch = arg("--batch", 512, int)
    lr = arg("--lr", 1e-3, float)
    n_val = arg("--val", 200_000, int)
    eval_every = arg("--eval-every", 3_000, int)
    seed = arg("--seed", 0, int)

    device = pick_device()
    use_amp = device_supports_amp()
    dtype = amp_dtype()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    ckpt = torch.load(ckpt_path, map_location=device)
    if ckpt.get("encoding") != "v2":
        sys.exit(f"{ckpt_path} is not a v2 checkpoint")
    model = ChessNetV2(ckpt.get("blocks", 12), ckpt.get("channels", 256),
                       **head_sizes(ckpt["model"]))
    model.load_state_dict(ckpt["model"])
    model.to(device)

    # The frozen trunk, in eval mode so BatchNorm uses its running
    # statistics and never updates them.
    trunk = nn.Sequential(model.stem, model.blocks).eval()
    for p in trunk.parameters():
        p.requires_grad_(False)

    heads = {"orig": OriginalHead(model)}
    for w in widths:
        heads[f"w{w}"] = ValueHead(model.channels, w, hidden)
    heads = {name: head.to(device).train() for name, head in heads.items()}
    opt = torch.optim.AdamW(
        [p for head in heads.values() for p in head.parameters()],
        lr=lr, weight_decay=1e-4)

    data = np.memmap(data_path, dtype=EVAL_RECORD, mode="r")
    n_val = min(n_val, len(data) // 100)
    train_data, val_sets = data[:-n_val], {"data": np.array(data[-n_val:])}
    if hard_path:
        hard = np.memmap(hard_path, dtype=EVAL_RECORD, mode="r")
        val_sets["hard"] = np.array(hard[-min(n_val, len(hard)):])

    print(f"device: {device}   mixed precision: "
          + (str(dtype).split('.')[-1] if use_amp else "off"))
    print(f"trunk frozen from {ckpt_path} (step {ckpt.get('step', '?')})")
    for name, head in heads.items():
        print(f"  head {name:<5} {sum(p.numel() for p in head.parameters()):>9,}"
              " parameters")
    print(f"train on {data_path}: {len(train_data):,} records")
    for name, val in val_sets.items():
        print(f"validate on {name}: {len(val):,} records")
    print(f"{steps:,} steps of {batch}, lr {lr} cosine to {lr / 100}, "
          f"seed {seed}\n")

    def score(step):
        print(f"step {step:,}: mean absolute value error")
        for name, val in val_sets.items():
            report(name, errors(trunk, heads, val, device, batch,
                                use_amp, dtype))
        sys.stdout.flush()

    score(0)
    running = {name: 0.0 for name in heads}
    last = time.time()
    for step in range(1, steps + 1):
        for group in opt.param_groups:
            group["lr"] = lr / 100 + (lr - lr / 100) * 0.5 * (
                1 + np.cos(np.pi * (step - 1) / steps))
        idx = np.sort(rng.integers(0, len(train_data), batch))
        x, _, value, _ = to_device(train_data[idx], device, 400.0)
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype,
                                             enabled=use_amp):
            features = trunk(x)
        losses = {}
        with torch.autocast("cuda", dtype=dtype, enabled=use_amp):
            for name, head in heads.items():
                losses[name] = F.mse_loss(head(features).float(), value)
        # Heads share nothing, so one summed loss gives each head exactly
        # the gradient of its own loss.
        total = sum(losses.values())
        if not torch.isfinite(total):
            print(f"  step {step}: non-finite loss, skipped")
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        total.backward()
        opt.step()
        for name, loss in losses.items():
            running[name] += loss.item()

        if step % 500 == 0:
            rate = 500 / (time.time() - last)
            print(f"step {step:>7,} | mse " + "  ".join(
                f"{n} {running[n] / 500:.5f}" for n in heads)
                + f" | {rate:4.1f} steps/s", flush=True)
            running = {name: 0.0 for name in heads}
            last = time.time()
        if step % eval_every == 0 or step == steps:
            score(step)


if __name__ == "__main__":
    main()
