"""
train_search.py - train a v2 net on mix_best's search, while the search is
still producing the data.

`v2cpp label` processes (one or more per GPU) search positions from
data/evals_d22.bin and append one SearchLabel per position to their own
.slab file: the root's visits over its top moves and the root value. This
script trains on every label written so far, rescanning the files as they
grow, so labelling and training overlap - AlphaZero's actor/learner split
with a fixed teacher.

Targets, per position:
    policy  the search's visit shares (soft cross-entropy). Its floor is the
            targets' own entropy, so the log also prints KL = loss - entropy,
            the part that can still shrink
    value   the search's root value, for the side to move

The Stockfish labels of the same record come along for free (a label only
points at its record), so --sf-value W / --sf-policy W blend them in.

Data-starvation guard: early on there are few labels, and training at full
speed would memorise them. Training starts once --min-records labels exist,
and pauses whenever it has drawn more than --max-reuse samples per label
written; it resumes as the labellers catch up. Labels whose record number
is a multiple of VAL_EVERY are never trained on, and form the validation set.

Usage:
    python train_search.py --labels 'data/searchlab/*.slab' --out checkpoints/srch24 \\
        --blocks 24 --channels 256 --lr 5e-4 --warmup 2000

Options (defaults in brackets):
    --labels        glob of .slab files                                (required)
    --evals         the eval-record file the labels point into  [data/evals_d22.bin]
    --out           checkpoint prefix                          [checkpoints/srch]
    --blocks / --channels    a fresh net's shape                     [24 / 256]
    --init          start from this checkpoint's weights instead (a fine-tune)
    --batch         positions per step                                   [512]
    --lr, --warmup, --steps, --lr-schedule, --decay-from, --lr-min
                    as train_v2.py. The rate is set from the command line
                    every step, so a run can be resumed with a new schedule
                    (e.g. start constant, add a cosine decay once labelling ends)
    --min-records   labels needed before training starts           [2,000,000]
    --max-reuse     at most this many samples drawn per label written      [8]
    --sf-value W    value target = (1 - W) search + W Stockfish          [0.0]
    --sf-policy W   policy target = (1 - W) visits + W Stockfish's move  [0.0]
    --keep-every N  also save <out>_step<N>.pt every N steps           [25000]
    --extra FILE    eval records (extract_evals.py / label_all.py format, e.g.
                    Stockfish-labelled mistakes): each batch draws
                    --extra-frac of its positions from it, trained on
                    Stockfish's move (one-hot) and eval; the rest comes from
                    the search labels. Its last 1% (at most 200k) is held out
                    and reported as an extra validation line
    --extra-frac F  share of each batch from --extra                    [0.25]

Several GPUs: as train_v2.py - one process per GPU with RANK, LOCAL_RANK
and WORLD_SIZE set (ddp_train.sh with SCRIPT=train_search.py does it under
Slurm). --batch is per GPU, so a step trains on WORLD_SIZE x --batch
positions; only rank 0 prints, validates and saves, and every process
pauses together when the labels run short.
"""

import glob
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from encoding_v2 import POLICY_SIZE
from train_v2 import (EVAL_RECORD, ChessNetV2, head_sizes, amp_dtype, arg, assess,
                      expand, pick_device)

# Must match SearchLabel in v2cpp/main.cpp.
LABEL = np.dtype([
    ("idx", "<u4"), ("value", "<i2"), ("n", "u1"), ("flags", "u1"),
    ("move", "<u2", (24,)), ("visits", "<u2", (24,)),
])
assert LABEL.itemsize == 104
VAL_EVERY = 500              # record numbers divisible by this are validation
VAL_MAX = 20_000             # validation labels kept
RESCAN_EVERY = 500           # steps between looks for new labels
LOG_EVERY, EVAL_EVERY, SAVE_EVERY = 100, 2_000, 2_000


class Labels:
    """Every whole label written so far, across all files."""

    def __init__(self, pattern):
        self.pattern = pattern
        self.files, self.counts = [], []
        self.val = np.zeros(0, dtype=LABEL)

    def rescan(self):
        files, counts = [], []
        for path in sorted(glob.glob(self.pattern)):
            n = os.path.getsize(path) // LABEL.itemsize
            if n:
                files.append(np.memmap(path, dtype=LABEL, mode="r", shape=(n,)))
                counts.append(n)
        self.files, self.counts = files, counts
        self.cum = np.cumsum([0] + counts)
        if len(self.val) < VAL_MAX:
            got = [f[f["idx"] % VAL_EVERY == 0] for f in files]
            got = [g[g["n"] > 0] for g in got if len(g)]
            if got:
                self.val = np.concatenate(got)[:VAL_MAX]
        return self.total

    @property
    def total(self):
        return int(self.cum[-1]) if self.files else 0

    def sample(self, rng, n):
        """n labels drawn uniformly from everything written, minus validation."""
        picks = np.sort(rng.integers(0, self.total, n))
        which = np.searchsorted(self.cum, picks, side="right") - 1
        parts = [self.files[f][picks[which == f] - self.cum[f]]
                 for f in np.unique(which)]
        recs = np.concatenate(parts)
        return recs[(recs["idx"] % VAL_EVERY != 0) & (recs["n"] > 0)]


def batch_tensors(labels, evals, device, sf_value, sf_policy, scale=400.0):
    """Planes and targets for a batch of labels."""
    labels = labels[np.argsort(labels["idx"], kind="stable")]
    recs = evals[labels["idx"].astype(np.int64)]
    x, sf_move, sf_val, valid = expand(np.array(recs), scale)
    moves = torch.from_numpy(labels["move"].astype(np.int64)).to(device)
    visits = torch.from_numpy(labels["visits"].astype(np.float32)).to(device)
    keep = torch.arange(24, device=device)[None, :] < torch.from_numpy(
        labels["n"].astype(np.int64)).to(device)[:, None]
    visits = visits * keep
    target = torch.zeros(len(labels), POLICY_SIZE, device=device)
    target.scatter_add_(1, moves, visits)
    target /= target.sum(1, keepdim=True).clamp_min(1e-9)
    if sf_policy:
        sf = F.one_hot(torch.from_numpy(sf_move).to(device), POLICY_SIZE).float()
        ok = torch.from_numpy(valid).to(device)[:, None]
        target = torch.where(ok, (1 - sf_policy) * target + sf_policy * sf, target)
    value = torch.from_numpy(labels["value"].astype(np.float32) / 32767.0).to(device)
    if sf_value:
        value = (1 - sf_value) * value + sf_value * torch.from_numpy(sf_val).to(device)
    return torch.from_numpy(x).to(device), target, value


def soft_loss(logits, target):
    """Cross-entropy against a distribution, and the distribution's entropy."""
    loss = -(target * F.log_softmax(logits.float(), 1)).sum(1).mean()
    entropy = -(target * target.clamp_min(1e-12).log()).sum(1).mean()
    return loss, entropy


@torch.no_grad()
def assess_search(model, val, evals, device, sf_value, sf_policy, batch=512):
    """Against held-out search labels: KL, top-move agreement, value error."""
    model.eval()
    kl = top = err = seen = 0.0
    for i in range(0, len(val), batch):
        x, target, value = batch_tensors(val[i:i + batch], evals, device, 0.0, 0.0)
        with torch.autocast("cuda", dtype=torch.float16,
                            enabled=torch.cuda.is_available()):
            logits, predicted = model(x)
        loss, entropy = soft_loss(logits, target)
        n = len(x)
        kl += (loss - entropy).item() * n
        top += (logits.argmax(1) == target.argmax(1)).sum().item()
        err += (predicted.float() - value).abs().sum().item()
        seen += n
    model.train()
    return kl / seen, top / seen, err / seen


def main():
    pattern = arg("--labels")
    if not pattern:
        print(__doc__)
        sys.exit(1)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world > 1
    if distributed:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        if rank != 0:
            sys.stdout = open(os.devnull, "w")   # rank 0 does the talking
    evals_path = arg("--evals", "data/evals_d22.bin")
    out_prefix = arg("--out", "checkpoints/srch")
    blocks = arg("--blocks", 24, int)
    channels = arg("--channels", 256, int)
    init_path = arg("--init")
    batch = arg("--batch", 512, int)
    lr = arg("--lr", 5e-4, float)
    warmup = arg("--warmup", 2000, int)
    max_steps = arg("--steps", 0, int)
    schedule = arg("--lr-schedule", "constant")
    decay_from = arg("--decay-from", 0, int)
    lr_min = arg("--lr-min", lr / 10, float)
    min_records = arg("--min-records", 2_000_000, int)
    max_reuse = arg("--max-reuse", 8.0, float)
    sf_value = arg("--sf-value", 0.0, float)
    sf_policy = arg("--sf-policy", 0.0, float)
    keep_every = arg("--keep-every", 25_000, int)
    extra_path = arg("--extra")
    extra_frac = arg("--extra-frac", 0.25, float)
    n_extra = round(batch * extra_frac) if extra_path else 0
    clip = 1.0
    if schedule != "constant" and not (max_steps and 0 <= decay_from < max_steps):
        sys.exit("a decaying --lr-schedule needs --steps above --decay-from")

    def lr_at(step):
        ramp = min(1.0, (step + 1) / warmup) if warmup else 1.0
        if schedule == "constant" or step < decay_from:
            return lr * ramp
        t = min(1.0, (step - decay_from) / (max_steps - decay_from))
        if schedule == "linear":
            return (lr - (lr - lr_min) * t) * ramp
        return (lr_min + (lr - lr_min) * 0.5 * (1 + math.cos(math.pi * t))) * ramp

    device = pick_device()
    if distributed and device.type == "cuda":
        index = local_rank if torch.cuda.device_count() > local_rank else 0
        torch.cuda.set_device(index)
        device = torch.device("cuda", index)
    elif distributed:
        device = torch.device("cpu")     # gloo, for testing off the cluster
    print("device:", device)
    if distributed:
        print(f"distributed: {world} processes ({dist.get_backend()}), "
              f"{batch} positions each, {batch * world} a step")
    if device.type == "cuda":
        print("gpu:", torch.cuda.get_device_name(device))
        torch.backends.cudnn.benchmark = True
    use_amp = device.type == "cuda"
    dtype = amp_dtype()

    evals = np.memmap(evals_path, dtype=EVAL_RECORD, mode="r")
    n_val = min(200_000, len(evals) // 100)
    eval_val = evals[-n_val:]                # train_v2's validation tail, for
                                             # numbers comparable with its runs
    labels = Labels(pattern)
    if extra_path:
        extra = np.memmap(extra_path, dtype=EVAL_RECORD, mode="r")
        n_extra_val = min(200_000, len(extra) // 100)
        extra_train, extra_val = extra[:-n_extra_val], extra[-n_extra_val:]
    latest_path = out_prefix + "_latest.pt"
    os.makedirs(os.path.dirname(latest_path) or ".", exist_ok=True)

    ckpt = {}
    if os.path.exists(latest_path):
        ckpt = torch.load(latest_path, map_location=device)
        blocks, channels = ckpt["blocks"], ckpt["channels"]
        step, drawn = ckpt["step"], ckpt.get("drawn", 0)
        print(f"resumed from {latest_path} at step {step:,}")
    elif init_path:
        start = torch.load(init_path, map_location=device)
        blocks, channels = start["blocks"], start["channels"]
        step, drawn = 0, 0
    else:
        step, drawn = 0, 0
    saved = ckpt["model"] if ckpt else start["model"] if init_path else None
    model = ChessNetV2(blocks, channels,
                       **(head_sizes(saved) if saved else {})).to(device)
    if ckpt:
        model.load_state_dict(ckpt["model"])
    elif init_path:
        model.load_state_dict(start["model"])
        print(f"starting from the weights of {init_path}")
    else:
        print("starting from random weights")
    net = model
    if distributed:
        net = DistributedDataParallel(
            model, device_ids=[device.index] if device.type == "cuda" else None)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    if "opt" in ckpt:
        opt.load_state_dict(ckpt["opt"])

    print(f"model: {blocks} blocks x {channels} channels, "
          f"{sum(p.numel() for p in model.parameters())/1e6:.1f}M parameters")
    print(f"labels: {pattern} -> records in {evals_path}")
    print(f"lr {lr}, warmup {warmup}, schedule {schedule}"
          + (f" from step {decay_from:,} to {lr_min} at {max_steps:,}"
             if schedule != "constant" else "")
          + f", batch {batch}")
    print(f"targets: policy = visits" + (f" + {sf_policy} Stockfish move" if sf_policy else "")
          + f", value = search" + (f" + {sf_value} Stockfish" if sf_value else ""))
    if extra_path:
        print(f"extra: {extra_path}, {len(extra_train):,} train / {len(extra_val):,} held out, "
              f"{n_extra} of each {batch} (Stockfish move + eval targets)")
    print(f"starts at {min_records:,} labels; at most {max_reuse} samples drawn "
          f"per label written\n")

    def save(path, with_opt):
        blob = {"model": model.state_dict(), "step": step, "drawn": drawn,
                "blocks": blocks, "channels": channels, "encoding": "v2",
                "scale": 400.0, "trained_on": "search labels " + pattern}
        if with_opt:
            blob["opt"] = opt.state_dict()
        torch.save(blob, path)

    rng = np.random.default_rng()
    run_p = run_kl = run_v = 0.0
    logged = 0
    last_log = time.time()
    waiting_since = None

    try:
        while not max_steps or step < max_steps:
            if step % RESCAN_EVERY == 0 or labels.total == 0:
                labels.rescan()
            total = labels.total
            short = total < min_records or drawn > max_reuse * total
            if distributed:
                # Every process must pause or train together, or the others
                # would wait forever at the next gradient average.
                flag = torch.tensor(int(short), device=device)
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                short = bool(flag)
            if short:
                if waiting_since is None:
                    waiting_since = time.time()
                    why = (f"{total:,} labels, waiting for {min_records:,}"
                           if total < min_records else
                           f"drawn {drawn:,} = {drawn / total:.1f} per label; "
                           f"waiting for labellers")
                    print(f"    [{time.strftime('%H:%M')}] paused: {why}")
                time.sleep(60)
                labels.rescan()
                continue
            if waiting_since is not None:
                print(f"    [{time.strftime('%H:%M')}] resumed after "
                      f"{(time.time() - waiting_since) / 60:.0f} min, {total:,} labels")
                waiting_since = None
                last_log = time.time()

            recs = labels.sample(rng, batch - n_extra)
            x, target, value = batch_tensors(recs, evals, device, sf_value, sf_policy)
            n_label = len(x)
            if n_extra:
                er = np.array(extra_train[np.sort(rng.integers(0, len(extra_train), n_extra))])
                ex, sf_move, sf_val, ok = expand(er, 400.0)
                et = F.one_hot(torch.from_numpy(sf_move).to(device), POLICY_SIZE).float()
                et = et * torch.from_numpy(ok).to(device)[:, None]
                x = torch.cat([x, torch.from_numpy(ex).to(device)])
                target = torch.cat([target, et])
                value = torch.cat([value, torch.from_numpy(sf_val).to(device)])
            with torch.autocast("cuda", dtype=dtype, enabled=use_amp):
                logits, predicted = net(x)
            policy_loss, entropy = soft_loss(logits, target)
            value_loss = F.mse_loss(predicted.float(), value)
            loss = policy_loss + value_loss
            finite = torch.isfinite(loss)
            if distributed:
                finite = finite.to(torch.int32)
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not bool(finite):
                print("    skipped a non-finite batch")
                continue
            for group in opt.param_groups:
                group["lr"] = lr_at(step)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            step += 1
            drawn += n_label * world
            run_p += policy_loss.item()
            run_kl += (policy_loss - entropy).item()
            run_v += value_loss.item()
            logged += 1

            if step % LOG_EVERY == 0:
                rate = logged / (time.time() - last_log)
                print(f"step {step:>8,} | policy {run_p/logged:6.3f} (KL {run_kl/logged:5.3f}) "
                      f"| value {run_v/logged:7.5f} | {rate:4.1f} steps/s "
                      f"| {total:,} labels, {drawn / total:4.1f} draws each "
                      f"| lr {lr_at(step):.2e}")
                run_p = run_kl = run_v = 0.0
                logged = 0
                last_log = time.time()

            if rank != 0:
                continue      # validation and checkpoints are rank 0's job
            if step % EVAL_EVERY == 0:
                if len(labels.val):
                    kl, top, err = assess_search(model, labels.val, evals, device,
                                                 sf_value, sf_policy)
                    print(f"    validation vs search ({len(labels.val):,}): KL {kl:.3f}  "
                          f"top move {top*100:.1f}%  value error {err:.4f}")
                match, error = assess(model, eval_val, device, 400.0, batch)
                print(f"    validation vs Stockfish: policy {match*100:.1f}%  "
                      f"value error {error:.4f}")
                if extra_path:
                    match, error = assess(model, extra_val, device, 400.0, batch)
                    print(f"    extra validation (held-out {extra_path}): policy "
                          f"{match*100:.1f}%  value error {error:.4f}")
                last_log = time.time()
            if step % SAVE_EVERY == 0:
                save(latest_path, with_opt=True)
            if keep_every and step % keep_every == 0:
                save(f"{out_prefix}_step{step}.pt", with_opt=False)
                print(f"    kept a copy: {out_prefix}_step{step}.pt")
    except KeyboardInterrupt:
        print("\nstopping...")
    if rank == 0:
        save(latest_path, with_opt=True)
        print(f"saved at step {step:,}")
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
