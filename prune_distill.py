"""
prune_distill.py - cut a trained net down to a smaller shape, then heal it
by distillation from the original.

The idea is NVIDIA's Minitron recipe applied to Citrus: structurally prune
a big trained net (fewer residual blocks, fewer channels), then retrain the
small one to imitate the big one. The question it answers is whether a net
around 100x cheaper than mix_best keeps enough of its judgement to win
through extra search - the middle point between Citrus and an NNUE.

The student is an ordinary ChessNetV2(blocks, channels), so search_v2.py,
versus.py and match_v2.py play it with no changes.

Pruning (--init prune):

  blocks    A residual block computes relu(x + f(x)); dropping one leaves x
            unchanged, so removing a block is always well defined. Each
            block is scored by how much it changes its input on average,
            |f(x)| relative to |x|, and the --blocks largest are kept in
            their original order.
  channels  The 256 channels of the residual stream are one set all the
            way through - the skip connections carry channel j from the
            stem to the heads - so one subset is chosen for all of them.
            Each channel is scored Wanda-style: its average activation
            times the size of the weights that read it, summed over every
            point in the trunk. The --channels best are kept.
  inside    Each kept block's middle channels (between its two convolutions)
            and the policy head's hidden channels are chosen the same way,
            on their own.
  BN        Afterwards every BatchNorm's statistics are recomputed on the
            calibration positions, since the old ones no longer fit.

What the cut keeps before any healing, measured on mix_best (Oct 16):
dropping blocks hurts gently (8 of 12 blocks: 54-57% top-move agreement
with the teacher), dropping channels badly (192 of 256: 32%; 64 channels
and 2 blocks: ~0%). At the small shapes this is meant for, the pruned
weights are a starting point for healing, not a working net - whether
they heal faster than random weights is exactly what --init random tests.
The channel scores were no better than a random choice of channels in
that check; the block scores were (8 blocks: 57% against 47%).

--score obd (Nov 16) scores the channels by Optimal Brain Damage instead:
each channel's saliency is 1/2 E[(dL/dm)^2] for a gate m on its activation
(obd.py, Theis et al. 2018), from one backward pass per calibration
position. Measured on l10h5_best before healing (obd.py, after BN
recalibration): 25% of the stream cut, OBD 41.4% top move against Wanda's
34.1% and random's 26.9%; 25% of every block's middle, 44.3% against 34.4%
and 38.4% (unpruned 51.8%). Block choice is unchanged.

--mid and --policy-channels set the widths inside each block and in the
policy head separately from the stream (default: the stream width, and the
teacher's policy width scaled with the stream). The value head keeps the
teacher's sizes. Nets with a narrower middle load everywhere through
train_v2.head_sizes().

--init random builds the same shape from random weights, as the control:
if pruned-from-Citrus students beat random ones trained identically, the
big net's knowledge survives the cut.

Distillation, every step:

  policy   (1 - --hard) x KL from the teacher's full policy, plus
           --hard x cross-entropy against Stockfish's best move
  value    squared error against a blend: --teacher-value x the teacher's
           value + the rest x Stockfish's eval (tanh(cp / 400))

Validation (the last --val records, which train_v2.py also held out):
value error against Stockfish and against the teacher, how often the
student's top move matches Stockfish's and the teacher's, and the same
numbers for the teacher itself as the reference.

Usage:
    python prune_distill.py --teacher checkpoints/mix_best.pt \\
        --data data/evals_d22.bin --blocks 2 --channels 64 \\
        --out checkpoints/pd_b2c64
    python prune_distill.py ... --init random --out checkpoints/pd_b2c64_rand
    python prune_distill.py --self-test --teacher checkpoints/mix_best.pt \\
        --data data/evals_d22.bin

Options:
    --teacher        trained net to prune and imitate          (required);
                     several, comma-separated, are an ensemble teacher:
                     their move probabilities and values are averaged
    --data           eval records (train_v2.py format)          (required)
    --blocks         residual blocks to keep                      (default 2)
    --channels       trunk width to keep                         (default 64)
    --mid            channels inside each block       (default --channels)
    --policy-channels  policy head hidden channels  (default: the teacher's,
                     scaled by --channels / teacher width)
    --score          wanda or obd: how channels are chosen  (default wanda)
    --init           prune or random                         (default prune)
    --init-ckpt      start the student from this checkpoint instead (its
                     shape overrides --blocks/--channels): fine-tuning
                     toward the teacher, e.g. mix_best toward an ensemble
    --keep-steps     comma-separated steps at which to save a copy
    --out            checkpoint prefix        (default checkpoints/pd_bXcY)
    --steps          training steps                          (default 100000)
    --batch          positions per step                         (default 512)
    --lr             peak learning rate, cosine to lr/20       (default 1e-3)
    --warmup         steps of linear warmup to --lr                (default 0)
    --hard           share of the policy loss on Stockfish's move (default 0.5)
    --teacher-value  share of the value target from the teacher (default 0.5)
    --calib          positions used to score blocks and channels (default 8192)
    --val            validation positions                    (default 200000)
    --eval-every     steps between validation checks            (default 5000)
    --seed           sampling and initialisation seed               (default 0)
    --self-test      prune to the teacher's own shape and check the student
                     reproduces it exactly, then exit

Runs resume from <out>_latest.pt if it exists. <out>_best.pt is the copy
with the lowest validation value error against Stockfish.
"""

import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_v2 import (ChessNetV2, head_sizes, EVAL_RECORD, amp_dtype, arg,
                      device_supports_amp, pick_device, to_device)


# ---------------------------------------------------------------- shapes


def macs(model):
    """Multiply-adds for one position through the whole net."""
    total = 0
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            total += m.weight.numel() * 64        # 8x8 board, same padding
        elif isinstance(m, nn.Linear):
            total += m.weight.numel()
    return total


class Ensemble(torch.nn.Module):
    """Several teachers as one: move probabilities and values averaged.

    The policy output is the log of the averaged probabilities, which works
    wherever logits do (softmax of it gives the averaged distribution back).
    """

    def __init__(self, members):
        super().__init__()
        self.members = torch.nn.ModuleList(members)
        self.blocks = members[0].blocks
        self.channels = members[0].channels

    def forward(self, x):
        probs = value = None
        for m in self.members:
            p, v = m(x)
            p = F.softmax(p.float(), dim=1)
            probs = p if probs is None else probs + p
            value = v.float() if value is None else value + v.float()
        n = len(self.members)
        return torch.log((probs / n).clamp_min(1e-12)), value / n


def load_teacher(path, device):
    ckpt = torch.load(path, map_location=device)
    if ckpt.get("encoding") != "v2":
        sys.exit(f"{path} is not a v2 checkpoint")
    model = ChessNetV2(ckpt.get("blocks", 12), ckpt.get("channels", 256),
                       **head_sizes(ckpt["model"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ---------------------------------------------------------------- pruning


@torch.no_grad()
def importance(teacher, calib, device, batch=512):
    """
    Scores from a forward pass over calibration positions: how much each
    block changes the stream, and the mean absolute activation of every
    stream channel (at each point in the trunk), every block's middle
    channels and the policy head's hidden channels.
    """
    n_blocks = len(teacher.blocks)
    width = teacher.channels
    mid_width = teacher.blocks[0].conv1.out_channels
    block_change = torch.zeros(n_blocks, device=device)
    stream_act = torch.zeros(n_blocks + 1, width, device=device)
    mid_act = torch.zeros(n_blocks, mid_width, device=device)
    policy_act = torch.zeros(teacher.policy[0].out_channels, device=device)
    seen = 0

    for i in range(0, len(calib), batch):
        x, _, _, _ = to_device(calib[i:i + batch], device, 400.0)
        h = teacher.stem(x)
        stream_act[0] += h.abs().mean(dim=(2, 3)).sum(0)
        for b, block in enumerate(teacher.blocks):
            mid = F.relu(block.bn1(block.conv1(h)))
            mid_act[b] += mid.abs().mean(dim=(2, 3)).sum(0)
            out = F.relu(h + block.bn2(block.conv2(mid)))
            change = ((out - h).flatten(1).norm(dim=1)
                      / h.flatten(1).norm(dim=1).clamp_min(1e-6))
            block_change[b] += change.sum()
            stream_act[b + 1] += out.abs().mean(dim=(2, 3)).sum(0)
            h = out
        hidden = teacher.policy[2](teacher.policy[1](teacher.policy[0](h)))
        policy_act += hidden.abs().mean(dim=(2, 3)).sum(0)
        seen += len(x)

    return (block_change / seen, stream_act / seen, mid_act / seen,
            policy_act / seen)


def weight_norm_in(conv):
    """For each input channel, the size of the weights that read it."""
    return conv.weight.detach().float().transpose(0, 1).flatten(1).norm(dim=1)


def obd_scores(teacher, calib, device):
    """OBD channel saliencies (stream, each block's middle, policy hidden)."""
    from obd import saliencies       # obd.py imports this file, so not at the top
    for p in teacher.parameters():
        p.requires_grad_(False)
    _, _, s_stream, s_mid, s_pol = saliencies(teacher, calib, device)
    for p in teacher.parameters():   # saliencies() switches the weights off again,
        p.requires_grad_(False)      # but say so for the teacher's sake
    return s_stream, s_mid, s_pol


def top(score, n):
    return torch.sort(torch.argsort(score, descending=True)[:n]).values


@torch.no_grad()
def choose(teacher, scores, blocks, channels, mid=None, policy=None, obd=None):
    """
    Which blocks, stream channels and inner channels to keep. obd: the
    (stream, middle, policy) saliencies from obd_scores(), used in place of
    the Wanda scores for the channels.
    """
    block_change, stream_act, mid_act, policy_act = scores
    n_blocks = len(teacher.blocks)
    mid = mid or channels
    policy = policy or channels

    if obd is not None:
        keep_blocks = sorted(torch.argsort(block_change, descending=True)
                             [:blocks].tolist())
        s_stream, s_mid, s_pol = obd
        return (keep_blocks, top(s_stream, channels),
                [top(s_mid[b], mid) for b in keep_blocks],
                top(s_pol, policy), s_stream)

    keep_blocks = sorted(torch.argsort(block_change, descending=True)
                         [:blocks].tolist())

    # A stream channel matters where it is large and where something reads
    # it with large weights: each block's first conv, then both heads.
    stream_score = torch.zeros_like(stream_act[0])
    for level in range(n_blocks + 1):
        if level < n_blocks:
            readers = weight_norm_in(teacher.blocks[level].conv1)
        else:
            readers = (weight_norm_in(teacher.policy[0])
                       + weight_norm_in(teacher.value_conv[0]))
        stream_score += stream_act[level] * readers
    keep_stream = top(stream_score, channels)

    keep_mid = [top(mid_act[b] * weight_norm_in(teacher.blocks[b].conv2), mid)
                for b in keep_blocks]
    keep_policy = top(policy_act * weight_norm_in(teacher.policy[3]), policy)

    return keep_blocks, keep_stream, keep_mid, keep_policy, stream_score


def copy_bn(dst, src, idx=None):
    for name in ("weight", "bias", "running_mean", "running_var"):
        value = getattr(src, name).detach()
        getattr(dst, name).copy_(value if idx is None else value[idx])
    dst.num_batches_tracked.copy_(src.num_batches_tracked)


@torch.no_grad()
def build_student(teacher, plan, device):
    keep_blocks, S, keep_mid, P, _ = plan
    sizes = head_sizes(teacher.state_dict())
    if sizes["wdl"] or sizes["dual"]:
        sys.exit("pruning a WDL net is not supported")
    student = ChessNetV2(len(keep_blocks), len(S), policy_channels=len(P),
                         value_channels=sizes["value_channels"],
                         value_hidden=sizes["value_hidden"],
                         mid_channels=len(keep_mid[0]) if keep_mid else None
                         ).to(device)

    student.stem[0].weight.copy_(teacher.stem[0].weight[S])
    copy_bn(student.stem[1], teacher.stem[1], S)

    for new, b, M in zip(student.blocks, keep_blocks, keep_mid):
        old = teacher.blocks[b]
        new.conv1.weight.copy_(old.conv1.weight[M][:, S])
        copy_bn(new.bn1, old.bn1, M)
        new.conv2.weight.copy_(old.conv2.weight[S][:, M])
        copy_bn(new.bn2, old.bn2, S)

    student.policy[0].weight.copy_(teacher.policy[0].weight[P][:, S])
    copy_bn(student.policy[1], teacher.policy[1], P)
    student.policy[3].weight.copy_(teacher.policy[3].weight[:, P])
    student.policy[3].bias.copy_(teacher.policy[3].bias)

    student.value_conv[0].weight.copy_(teacher.value_conv[0].weight[:, S])
    copy_bn(student.value_conv[1], teacher.value_conv[1])
    student.value_fc.load_state_dict(teacher.value_fc.state_dict())
    return student


@torch.no_grad()
def recalibrate_bn(model, calib, device, batch=512):
    """
    Recompute every BatchNorm's running statistics on calibration data.

    Removing channels changes what each convolution adds up, so the means
    and variances the teacher's BatchNorms learned no longer fit. Measured
    on mix_best before any healing: keeping 224 of 256 channels, top-move
    agreement with the teacher went from 40% to 50% with this alone.
    """
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None             # a plain average over the batches
    model.train()
    for i in range(0, len(calib), batch):
        x, _, _, _ = to_device(calib[i:i + batch], device, 400.0)
        model(x)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 0.1
    model.eval()


# ---------------------------------------------------------------- scoring


@torch.no_grad()
def assess(model, teacher, val, device, batch, use_amp, dtype):
    """Validation numbers for the student, and the teacher's for reference."""
    model.eval()
    sums = dict(sf_err=0.0, t_err=0.0, sf_top=0, t_top=0, valid=0,
                teacher_sf_err=0.0, teacher_sf_top=0)
    for i in range(0, len(val), batch):
        x, target, value, valid = to_device(val[i:i + batch], device, 400.0)
        with torch.autocast("cuda", dtype=dtype, enabled=use_amp):
            s_pol, s_val = model(x)
            t_pol, t_val = teacher(x)
        s_val, t_val = s_val.float(), t_val.float()
        s_top, t_top = s_pol.argmax(1), t_pol.argmax(1)
        sums["sf_err"] += (s_val - value).abs().sum().item()
        sums["t_err"] += (s_val - t_val).abs().sum().item()
        sums["teacher_sf_err"] += (t_val - value).abs().sum().item()
        sums["sf_top"] += ((s_top == target) & valid).sum().item()
        sums["teacher_sf_top"] += ((t_top == target) & valid).sum().item()
        sums["t_top"] += (s_top == t_top).sum().item()
        sums["valid"] += valid.sum().item()
    model.train()
    n = len(val)
    return {
        "value_err_sf": sums["sf_err"] / n,
        "value_err_teacher": sums["t_err"] / n,
        "move_match_sf": sums["sf_top"] / max(sums["valid"], 1),
        "move_match_teacher": sums["t_top"] / n,
        "teacher_value_err_sf": sums["teacher_sf_err"] / n,
        "teacher_move_match_sf": sums["teacher_sf_top"] / max(sums["valid"], 1),
    }


def report(step, m, final=False):
    print(f"{'final' if final else 'step ' + format(step, ',')}: "
          f"value error vs SF {m['value_err_sf']:.4f} "
          f"(teacher {m['teacher_value_err_sf']:.4f}), "
          f"vs teacher {m['value_err_teacher']:.4f} | "
          f"top move = SF {m['move_match_sf']:.1%} "
          f"(teacher {m['teacher_move_match_sf']:.1%}), "
          f"= teacher {m['move_match_teacher']:.1%}", flush=True)


# ---------------------------------------------------------------- self-test


def self_test(teacher, calib, val, device):
    """Pruning to the teacher's own shape must reproduce it exactly."""
    scores = importance(teacher, calib, device)
    plan = choose(teacher, scores, len(teacher.blocks), teacher.channels,
                  teacher.blocks[0].conv1.out_channels,
                  teacher.policy[0].out_channels)
    student = build_student(teacher, plan, device).eval()
    x, _, _, _ = to_device(val[:256], device, 400.0)
    with torch.no_grad():
        tp, tv = teacher(x)
        sp, sv = student(x)
    policy_gap = (tp - sp).abs().max().item()
    value_gap = (tv - sv).abs().max().item()
    ok = policy_gap < 1e-4 and value_gap < 1e-5
    print(f"full-size prune reproduces the teacher: policy max gap "
          f"{policy_gap:.2e}, value max gap {value_gap:.2e} -> "
          f"{'PASS' if ok else 'FAIL'}")

    # A real cut, to show what the scores pick.
    blocks, channels = 2, 64
    plan = choose(teacher, scores, blocks, channels, channels,
                  teacher.policy[0].out_channels * channels // teacher.channels)
    block_change = scores[0].tolist()
    print("block change scores:", " ".join(f"{c:.3f}" for c in block_change))
    print(f"a {blocks}-block, {channels}-channel cut keeps blocks "
          f"{plan[0]} and stream channels {plan[1][:12].tolist()}...")
    small = build_student(teacher, plan, device)
    recalibrate_bn(small, calib, device)
    with torch.no_grad():
        sp, sv = small(x)
    print(f"  before healing: value gap to teacher {(tv - sv).abs().mean():.3f}, "
          f"top move agrees {(sp.argmax(1) == tp.argmax(1)).float().mean():.1%}")
    return ok


# ---------------------------------------------------------------- main


def main():
    teacher_path = arg("--teacher")
    data_path = arg("--data")
    if not teacher_path or not data_path:
        print(__doc__)
        sys.exit(1)
    blocks = arg("--blocks", 2, int)
    channels = arg("--channels", 64, int)
    init_ckpt = arg("--init-ckpt")
    init = "ckpt" if init_ckpt else arg("--init", "prune")
    if init not in ("prune", "random", "ckpt"):
        sys.exit("--init is prune or random (or give --init-ckpt)")
    if init_ckpt:
        shape = torch.load(init_ckpt, map_location="cpu")
        blocks, channels = shape.get("blocks", 12), shape.get("channels", 256)
        del shape
    out = arg("--out", f"checkpoints/pd_b{blocks}c{channels}"
              + ("_rand" if init == "random" else "_ft" if init == "ckpt" else ""))
    keep_steps = {int(v) for v in (arg("--keep-steps") or "").split(",") if v}
    mid = arg("--mid", channels, int)
    policy_arg = arg("--policy-channels", None, int)
    score = arg("--score", "wanda")
    if score not in ("wanda", "obd"):
        sys.exit("--score is wanda or obd")
    warmup = arg("--warmup", 0, int)
    steps = arg("--steps", 100_000, int)
    batch = arg("--batch", 512, int)
    lr = arg("--lr", 1e-3, float)
    hard = arg("--hard", 0.5, float)
    teacher_value = arg("--teacher-value", 0.5, float)
    n_calib = arg("--calib", 8192, int)
    n_val = arg("--val", 200_000, int)
    eval_every = arg("--eval-every", 5_000, int)
    seed = arg("--seed", 0, int)

    device = pick_device()
    use_amp = device_supports_amp()
    dtype = amp_dtype()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    teacher_paths = [p for p in teacher_path.split(",") if p]
    members = [load_teacher(p, device) for p in teacher_paths]
    teacher = members[0] if len(members) == 1 else Ensemble(members).to(device).eval()
    prune_from = members[0]
    t_sizes = head_sizes(prune_from.state_dict())
    policy_channels = policy_arg or (t_sizes["policy_channels"] * channels
                                     // prune_from.channels)
    data = np.memmap(data_path, dtype=EVAL_RECORD, mode="r")
    n_val = min(n_val, len(data) // 100)
    train_data, val = data[:-n_val], np.array(data[-n_val:])
    calib = np.array(train_data[np.sort(rng.choice(
        len(train_data), min(n_calib, len(train_data)), replace=False))])

    if "--self-test" in sys.argv:
        sys.exit(0 if self_test(prune_from, calib, val[:2048], device) else 1)

    if (blocks > len(teacher.blocks) or channels > teacher.channels
            or mid > prune_from.blocks[0].conv1.out_channels
            or policy_channels > t_sizes["policy_channels"]):
        sys.exit("the student cannot be bigger than the teacher")

    latest, best = out + "_latest.pt", out + "_best.pt"
    os.makedirs(os.path.dirname(latest) or ".", exist_ok=True)
    print(f"device: {device}   mixed precision: "
          + (str(dtype).split('.')[-1] if use_amp else "off"))
    print(f"teacher {' + '.join(teacher_paths)}"
          + (f" (ensemble of {len(members)}, probabilities and values averaged)"
             if len(members) > 1 else "") + f": {len(teacher.blocks)} blocks x "
          f"{teacher.channels}, {macs(prune_from) / 1e6:,.0f}M "
          f"multiply-adds a position")
    print(f"student {blocks} blocks x {channels}, middle {mid}, policy "
          f"{policy_channels}, init {init}"
          + (f", channels by {score}" if init == "prune" else ""))

    step, best_err, ckpt = 0, float("inf"), {}
    if os.path.exists(latest):
        ckpt = torch.load(latest, map_location=device)
        student = ChessNetV2(ckpt["blocks"], ckpt["channels"],
                             **head_sizes(ckpt["model"])).to(device)
        student.load_state_dict(ckpt["model"])
        step, best_err = ckpt["step"], ckpt.get("best_error", best_err)
        print(f"resumed from {latest} at step {step:,}")
    elif init == "ckpt":
        start = torch.load(init_ckpt, map_location=device)
        student = ChessNetV2(blocks, channels, **head_sizes(start["model"])).to(device)
        student.load_state_dict(start["model"])
        print(f"student starts from the weights of {init_ckpt}")
    elif init == "prune":
        scores = importance(prune_from, calib, device)
        obd = None
        if score == "obd":
            print(f"OBD saliencies on {len(calib):,} positions...", flush=True)
            obd = obd_scores(prune_from, calib, device)
        plan = choose(prune_from, scores, blocks, channels, mid,
                      policy_channels, obd)
        student = build_student(prune_from, plan, device)
        recalibrate_bn(student, calib, device)
        print(f"kept blocks {plan[0]} of {len(prune_from.blocks)} "
              f"(change scores " + " ".join(f"{c:.2f}" for c in
                                            scores[0].tolist()) + ")")
        kept = plan[4][plan[1]].sum() / plan[4].sum()
        print(f"kept {channels} stream channels holding {kept:.0%} of the "
              f"importance score")
    else:
        student = ChessNetV2(blocks, channels, policy_channels=policy_channels,
                             value_channels=t_sizes["value_channels"],
                             value_hidden=t_sizes["value_hidden"],
                             mid_channels=mid).to(device)
    student.train()
    print(f"student: {macs(student) / 1e6:,.0f}M multiply-adds a position, "
          f"{macs(student) / macs(prune_from):.2f} of the teacher's")

    params = sum(p.numel() for p in student.parameters())
    print(f"student parameters: {params / 1e6:.2f}M")
    print(f"{steps:,} steps of {batch}, lr {lr} cosine to {lr / 20}"
          + (f" after {warmup:,} warmup steps" if warmup else "") + ", policy "
          f"{1 - hard:.0%} teacher / {hard:.0%} Stockfish move, value "
          f"{teacher_value:.0%} teacher / {1 - teacher_value:.0%} Stockfish\n",
          flush=True)

    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    if "opt" in ckpt:
        opt.load_state_dict(ckpt["opt"])

    def save(path, with_opt):
        blob = {"model": student.state_dict(), "step": step,
                "blocks": blocks, "channels": channels, "encoding": "v2",
                "scale": 400.0, "best_error": best_err,
                "teacher": teacher_path, "init": init_ckpt or init}
        if with_opt:
            blob["opt"] = opt.state_dict()
        torch.save(blob, path)

    if step == 0:
        report(0, assess(student, teacher, val, device, batch, use_amp, dtype))

    running_p = running_v = 0.0
    last = time.time()
    while step < steps:
        for group in opt.param_groups:
            group["lr"] = (lr / 20 + (lr - lr / 20) * 0.5 * (
                1 + math.cos(math.pi * step / steps))) * min(1.0, (step + 1) / max(warmup, 1))
        idx = np.sort(rng.integers(0, len(train_data), batch))
        x, target, sf_value, valid = to_device(train_data[idx], device, 400.0)

        with torch.no_grad(), torch.autocast("cuda", dtype=dtype,
                                             enabled=use_amp):
            t_pol, t_val = teacher(x)
        t_logp = F.log_softmax(t_pol.float(), dim=1)
        value_target = (teacher_value * t_val.float()
                        + (1 - teacher_value) * sf_value)

        with torch.autocast("cuda", dtype=dtype, enabled=use_amp):
            s_pol, s_val = student(x)
        s_logp = F.log_softmax(s_pol.float(), dim=1)
        soft = F.kl_div(s_logp, t_logp, log_target=True,
                        reduction="batchmean")
        hard_loss = (F.nll_loss(s_logp[valid], target[valid])
                     if bool(valid.any()) else s_logp.sum() * 0)
        policy_loss = (1 - hard) * soft + hard * hard_loss
        value_loss = F.mse_loss(s_val.float(), value_target)
        loss = policy_loss + value_loss

        if not torch.isfinite(loss):
            print(f"  step {step}: non-finite loss, skipped")
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        step += 1
        running_p += policy_loss.item()
        running_v += value_loss.item()

        if step % 500 == 0:
            rate = 500 / (time.time() - last)
            print(f"step {step:>8,} | policy {running_p / 500:6.3f} | value "
                  f"{running_v / 500:7.5f} | {rate:5.1f} steps/s", flush=True)
            running_p = running_v = 0.0
            last = time.time()

        if step % eval_every == 0 or step == steps:
            m = assess(student, teacher, val, device, batch, use_amp, dtype)
            report(step, m)
            if m["value_err_sf"] < best_err:
                best_err = m["value_err_sf"]
                save(best, with_opt=False)
            save(latest, with_opt=True)
        if step in keep_steps:
            save(f"{out}_step{step}.pt", with_opt=False)

    report(step, assess(student, teacher, val, device, batch, use_amp, dtype),
           final=True)


if __name__ == "__main__":
    main()
