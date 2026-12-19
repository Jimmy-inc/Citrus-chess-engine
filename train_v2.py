"""
train_v2.py - train the version two network on Stockfish evaluation records.

What is different from train_evals.py:

  * the board is canonicalized to the mover's point of view, so the net sees
    one problem instead of two mirrored ones;
  * the policy head is convolutional - 73 move-type planes over 8x8 - rather
    than a dense layer over all 4096 from/to pairs.

The second change is where the parameters move. In the old 6x128 net, 8.4M
of 10.3M parameters sat in the policy output layer and 1.8M in the trunk
that did the actual thinking. Here a 12x256 trunk holds about 14M and the
policy head about 0.6M, so nearly all the capacity is somewhere useful.

Usage:
    python train_v2.py --data data/evals_d22.bin
    python train_v2.py --data data/evals_d22.bin --blocks 12 --channels 256
    python train_v2.py --data data/evals_d22.bin --steps 0 --sleep 0.05

    # fine-tune an existing net, keeping copies along the way
    python train_v2.py --data data/mix.bin --init checkpoints/mix_best.pt \
        --out checkpoints/v3a --lr 1e-4 --steps 98000 \
        --keep-steps 12000,25000,37000 --keep-epochs

    # the same, with the learning rate decaying over the last 30k steps
    python train_v2.py --data data/mix.bin --init checkpoints/mix_best.pt \
        --out checkpoints/v3b --lr 1e-4 --steps 98000 \
        --lr-schedule cosine --decay-from 68000 --lr-min 1e-5

Options:
    --data          eval records from extract_evals.py        (required)
    --blocks        residual blocks                           (default 12)
    --channels      trunk width                              (default 256)
    --out           checkpoint prefix              (default checkpoints/v2)
    --lr            learning rate                          (default 1e-3)
    --value-weight  value loss weight against policy         (default 1.0)
    --scale         centipawns per unit of tanh input        (default 400)
    --batch         positions per step                       (default 512)
    --steps         stop after this many steps, 0 = never  (default 200000)
    --sleep         idle seconds per step, to run cooler       (default 0)
    --fp32          disable mixed precision (CUDA only)
    --clip          gradient norm clip, 0 disables            (default 1.0)
    --init          start from this checkpoint's weights instead of random
                    ones (fine-tuning): step 0, fresh optimizer. Ignored
                    once <out>_latest.pt exists - that run resumes instead
    --grow N        with --init: deepen the checkpoint's net to N blocks. Old
                    blocks are spread evenly through the new stack, and new
                    ones start as identities (last BatchNorm scale and shift
                    zero), so at step 0 it plays exactly like the --init net
    --keep-steps    comma-separated steps at which to also save a permanent
                    copy, <out>_step<N>.pt                      (default none)
    --keep-epochs   also save <out>_ep<K>.pt at every whole epoch
    --lr-schedule   constant, cosine or linear                (default constant)
    --decay-from    step at which a schedule starts lowering the rate; it
                    reaches --lr-min at --steps                    (default 0)
    --lr-min        where a schedule ends                  (default lr / 10)
    --warmup        raise the rate linearly from 0 over this many steps
                                                                  (default 0)
    --shrink-perturb LAMBDA,NOISE
                    with --init: start from LAMBDA x the checkpoint's weights
                    plus NOISE x a freshly initialised net's (Ash & Adams
                    2020, "On Warm-Starting Neural Network Training"; they
                    used 0.6,0.01). Every parameter, BatchNorm included
    --extra         a second record file, e.g. weakness positions: each batch
                    draws --extra-frac of its positions from it and the rest
                    from --data. Its last 1% (at most 200k) is held out and
                    reported as a second validation line
    --extra-frac    share of each batch from --extra           (default 0.25)
    --data          may also be a glob (quote it) or comma-separated list of
                    record files, read together without merging them
    --val FILE      validate on this record file (e.g. data/evals_d22_valtail.bin,
                    the yardstick every earlier net was measured on); best
                    checkpoint by it. The held-out tail of --data is still
                    reported as a second line
    --ddp-bf16      multi-GPU: send gradients between GPUs in bfloat16,
                    halving the traffic (for runs spanning nodes)
    --policy-channels  width of the policy head's 3x3 convolution, for a
                    net started from random weights      (default --channels)
    --value-channels   channels of the value head's 1x1 convolution  (default 8)
    --value-hidden     the value head's hidden layer             (default 256)
                    The defaults are every net before Oct 28. 768 / 16 / 256
                    on a 256-wide net give 3x the policy head's parameters
                    and 2x the value head's
    --wdl R         a win/draw/loss value head (three outputs) instead of one
                    tanh number, for a net started from random weights. Its
                    target blends two distributions: (1 - R) x the WDL the
                    record's eval implies, plus R x the game's actual result
                    where a .result file sits beside the record file (fishtest
                    has them; records without one use the eval part alone).
                    The eval -> WDL map is Stockfish's form, win =
                    sigmoid((cp - a) / b), loss = sigmoid((-cp - a) / b), with
                    a and b fitted to the results at the start of the run and
                    kept in the checkpoint. search_v2.load reads such a net as
                    win - loss, so the engines need no change
    --dual          with --wdl: keep the ordinary tanh value head (trained
                    as without --wdl, and what the search reads) and add the
                    WDL head beside it, sharing the value convolution. Win -
                    loss saturates past about +-3 pawns on fishtest, so on
                    its own it cannot rank one won position above another;
                    the tanh value still can
    --data X.ranges a text file of "path first end" lines: stretches of record
                    files used in place (e.g. one period's fishtest tests).
                    .result files are sliced the same way
    --freeze N      fix the stem and the first N residual blocks: no gradient
                    and no weight decay for them, and their BatchNorm layers
                    kept in eval mode (stored statistics, never updated), so
                    they compute exactly what the starting net did. Stage 1
                    of a two-stage fine-tune (ValizadehAslani et al. 2022,
                    Shi et al. 2022): the last block(s) and the heads adapt
                    first, then a normal fine-tune follows
    --channels-last store activations and weights square by square (NHWC)
                    rather than channel by channel, the layout the tensor
                    cores read fastest. +15% on an A4000 (bench_train.py)
    --compile       torch.compile the training forward pass, fusing the
                    small operations (BatchNorm, ReLU, the residual add)
                    into fewer GPU kernels. The first step takes a minute
                    or two to compile. With --channels-last: +24% for
                    12x256, +28% for 24x256 (Oct 28, one A4000)

Several GPUs: run one process per GPU with RANK, LOCAL_RANK and WORLD_SIZE
set (torchrun sets them; ddp_train.sh does it under Slurm, across nodes as
well). Gradients are averaged across processes each step (PyTorch's
DistributedDataParallel), so it is one net trained on WORLD_SIZE x --batch
positions a step: --batch is per GPU. Only rank 0 prints, validates and
saves.

The learning rate is set explicitly every step. Before Oct 14 a resumed run
took its rate from the saved optimizer state, so a new --lr was silently
ignored on resume; now the command line always wins.

bfloat16 is preferred over float16 where the card supports it. It has the
same exponent range as float32, so activations cannot overflow the way they
can in float16 - which is what silently turns a network to NaN partway
through a long run.

Mixed precision is on by default on CUDA. The tensor cores on an A4000 sit
idle in fp32, and turning them on is worth roughly two to three times the
throughput on a convolutional net this size, for no measurable loss in
quality. Gradients are scaled to stop small values underflowing in fp16.
"""

import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from encoding_v2 import (PLANES, POLICY_SIZE, POLICY_PLANES, MOVE_LOOKUP,
                         canonicalize, planes_from_pieces)

VAL_POSITIONS = 200_000
LOG_EVERY = 100
EVAL_EVERY = 2_000
SAVE_EVERY = 2_000

# Must match EVAL_RECORD in extract_evals.py.
EVAL_RECORD = np.dtype([
    ("pieces",   np.int8, (64,)),
    ("stm",      np.int8),
    ("castling", np.int8),
    ("ep",       np.int8),
    ("from_sq",  np.int8),
    ("to_sq",    np.int8),
    ("promo",    np.int8),
    ("cp",       np.int16),
])


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_supports_amp():
    return torch.cuda.is_available()


def amp_dtype():
    """
    bfloat16 when the card has it, float16 otherwise.

    float16 has only 5 exponent bits, so a large activation overflows to
    infinity and poisons every weight downstream. bfloat16 keeps float32's
    range at the cost of precision that a training loop does not need.
    """
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def arg(name, default=None, cast=str):
    if name in sys.argv:
        return cast(sys.argv[sys.argv.index(name) + 1])
    return default


# ---------------------------------------------------------------- model


class ResidualBlock(nn.Module):
    """mid: channels between the two convolutions (default: as wide as the
    stream). Narrower middles come from prune_distill.py --mid."""

    def __init__(self, channels, mid=None):
        super().__init__()
        mid = mid or channels
        self.conv1 = nn.Conv2d(channels, mid, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.conv2 = nn.Conv2d(mid, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)


class ChessNetV2(nn.Module):
    """
    The head sizes default to what every net before Oct 28 had: a policy
    convolution as wide as the trunk, and a value head of 8 channels into
    256 hidden units. They are not stored separately in checkpoints; any
    loader reads them back off the weights with head_sizes().

    wdl=True gives the value head three outputs, win/draw/loss logits,
    instead of one tanh number. Training reads the logits; with as_score
    set (search_v2.load sets it) the net returns win - loss instead, an
    expected score on the same -1..+1 range the search already uses.

    dual=True keeps the ordinary tanh value head and adds a WDL head beside
    it (wdl_fc), reading the same value convolution. The search uses the
    tanh value, which still ranks one winning position above another; the
    WDL head says how drawish a position is. With emit_wdl set (the trainer
    sets it) the net also returns the WDL logits as a third output.
    """

    def __init__(self, blocks=12, channels=256, policy_channels=None,
                 value_channels=8, value_hidden=256, wdl=False, dual=False,
                 mid_channels=None):
        super().__init__()
        if wdl and dual:
            raise ValueError("wdl (WDL instead of tanh) and dual (both) exclude each other")
        self.blocks_count = blocks
        self.channels = channels
        self.wdl = wdl
        self.dual = dual
        self.as_score = False
        self.emit_wdl = False
        policy_channels = policy_channels or channels

        self.stem = nn.Sequential(
            nn.Conv2d(PLANES, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(
            *[ResidualBlock(channels, mid_channels) for _ in range(blocks)])

        # Policy stays convolutional right to the output: one channel per
        # move type, one square per origin. A knight move learned on d4 is
        # the same weights as the one on e5.
        self.policy = nn.Sequential(
            nn.Conv2d(channels, policy_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(policy_channels),
            nn.ReLU(),
            nn.Conv2d(policy_channels, POLICY_PLANES, 1),
        )

        self.value_conv = nn.Sequential(
            nn.Conv2d(channels, value_channels, 1, bias=False),
            nn.BatchNorm2d(value_channels),
            nn.ReLU(),
        )
        # Index 2 is the output layer either way, so a WDL net's weights
        # keep the same names and head_sizes() can tell them apart by shape.
        self.value_fc = nn.Sequential(
            nn.Linear(value_channels * 64, value_hidden),
            nn.ReLU(),
            nn.Linear(value_hidden, 3 if wdl else 1),
            *([] if wdl else [nn.Tanh()]),
        )
        if dual:
            self.wdl_fc = nn.Sequential(
                nn.Linear(value_channels * 64, value_hidden),
                nn.ReLU(),
                nn.Linear(value_hidden, 3),
            )

    def freeze(self, n):
        """
        Fixes the stem and the first n residual blocks for training (see
        --freeze): their weights get no gradient, and their BatchNorm layers
        stay in eval mode, normalising with the stored running statistics
        and not updating them, so the frozen part computes exactly what it
        did before. Without the second half the "frozen" trunk would still
        drift: BatchNorm in training mode normalises by each batch's own
        statistics and refreshes the stored ones towards them.
        """
        self.frozen = n
        for m in [self.stem, *self.blocks[:n]]:
            for p in m.parameters():
                p.requires_grad_(False)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if getattr(self, "frozen", 0):
            for m in [self.stem, *self.blocks[:self.frozen]]:
                m.eval()
        return self

    def forward(self, x):
        x = self.blocks(self.stem(x))

        policy = self.policy(x)                       # (B, 73, 8, 8)
        # Rearrange so the flat index reads square * 73 + plane, matching
        # the lookup table in encoding_v2.
        policy = policy.permute(0, 2, 3, 1).reshape(-1, POLICY_SIZE)

        v = self.value_conv(x).flatten(1)
        value = self.value_fc(v)
        if not self.wdl:
            value = value.squeeze(1)
        elif self.as_score:
            p = torch.softmax(value.float(), 1)
            value = p[:, 0] - p[:, 2]
        if self.dual and self.emit_wdl:
            return policy, value, self.wdl_fc(v)
        return policy, value


def head_sizes(state):
    """
    ChessNetV2's head-size arguments, read off a saved state_dict's shapes,
    so a net is rebuilt the way it was trained whichever script saved it.
    """
    return {"policy_channels": state["policy.0.weight"].shape[0],
            "value_channels": state["value_conv.0.weight"].shape[0],
            "value_hidden": state["value_fc.0.weight"].shape[0],
            "wdl": state["value_fc.2.weight"].shape[0] == 3,
            "dual": "wdl_fc.0.weight" in state,
            # Width inside each residual block (None: as wide as the stream).
            "mid_channels": (state["blocks.0.conv1.weight"].shape[0]
                             if "blocks.0.conv1.weight" in state else None)}


def grow(small, blocks):
    """
    A deeper net that computes exactly what `small` does (Net2Net-style).

    The old blocks are spread evenly through the new stack (12 -> 24: old
    block i at position 2i) and the stem and heads are copied. Each new block
    keeps its random convolutions but has its last BatchNorm's scale and
    shift set to zero, so its branch outputs zero and the block returns
    relu(x + 0) = x (x is already past a ReLU). With the scale at zero the
    new convolutions get no gradient on the very first step; the scale and
    shift do, and once they move off zero everything in the block learns.
    """
    old = small.blocks_count
    if blocks <= old:
        raise ValueError(f"--grow {blocks} is not more than the {old} blocks there")
    big = ChessNetV2(blocks, small.channels, **head_sizes(small.state_dict())).to(
        next(small.parameters()).device)
    big.stem.load_state_dict(small.stem.state_dict())
    big.policy.load_state_dict(small.policy.state_dict())
    big.value_conv.load_state_dict(small.value_conv.state_dict())
    big.value_fc.load_state_dict(small.value_fc.state_dict())
    if small.dual:
        big.wdl_fc.load_state_dict(small.wdl_fc.state_dict())
    placed = {round(i * blocks / old): i for i in range(old)}
    with torch.no_grad():
        for j, block in enumerate(big.blocks):
            if j in placed:
                block.load_state_dict(small.blocks[placed[j]].state_dict())
            else:
                block.bn2.weight.zero_()
                block.bn2.bias.zero_()
    return big


# ---------------------------------------------------------------- data


class Records:
    """Several record files read as one, for sampling with sorted indices."""

    def __init__(self, parts):
        self.parts = parts
        self.cum = np.cumsum([0] + [len(p) for p in parts])

    def __len__(self):
        return int(self.cum[-1])

    def __getitem__(self, idx):
        idx = np.asarray(idx)
        which = np.searchsorted(self.cum, idx, side="right") - 1
        return np.concatenate([np.asarray(self.parts[w][idx[which == w] - self.cum[w]])
                               for w in np.unique(which)])


NO_RESULT = -2


def results_beside(part, path):
    """Game results for a record file (memmap or slice of one): its .result
    file, +1 win / 0 draw / -1 loss for the side to move, or NO_RESULT
    throughout when there is none."""
    res_path = path[:-4] + ".result"
    if not os.path.exists(res_path):
        return np.full(len(part), NO_RESULT, dtype=np.int8)
    res = np.memmap(res_path, dtype=np.int8, mode="r")
    if len(res) != len(part):
        sys.exit(f"{res_path} holds {len(res):,} results for {len(part):,} records")
    return res


# ---------------------------------------------------------------- WDL


def wdl_from_cp(cp, fit):
    """Win/draw/loss probabilities an eval implies, (B, 3), in Stockfish's
    form: win = sigmoid((cp - a) / b), loss = sigmoid((-cp - a) / b)."""
    a, b = fit
    cp = np.asarray(cp, dtype=np.float64)
    win = 1 / (1 + np.exp(-(cp - a) / b))
    loss = 1 / (1 + np.exp(-(-cp - a) / b))
    return np.stack([win, 1 - win - loss, loss], 1).astype(np.float32)


def score_to_cp(score, fit):
    """The eval whose implied win - loss is `score`, for comparing a WDL
    net's value with tanh-headed nets on the same yardstick."""
    grid = np.arange(-3000, 3001, dtype=np.float64)
    p = wdl_from_cp(grid, fit)
    return np.interp(score, p[:, 0] - p[:, 2], grid)


def fit_wdl(data, results, seed=0, chunks=400, length=5_000):
    """
    a and b for wdl_from_cp, by maximum likelihood on game results.

    Reads `chunks` contiguous runs of records at random places rather than
    scattered single records, which a network file system serves far
    faster. The seed is fixed, so every process of a run fits the same.
    """
    rng = np.random.default_rng(seed)
    starts = np.sort(rng.integers(0, len(data) - length, chunks))
    idx = (starts[:, None] + np.arange(length)).ravel()
    cp = data[idx]["cp"].astype(np.float64)
    res = results[idx]
    keep = res != NO_RESULT
    cp, res = torch.tensor(cp[keep]), torch.tensor(res[keep].astype(np.int64))
    if len(cp) == 0:
        sys.exit("--wdl needs records with game results to fit the eval -> WDL map")
    a = torch.tensor(200.0, dtype=torch.float64, requires_grad=True)
    log_b = torch.tensor(math.log(150.0), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([a, log_b], max_iter=200, line_search_fn="strong_wolfe")

    def nll():
        opt.zero_grad()
        b = log_b.exp()
        win = torch.sigmoid((cp - a) / b)
        loss = torch.sigmoid((-cp - a) / b)
        p = torch.stack([win, (1 - win - loss).clamp_min(1e-9), loss], 1)
        out = -torch.log(p.gather(1, (1 - res)[:, None]).clamp_min(1e-12)).mean()
        out.backward()
        return out

    opt.step(nll)
    return a.item(), log_b.exp().item(), len(cp)


def wdl_target(cp, res, fit, weight):
    """(1 - weight) x the eval's WDL + weight x the game result, where there
    is one; the eval's WDL alone where there is not."""
    t = wdl_from_cp(cp, fit)
    has = res != NO_RESULT
    if weight and has.any():
        onehot = np.zeros_like(t)
        onehot[np.arange(len(t)), 1 - res.astype(np.int64).clip(-1, 1)] = 1
        t[has] = (1 - weight) * t[has] + weight * onehot[has]
    return t


def castle_onto_rook(pieces, from_sq, to_sq):
    """
    Castling written as e1g1 rewritten as e1h1 (and e1c1 as e1a1).

    Lichess's database, which most records come from, writes castling with
    the king landing on its rook, so that is where the nets learned it.
    Records written by python-chess (self-play, label_weak.py) use e1g1.
    One spelling for all of them, so they teach the same output. Works on
    canonical boards, where the mover's king is 6 and starts on e1.
    """
    rows = np.arange(len(pieces))
    king = pieces[rows, from_sq.astype(np.int64)] == 6
    castle = king & (from_sq == 4) & ((to_sq == 6) | (to_sq == 2))
    return np.where(castle, np.where(to_sq == 6, 7, 0), to_sq)


def expand(recs, scale):
    """Canonical planes, policy targets and value targets for a batch."""
    pieces, castling, ep, from_sq, to_sq = canonicalize(
        recs["pieces"], recs["stm"], recs["castling"], recs["ep"],
        recs["from_sq"], recs["to_sq"])
    to_sq = castle_onto_rook(pieces, from_sq, to_sq)

    x = planes_from_pieces(pieces, castling, ep)

    promo = recs["promo"].astype(np.int64)
    target = MOVE_LOOKUP[from_sq.astype(np.int64),
                         to_sq.astype(np.int64),
                         promo].astype(np.int64)

    # A move the geometry cannot express should not happen for legal moves,
    # but if one slips through, park it on index 0 and mask it out of the
    # loss rather than letting it train on nonsense.
    valid = target >= 0
    target = np.where(valid, target, 0)

    value = np.tanh(recs["cp"].astype(np.float32) / scale)

    return x, target, value, valid


def to_device(recs, device, scale):
    x, target, value, valid = expand(recs, scale)
    return (torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(target).to(device, non_blocking=True),
            torch.from_numpy(value).to(device, non_blocking=True),
            torch.from_numpy(valid).to(device, non_blocking=True))


@torch.no_grad()
def assess(model, val, device, scale, batch, batches=20, fit=None):
    """Policy match and value error. A WDL net's win - loss is turned back
    into an eval through `fit`, so its error is on the tanh nets' scale."""
    model.eval()
    correct = seen = 0
    error = 0.0
    for i in range(batches):
        recs = val[i * batch:(i + 1) * batch]
        if len(recs) == 0:
            break
        x, target, value, valid = to_device(recs, device, scale)
        with torch.autocast("cuda", dtype=torch.float16,
                            enabled=torch.cuda.is_available()):
            policy, predicted = model(x)[:2]
        predicted = predicted.float()
        if getattr(model, "wdl", False):
            p = torch.softmax(predicted, 1)
            cp = score_to_cp((p[:, 0] - p[:, 2]).cpu().numpy(), fit)
            predicted = torch.from_numpy(np.tanh(cp / scale).astype(np.float32)).to(device)
        correct += ((policy.argmax(1) == target) & valid).sum().item()
        error += (predicted - value).abs().sum().item()
        seen += len(recs)
    model.train()
    return correct / seen, error / seen


@torch.no_grad()
def assess_results(model, val, val_res, device, scale, batch, fit, batches=20):
    """
    How well a WDL head predicts actual game results: the mean log loss of
    the result that happened, next to the same for the fitted eval -> WDL
    map applied to Stockfish's own eval. Beating that reference means the
    net knows something about outcomes that the eval number does not
    carry - which positions are drawish, say.
    """
    model.eval()
    net_loss = ref_loss = seen = 0.0
    for i in range(batches):
        sl = slice(i * batch, (i + 1) * batch)
        recs, res = val[sl], np.asarray(val_res[sl])
        has = res != NO_RESULT
        if len(recs) == 0:
            break
        if not has.any():
            continue
        x, _, _, _ = to_device(recs, device, scale)
        with torch.autocast("cuda", dtype=torch.float16,
                            enabled=torch.cuda.is_available()):
            logits = model(x)[-1]          # the WDL head, sole or beside tanh
        logp = torch.log_softmax(logits.float(), 1).cpu().numpy()[has]
        k = 1 - res[has].astype(np.int64)
        rows = np.arange(len(k))
        net_loss -= logp[rows, k].sum()
        ref = wdl_from_cp(recs["cp"][has], fit)
        ref_loss -= np.log(np.maximum(ref[rows, k], 1e-12)).sum()
        seen += len(k)
    model.train()
    return (net_loss / seen, ref_loss / seen) if seen else (float("nan"),) * 2


# ---------------------------------------------------------------- main


def main():
    data_path = arg("--data")
    if data_path is None:
        print(__doc__)
        sys.exit(1)

    # One process per GPU when launched with torchrun or ddp_train.sh.
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world > 1
    if distributed:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        if rank != 0:
            sys.stdout = open(os.devnull, "w")   # rank 0 does the talking

    arch = arg("--arch", "v2")
    swa_from = arg("--swa-from", 0, int)
    swa_every = arg("--swa-every", 500, int)
    blocks = arg("--blocks", 12, int)
    channels = arg("--channels", 256, int)
    out_prefix = arg("--out", "checkpoints/v2")
    lr = arg("--lr", 1e-3, float)
    value_weight = arg("--value-weight", 1.0, float)
    scale = arg("--scale", 400.0, float)
    batch = arg("--batch", 512, int)
    max_steps = arg("--steps", 200_000, int)
    sleep_per_step = arg("--sleep", 0.0, float)
    clip = arg("--clip", 1.0, float)
    init_path = arg("--init")
    grow_to = arg("--grow", 0, int)
    if grow_to and not init_path:
        sys.exit("--grow needs --init (the net to grow)")
    keep_steps = {int(s) for s in arg("--keep-steps", "").split(",") if s}
    keep_epochs = "--keep-epochs" in sys.argv
    schedule = arg("--lr-schedule", "constant")
    decay_from = arg("--decay-from", 0, int)
    lr_min = arg("--lr-min", lr / 10, float)
    warmup = arg("--warmup", 0, int)
    shrink_perturb = arg("--shrink-perturb")
    if shrink_perturb:
        shrink_perturb = tuple(float(v) for v in shrink_perturb.split(","))
        if len(shrink_perturb) != 2 or not init_path:
            sys.exit("--shrink-perturb takes LAMBDA,NOISE and needs --init")
    # Head sizes for a net started from random weights; a resumed or
    # --init net keeps the sizes it was trained with.
    heads = {"policy_channels": arg("--policy-channels", channels, int),
             "value_channels": arg("--value-channels", 8, int),
             "value_hidden": arg("--value-hidden", 256, int)}
    if arch == "cf6m":  # Dec 17: --pos-enc gab = Geometric Attention Bias (fresh nets)
        heads["pos_enc"] = arg("--pos-enc", "shaw")
    wdl_weight = arg("--wdl", None, float)
    dual = "--dual" in sys.argv
    if dual and wdl_weight is None:
        sys.exit("--dual needs --wdl, the game result's weight in the WDL target")
    if wdl_weight is not None:
        if not 0 <= wdl_weight <= 1:
            sys.exit("--wdl is the game result's weight in the target, 0 to 1")
        heads["dual" if dual else "wdl"] = True
    channels_last = "--channels-last" in sys.argv
    compiled = "--compile" in sys.argv
    extra_path = arg("--extra")
    extra_frac = arg("--extra-frac", 0.25, float)
    n_extra = round(batch * extra_frac) if extra_path else 0
    if schedule not in ("constant", "cosine", "linear"):
        sys.exit(f"--lr-schedule is constant, cosine or linear, not {schedule!r}")
    if schedule != "constant" and not (0 <= decay_from < max_steps):
        sys.exit("a decaying --lr-schedule needs --steps above --decay-from "
                 "(it decays to --lr-min by the final step)")

    def lr_at(step):
        """The learning rate for this step under the chosen schedule."""
        ramp = min(1.0, (step + 1) / warmup) if warmup else 1.0
        if schedule == "constant" or step < decay_from:
            return lr * ramp
        t = min(1.0, (step - decay_from) / (max_steps - decay_from))
        if schedule == "linear":
            return (lr - (lr - lr_min) * t) * ramp
        return (lr_min + (lr - lr_min) * 0.5 * (1 + math.cos(math.pi * t))) * ramp

    latest_path = out_prefix + "_latest.pt"
    best_path = out_prefix + "_best.pt"
    os.makedirs(os.path.dirname(latest_path) or ".", exist_ok=True)

    use_amp = device_supports_amp() and "--fp32" not in sys.argv

    device = pick_device()
    if distributed and device.type == "cuda":
        # ddp_train.sh gives each process one GPU, so it sees device 0;
        # torchrun on one node shows them all, so pick by local rank.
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
        # Input shapes never change here, so let cuDNN pick the fastest
        # algorithm once rather than re-deciding every step.
        torch.backends.cudnn.benchmark = True
    dtype = amp_dtype()
    print("mixed precision:",
          f"on ({str(dtype).split('.')[-1]})" if use_amp else "off")

    import glob as _glob
    if data_path.endswith(".ranges"):
        # "path first end" per line: stretches of record files, e.g. the
        # fishtest tests of one period, read in place rather than copied.
        spans = [(p, int(lo), int(hi)) for p, lo, hi in
                 (line.split() for line in open(data_path) if line.strip())]
        paths = [p for p, _, _ in spans]
        parts = [np.memmap(p, dtype=EVAL_RECORD, mode="r")[lo:hi] for p, lo, hi in spans]
        res_parts = ([results_beside(np.memmap(p, dtype=EVAL_RECORD, mode="r"), p)[lo:hi]
                      for p, lo, hi in spans] if wdl_weight is not None else None)
    else:
        paths = (sorted(_glob.glob(data_path)) if any(c in data_path for c in "*?[")
                 else data_path.split(","))
        if not paths:
            sys.exit(f"no files match {data_path}")
        parts = [np.memmap(p, dtype=EVAL_RECORD, mode="r") for p in paths]
        res_parts = ([results_beside(part, p) for part, p in zip(parts, paths)]
                     if wdl_weight is not None else None)
    n_val = min(VAL_POSITIONS, len(parts[-1]) // 100)
    tail_val = parts[-1][-n_val:]            # held out from the last file
    parts[-1] = parts[-1][:-n_val]
    train_data = parts[0] if len(parts) == 1 else Records(parts)
    if res_parts is not None:
        tail_res = res_parts[-1][-n_val:]
        res_parts[-1] = res_parts[-1][:-n_val]
        train_res = res_parts[0] if len(res_parts) == 1 else Records(res_parts)
    val_path = arg("--val")
    val_data = np.memmap(val_path, dtype=EVAL_RECORD, mode="r") if val_path else tail_val
    print(f"train positions: {len(train_data):,} in {len(set(paths))} file(s)"
          + (f", {len(paths)} stretches" if len(set(paths)) != len(paths) else "") + "   "
          f"validation: {len(val_data):,}" + (f" ({val_path}), plus {n_val:,} held out "
                                               f"of the training data" if val_path else ""))
    if extra_path:
        extra = np.memmap(extra_path, dtype=EVAL_RECORD, mode="r")
        n_extra_val = min(VAL_POSITIONS, len(extra) // 100)
        extra_train = extra[:-n_extra_val]
        extra_val = extra[-n_extra_val:]
        if wdl_weight is not None:
            extra_res = results_beside(extra, extra_path)[:-n_extra_val]
        print(f"extra: {extra_path}, {len(extra_train):,} train, "
              f"{len(extra_val):,} validation, {n_extra} of each {batch}")

    def build_model(a, b, c, h):
        if a == "cf6m":
            from chessformer import ChessFormerV2
            return ChessFormerV2(layers=b, d_model=c, d_ff=h.get("d_ff", 256),
                                 pawn_attn=h.get("pawn_attn", ()),
                                 pos_enc=h.get("pos_enc", "shaw"),
                                 value_channels=h["value_channels"],
                                 value_hidden=h["value_hidden"]).to(device)
        return ChessNetV2(b, c, **h).to(device)

    if os.path.exists(latest_path):
        ckpt = torch.load(latest_path, map_location=device)
        arch = ckpt.get("arch", arch)
        blocks = ckpt.get("blocks", blocks)
        channels = ckpt.get("channels", channels)
        if arch == "cf6m":
            heads["value_channels"] = ckpt.get("value_channels", heads["value_channels"])
            heads["value_hidden"] = ckpt.get("value_hidden", heads["value_hidden"])
            heads["d_ff"] = ckpt.get("d_ff", 256)
            heads["pawn_attn"] = ckpt.get("pawn_attn", [])
            heads["pos_enc"] = ckpt.get("pos_enc", "shaw")
            model = build_model(arch, blocks, channels, heads)
        else:
            model = ChessNetV2(blocks, channels, **head_sizes(ckpt["model"])).to(device)
        model.load_state_dict(ckpt["model"])
        step = ckpt.get("step", 0)
        best_error = ckpt.get("best_error", float("inf"))
        print(f"resumed from {latest_path} at step {step:,}")
        if init_path:
            print(f"  (--init {init_path} ignored: resuming this run instead)")
    elif init_path:
        # A fine-tune: the starting net's weights, but a new run - step 0,
        # a fresh optimizer, and its own best-so-far.
        ckpt = torch.load(init_path, map_location=device)
        if ckpt.get("encoding") != "v2":
            sys.exit(f"{init_path} is not a v2 checkpoint")
        arch = ckpt.get("arch", arch)
        blocks = ckpt.get("blocks", blocks)
        channels = ckpt.get("channels", channels)
        if arch == "cf6m":
            heads["value_channels"] = ckpt.get("value_channels", heads["value_channels"])
            heads["value_hidden"] = ckpt.get("value_hidden", heads["value_hidden"])
            heads["d_ff"] = ckpt.get("d_ff", 256)
            heads["pawn_attn"] = ckpt.get("pawn_attn", [])
            heads["pos_enc"] = ckpt.get("pos_enc", "shaw")
            model = build_model(arch, blocks, channels, heads)
        else:
            model = ChessNetV2(blocks, channels, **head_sizes(ckpt["model"])).to(device)
        model.load_state_dict(ckpt["model"])
        ckpt = {}                    # take the weights only
        step = 0
        best_error = float("inf")
        print(f"starting from the weights of {init_path}")
        if grow_to:
            torch.manual_seed(0)     # the same new blocks in every process
            model = grow(model, grow_to)
            print(f"grown from {blocks} to {grow_to} blocks: new blocks "
                  f"start as identities, so step 0 plays like {init_path}")
            blocks = grow_to
        if shrink_perturb:
            lam, noise = shrink_perturb
            # Seeded so every process builds the same start (DDP would
            # copy rank 0's anyway). BatchNorm running statistics are
            # buffers, not parameters: training mode ignores them and they
            # refresh within a few dozen steps.
            torch.manual_seed(0)
            fresh = ChessNetV2(blocks, channels, **head_sizes(model.state_dict())).to(device)
            with torch.no_grad():
                for p, q in zip(model.parameters(), fresh.parameters()):
                    p.mul_(lam).add_(q, alpha=noise)
            del fresh
            print(f"shrink and perturb: weights x {lam}, "
                  f"plus {noise} x a fresh net's")
    else:
        ckpt = {}
        model = build_model(arch, blocks, channels, heads)
        step = 0
        best_error = float("inf")
        print(f"starting {arch} from random weights")

    if arch == "cf6m":
        channels_last = False
        uses_wdl = False
        wdl_fit = None
        params = sum(p.numel() for p in model.parameters())
        trunk = sum(p.numel() for p in model.blocks.parameters())
        print(f"model: ChessFormerV2 {blocks} layers x {channels} d_model, "
              f"{params/1e6:.2f}M parameters (trunk {trunk/1e6:.2f}M)")
    else:
        uses_wdl = model.wdl or model.dual
        if (wdl_weight is not None) != uses_wdl:
            sys.exit("--wdl needs a net with a WDL head: a fresh one, or resuming one"
                     if wdl_weight is not None else
                     "this net has a WDL head: give --wdl, the game result's weight")
        if model.dual:
            model.emit_wdl = True        # the WDL logits as a third output
            print("value heads: tanh (for the search) and WDL beside it")
        wdl_fit = None
        if uses_wdl:
            # Fitted once; a resumed run keeps its own, so its targets stay put.
            if "wdl_fit" in ckpt:
                wdl_fit = tuple(ckpt["wdl_fit"])
                print(f"WDL head: eval -> WDL map a {wdl_fit[0]:.1f}, b {wdl_fit[1]:.1f} "
                      f"(from the checkpoint), game result weight {wdl_weight}")
            else:
                a, b, n = fit_wdl(train_data, train_res)
                wdl_fit = (a, b)
                p = wdl_from_cp([0, 100, 200], wdl_fit)
                print(f"WDL head: eval -> WDL map fitted on {n:,} results: a {a:.1f}, "
                      f"b {b:.1f} (0 cp: {p[0, 0]:.0%}/{p[0, 1]:.0%}/{p[0, 2]:.0%}, "
                      f"+100: {p[1, 0]:.0%}/{p[1, 1]:.0%}/{p[1, 2]:.0%}, "
                      f"+200: {p[2, 0]:.0%}/{p[2, 1]:.0%}/{p[2, 2]:.0%} W/D/L), "
                      f"game result weight {wdl_weight}")

        params = sum(p.numel() for p in model.parameters())
        trunk = sum(p.numel() for p in model.blocks.parameters())
        policy_params = sum(p.numel() for p in model.policy.parameters())
        print(f"model: {blocks} blocks x {channels} channels, "
              f"{params/1e6:.1f}M parameters")
        value_params = sum(p.numel() for p in model.value_conv.parameters()) + \
            sum(p.numel() for p in model.value_fc.parameters())
        sizes = head_sizes(model.state_dict())
        print(f"  trunk {trunk/1e6:.1f}M, policy head {policy_params/1e6:.2f}M "
              f"({sizes['policy_channels']} channels), value head {value_params/1e6:.3f}M "
              f"({sizes['value_channels']} channels, {sizes['value_hidden']} hidden)")
    print(f"lr {lr}, value weight {value_weight}, scale {scale}cp, "
          f"batch {batch}, grad clip {clip or 'off'}")
    if warmup:
        print(f"warmup: lr rises from 0 over the first {warmup:,} steps")
    if schedule != "constant":
        print(f"lr schedule: {schedule}, held at {lr} until step "
              f"{decay_from:,}, down to {lr_min} at step {max_steps:,}")
    if keep_steps or keep_epochs:
        print("keeping copies at: "
              + ", ".join([f"step {s:,}" for s in sorted(keep_steps)]
                          + (["every whole epoch"] if keep_epochs else [])))
    if sleep_per_step:
        print(f"throttled: idling {sleep_per_step*1000:.0f} ms per step")

    freeze = arg("--freeze", 0, int)
    if freeze:
        if not 0 < freeze <= blocks:
            sys.exit(f"--freeze takes 1 to {blocks} (this net's blocks)")
        model.freeze(freeze)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"frozen: the stem and blocks 1-{freeze} (weights and BatchNorm "
              f"statistics); training {trainable/1e6:.2f}M of {params/1e6:.1f}M "
              f"parameters")

    if channels_last:
        # Before the optimizer exists, so its state takes the same layout.
        model = model.to(memory_format=torch.channels_last)
        print("memory layout: channels-last")

    # `net` is what trains; `model` stays the plain module, for saving and
    # validation (the same parameters either way).
    net = model
    if distributed:
        net = DistributedDataParallel(
            model, device_ids=[device.index] if device.type == "cuda" else None)
        if "--ddp-bf16" in sys.argv:
            from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
            net.register_comm_hook(None, default_hooks.bf16_compress_hook)
            print("gradients sent between GPUs in bfloat16")
    if compiled:
        # Only the forward pass is compiled; the loss, with its data-dependent
        # masking, stays outside. Validation runs `model`, uncompiled.
        net = torch.compile(net)
        print("torch.compile: on (the first step compiles, a minute or two)")

    # Only what trains: frozen weights would otherwise still be shrunk by
    # the weight decay.
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=lr, weight_decay=1e-4)
    if "opt" in ckpt:
        opt.load_state_dict(ckpt["opt"])

    # A scaler is only needed for float16; bfloat16 does not underflow the
    # way float16 does, so scaling would be pointless work.
    needs_scaler = use_amp and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=needs_scaler)
    if "scaler" in ckpt and use_amp:
        scaler.load_state_dict(ckpt["scaler"])

    steps_per_epoch = len(train_data) // ((batch - n_extra) * world)
    print(f"one pass over the data = {steps_per_epoch:,} steps\n")

    swa_model = None
    if swa_from and rank == 0:
        swa_model = torch.optim.swa_utils.AveragedModel(model)
        if "swa" in ckpt:
            swa_model.load_state_dict(ckpt["swa"])
        print(f"SWA: averaging every {swa_every} steps from step {swa_from:,}")

    def save(path, with_opt, state_override=None):
        # Contiguous copies, so a channels-last run's checkpoint is the same
        # ordinary tensors every loader and exporter expects.
        src_state = state_override if state_override is not None else model.state_dict()
        weights = {k: v.contiguous() for k, v in src_state.items()}
        blob = {"model": weights, "step": step, "arch": arch,
                "blocks": blocks, "channels": channels,
                "best_error": best_error,
                "encoding": "v2", "scale": scale}
        if arch == "cf6m":
            blob["value_channels"] = heads["value_channels"]
            blob["value_hidden"] = heads["value_hidden"]
            blob["d_ff"] = heads.get("d_ff", 256)
            if heads.get("pawn_attn"):
                blob["pawn_attn"] = list(heads["pawn_attn"])
            if heads.get("pos_enc", "shaw") != "shaw":
                blob["pos_enc"] = heads["pos_enc"]
        if wdl_fit:
            blob["wdl_fit"] = wdl_fit
            blob["wdl_weight"] = wdl_weight
        if with_opt:
            blob["opt"] = opt.state_dict()
            blob["scaler"] = scaler.state_dict()
            if swa_model is not None:
                blob["swa"] = swa_model.state_dict()
        torch.save(blob, path)

    rng = np.random.default_rng()
    running_policy = running_value = running_wdl = 0.0
    skipped = 0
    last_log = time.time()

    try:
        while not max_steps or step < max_steps:
            idx = np.sort(rng.integers(0, len(train_data), batch - n_extra))
            recs = train_data[idx]
            res = np.asarray(train_res[idx]) if uses_wdl else None
            if n_extra:
                idx = np.sort(rng.integers(0, len(extra_train), n_extra))
                recs = np.concatenate([recs, extra_train[idx]])
                if uses_wdl:
                    res = np.concatenate([res, np.asarray(extra_res[idx])])
            x, target, value, valid = to_device(recs, device, scale)
            if uses_wdl:
                wdl_t = torch.from_numpy(wdl_target(recs["cp"], res, wdl_fit, wdl_weight)).to(
                    device, non_blocking=True)
                if model.wdl:
                    value = wdl_t
            if channels_last:
                x = x.contiguous(memory_format=torch.channels_last)

            if not distributed and not bool(valid.any()):
                continue          # nothing to learn from; skip the batch

            with torch.autocast("cuda", dtype=dtype, enabled=use_amp):
                out = net(x)
                if arch == "cf6m":
                    policy, predicted, val_cat, val_err = out
                    policy_loss = F.cross_entropy(policy[valid], target[valid])
                    value_loss = F.mse_loss(predicted.float(), value)
                    bins = torch.clamp(((value + 1.0) * 0.5 * model.value_bins).long(),
                                       0, model.value_bins - 1)
                    cat_loss = 0.1 * F.cross_entropy(val_cat.float(), bins)
                    err_target = (value.float() - predicted.float().detach()).pow(2)
                    err_loss = 0.5 * F.mse_loss(val_err.float(), err_target)
                    loss = policy_loss + value_weight * value_loss + cat_loss + err_loss
                else:
                    policy, predicted = out[0], out[1]
                    policy_loss = F.cross_entropy(policy[valid], target[valid])
                    if model.wdl:
                        # Cross-entropy against a soft target: its floor is the
                        # target's own entropy, not zero.
                        value_loss = -(value * torch.log_softmax(predicted.float(), 1)).sum(1).mean()
                    else:
                        value_loss = F.mse_loss(predicted.float(), value)
                    loss = policy_loss + value_weight * value_loss
                    if model.dual:
                        wdl_loss = -(wdl_t * torch.log_softmax(out[2].float(), 1)).sum(1).mean()
                        loss = loss + value_weight * wdl_loss

            finite = torch.isfinite(loss)
            if distributed:
                # Every process must skip together: one skipping alone would
                # leave the others waiting forever to average gradients.
                finite = finite.to(torch.int32)
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not bool(finite):
                # One bad batch should cost a step, not the whole run.
                skipped += 1
                if skipped in (1, 10, 100) or skipped % 1000 == 0:
                    print(f"    skipped {skipped} non-finite batches so far")
                opt.zero_grad(set_to_none=True)
                continue

            opt.zero_grad(set_to_none=True)
            for group in opt.param_groups:
                group["lr"] = lr_at(step)
            scaler.scale(loss).backward()

            if clip:
                # Unscale first, or the clip threshold would be applied to
                # scaled gradients and mean nothing.
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)

            scaler.step(opt)
            scaler.update()

            running_policy += policy_loss.item()
            running_value += value_loss.item()
            if model.dual:
                running_wdl += wdl_loss.item()
            step += 1

            if sleep_per_step:
                time.sleep(sleep_per_step)

            if step % LOG_EVERY == 0:
                rate = LOG_EVERY / (time.time() - last_log)
                epochs = step / steps_per_epoch
                print(f"step {step:>8,} | policy {running_policy/LOG_EVERY:6.3f} "
                      f"| value {running_value/LOG_EVERY:7.5f} "
                      + (f"| wdl {running_wdl/LOG_EVERY:7.5f} " if model.dual else "")
                      + f"| {rate:5.1f} steps/s"
                      + (f" ({rate * batch * world:,.0f} pos/s)" if distributed else "")
                      + f" | {epochs:5.2f} epochs"
                      + (f" | lr {lr_at(step):.2e}" if schedule != "constant"
                         else ""))
                running_policy = running_value = running_wdl = 0.0
                last_log = time.time()

            if rank != 0:
                continue      # validation and checkpoints are rank 0's job

            if swa_model is not None and step >= swa_from and step % swa_every == 0:
                swa_model.update_parameters(model)

            if step % EVAL_EVERY == 0:
                match, error = assess(model, val_data, device, scale, batch, fit=wdl_fit)
                marker = ""
                if error < best_error:
                    best_error = error
                    save(best_path, with_opt=False)
                    marker = "   <- new best, saved"
                print(f"    validation: policy {match*100:.1f}%  "
                      f"value error {error:.4f}{marker}")
                if swa_model is not None and step >= swa_from:
                    save(f"{out_prefix}_swa.pt", with_opt=False,
                         state_override=swa_model.module.state_dict())
                if val_path:
                    match, error = assess(model, tail_val, device, scale, batch, fit=wdl_fit)
                    print(f"    held-out training data: policy {match*100:.1f}%  "
                          f"value error {error:.4f}")
                if arch != "cf6m" and uses_wdl:
                    net_ll, ref_ll = assess_results(model, tail_val, tail_res, device,
                                                    scale, batch, wdl_fit)
                    print(f"    game results, held out: log loss {net_ll:.4f} "
                          f"(the eval's own WDL: {ref_ll:.4f})")
                if extra_path:
                    match, error = assess(model, extra_val, device, scale, batch, fit=wdl_fit)
                    print(f"    extra validation: policy {match*100:.1f}%  "
                          f"value error {error:.4f}")
                last_log = time.time()

            if step % SAVE_EVERY == 0:
                save(latest_path, with_opt=True)

            if step in keep_steps:
                save(f"{out_prefix}_step{step}.pt", with_opt=False)
                print(f"    kept a copy: {out_prefix}_step{step}.pt")
            if (keep_epochs and steps_per_epoch
                    and step % steps_per_epoch == 0):
                epoch = step // steps_per_epoch
                save(f"{out_prefix}_ep{epoch}.pt", with_opt=False)
                print(f"    kept a copy: {out_prefix}_ep{epoch}.pt "
                      f"(end of epoch {epoch})")

    except KeyboardInterrupt:
        print("\nstopping...")

    if rank == 0:
        save(latest_path, with_opt=True)
        if swa_model is not None and step >= swa_from:
            save(f"{out_prefix}_swa.pt", with_opt=False,
                 state_override=swa_model.module.state_dict())
        print(f"saved at step {step:,}  (best value error {best_error:.4f})")
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
