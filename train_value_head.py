"""
train_value_head.py - a fresh value head for a trained Citrus net, trained on
Leela BT4's evaluations streamed from HuggingFace, with everything else frozen.

    python -u train_value_head.py --ckpt checkpoints/l12wk_cos_final.pt \\
        --out checkpoints/l12bt4v --steps 150000

What it does:

1. Starts the stream: nnue/stream_records (Rust) reads the relabelled Leela
   binpacks over HTTP and writes Citrus's 72-byte records to a pipe: every
   position (captures, checks, all plies) except those with no score, half
   of them kept at random, shuffled in a 4M-position buffer. The validation
   file's source (test80-2023-08-aug) is excluded, so the BT4 validation set
   below is unseen.

2. Calibrates the score scale. The binpacks store BT4's evals in Stockfish's
   internal units; Citrus learned tanh(cp / 400) on Lichess's centipawns.
   The search (cpuct, draw handling) was tuned on that scale, so the new
   head should speak it. S is chosen so that tanh(score / S) best matches
   the net's current value head over --calib positions (least squares over
   a grid); the target is then tanh(score / S).

3. Replaces the value head (value_conv + value_fc, same sizes) with freshly
   initialised layers and freezes everything else: stem, trunk, policy head,
   and their BatchNorm statistics (eval mode). The trunk runs under
   no_grad; only the head learns.

4. Trains with AdamW, lr --lr with --warmup, cosine to --lr-end, MSE on the
   tanh value (as train_v2.py), and reports value error (mean |error| of the
   tanh value, train_v2's measure) on three sets, for the old head and the
   new: the Lichess yardstick (evals_d22_valtail.bin, tanh(cp / 400): the
   number every earlier net has), its first 20,480 (train_v2's log figure),
   and 50,000 unseen BT4 positions (nnue/data/val_aug23.txt, tanh(score/S)).

Saves --out_best.pt (lowest BT4 validation error) and --out_final.pt in
train_v2's checkpoint format, so search_v2.load, export_torchscript.py and
the C++ engine take them unchanged. Same net, same speed: a match against
the original isolates what the new value head knows.
"""

import math
import os
import subprocess
import sys
import time

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from extract import PIECE_ID
from train_v2 import EVAL_RECORD, ChessNetV2, arg, head_sizes, to_device


def records_from_val(path, limit):
    """nnue/data/val_aug23.txt ("fen | score | result", white-relative) as records."""
    lines = open(path).read().splitlines()[:limit]
    recs = np.zeros(len(lines), dtype=EVAL_RECORD)
    for i, line in enumerate(lines):
        fen, score, _ = [x.strip() for x in line.split("|")]
        b = chess.Board(fen)
        p = recs["pieces"][i]
        for sq, pc in b.piece_map().items():
            p[sq] = PIECE_ID[(pc.piece_type, pc.color)]
        c = 0
        c |= 1 if b.has_kingside_castling_rights(chess.WHITE) else 0
        c |= 2 if b.has_queenside_castling_rights(chess.WHITE) else 0
        c |= 4 if b.has_kingside_castling_rights(chess.BLACK) else 0
        c |= 8 if b.has_queenside_castling_rights(chess.BLACK) else 0
        recs["stm"][i] = 1 if b.turn == chess.WHITE else 0
        recs["castling"][i] = c
        recs["ep"][i] = b.ep_square if b.ep_square is not None else -1
        s = int(score)
        recs["cp"][i] = s if b.turn == chess.WHITE else -s
    return recs


class Stream:
    """Fixed-size batches of records from stream_records' stdout."""

    def __init__(self, cmd):
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=1 << 24)

    def take(self, n):
        want = n * EVAL_RECORD.itemsize
        buf = bytearray()
        while len(buf) < want:
            chunk = self.proc.stdout.read(want - len(buf))
            if not chunk:
                sys.exit("stream_records ended unexpectedly")
            buf += chunk
        return np.frombuffer(bytes(buf), dtype=EVAL_RECORD)

    def close(self):
        self.proc.kill()


def trunk(model, x):
    return model.blocks(model.stem(x))


def head(model, h):
    return model.value_fc(model.value_conv(h).flatten(1)).squeeze(1)


@torch.no_grad()
def value_error(model, recs, device, scale, batch=2048):
    """Mean |value - tanh(cp / scale)| over recs."""
    err, n = 0.0, 0
    for i in range(0, len(recs), batch):
        x, _, target, _ = to_device(recs[i:i + batch], device, scale)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            v = head(model, trunk(model, x)).float()
        err += (v - target).abs().sum().item()
        n += len(x)
    return err / n


def main():
    ckpt_path = arg("--ckpt", "checkpoints/l12wk_cos_final.pt")
    out = arg("--out", "checkpoints/l12bt4v")
    steps = arg("--steps", 150_000, int)
    batch = arg("--batch", 1024, int)
    lr_max = arg("--lr", 1e-3, float)
    lr_end = arg("--lr-end", 1e-5, float)
    warmup = arg("--warmup", 1000, int)
    n_calib = arg("--calib", 200_000, int)
    eval_every = arg("--eval-every", 10_000, int)
    stream_bin = arg("--stream", os.path.expanduser("/tmp/UTORID/nnue_target_moe/release/stream_records"))
    seed = arg("--seed", 1, int)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    ck = torch.load(ckpt_path, map_location="cpu")
    model = ChessNetV2(ck["blocks"], ck["channels"], **head_sizes(ck["model"]))
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    sizes = head_sizes(ck["model"])
    print(f"{ckpt_path}: {ck['blocks']} x {ck['channels']}, step {ck.get('step')}, heads {sizes}")
    if sizes["wdl"] or sizes["dual"]:
        sys.exit("a tanh value head is expected")

    nnue_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nnue")
    stream = Stream([stream_bin, "--sources", os.path.join(nnue_dir, "data/sources.txt"),
                     "--exclude", "test80-2023-08-aug", "--seed", str(seed)])

    # 2. calibration against the current head
    t0 = time.time()
    calib = stream.take(n_calib)
    scores = calib["cp"].astype(np.float64)
    olds = []
    with torch.no_grad():
        for i in range(0, n_calib, 4096):
            x, _, _, _ = to_device(calib[i:i + 4096], device, 400.0)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                olds.append(head(model, trunk(model, x)).float().cpu().numpy())
    old = np.concatenate(olds).astype(np.float64)
    grid = np.arange(100, 8001, 10)
    mse = [np.mean((np.tanh(scores / s) - old) ** 2) for s in grid]
    S = float(grid[int(np.argmin(mse))])
    forced = arg("--scale", 0.0, float)      # --scale S: use this S instead of the fit
    if forced > 0:
        print(f"--scale {forced:.0f} given (least-squares fit would be {S:.0f})")
        S = forced
    if forced <= 0 and S >= grid[-1] - 10:
        sys.exit(f"calibration hit the grid's edge (S = {S:.0f}): widen the grid")
    corr = np.corrcoef(np.tanh(scores / S), old)[0, 1]
    # A second estimate: where the old head is neither near 0 nor saturated,
    # score / S should equal atanh(old), so S = median(score / atanh(old)).
    mid = (np.abs(old) > 0.1) & (np.abs(old) < 0.9) & (np.sign(scores) == np.sign(old))
    S2 = float(np.median(scores[mid] / np.arctanh(old[mid])))
    print(f"calibration on {n_calib:,} stream positions ({time.time() - t0:.0f} s): "
          f"S = {S:.0f} (least squares; mse {min(mse):.4f}, correlation {corr:.3f}); "
          f"cross-check median ratio S = {S2:.0f} over {mid.sum():,} positions; "
          f"median |score| {np.median(np.abs(scores)):.0f}")

    # validation sets
    yard = np.array(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r"))
    bt4 = records_from_val(os.path.join(nnue_dir, "data/val_aug23.txt"), 50_000)

    def report(tag):
        model.eval()
        y_all = value_error(model, yard, device, 400.0)
        y_first = value_error(model, yard[:20480], device, 400.0)
        b = value_error(model, bt4, device, S)
        print(f"{tag}: value error yardstick {y_all:.4f} (first 20,480: {y_first:.4f}) | "
              f"BT4 unseen {b:.4f}", flush=True)
        return b

    report("original head")

    # 3. fresh head, everything else frozen
    ch = ck["channels"]
    vc, vh = sizes["value_channels"], sizes["value_hidden"]
    model.value_conv = nn.Sequential(nn.Conv2d(ch, vc, 1, bias=False), nn.BatchNorm2d(vc), nn.ReLU()).to(device)
    model.value_fc = nn.Sequential(nn.Linear(vc * 64, vh), nn.ReLU(), nn.Linear(vh, 1), nn.Tanh()).to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    params = list(model.value_conv.parameters()) + list(model.value_fc.parameters())
    for p in params:
        p.requires_grad_(True)
    print(f"trainable: {sum(p.numel() for p in params):,} of {sum(p.numel() for p in model.parameters()):,} "
          f"parameters (value head only); target tanh(score / {S:.0f})")
    report("fresh head")
    opt = torch.optim.AdamW(params, lr=lr_max, weight_decay=1e-4)

    def save(path, step):
        torch.save({"model": model.state_dict(), "blocks": ck["blocks"], "channels": ch,
                    "encoding": "v2", "scale": 400.0, "step": step, "value_scale_S": S,
                    "init": ckpt_path, "note": "value head retrained on BT4 evals, rest frozen"}, path)

    best = float("inf")
    t0, run_loss = time.time(), 0.0
    for step in range(1, steps + 1):
        lr = lr_max * min(1.0, step / warmup)
        if step > warmup:
            t = (step - warmup) / max(1, steps - warmup)
            lr = lr_end + (lr_max - lr_end) * 0.5 * (1 + math.cos(math.pi * t))
        for g in opt.param_groups:
            g["lr"] = lr
        recs = stream.take(batch)
        x, _, target, _ = to_device(recs, device, S)
        model.eval()                      # frozen BatchNorms keep their statistics
        model.value_conv.train()          # the new head's BatchNorm learns
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h = trunk(model, x)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            v = head(model, h.float())
        loss = F.mse_loss(v.float(), target)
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
                save(out + "_best.pt", step)
            save(out + "_final.pt", step)
            t0 = time.time()
    stream.close()
    print(f"done: best BT4 value error {best:.4f}; {out}_best.pt, {out}_final.pt")


if __name__ == "__main__":
    main()
