"""
export_net.py - write a v2 checkpoint as a flat weight file for the C++
alpha-beta engine (abengine/).

BatchNorm is folded into the convolutions first (search_v2.fuse_batchnorm),
so the engine only needs convolutions, biases, ReLU and two small dense
layers. The policy lookup table (encoding_v2.MOVE_LOOKUP) is written too,
so the engine maps moves to policy outputs with exactly the table the net
was trained against rather than a re-derivation of it.

File layout, all little-endian:
    "CTRS"  magic
    int32   version (1), blocks, channels
    float32 tensors, in this order:
        stem conv  (C, 17, 3, 3), bias (C)
        per block: conv1 (C, C, 3, 3), bias (C), conv2 (C, C, 3, 3), bias (C)
        policy conv (C, C, 3, 3), bias (C); policy out (73, C), bias (73)
        value conv (8, C), bias (8); fc1 (256, 512), bias (256);
        fc2 (1, 256), bias (1)
    int16   MOVE_LOOKUP (64, 64, 6)

Usage:
    python export_net.py --ckpt checkpoints/pd_b2c64_rand_best.pt \\
        --out abengine/net.bin
    python export_net.py --ckpt ... --out ... --check FEN_FILE
        # also write reference outputs for abengine's 'evalcheck' test
"""

import struct
import sys

import chess
import numpy as np
import torch

import search_v2
from encoding_v2 import MOVE_LOOKUP, policy_indices


def arg(name, default=None):
    if name in sys.argv:
        return sys.argv[sys.argv.index(name) + 1]
    return default


def tensors(model):
    def conv(c):
        return [c.weight, c.bias]
    out = conv(model.stem[0])
    for block in model.blocks:
        out += conv(block.conv1) + conv(block.conv2)
    out += conv(model.policy[0]) + conv(model.policy[3])
    out += conv(model.value_conv[0])
    out += [model.value_fc[0].weight, model.value_fc[0].bias,
            model.value_fc[2].weight, model.value_fc[2].bias]
    return [t.detach().float().cpu().contiguous().numpy() for t in out]


def main():
    ckpt, out = arg("--ckpt"), arg("--out")
    if not ckpt or not out:
        print(__doc__)
        sys.exit(1)
    model, info = search_v2.load(ckpt)          # folded BatchNorm, eval mode
    model.cpu()
    blocks, channels = info.get("blocks", 12), info.get("channels", 256)
    with open(out, "wb") as f:
        f.write(b"CTRS")
        f.write(struct.pack("<3i", 1, blocks, channels))
        count = 0
        for t in tensors(model):
            f.write(t.astype("<f4").tobytes())
            count += t.size
        f.write(MOVE_LOOKUP.astype("<i2").tobytes())
    print(f"{ckpt} ({blocks}x{channels}): {count:,} weights -> {out}")

    fens_path = arg("--check")
    if fens_path:
        # Reference outputs: value and the softmaxed prior of every legal
        # move, from the same folded model the engine was given.
        device = torch.device("cpu")
        lines = []
        for fen in open(fens_path).read().split("\n"):
            if not fen.strip():
                continue
            board = chess.Board(fen)
            moves = list(board.generate_legal_moves())
            if not moves:
                continue
            kept, idx = policy_indices(board, moves)
            priors, values = search_v2.evaluate_leaves(
                model, [board], [idx], device)
            pairs = " ".join(f"{m.uci()}:{p:.6f}"
                             for m, p in zip(kept, priors[0]))
            lines.append(f"{fen}|{values[0]:.6f}|{pairs}")
        ref = out + ".check"
        open(ref, "w").write("\n".join(lines) + "\n")
        print(f"reference outputs for {len(lines)} positions -> {ref}")


if __name__ == "__main__":
    main()
