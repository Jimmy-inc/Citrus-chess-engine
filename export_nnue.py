"""
export_nnue.py - write a train_nnue.py checkpoint as integer weights for the
C++ engine (abengine/nnue.h), plus a reference file to check it against.

Quantisation, as bullet and most NNUE engines do it:

  feature transformer  weights and bias x QA (255), int16. The accumulator
                       is then QA x the float one, and clamping it to 0..QA
                       is the float clamp to 0..1
  output layer         weights x QB (64), int16 (they were clipped to
                       +-127/64 in training, so they fit int8 too); bias x
                       QA x QB, int32
  evaluation           sum of clamp(acc, 0, QA)^2 x w over both halves,
                       divided by QA, plus the bias: QA x QB x y. Times K
                       and divided by QA x QB: centipawns. Divisions
                       truncate toward zero, as C++ integer division does

File layout, little-endian:
    "CNUE"  magic
    int32   version (1), hidden H, K
    int16   ft weights (768, H), row per feature
    int16   ft bias (H)
    int16   output weights (2H): side to move's half, then the other side's
    int32   output bias

The check file has one position a line: FEN | integer eval (what the engine
must print exactly) | float eval of the PyTorch model (to see what
quantisation costs). Positions come from --positions (eval records).

Usage:
    python export_nnue.py --ckpt checkpoints/nnue256_latest.pt \\
        --out abengine/nnue256.nnue --positions data/evals_d22_valtail.bin
"""

import struct
import sys

import numpy as np
import torch

from mine_hard import board_of
from train_nnue import NNUE, QA, QB, features
from train_v2 import EVAL_RECORD


def arg(name, default=None, cast=str):
    if name in sys.argv:
        return cast(sys.argv[sys.argv.index(name) + 1])
    return default


def tdiv(a, b):
    """Integer division truncating toward zero, like C++."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


def main():
    ckpt, out = arg("--ckpt"), arg("--out")
    if not ckpt or not out:
        print(__doc__)
        sys.exit(1)
    blob = torch.load(ckpt, map_location="cpu")
    H, K = blob["hidden"], int(round(blob["K"]))
    model = NNUE(H)
    model.load_state_dict(blob["model"])
    model.eval()

    ft = model.ft.detach().numpy()[:768].astype(np.float64)
    fb = model.ft_bias.detach().numpy().astype(np.float64)
    ow = model.out.weight.detach().numpy()[0].astype(np.float64)
    ob = float(model.out.bias.detach()[0])
    ft_q = np.round(ft * QA).astype(np.int64)
    fb_q = np.round(fb * QA).astype(np.int64)
    ow_q = np.round(ow * QB).astype(np.int64)
    ob_q = int(round(ob * QA * QB))
    print(f"{ckpt}: step {blob['step']:,}, H {H}, K {K}, wdl {blob.get('wdl')}")
    print(f"  ft weights x{QA}: max |w| {np.abs(ft_q).max()} (int16 limit 32767); "
          f"output weights x{QB}: max |w| {np.abs(ow_q).max()} (int8 limit 127)")
    if np.abs(ft_q).max() > 32767 or np.abs(fb_q).max() > 32767 or np.abs(ow_q).max() > 127:
        sys.exit("weights do not fit their integer types")

    with open(out, "wb") as f:
        f.write(b"CNUE")
        f.write(struct.pack("<3i", 1, H, K))
        f.write(ft_q.astype("<i2").tobytes())
        f.write(fb_q.astype("<i2").tobytes())
        f.write(ow_q.astype("<i2").tobytes())
        f.write(struct.pack("<i", ob_q))
    print(f"wrote {out}")

    pos_path = arg("--positions")
    if not pos_path:
        return
    n = arg("--n", 2000, int)
    recs = np.array(np.memmap(pos_path, dtype=EVAL_RECORD, mode="r")[:n])
    pieces, stm = torch.from_numpy(recs["pieces"]), torch.from_numpy(recs["stm"])
    with torch.no_grad():
        y = model(pieces, stm).numpy().astype(np.float64)
    us, them = (t.numpy() for t in features(pieces, stm))
    widest = 0
    lines, gaps = [], []
    for i, r in enumerate(recs):
        halves = []
        for idx in (us[i], them[i]):
            acc = fb_q + ft_q[idx[idx != 768]].sum(0)
            widest = max(widest, int(np.abs(acc).max()))
            halves.append(np.clip(acc, 0, QA) ** 2)
        s = int((halves[0] * ow_q[:H]).sum() + (halves[1] * ow_q[H:]).sum())
        cp_int = tdiv((tdiv(s, QA) + ob_q) * K, QA * QB)
        cp_float = y[i] * K
        gaps.append(abs(cp_int - cp_float))
        lines.append(f"{board_of(r).fen()}|{cp_int}|{cp_float:.2f}")
    with open(out + ".check", "w") as f:
        f.write("\n".join(lines) + "\n")
    gaps = np.array(gaps)
    print(f"  accumulator: widest |value| {widest} (int16 limit 32767)")
    print(f"  quantised vs float on {len(recs):,} positions: mean gap {gaps.mean():.2f} cp, "
          f"max {gaps.max():.2f} cp")
    print(f"wrote {out}.check")


if __name__ == "__main__":
    main()
