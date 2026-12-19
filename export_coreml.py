"""
export_coreml.py - convert a v2 checkpoint to Core ML, for running the net
on the Mac's Neural Engine from v2cpp (--backend ane).

The Neural Engine computes in 16-bit floating point, so its outputs are
close to, not identical with, the PyTorch/MPS outputs: the MPS backend stays
the verified-identical one, and this is the fast option. The model is the
same BatchNorm-folded network search_v2.load builds.

The Neural Engine only takes the model at a fixed batch size: converted
with a set of allowed sizes (EnumeratedShapes), Core ML silently ran it on
the CPU at ~1,200 positions/s; at one fixed size it ran at ~9,100 (batch
48, M4 Pro, Oct 16). So one model is written per batch size in BATCHES,
into a folder, and the engine uses the smallest that fits, padding with
empty boards.

Usage:
    python export_coreml.py --ckpt checkpoints/mix_best.pt
        # writes checkpoints/mix_best.coreml/b1.mlpackage ... b48.mlpackage
    python export_coreml.py --ckpt X.pt --check
        # also compares against PyTorch and times both on this Mac
"""

import sys
import time

import numpy as np
import torch

import search_v2

BATCHES = [1, 8, 16, 32, 48]


def arg(name, default=None):
    if name in sys.argv:
        return sys.argv[sys.argv.index(name) + 1]
    return default


def main():
    import coremltools as ct

    ckpt_path = arg("--ckpt")
    if not ckpt_path:
        print(__doc__)
        sys.exit(1)
    out = arg("--out", ckpt_path[:-3] + ".coreml" if ckpt_path.endswith(".pt")
              else ckpt_path + ".coreml")
    import os
    os.makedirs(out, exist_ok=True)
    model, ckpt = search_v2.load(ckpt_path)
    model.cpu().eval()
    with torch.no_grad():
        traced = torch.jit.trace(model, torch.zeros(48, 17, 8, 8), check_trace=False)
    for b in BATCHES:
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name="planes", shape=(b, 17, 8, 8), dtype=np.float32)],
            outputs=[ct.TensorType(name="policy", dtype=np.float32),
                     ct.TensorType(name="value", dtype=np.float32)],
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
            minimum_deployment_target=ct.target.macOS13,
        )
        mlmodel.short_description = (f"Citrus v2 {ckpt.get('blocks', 12)}x"
                                     f"{ckpt.get('channels', 256)} step "
                                     f"{ckpt.get('step', 0)}, batch {b}")
        mlmodel.save(os.path.join(out, f"b{b}.mlpackage"))
    print(f"{ckpt_path} -> {out}/  (batches {BATCHES})")

    if "--check" in sys.argv:
        import chess
        from encoding_v2 import encode_boards
        rng = np.random.default_rng(0)
        boards = []
        while len(boards) < 48:
            b = chess.Board()
            for _ in range(int(rng.integers(0, 60))):
                moves = list(b.legal_moves)
                if not moves:
                    break
                b.push(moves[int(rng.integers(len(moves)))])
            if not b.is_game_over():
                boards.append(b)
        x = encode_boards(boards, np.float32).numpy()
        with torch.no_grad():
            tp, tv = model(torch.from_numpy(x))
        tp, tv = tp.numpy(), tv.numpy()
        ml = ct.models.MLModel(os.path.join(out, "b48.mlpackage"),
                               compute_units=ct.ComputeUnit.CPU_AND_NE)
        res = ml.predict({"planes": x})
        mp, mv = np.asarray(res["policy"]).reshape(48, -1), np.asarray(res["value"]).reshape(-1)
        same_top = (mp.argmax(1) == tp.argmax(1)).mean()
        print(f"vs PyTorch (CPU, float32): value max gap {np.abs(mv - tv).max():.4f}, "
              f"mean {np.abs(mv - tv).mean():.4f}; top policy move agrees {same_top:.0%}")
        for b in (1, 16, 48):
            xb = x[:b]
            ml = ct.models.MLModel(os.path.join(out, f"b{b}.mlpackage"),
                                   compute_units=ct.ComputeUnit.CPU_AND_NE)
            ml.predict({"planes": xb})
            n, t0 = 0, time.time()
            while time.time() - t0 < 2.0:
                ml.predict({"planes": xb}); n += 1
            print(f"  Core ML batch {b:2d}: {n * b / (time.time() - t0):7.0f} positions/s")


if __name__ == "__main__":
    main()
