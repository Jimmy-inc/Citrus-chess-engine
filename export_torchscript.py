"""
export_torchscript.py - save a v2 checkpoint as TorchScript for v2cpp, the
C++ copy of Citrus v2.

The model is loaded exactly as search_v2.load does (BatchNorm folded into
the convolutions, eval mode) and traced, so the C++ engine runs the same
operations through the same libtorch kernels on the same device as the
Python engine. The checkpoint's step, blocks and channels travel inside the
file, so the engine can report them the way uci_v2.py does.

Usage:
    python export_torchscript.py --ckpt checkpoints/mix_best.pt
        # writes checkpoints/mix_best.ts beside it
    python export_torchscript.py --ckpt X.pt --out Y.ts
"""

import json
import sys

import torch

import search_v2


def arg(name, default=None):
    if name in sys.argv:
        return sys.argv[sys.argv.index(name) + 1]
    return default


def main():
    ckpt_path = arg("--ckpt")
    if not ckpt_path:
        print(__doc__)
        sys.exit(1)
    out = arg("--out", ckpt_path[:-3] + ".ts" if ckpt_path.endswith(".pt")
              else ckpt_path + ".ts")
    model, ckpt = search_v2.load(ckpt_path)
    model.cpu().eval()
    example = torch.zeros(2, 17, 8, 8)
    with torch.no_grad():
        traced = torch.jit.trace(model, example, check_trace=False)
    meta = {"checkpoint": ckpt_path, "step": ckpt.get("step", 0),
            "blocks": ckpt.get("blocks", 12),
            "channels": ckpt.get("channels", 256)}
    traced.save(out, _extra_files={"meta.json": json.dumps(meta)})
    print(f"{ckpt_path} -> {out}  {meta}")


if __name__ == "__main__":
    main()
