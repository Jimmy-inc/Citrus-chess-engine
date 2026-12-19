#!/bin/bash
# pd_final.sh NAME...: for each finished prune_distill run, a weights-only
# checkpoints/NAME_final.pt from NAME_latest.pt (the step-200,000 net), then
# delete the resumable _latest (weights + AdamW state, ~3x the size) and
# export the final net to TorchScript for the C++ engine.
cd ~/chessbot || exit 1
for n in "$@"; do
  if [ -f "checkpoints/${n}_latest.pt" ]; then
    ./.venv/bin/python - "$n" <<'PY' || exit 1
import sys, torch
n = sys.argv[1]
b = torch.load(f"checkpoints/{n}_latest.pt", map_location="cpu", weights_only=False)
b.pop("opt", None)
torch.save(b, f"checkpoints/{n}_final.pt")
print(f"checkpoints/{n}_final.pt: step {b['step']}")
PY
    rm -f "checkpoints/${n}_latest.pt"
  fi
  ./.venv/bin/python export_torchscript.py --ckpt "checkpoints/${n}_final.pt" 2>&1 | grep -v -i warn || exit 1
done
