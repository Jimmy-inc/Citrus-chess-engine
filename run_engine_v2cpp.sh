#!/bin/bash
# Launcher for the C++ Citrus v2 (v2cpp/), for lichess-bot or any UCI GUI.
# Same options as run_engine_v2.sh; the Checkpoint option takes the .pt path
# and loads the TorchScript copy beside it:
#   python export_torchscript.py --ckpt checkpoints/mix_best.pt
cd "$(dirname "$0")" || exit 1
exec v2cpp/v2cpp "$@"
