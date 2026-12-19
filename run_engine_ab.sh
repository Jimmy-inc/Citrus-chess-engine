#!/bin/bash
# Launcher for the compiled alpha-beta engine, for lichess-bot or any UCI GUI.
# It plays whatever net was last exported to abengine/net.bin:
#   python export_net.py --ckpt checkpoints/NET.pt --out abengine/net.bin
cd "$(dirname "$0")" || exit 1
exec abengine/citrus_ab --weights abengine/net.bin "$@"
