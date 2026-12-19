#!/bin/bash
# Launcher for Leela Chess Zero (Dec 4): ~/lc0/src/build/release/lc0, v0.32.1 built
# from source on the cluster (plain CUDA backend, sm_86, no cuDNN), with the net
# Leela recommends for strong play, BT4-it332 (BT4-1024x15x32h-swa-6147500-
# policytune-332). LC0_NET overrides the net. Extra arguments go to lc0.
export LD_LIBRARY_PATH=/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
exec "$HOME/lc0/src/build/release/lc0" --weights="${LC0_NET:-$HOME/lc0/nets/BT4-it332.pb.gz}" "$@"
