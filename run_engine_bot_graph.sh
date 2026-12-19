#!/bin/bash
# lichess-bot launcher from Nov 24: v2cpp_graph/ (the bot's v2cpp_bot/ code +
# the float16 fix for integer buffers + CUDA graphs for the torch lanes), with
# the graphs switched on. Set Checkpoint (a .pt or a .ts) and Backend "torch"
# in uci_options.
cd "$(dirname "$0")" || exit 1
export V2CPP_CUDA_GRAPH=1
exec v2cpp_graph/v2cpp "$@"
