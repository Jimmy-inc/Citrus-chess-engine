#!/bin/bash
# Launcher for v2cpp_unc/ (Dec 8): v2cpp_graph2 + the UncPower option (cpuct scaled
# at each node by the net's predicted value error; needs an export with a third
# output, chessformer_fast.py --gate X.pt --fused --with-err). UncPower 0 = graph2.
cd "$(dirname "$0")" || exit 1
export V2CPP_CUDA_GRAPH=1
exec v2cpp_unc/v2cpp "$@"
