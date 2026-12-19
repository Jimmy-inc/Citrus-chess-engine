#!/bin/bash
# Launcher for v2cpp_q/ (v2cpp_2gpu + depth-1 quiescence, UCI option Quiesce, Dec 10).
cd "$(dirname "$0")" || exit 1
export V2CPP_CUDA_GRAPH=1
exec v2cpp_q/v2cpp "$@"
