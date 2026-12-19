#!/bin/bash
# Launcher for v2cpp_qh/ (v2cpp_q + Quiesce 2, the capture-value head, Dec 11).
cd "$(dirname "$0")" || exit 1
export V2CPP_CUDA_GRAPH=1
exec v2cpp_qh/v2cpp "$@"
