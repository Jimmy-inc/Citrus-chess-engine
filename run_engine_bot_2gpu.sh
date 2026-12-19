#!/bin/bash
# Launcher for v2cpp_2gpu/ (v2cpp_graph2 + torch lanes on a chosen GPU, Dec 9):
# Backend cuda2 runs one lane on each of two GPUs, cuda2x2 two on each.
cd "$(dirname "$0")" || exit 1
export V2CPP_CUDA_GRAPH=1
exec v2cpp_2gpu/v2cpp "$@"
