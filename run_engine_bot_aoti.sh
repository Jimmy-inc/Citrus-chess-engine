#!/bin/bash
# Launcher for v2cpp_aoti/ (Dec 14): v2cpp_2gpu + torch lanes running the net
# compiled by AOTInductor (X.pt2 beside the X.ts given as Checkpoint;
# export_aoti.py), recorded in a CUDA graph per lane. ~1.2x the nodes/s.
cd "$(dirname "$0")" || exit 1
export V2CPP_CUDA_GRAPH=1
export V2CPP_AOTI=1
exec v2cpp_aoti/v2cpp "$@"
