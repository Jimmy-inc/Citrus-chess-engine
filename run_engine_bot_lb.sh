#!/bin/bash
# Launcher for v2cpp_lb/ (Dec 16): v2cpp_spr + Backend torch32/torch24/cuda2b32/cuda2b24 (lane batch 32 or 24;
# give a Checkpoint whose .pt2 was exported at that batch, e.g. cf6m_gate_eval_b32_fused.ts).
cd "$(dirname "$0")" || exit 1
export V2CPP_CUDA_GRAPH=1
export V2CPP_AOTI=1
exec v2cpp_lb/v2cpp "$@"
