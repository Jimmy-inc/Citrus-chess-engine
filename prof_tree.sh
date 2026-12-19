#!/bin/bash
# prof_tree.sh BINARY BACKEND [SIMS]: tree search speed on data/bench40.fen, the bot net
cd ~/chessbot
export V2CPP_CUDA_GRAPH=1
$1 tree data/bench40.fen ${3:-20000} --solver --ckpt checkpoints/cf6m_gate_eval_fused.ts --backend $2 > /tmp/prof_$$.out
md5sum /tmp/prof_$$.out | cut -c1-12; rm -f /tmp/prof_$$.out
