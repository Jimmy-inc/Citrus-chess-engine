#!/bin/bash
# batch_sweep.sh: AOTI engine speed at lane batch B (Dec 16). For each B, a
# copy of the gate's .ts named cf6m_gate_eval_bB_fused.ts with its own .pt2
# at batch B, then v2cpp tree on bench40 with one lane torch:B.
cd ~/chessbot
export V2CPP_CUDA_GRAPH=1 V2CPP_AOTI=1
for B in ${BATCHES:-16 24 32 48 64}; do
  ts=checkpoints/cf6m_gate_eval_b${B}_fused.ts
  [ -e $ts ] || cp checkpoints/cf6m_gate_eval_fused.ts $ts
  [ -e ${ts%.ts}.pt2 ] || ./.venv/bin/python -u export_aoti.py --gate checkpoints/cf6m_gate_eval.pt --like $ts --batch $B
  echo "== batch $B"
  v2cpp_aoti/v2cpp tree data/bench40.fen ${SIMS:-20000} --solver --ckpt $ts --backend lanes:torch:$B 2>&1 >/tmp/bs_$$.out | grep -E "simulations a second|busy|search thread"
  md5sum /tmp/bs_$$.out | cut -c1-12; rm -f /tmp/bs_$$.out
done
