#!/bin/bash
# loop/smoke2.sh: after the value-target fix. Rebuilds v2cpp_gl, labels 60k
# BT4-stream positions, checks the new value target's bias against the net's
# own value, then runs the learner 1,200 steps and watches the yardstick.
set -x
cd ~/chessbot/v2cpp_gl && make 2>&1 | tail -3 && cd ~/chessbot || exit 1
T=/tmp/UTORID/smoke2_$SLURM_JOB_ID; mkdir -p $T
./.venv/bin/python export_torchscript.py --ckpt checkpoints/l12wk_cos_final.pt --out $T/start.ts
loop/bin/stream_records --sources nnue/data/sources.txt --exclude test80-2023-08-aug --seed 11 2>/dev/null \
  | v2cpp_gl/v2cpp glabel --ckpt $T/start.ts --out-dir $T/labels --prefix s --sims 32 --m 16 \
    --trees 512 --chunk 30000 --report 30000 --limit 120000 --seed 11
./.venv/bin/python - $T/labels <<'EOF'
import sys, glob, numpy as np
from train_gumbel import LBL
L = np.concatenate([np.fromfile(f, dtype=LBL) for f in sorted(glob.glob(sys.argv[1] + "/*.glab"))])
v, nv = L["value"] / 32767, L["net_value"] / 32767
print(f"BIAS CHECK: {len(L)} labels; mean(target - net value) {np.mean(v - nv):+.4f}; "
      f"target lower in {np.mean(v < nv) * 100:.0f}%; mean |target - net| {np.mean(abs(v - nv)):.3f}; "
      f"corr {np.corrcoef(v, nv)[0, 1]:.3f}")
EOF
timeout 420 ./.venv/bin/python -u train_gumbel.py --init checkpoints/l12wk_cos_final.pt --labels $T/labels \
  --out $T/nets/gl --publish $T/pub.ts --batch 512 --min-labels 50000 --publish-every 200 \
  --max-reuse 100 --warmup 200 2>&1 | grep -E '"event"|^step|train_gumbel'
rm -rf $T
