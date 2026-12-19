#!/bin/bash
# loop/smoke.sh: one-GPU test of the loop's pieces before it runs for real.
#   1. labelling speed: the BT4 stream into glabel, trees 512 and 1024
#   2. the learner on those labels, BatchNorm frozen vs trained, at batch 512,
#      to see how fast each moves the value away from the Lichess yardstick
set -x
cd ~/chessbot || exit 1
T=/tmp/UTORID/smoke_$SLURM_JOB_ID; mkdir -p $T
./.venv/bin/python export_torchscript.py --ckpt checkpoints/l12wk_cos_final.pt --out $T/start.ts
for trees in 512 1024; do
  loop/bin/stream_records --sources nnue/data/sources.txt --exclude test80-2023-08-aug --seed $trees 2>/dev/null \
    | v2cpp_gl/v2cpp glabel --ckpt $T/start.ts --out-dir $T/lab$trees --prefix s$trees --sims 32 --m 16 \
      --trees $trees --chunk 25000 --report 10000 --limit 60000 --seed $trees
done
ls -la $T/lab512 $T/lab1024
mkdir -p $T/labels && cp $T/lab512/*.glab $T/lab1024/*.glab $T/labels/
for cfg in "frozen:" "trained:--bn-train"; do
  name=${cfg%%:*}; flags=${cfg#*:}
  echo "== learner, BatchNorm $name"
  timeout 300 ./.venv/bin/python -u train_gumbel.py --init checkpoints/l12wk_cos_final.pt --labels $T/labels \
    --out $T/nets_$name/gl --publish $T/pub_$name.ts --batch 512 --min-labels 50000 --publish-every 200 \
    --max-reuse 100 --warmup 200 $flags 2>&1 | grep -E '"event"|^step|train_gumbel'
done
rm -rf $T
