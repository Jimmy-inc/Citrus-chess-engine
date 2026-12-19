#!/bin/bash
# loop/learner.sh: the Gumbel loop's learner (one GPU), resumed from
# loop/nets/gl_latest.pt when it exists. Submitted by loop/controller.py.
cd ~/chessbot || exit 1
echo "learner on $(hostname), job $SLURM_JOB_ID, $(date)"
exec ./.venv/bin/python -u train_gumbel.py --init checkpoints/l12wk_cos_final.pt \
  --labels loop/labels --out loop/nets/gl --publish loop/current.ts \
  --batch 512 --lr 1e-4 --warmup 2000 --single-pass \
  --min-labels 400000 --publish-every 5000 --keep-every 100000 ${LEARNER_ARGS:-}
