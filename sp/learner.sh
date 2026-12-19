#!/bin/bash
# sp/learner.sh: the self-play loop's learner (one GPU), resumed from
# sp/nets/sp_latest.pt when it exists. Submitted by sp/controller.py.
# srch24's recipe on cf6m_swa (Jimmy, Nov 30): soft target = the 800-sim visit
# distribution, value = the search's root value only; batch 512, max reuse 8,
# min 2M labels before training; lr 1e-4 (not srch24's 5e-4: a trained net),
# 2k warmup, constant. Publishes sp/current.ts every 5,000 steps.
cd ~/chessbot || exit 1
echo "learner on $(hostname), job $SLURM_JOB_ID, $(date)"
exec ./.venv/bin/python -u train_gumbel.py --init checkpoints/cf6m_swa.pt \
  --labels sp/labels --out sp/nets/sp --publish sp/current.ts \
  --batch 512 --lr 1e-4 --warmup 2000 --max-reuse 8 --window 12000000 \
  --min-labels ${MIN_LABELS:-2000000} --publish-every 5000 --keep-every 50000 ${LEARNER_ARGS:-}
