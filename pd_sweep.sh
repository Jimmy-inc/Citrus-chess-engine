#!/bin/bash
# One task of the prune-and-distill sweep: four student shapes, each
# pruned from mix_best and from random weights (the control).
# Submit as a throttled array, e.g. 4 GPUs at a time:
#   sbatch -p general --gres gpu --cpus-per-task=1 --mem=16G --time=4:00:00 \
#     --exclude=coral13 --array=0-7%4 -o logs/pd_%a.out pd_sweep.sh
SHAPES=(1x32 2x64 4x64 2x128)
INITS=(prune random)
t=${SLURM_ARRAY_TASK_ID:?run as an array task}
shape=${SHAPES[t / 2]}
init=${INITS[t % 2]}
blocks=${shape%x*}
channels=${shape#*x}
suffix=$([ "$init" = random ] && echo _rand)

cd ~/chessbot || exit 1
exec ./.venv/bin/python -u prune_distill.py --teacher checkpoints/mix_best.pt \
    --data data/evals_d22.bin --blocks "$blocks" --channels "$channels" \
    --init "$init" --steps 100000 --out "checkpoints/pd_b${blocks}c${channels}${suffix}"
