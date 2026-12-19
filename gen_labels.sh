#!/bin/bash
# gen_labels.sh - mix_best's search labelling positions for train_search.py.
#
# One Slurm array task per GPU; each runs PROCS `v2cpp label` processes on
# that GPU, each searching TREES positions in lockstep (2 x 16 was fastest on
# an A4000: one big network batch per round, GPU ~95% busy).
#
# The order over evals_d22.bin's training records (v2cpp's fixed
# pseudo-random permutation) is cut into blocks of BLOCK positions; block ID
# is order positions ID * BLOCK .. ID * BLOCK + BLOCK - 1 and always goes to
# data/searchlab/g<ID>.slab. A job owns the blocks FROM..TO; its process slot
# k = task * PROCS + p works through blocks FROM + k, FROM + k + S, ...
# (S = tasks x PROCS) up to TO, so its slots share its blocks between them.
# Two jobs running at once must own disjoint ranges, or two processes could
# write the same file. A block already finished is skipped in seconds; a
# partly done one resumes where it stopped.
#
# Since Oct 20: the main 7-GPU job owns blocks 0-29 (the default) and the
# extra 2-GPU job on coral13 owns 30-39.
#
#   sbatch -p general --gres gpu --cpus-per-task=4 --mem=12G --time=4-00:00:00 \
#     --array=0-6 -o logs/gen_%a.out gen_labels.sh [PROCS] [SIMS] [TREES] [FROM] [TO]
cd ~/chessbot || exit 1
PROCS=${1:-2}
SIMS=${2:-800}
TREES=${3:-16}
FROM=${4:-0}
TO=${5:-29}
BLOCK=5000000
TASK=${SLURM_ARRAY_TASK_ID:-0}
TASKS=${SLURM_ARRAY_TASK_COUNT:-1}
STRIDE=$((TASKS * PROCS))
RECORDS=$(( $(stat -c %s data/evals_d22.bin) / 72 ))
VAL=$(( RECORDS / 100 < 200000 ? RECORDS / 100 : 200000 ))
LAST=$(( (RECORDS - VAL - 1) / BLOCK ))          # highest block number
[ "$TO" -lt "$LAST" ] && LAST=$TO
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p data/searchlab
echo "gen_labels: task $TASK of $TASKS on $(hostname), GPU ${CUDA_VISIBLE_DEVICES:-?}, $PROCS processes x $TREES trees, $SIMS sims, blocks $FROM-$LAST, stride $STRIDE ($(date))"
for p in $(seq 0 $((PROCS - 1))); do
  (
    ID=$((FROM + TASK * PROCS + p))
    while [ "$ID" -le "$LAST" ]; do
      v2cpp/v2cpp label --ckpt checkpoints/mix_best.pt --evals data/evals_d22.bin \
        --sims "$SIMS" --trees "$TREES" --first $((ID * BLOCK)) --count $BLOCK \
        --out data/searchlab/g$ID.slab --report 2000 >> logs/gen_p$ID.out 2>&1
      ID=$((ID + STRIDE))
    done
  ) &
done
wait
echo "gen_labels: task $TASK finished its blocks ($(date))"
