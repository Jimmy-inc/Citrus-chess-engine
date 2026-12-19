#!/bin/bash
# sp/actor.sh SLOT: one actor of the self-play loop (Nov 30), on one GPU.
#
# Streams BT4-relabelled positions (its share of the source files: file i
# when i % 12 == SLOT) into `v2cpp_sp plabel`, which searches each with the
# current net (sp/current.ts, re-read when the learner publishes) at 800
# simulations of ordinary PUCT, the srch24 recipe, and writes label chunks
# (visit distribution + root search value) to sp/labels/. Stateless: cancelling
# it loses at most one unfinished chunk. Started and stopped by sp/controller.py.
SLOT=${1:-0}
NSLOT=12
L=~/chessbot/sp
cd ~/chessbot || exit 1
mkdir -p /tmp/UTORID $L/labels $L/logs
SRC=/tmp/UTORID/sp_sources_$SLURM_JOB_ID.txt
grep -v '^\s*#' nnue/data/sources.txt | grep -v '^\s*$' | grep -v test80-2023-08-aug \
  | awk -v s=$SLOT -v n=$NSLOT '(NR - 1) % n == s' > $SRC
echo "actor slot $SLOT on $(hostname), job $SLURM_JOB_ID, $(wc -l < $SRC) source files, $(date)"
nnue/bin/stream_records --sources $SRC --seed $SLURM_JOB_ID --streams 2 --decoders 2 \
    2> $L/logs/stream_$SLURM_JOB_ID.err \
  | v2cpp_sp/v2cpp plabel --ckpt $L/current.ts --out-dir $L/labels --prefix a$SLURM_JOB_ID \
    --sims ${SIMS:-800} --trees ${TREES:-48} --chunk 20000 --report 2000
rm -f $SRC
