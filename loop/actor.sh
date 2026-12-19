#!/bin/bash
# loop/actor.sh SLOT: one actor of the Gumbel loop, on one GPU.
#
# Streams BT4-relabelled positions (its share of the source files: file i
# when i % 12 == SLOT, so actors label different positions) into
# `v2cpp glabel`, which searches each with the current net (loop/current.ts,
# reloaded when the learner publishes) and writes label chunks to
# loop/labels/. Stateless: cancelling it loses at most one unfinished chunk.
# Started and stopped by loop/controller.py.
SLOT=${1:-0}
NSLOT=12
L=~/chessbot/loop
cd ~/chessbot || exit 1
mkdir -p /tmp/UTORID $L/labels $L/logs
SRC=/tmp/UTORID/gl_sources_$SLURM_JOB_ID.txt
grep -v '^\s*#' nnue/data/sources.txt | grep -v '^\s*$' | grep -v test80-2023-08-aug \
  | awk -v s=$SLOT -v n=$NSLOT '(NR - 1) % n == s' > $SRC
echo "actor slot $SLOT on $(hostname), job $SLURM_JOB_ID, $(wc -l < $SRC) source files, $(date)"
$L/bin/stream_records --sources $SRC --seed $SLURM_JOB_ID --streams 3 --decoders 2 \
    2> $L/logs/stream_$SLURM_JOB_ID.err \
  | v2cpp_gl/v2cpp glabel --ckpt $L/current.ts --out-dir $L/labels --prefix a$SLURM_JOB_ID \
    --sims ${SIMS:-32} --m 16 --trees ${TREES:-1024} --chunk 50000 --seed $SLURM_JOB_ID
rm -f $SRC
