#!/bin/bash
# Starts the labelling of the gauntlet-engine games once they are finished:
# gw_prep.py makes the work units, then wk12_ctl.sh (the wk12 controller,
# unchanged) keeps gw_pool.sh workers on every spare pair of cores, cancelling
# one when anyone's GPU job waits for resources (it resumes later). Up to 24
# workers of 2 cores. RESERVE=0: no cores are held back beside idle GPUs, as
# Jimmy chose for wk12 on Oct 31; others' GPU jobs rely on the yield rule.
#
#   sbatch -p general -c 1 --mem=2G --time=6-00:00:00 -J gwctl \
#     --dependency=afterany:GAME_JOBS -o logs/gwctl.out gw_label_start.sh
cd ~/chessbot || exit 1
./.venv/bin/python -u gw_prep.py || exit 1
RESERVE=0 NAME=gwpool CMD=gw_pool.sh DONE=data/gw/labels/pooldone_ ./wk12_ctl.sh
