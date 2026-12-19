#!/bin/bash
# stop_run.sh NAME: stops an open-ended run (train_moe_forever.sh) for good:
# no successor will start, and the running job and any queued successor are
# cancelled. Training since the last save (at most --save-every superbatches)
# is lost; the latest checkpoint stays in runs/NAME/ for the cool-down.
touch ~/chessbot/nnue/runs/$1/STOP
scancel -u $USER -n nnue_$1
sleep 2; squeue -u $USER -n nnue_$1
ls -d ~/chessbot/nnue/runs/$1/$1-sb* | sort -V | tail -1
