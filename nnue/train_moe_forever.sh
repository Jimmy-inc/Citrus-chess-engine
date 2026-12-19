#!/bin/bash
# train_moe_forever.sh NAME [train_moe args...]: an open-ended committee run
# (WSD schedule) that keeps going until stopped with stop_run.sh NAME.
#
# Each job: builds, resumes from runs/NAME's latest checkpoint (or starts),
# trains until --max-hours (29 of the 30-hour limit), saves and exits. After
# it has trained healthily for 30 minutes it queues its own successor, which
# starts when it ends - so a broken build or a crash at start-up cannot loop.
# A file runs/NAME/STOP stops the chain.
#   sbatch -p general --gres=gpu:1 -c 4 --mem=24G --time=30:00:00 --open-mode=append \
#     -o ~/chessbot/logs/nnue_c2.out ~/chessbot/nnue/train_moe_forever.sh c2 ARGS
set -x
mkdir -p /tmp/UTORID
NAME=$1; shift
RUN=~/chessbot/nnue/runs/$NAME; mkdir -p $RUN
[ -f $RUN/STOP ] && { echo "$RUN/STOP exists: not starting"; exit 0; }
export RUSTUP_HOME=/tmp/UTORID/rustup CARGO_HOME=/tmp/UTORID/cargo CARGO_TARGET_DIR=/tmp/UTORID/nnue_target_moe
export CUDA_PATH=/usr/local/cuda-13.2 PATH=/tmp/UTORID/cargo/bin:/usr/local/cuda-13.2/bin:$PATH
[ -x $CARGO_HOME/bin/cargo ] || curl -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal > /tmp/UTORID/rustup.log 2>&1
cd ~/chessbot/nnue || exit 1
cargo build -q --release --features cuda --bin train_moe || exit 1
LAST=$(ls -d $RUN/$NAME-sb* 2>/dev/null | sed "s/.*-sb//" | sort -n | tail -1)
RES=""
[ -n "$LAST" ] && RES="--resume $RUN/$NAME-sb$LAST --start-sb $((LAST + 1))"
date; hostname; nvidia-smi --query-gpu=name --format=csv,noheader
$CARGO_TARGET_DIR/release/train_moe --name $NAME --out $RUN \
  --val ~/chessbot/nnue/data/val_aug23.txt --exclude test80-2023-08-aug \
  --schedule wsd --max-hours 29 $RES "$@" &
PID=$!
sleep 1800
if kill -0 $PID 2>/dev/null && [ ! -f $RUN/STOP ]; then
  NEXT=$(sbatch --parsable -p general --gres=gpu:1 -c 4 --mem=24G --time=30:00:00 --open-mode=append \
    --dependency=afterany:$SLURM_JOB_ID -J nnue_$NAME \
    --comment "Happy to free resources, email EMAIL" \
    -o ~/chessbot/logs/nnue_$NAME.out ~/chessbot/nnue/train_moe_forever.sh $NAME "$@")
  echo "queued successor $NEXT"
fi
wait $PID
echo "trainer exited with $? at $(date)"
