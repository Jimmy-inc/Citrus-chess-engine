#!/bin/bash
# Keeps wk12_label.sh shards running on spare cores without crowding out GPU
# users. Every 5 minutes, for each node of the partition:
#   - spare = idle cores, minus 2 if the node has an idle GPU (a GPU with no
#     free core is a GPU nobody else can use);
#   - each 2 spare cores take the next shard that has no job and is not done,
#     pinned to that node (nothing of ours waits in the queue grabbing cores).
# If any GPU job (anyone's) waits for resources, one of our shards on a node
# with an idle GPU is cancelled to make room; it resumes later from where it
# stopped. Exits when every shard has left its done marker.
#
#   sbatch -p general -c 1 --mem=1G --time=5-00:00:00 -J wk12ctl \
#       -o logs/wk12ctl.out --wrap "cd ~/chessbot && ./wk12_ctl.sh"
#
# RESERVE=0 ./wk12_ctl.sh keeps no cores back beside idle GPUs: others' GPU
# jobs then rely on the yield rule alone (up to 5 minutes' wait).
#
# NAME=wk12pool CMD=wk12_pool.sh DONE=data/wk12/labels/pooldone_ ./wk12_ctl.sh
# runs the pool workers of wk12_prep.py instead of the fixed shards.
cd "$(dirname "$0")" || exit 1
SHARDS=24 PER=2 RESERVE=${RESERVE:-2} PART=general
NAME=${NAME:-wk12lab} CMD=${CMD:-wk12_label.sh} DONE=${DONE:-data/wk12/labels/done_}
COMMENT="Happy to free resources, email EMAIL"

gpus_alloc() {      # GPUs in use on node $1, from its running jobs' requests
  # (this cluster's AllocTRES does not track GPUs): gres/gpu = 1, gres/gpu:2 = 2
  squeue -h -w "$1" -t R -o %b | awk '/gpu/ { n += ($0 ~ /:[0-9]+$/) ? substr($0, match($0, /[0-9]+$/)) : 1 }
    END { print n + 0 }'
}
gpus_total() {
  scontrol show node "$1" | grep -o 'Gres=gpu:[^ (]*' | grep -o '[0-9]*$' | grep . || echo 0
}
shard_job() {       # job id of shard $1, if queued or running
  squeue -h -u "$USER" -n "$NAME$1" -o %i | head -n 1
}

declare -A yields
while true; do
  left=0
  for ((i = 0; i < SHARDS; i++)); do
    [ -e "$DONE$i" ] || left=$((left + 1))
  done
  if [ "$left" = 0 ]; then echo "$(date '+%F %T') all shards done"; break; fi

  # Yield: a GPU job waiting for resources gets one of our shards' cores, up
  # to 4 shards per waiting job, so a job that cannot fit anyway (more GPUs
  # than any node has free) does not cancel our labelling for good.
  waiting=$(squeue -h -t PD -p "$PART" -o "%i %b %r" | grep gpu \
    | grep 'Resources\|Priority' | cut -d' ' -f1 | head -n 1)
  if [ -n "$waiting" ] && [ "${yields[$waiting]:-0}" -lt 4 ]; then
    for node in $(sinfo -h -N -p "$PART" -o %N); do
      [ "$(gpus_alloc "$node")" -lt "$(gpus_total "$node")" ] || continue
      victim=$(squeue -h -u "$USER" -w "$node" -t R -o "%i %j" | grep " $NAME" | head -n 1)
      if [ -n "$victim" ]; then
        echo "$(date '+%F %T') GPU job $waiting waiting: cancelling $victim on $node"
        scancel "${victim%% *}"
        yields[$waiting]=$(( ${yields[$waiting]:-0} + 1 ))
        break
      fi
    done
    sleep 300
    continue
  fi

  next=0
  for node in $(sinfo -h -N -p "$PART" -o "%N %T" | grep -v 'drain\|down' | cut -d' ' -f1); do
    idle=$(sinfo -h -n "$node" -p "$PART" -o %C | cut -d/ -f2)
    spare=$idle
    [ "$(gpus_alloc "$node")" -lt "$(gpus_total "$node")" ] && spare=$((idle - RESERVE))
    while [ "$spare" -ge "$PER" ]; do
      while [ "$next" -lt "$SHARDS" ] && { [ -e "$DONE$next" ] \
            || [ -n "$(shard_job "$next")" ]; }; do
        next=$((next + 1))
      done
      [ "$next" -lt "$SHARDS" ] || break 2
      sbatch -p "$PART" -w "$node" -c "$PER" --mem=4G --time=5-00:00:00 \
        -J "$NAME$next" --comment "$COMMENT" -o "logs/$NAME$next.out" \
        --open-mode=append --wrap "cd ~/chessbot && ./$CMD $next $SHARDS $PER" \
        | sed "s/^/$(date '+%F %T') shard $next on $node: /"
      next=$((next + 1))
      spare=$((spare - PER))
    done
  done
  sleep 300
done
