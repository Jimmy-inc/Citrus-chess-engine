#!/bin/bash
# A labelling worker for the wk12 pool (see wk12_prep.py): takes the first
# unit in data/wk12/units.txt that is neither complete nor held by another
# worker, labels it with label_all.py (which resumes the unit's label file),
# and repeats. A unit is held by a lock directory naming the holder's job;
# mkdir is atomic on NFS, unlike flock. A lock whose job has gone (a worker
# cancelled to make room for a GPU job) is taken over.
#
#   wk12_pool.sh SLOT NSLOTS WORKERS     (wk12_ctl.sh submits these)
#
# Leaves data/wk12/labels/pooldone_SLOT when nothing is left to take.
cd "$(dirname "$0")" || exit 1
slot=$1 workers=$3
L=data/wk12/labels
failed=" "
while true; do
  took=0
  while read -r unit; do
    [ -e "$L/$unit.complete" ] && continue
    case "$failed" in *" $unit "*) continue ;; esac
    lock=$L/$unit.lockdir
    if ! mkdir "$lock" 2>/dev/null; then
      holder=$(cat "$lock/job" 2>/dev/null)
      if [ -n "$holder" ] && squeue -h -j "$holder" 2>/dev/null | grep -q .; then
        continue
      fi
      rm -rf "$lock"                       # stale: its job is gone
      mkdir "$lock" 2>/dev/null || continue
    fi
    echo "$SLURM_JOB_ID" > "$lock/job"
    [ -e "$L/$unit.complete" ] && { rm -rf "$lock"; continue; }
    took=1
    echo "$(date '+%F %T') slot $slot: $unit"
    if ./.venv/bin/python -u label_all.py label --pgn "data/wk12/snap/$unit.pgn" \
        --out "$L/$unit.bin" --shard "${unit##*_}/24" --only lich12_final \
        --workers "$workers" --engine ./stockfish19 --depth 18 < /dev/null; then
      touch "$L/$unit.complete"
    else
      failed="$failed$unit "
    fi
    rm -rf "$lock"
    break                                  # rescan: the list order is the priority
  done < data/wk12/units.txt
  [ "$took" = 0 ] && break
done
touch "$L/pooldone_$slot"
echo "$(date '+%F %T') slot $slot: nothing left"
