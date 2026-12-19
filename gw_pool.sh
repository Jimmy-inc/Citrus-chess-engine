#!/bin/bash
# A labelling worker for the gauntlet-engine games (see gw_prep.py): takes the
# first unit in data/gw/units.txt that is neither complete nor held by another
# worker, labels l10h5_best's positions in it with Stockfish 19 at depth 18
# (label_all.py resumes the unit's label file), and repeats. As wk12_pool.sh:
# a unit is held by a lock directory naming the holder's job (mkdir is atomic
# on NFS); a lock whose job has gone is taken over.
#
#   gw_pool.sh SLOT NSLOTS WORKERS     (wk12_ctl.sh submits these)
#
# Leaves data/gw/labels/pooldone_SLOT when nothing is left to take.
cd "$(dirname "$0")" || exit 1
slot=$1 workers=$3
L=data/gw/labels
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
    if ./.venv/bin/python -u label_all.py label --pgn "data/gw/${unit%_*}.pgn" \
        --out "$L/$unit.bin" --shard "${unit##*_}/24" --only l10h5_best \
        --workers "$workers" --engine ./stockfish19 --depth 18 < /dev/null; then
      touch "$L/$unit.complete"
    else
      failed="$failed$unit "
    fi
    rm -rf "$lock"
    break                                  # rescan: the list order is the priority
  done < data/gw/units.txt
  [ "$took" = 0 ] && break
done
touch "$L/pooldone_$slot"
echo "$(date '+%F %T') slot $slot: nothing left"
