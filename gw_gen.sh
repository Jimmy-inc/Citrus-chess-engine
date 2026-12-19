#!/bin/bash
# Weakness-data games for l10h5_best (Nov 10): Citrus at 800 sims against one
# CCRL gauntlet engine at three strengths - weaker (x0.71), even, stronger
# (x1.41), from the calibration in gcal.sh (logs/gcal_*) - one stream per
# level, all on the job's GPU. Only Citrus's positions are labelled later
# (label_all.py --only l10h5_best).
#
#   gw_gen.sh ENGINE nodes|time GAMES SEED_BASE LOW EVEN HIGH
#   sbatch -p general --gres gpu -c 6 --mem=16G --time=14:00:00 \
#     -o logs/gw_sf10.job.out --wrap "cd ~/chessbot && ./gw_gen.sh sf10 nodes 3600 3110 15000 21500 30000"
#
# Levels as in gcal.sh: nodes a move, or ms a move for the engines without a
# node limit (Xiphos gets LEVEL + 150 ms, its own fixed margin). Each level
# uses seed SEED_BASE + 1, + 2, + 3 (fresh openings: calibration used 951
# and 952). Writes data/gw/ENGINE_LEVEL.pgn and logs/gw_ENGINE_LEVEL.out.
# Same engine build and settings as the calibration (run_engine_v2cpp.sh,
# default backend, solver on), so the levels hold.
cd "$(dirname "$0")" || exit 1
engine=$1 kind=$2 games=$3 base=$4
shift 4
mkdir -p data/gw logs
i=0
for level in "$@"; do
  i=$((i + 1))
  if [ "$kind" = nodes ]; then
    limit=(--b-nodes "$level")
  else
    ms=$level
    [ "$engine" = xiphos06 ] && ms=$((level + 150))
    limit=(--time "$(awk -v m="$ms" 'BEGIN { printf "%.3f", m / 1000 }')")
  fi
  ./.venv/bin/python -u uci_match.py --a ./run_engine_v2cpp.sh --a-name l10h5_best \
    --a-opt Checkpoint=checkpoints/l10h5_best.pt --a-nodes 800 \
    --b "engines/$engine" --b-name "${engine}_$level" --b-opt Threads=1,Hash=16 \
    "${limit[@]}" --games "$games" --seed $((base + i)) --net-evals a --restart-every 5 \
    --pgn "data/gw/${engine}_$level.pgn" > "logs/gw_${engine}_$level.out" 2>&1 &
done
wait
