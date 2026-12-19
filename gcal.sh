#!/bin/bash
# Calibration for the gauntlet-engine weakness data: what strength of each
# CCRL engine is an even match for Citrus (l10h5_best) at 800 simulations?
# One call plays one engine at several levels, one stream per level, all on
# the job's GPU:
#
#   gcal.sh ENGINE nodes|time SEED GAMES LEVEL [LEVEL...]
#   sbatch -p general --gres gpu -c 6 --mem=16G --time=4:00:00 \
#     -o logs/gcal_sf10.out --wrap "cd ~/chessbot && ./gcal.sh sf10 nodes 951 100 4000 16000 64000"
#
# ENGINE is a binary in engines/ (laser17 xiphos06 ethereal1275 sf8 sf9 sf10),
# one thread, 16 MB hash. LEVEL is nodes a move, or milliseconds a move for
# `time` - the engines with no node limit (Laser 1.7, Ethereal 12.75 and
# Xiphos 0.6 parse only depth and movetime). Xiphos subtracts a fixed 150 ms
# from every movetime (REDUCE_TIME in its uci.c), so it is sent LEVEL + 150.
# SF8 checks its node limit coarsely: 8,589 nodes for 1,000, 22,587 for 20,000,
# 51,224 for 50,000; the setting is calibrated, whatever it really searches.
#
# Writes data/gcal/ENGINE_LEVEL.pgn and logs/gcal_ENGINE_LEVEL.out. Keep the
# same SEED across levels (same openings, so the levels compare fairly) and
# use other seeds for the data games themselves.
cd "$(dirname "$0")" || exit 1
engine=$1 kind=$2 seed=$3 games=$4
shift 4
ckpt=${CKPT:-checkpoints/l10h5_best.pt}
sims=${SIMS:-800}
mkdir -p data/gcal logs
for level in "$@"; do
  if [ "$kind" = nodes ]; then
    limit=(--b-nodes "$level")
  else
    ms=$level
    [ "$engine" = xiphos06 ] && ms=$((level + 150))
    limit=(--time "$(awk -v m="$ms" 'BEGIN { printf "%.3f", m / 1000 }')")
  fi
  ./.venv/bin/python -u uci_match.py --a ./run_engine_v2cpp.sh --a-name citrus_$sims \
    --a-opt Checkpoint=$ckpt --a-nodes "$sims" \
    --b "engines/$engine" --b-name "${engine}_$level" --b-opt Threads=1,Hash=16 \
    "${limit[@]}" --games "$games" --seed "$seed" --net-evals a --restart-every 5 \
    --pgn "data/gcal/${engine}_$level.pgn" > "logs/gcal_${engine}_$level.out" 2>&1 &
done
wait
