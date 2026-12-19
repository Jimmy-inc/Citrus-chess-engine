#!/bin/bash
# Games for lich12's weakness dataset, one stream per call, for label_all.py
# --only lich12_final afterwards. Several streams share one GPU job:
#
#   sbatch ... --wrap "cd ~/chessbot && ./wk12_gen.sh mix_lo 1201 1500 1130 1600 mix &
#                      ./wk12_gen.sh self_eq 1401 750 1600 1600 self & wait"
#
# NAME SEED GAMES A_NODES B_NODES OPP
#   A is always lich12_final; OPP is mix (mix_best), self (lich12 again,
#   each opening once, since a deterministic engine against itself would
#   repeat the colour-swapped game) or sf (Stockfish 19, one thread; B_NODES
#   are its nodes). Writes data/wk12/NAME.pgn, log logs/wk12_NAME.out.
# Seeds must differ between streams, or deterministic engines replay the
# same games.
set -e
cd "$(dirname "$0")"
name=$1 seed=$2 games=$3 a_nodes=$4 b_nodes=$5 opp=$6
lich=checkpoints/lich12_final.pt
engine=./run_engine_v2cpp.sh
case $opp in
  mix)  b=(--b "$engine" --b-name mix_best --b-opt Checkpoint=checkpoints/mix_best.pt
           --net-evals ab --restart-every 3) ;;
  self) b=(--b "$engine" --b-name lich12_final --b-opt Checkpoint=$lich
           --net-evals ab --no-swap --restart-every 6) ;;
  sf)   b=(--b ./stockfish19 --b-name stockfish --b-opt Threads=1,Hash=16
           --net-evals a --restart-every 5) ;;
  *) echo "OPP is mix, self or sf"; exit 1 ;;
esac
mkdir -p data/wk12 logs
exec ./.venv/bin/python -u uci_match.py --a "$engine" --a-name lich12_final \
  --a-opt Checkpoint=$lich "${b[@]}" --a-nodes "$a_nodes" --b-nodes "$b_nodes" \
  --games "$games" --seed "$seed" --pgn "data/wk12/$name.pgn" \
  > "logs/wk12_$name.out" 2>&1
