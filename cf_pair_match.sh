#!/bin/bash
# cf_pair_match.sh A.ts B.ts TAG SEED GAMES: two transformer exports head to
# head, each in the bot's setup (run_engine_bot_graph.sh: v2cpp_graph with CUDA
# graphs, one torch lane, cpuct 2.5), 0.5 s a move, engines restarted every
# pair. Scores are from A's side.
# Optional env: LAUNCHER (default ./run_engine_bot_graph.sh), CPUCT_A / CPUCT_B
# (each side's CPuct; unset = the engine default, 2.5), BACKEND_A / BACKEND_B
# (each side's Backend; unset = torch; e.g. cuda2 on a 2-GPU job, Dec 9),
# OPT_A / OPT_B (more options for one side, e.g. Quiesce=1, Dec 10).
#   sbatch -p general --gres gpu:1 -c 4 --mem=16G --time=6:00:00 \
#     -o logs/TAG_sSEED.out cf_pair_match.sh A.ts B.ts TAG SEED GAMES
cd ~/chessbot || exit 1
a=$1 b=$2 tag=$3 seed=${4:-1} games=${5:-126} eng=${LAUNCHER:-./run_engine_bot_graph.sh}
oa="Checkpoint=$a,Backend=${BACKEND_A:-torch}${CPUCT_A:+,CPuct=$CPUCT_A}${OPT_A:+,$OPT_A}"
ob="Checkpoint=$b,Backend=${BACKEND_B:-torch}${CPUCT_B:+,CPuct=$CPUCT_B}${OPT_B:+,$OPT_B}"
echo "== $(hostname) $(date) [$eng] $a vs $b, seed $seed, $games games; A: $oa; B: $ob"
exec ./.venv/bin/python -u uci_match.py \
  --a "$eng" --a-opt "$oa" \
  --b "$eng" --b-opt "$ob" \
  --time 0.5 --games "$games" --seed "$seed" --restart-every 1 \
  --pgn "data/${tag}_s$seed.pgn"
