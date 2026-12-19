#!/bin/bash
# cf_cpuct.sh CPUCT SEED GAMES [NET.ts] [TAG]: cpuct for a transformer export as the bot
# runs it (v2cpp_graph + CUDA graphs, one torch lane), A at CPUCT against B at 2.5 (the
# default), 0.5 s a move, engines restarted every pair. NET defaults to cf6m_swa_fused.ts;
# TAG (default cf_cpuct) names the PGN data/TAG_C_sSEED.pgn.
#   sbatch -p general --gres gpu:1 -c 4 --mem=16G --time=6:00:00 \
#     -o logs/TAG_C_sSEED.out cf_cpuct.sh C SEED GAMES [NET.ts] [TAG]
cd ~/chessbot || exit 1
c=$1 seed=${2:-1} games=${3:-126} net=${4:-checkpoints/cf6m_swa_fused.ts} tag=${5:-cf_cpuct}
echo "== $(hostname) $(date) $net cpuct $c vs 2.5, seed $seed, $games games"
opt=Checkpoint=$net,Backend=torch
exec ./.venv/bin/python -u uci_match.py \
  --a ${LAUNCHER:-./run_engine_bot_graph.sh} --a-opt "$opt,CPuct=$c" \
  --b ${LAUNCHER:-./run_engine_bot_graph.sh} --b-opt "$opt,CPuct=2.5" \
  --time 0.5 --games "$games" --seed "$seed" --restart-every 1 \
  --pgn "data/${tag}_${c}_s$seed.pgn"
