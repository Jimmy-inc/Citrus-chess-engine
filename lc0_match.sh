#!/bin/bash
# lc0_match.sh TAG SEED GAMES: the Lichess bot's setup against Leela Chess Zero on
# the same GPU, one engine thinking at a time, 0.5 s a move, engines restarted every
# pair. Scores are from Citrus's side (A).
#   A: run_engine_bot_graph2.sh (v2cpp_graph2, CUDA graphs, one torch lane),
#      checkpoints/cf6m_gate_eval_fused.ts, CPuct 2.0 (the bot's config from Dec 3)
#   B: run_engine_lc0.sh (lc0 v0.32.1, BT4-it332, Lc0's default settings)
# Env: CITRUS_NET, CITRUS_CPUCT, LC0_OPT (extra lc0 UCI options, "Name=V,...").
#   sbatch -p general --gres gpu:1 -c 4 --mem=16G --time=6:00:00 \
#     -o logs/TAG_sSEED.out lc0_match.sh TAG SEED GAMES
cd ~/chessbot || exit 1
tag=$1 seed=${2:-1} games=${3:-126}
oa="Checkpoint=${CITRUS_NET:-checkpoints/cf6m_gate_eval_fused.ts},Backend=torch,CPuct=${CITRUS_CPUCT:-2.0}"
echo "== $(hostname) $(date) Citrus [$oa] vs Lc0 [$(basename "${LC0_NET:-BT4-it332}") ${LC0_OPT}], seed $seed, $games games"
exec ./.venv/bin/python -u uci_match.py \
  --a ./run_engine_bot_graph2.sh --a-opt "$oa" \
  --b ./run_engine_lc0.sh ${LC0_OPT:+--b-opt "$LC0_OPT"} \
  --time 0.5 --games "$games" --seed "$seed" --restart-every 1 \
  --pgn "data/${tag}_s$seed.pgn"
