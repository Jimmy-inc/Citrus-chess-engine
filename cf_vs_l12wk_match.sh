#!/bin/bash
# cf_vs_l12wk_match.sh SEED GAMES: the transformer as the bot runs it from
# Nov 24 (A: cf6m_swa_fused.ts, v2cpp_graph with CUDA graphs, one torch lane)
# against l12wk_cos as the bot ran it until Nov 20 (B: v2cpp_bot, torch, one
# lane), 0.5 s a move, engines restarted every pair (lichess-bot starts a
# fresh engine per game).
#   sbatch -p general --gres gpu:1 -c 4 --mem=16G --time=6:00:00 \
#     -o logs/cf_vs_l12wk_05s_sSEED.out cf_vs_l12wk_match.sh SEED GAMES
cd ~/chessbot || exit 1
seed=${1:-1} games=${2:-126}
echo "== $(hostname) $(date) seed $seed, $games games"
exec ./.venv/bin/python -u uci_match.py \
  --a ./run_engine_bot_graph.sh --a-opt Checkpoint=checkpoints/cf6m_swa_fused.ts,Backend=torch \
  --b ./run_engine_v2cpp_new.sh --b-opt Checkpoint=checkpoints/l12wk_cos_final.pt,Backend=torch \
  --time 0.5 --games "$games" --seed "$seed" --restart-every 1 \
  --pgn "data/cf_vs_l12wk_05s_s$seed.pgn"
