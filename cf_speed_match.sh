#!/bin/bash
# cf_speed_match.sh SEED GAMES: what the CUDA-graph engine is worth. The same
# net, cf6m_swa, at 0.5 s a move: A = cf6m_swa_fused.ts on v2cpp_graph with
# CUDA graphs (the bot's setup from Nov 24), B = cf6m_swa.pt plain TorchScript
# on v2cpp_bot (the bot's setup of Nov 23). One torch lane each; engines
# restarted every game, as lichess-bot starts a fresh engine per game.
#   sbatch -p general --gres gpu:1 -c 4 --mem=16G --time=6:00:00 \
#     -o logs/cf_speed_05s_sSEED.out cf_speed_match.sh SEED GAMES
cd ~/chessbot || exit 1
seed=${1:-1} games=${2:-125}
echo "== $(hostname) $(date) seed $seed, $games games"
exec ./.venv/bin/python -u uci_match.py \
  --a ./run_engine_bot_graph.sh --a-opt Checkpoint=checkpoints/cf6m_swa_fused.ts,Backend=torch \
  --b ./run_engine_v2cpp_new.sh --b-opt Checkpoint=checkpoints/cf6m_swa.pt,Backend=torch \
  --time 0.5 --games "$games" --seed "$seed" --restart-every 1 \
  --pgn "data/cf_speed_05s_s$seed.pgn"
