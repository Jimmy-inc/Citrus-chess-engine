#!/bin/bash
# unc_match.sh POWER SEED GAMES [TAG]: Jimmy's uncertainty-scaled cpuct (Dec 8). The bot's
# net with the error output (cf6m_gate_eval_fused_err.ts), the bot's setup otherwise (CUDA
# graphs, one torch lane, cpuct 2.0), A at UncPower POWER against B at UncPower 0 (= the
# bot's engine, checked by unc_smoke.py), 0.5 s a move, engines restarted every pair.
# Factor clamp UNC_MIN..UNC_MAX (env, default 0.5..2.0), reference UncRef 0.00938.
cd ~/chessbot || exit 1
p=$1 seed=${2:-1} games=${3:-126} tag=${4:-unc}
net=${UNC_NET:-checkpoints/cf6m_gate_eval_fused_err.ts}
echo "== $(hostname) $(date) $net UncPower $p (clamp ${UNC_MIN:-0.5}..${UNC_MAX:-2.0}) vs 0, cpuct 2.0, seed $seed, $games games"
opt=Checkpoint=$net,Backend=torch,CPuct=2.0
exec ./.venv/bin/python -u uci_match.py \
  --a ./run_engine_unc.sh --a-opt "$opt,UncPower=$p,UncMin=${UNC_MIN:-0.5},UncMax=${UNC_MAX:-2.0}" \
  --b ./run_engine_unc.sh --b-opt "$opt,UncPower=0" \
  --time 0.5 --games "$games" --seed "$seed" --restart-every 1 \
  --pgn "data/${tag}_${p}_s$seed.pgn"
