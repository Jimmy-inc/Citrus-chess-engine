#!/bin/bash
# bot_graph_check.sh: the bot's new setup (run_engine_bot_graph.sh,
# cf6m_swa_fused.ts, torch, CUDA graphs) through 4 games and a ponder cycle.
cd ~/chessbot || exit 1
echo "== $(hostname) $(date)"
echo "== ponder: go ponder -> ponderhit with a clock, 3 times"
{ echo uci; echo "setoption name Checkpoint value checkpoints/cf6m_swa_fused.ts"; echo "setoption name Backend value torch"
  echo "setoption name Ponder value true"; echo isready; m=""
  for pair in "e2e4 e7e5" "g1f3 b8c6" "f1b5 a7a6"; do
    set -- $pair
    echo "position startpos moves$m $1 $2"; echo "go ponder wtime 60000 btime 60000 winc 1000 binc 1000"; sleep 2
    echo "ponderhit"; sleep 4; m="$m $1 $2"
  done; echo quit; } | ./run_engine_bot_graph.sh 2>&1 | grep -E "^bestmove|error|not running|CUDA graph|carried|^info depth" | sed 's/ pv .*//' | tail -12
echo "== 4 games at 0.5 s against l12wk_cos (bot's old engine)"
./.venv/bin/python -u uci_match.py --a ./run_engine_bot_graph.sh --a-opt Checkpoint=checkpoints/cf6m_swa_fused.ts,Backend=torch \
  --b ./run_engine_v2cpp_new.sh --b-opt Checkpoint=checkpoints/l12wk_cos_final.pt,Backend=torch \
  --time 0.5 --games 4 --seed 3 --pgn data/bot_graph_check.pgn
grep -E "^\[(Result|Termination)" data/bot_graph_check.pgn | paste - -
echo "== done $(date)"
