#!/bin/bash
# sp/eval.sh SNAPSHOT.pt: the self-play loop's strength check. The snapshot
# (fused export) against the unchanged cf6m_swa_fused, 200 games at 800 nodes a
# side (about 45 Elo either way at 95%), both on run_engine_bot_graph2.sh.
# Submitted by the controller every few hours; results in sp/evals.txt.
SNAP=$1
cd ~/chessbot || exit 1
NAME=$(basename $SNAP .pt)
./.venv/bin/python chessformer_fast.py --ckpt $SNAP --fused --out sp/nets/${NAME}_fused.ts 2>&1 | grep -v -i warn | tail -2
./.venv/bin/python -u uci_match.py --a ./run_engine_bot_graph2.sh --a-opt Checkpoint=sp/nets/${NAME}_fused.ts,Backend=torch \
  --a-name $NAME --b ./run_engine_bot_graph2.sh --b-opt Checkpoint=checkpoints/cf6m_swa_fused.ts,Backend=torch \
  --b-name cf6m_swa --nodes 800 --games 200 --seed 1 --restart-every 5 --pgn sp/logs/eval_$NAME.pgn \
  | tee /dev/stderr | tail -1 | sed "s/^/$(date +%F\ %R) $NAME /" >> sp/evals.txt
rm -f sp/nets/${NAME}_fused.ts
