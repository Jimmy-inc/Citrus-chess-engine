#!/bin/bash
# loop/eval.sh SNAPSHOT.pt: the loop's strength check. The snapshot against
# the unchanged l12wk_cos, 200 games at 800 nodes a side (about 45 Elo either
# way at 95%), same engine and settings for both. Submitted by the controller
# every few hours; results in loop/logs/eval_<job>.out and loop/evals.txt.
SNAP=$1
cd ~/chessbot || exit 1
./.venv/bin/python export_torchscript.py --ckpt $SNAP || exit 1
NAME=$(basename $SNAP .pt)
./.venv/bin/python -u uci_match.py --a ./run_engine_v2cpp_new.sh --a-opt Checkpoint=$SNAP,Backend=torch \
  --a-name $NAME --b ./run_engine_v2cpp_new.sh --b-opt Checkpoint=checkpoints/l12wk_cos_final.pt,Backend=torch \
  --b-name l12wk_cos --nodes 800 --games 200 --seed 1 --restart-every 5 --pgn loop/logs/eval_$NAME.pgn \
  | tee /dev/stderr | tail -1 | sed "s/^/$(date +%F\ %R) $NAME /" >> loop/evals.txt
rm -f ${SNAP%.pt}.ts
