#!/bin/bash
# gate3_pipeline.sh: after the Incipit head (job 4494) - Incipit gate-training positions,
# the three three-head mixers (train_gate3_cf.py: hier, res3, sf3), their fused exports,
# and a first-search check of each export in the bot's engine.
#   sbatch -p general --gres gpu:1 -c 8 --mem=40G --time=3:00:00 -o logs/gate3_pipeline.out gate3_pipeline.sh [smoke]
set -e
cd ~/chessbot
echo "== $(hostname) $(date) $1"
if [ "$1" = smoke ]; then
  ./.venv/bin/python -u train_gate3_cf.py --ckpt checkpoints/cf6m_inch_final.pt --inc data/incipit/inc_val.bin \
    --limit 20000 --epochs 1 --out checkpoints/smoke_g3
  for d in hier res3 sf3; do ./.venv/bin/python chessformer_fast.py --gate3 checkpoints/smoke_g3_$d.pt --fused 2>&1 | grep -v Warn | grep -v warn; done
  rm -f checkpoints/smoke_g3_*
  exit 0
fi
T=/tmp/UTORID/incipit; mkdir -p $T
if [ ! -s data/incipit/inc_gate.bin ]; then
  [ -s $T/cb15_20.vf ] || curl -sfL -o $T/cb15_20.vf https://huggingface.co/datasets/adamtwiss/incipit-data/resolve/main/cal2/cb15/cb15_20.vf
  ./.venv/bin/python convert_incipit.py $T/cb15_20 $T/cb15_20.vf
  ./.venv/bin/python - <<'PY'
import numpy as np
from train_v2 import EVAL_RECORD
r = np.fromfile("/tmp/UTORID/incipit/cb15_20.bin", dtype=EVAL_RECORD)
s = np.fromfile("/tmp/UTORID/incipit/cb15_20.result", dtype=np.int8)
assert len(r) == len(s)
r[::5].tofile("data/incipit/inc_gate.bin"); s[::5].tofile("data/incipit/inc_gate.result")
print(f"Incipit gate set: every 5th of {len(r):,} kept positions of cb15_20 -> {len(r[::5]):,}")
PY
fi
./.venv/bin/python -u train_gate3_cf.py --ckpt checkpoints/cf6m_inch_final.pt \
  --inc data/incipit/inc_gate.bin --inc-hold data/incipit/inc_val.bin --out checkpoints/cf6m_g3
for d in hier res3 sf3; do
  ./.venv/bin/python chessformer_fast.py --gate3 checkpoints/cf6m_g3_$d.pt --fused 2>&1 | grep -v -i warn
  { echo uci; echo "setoption name Checkpoint value checkpoints/cf6m_g3_${d}_fused.ts"; echo "setoption name Backend value torch"
    echo isready; echo "position startpos"; echo "go movetime 1500"; sleep 3
    echo "position startpos moves e2e4"; echo "go movetime 1500"; sleep 3; echo quit; } \
    | ./run_engine_bot_graph.sh 2>&1 | grep -E "^bestmove|error|failed" | tr '\n' ' '
  echo " <- $d first searches"
  { echo uci; echo "setoption name Checkpoint value checkpoints/cf6m_g3_${d}_fused.ts"; echo "setoption name Backend value torch"
    echo isready; echo "position startpos"; echo "go movetime 1500"; sleep 3; echo quit; } \
    | ./run_engine_bot_graph.sh 2>&1 | grep -E "^info depth" | tail -1 | grep -oE "nodes [0-9]+|nps [0-9]+" | tr '\n' ' '
  echo
done
echo "== done $(date)"
