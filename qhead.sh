#!/bin/bash
# qhead.sh smoke|full - data, training and evaluation of the capture-value head (Dec 11)
cd ~/chessbot || exit 1
PY=./.venv/bin/python; export W=3
mkdir -p data/qhead
set -e
if [ "$1" = smoke ]; then
  $PY -u qhead_cf.py gen --workers $W --data data/evals_d22_valtail.bin --start 0 --n 2000 --see --out data/qhead/smoke_val
  $PY -u qhead_cf.py gen --workers $W --data data/evals_new.bin --start 0 --n 20000 --out data/qhead/smoke_train
  $PY -u qhead_cf.py train --sets data/qhead/smoke_train --val data/qhead/smoke_val --steps 200 --out checkpoints/smoke_qhead
  $PY -u qhead_cf.py eval --set data/qhead/smoke_val --head checkpoints/smoke_qhead.pt
else
  [ -f data/qhead/val.npz ] || $PY -u qhead_cf.py gen --workers $W --data data/evals_d22_valtail.bin --start 0 --n 50000 --see --out data/qhead/val
  [ -f data/qhead/train0.npz ] || $PY -u qhead_cf.py gen --workers $W --data data/evals_new.bin --start 0 --n 1500000 --out data/qhead/train0
  $PY -u qhead_cf.py eval --set data/qhead/val
  $PY -u qhead_cf.py train --sets data/qhead/train0 --val data/qhead/val --steps ${STEPS:-30000} --out checkpoints/cf6m_qhead
  $PY -u qhead_cf.py eval --set data/qhead/val --head checkpoints/cf6m_qhead.pt
fi
