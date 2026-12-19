#!/bin/bash
# Writes the wk12 weakness set once every labelling unit is complete (fails,
# so dependent fine-tunes do not start, if any unit is missing).
#
#   sbatch ... --dependency=afterok:CONTROLLER wk12_select.sh
cd ~/chessbot || exit 1
units=$(ls data/wk12/snap/*.pgn | wc -l)
complete=$(ls data/wk12/labels/*.complete | wc -l)
echo "units complete: $complete of $units"
[ "$complete" = "$units" ] || exit 1
./.venv/bin/python -u label_all.py select --labels 'data/wk12/labels/*.bin' \
  --rule old-same --out data/weak_wk12_oldsame.bin
