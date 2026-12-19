#!/bin/bash
# Writes the gauntlet-engine weakness sets once every labelling unit is
# complete (fails if any is missing): data/weak_gw_oldsame.bin, the rule the
# wk12 fine-tunes used (l12wk_cos, l10wk_cos), and data/weak_gw_new.bin, the
# stricter new rule, for comparison.
#
#   sbatch ... --dependency=afterok:CONTROLLER gw_select.sh
cd ~/chessbot || exit 1
units=$(( $(ls data/gw/*.pgn | wc -l) * 24 ))
complete=$(ls data/gw/labels/*.complete | wc -l)
echo "units complete: $complete of $units"
[ "$complete" = "$units" ] || exit 1
./.venv/bin/python -u label_all.py select --labels 'data/gw/labels/*.bin' \
  --rule old-same --out data/weak_gw_oldsame.bin || exit 1
./.venv/bin/python -u label_all.py select --labels 'data/gw/labels/*.bin' \
  --rule new --out data/weak_gw_new.bin
