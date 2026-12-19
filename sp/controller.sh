#!/bin/bash
# sp/controller.sh: the controller as a 1-core job (a week at most; resubmit
# to continue). Stop the whole loop with:  echo stop > ~/chessbot/sp/STOP
#   sbatch -p general -c 1 --mem=1G --time=7-00:00:00 -J sp_controller \
#     -o ~/chessbot/sp/logs/controller.out ~/chessbot/sp/controller.sh
cd ~/chessbot || exit 1
exec ./.venv/bin/python -u sp/controller.py
