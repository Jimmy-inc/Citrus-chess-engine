#!/bin/bash
# loop/controller.sh: the controller as a 1-core job (a week at most; resubmit
# to continue). Stop the whole loop with:  echo stop > ~/chessbot/loop/STOP
#   sbatch -p general -c 1 --mem=1G --time=7-00:00:00 -J gl_controller \
#     -o ~/chessbot/loop/logs/controller.out ~/chessbot/loop/controller.sh
cd ~/chessbot || exit 1
exec ./.venv/bin/python -u loop/controller.py
