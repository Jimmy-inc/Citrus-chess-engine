#!/bin/bash
# Healing runs, Nov 16: l10h5_best cut to a cheaper shape, then distilled from
# itself (prune_distill.py). Two shapes, three starts each:
#
#   m192   stream 256, middle 192, policy hidden 640   ~0.70x l10h5's compute
#   s192   stream 192, middle 192, policy hidden 640   ~0.53x
#
#   obd    channels chosen by OBD saliency, lr 2e-4
#   wanda  channels chosen by activation x reading weights, lr 2e-4
#   rand   random weights, lr 5e-4 (a from-scratch rate)
#
#   pd_heal.sh m192|s192 obd|wanda|rand
#   sbatch -p general --gres gpu -c 4 --mem=16G --time=10:00:00 \
#     -o logs/pd_m192_obd.out pd_heal.sh m192 obd
cd ~/chessbot || exit 1
case $1 in
  m192) shape="--channels 256 --mid 192 --policy-channels 640" ;;
  s192) shape="--channels 192 --mid 192 --policy-channels 640" ;;
  *) echo "usage: pd_heal.sh m192|s192 obd|wanda|rand"; exit 1 ;;
esac
case $2 in
  obd|wanda) start="--init prune --score $2 --lr 2e-4" ;;
  rand) start="--init random --lr 5e-4" ;;
  *) echo "usage: pd_heal.sh m192|s192 obd|wanda|rand"; exit 1 ;;
esac
exec ./.venv/bin/python -u prune_distill.py --teacher checkpoints/l10h5_best.pt \
  --data data/evals_d22.bin --blocks 10 $shape $start \
  --steps 200000 --warmup 1000 --calib 8192 --eval-every 5000 \
  --out "checkpoints/pd_$1_$2"
