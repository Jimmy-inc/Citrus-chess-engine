#!/bin/bash
# incipit_head.sh MODE [ARGS]: Incipit's newest calibrated self-play set (cal2/cb15,
# net 68AF0045, GM-book openings, 8,000 nodes a move) -> a third value head on cf6m.
# Downloads and converts in the node's /tmp (home quota is nearly full): cb15_00-02
# for training, cb15_31 for held-out (its first 200,000 kept positions are copied to
# data/incipit/inc_val.bin + .result). MODE calib = calibration and step-0 report only;
# MODE train = the full head run (train_inc_head_cf.py ARGS).
#   sbatch -p general --gres gpu:1 -c 4 --mem=24G --time=8:00:00 -o logs/incipit_head_MODE.out incipit_head.sh MODE
set -e
cd ~/chessbot
mode=${1:-calib}; shift || true
echo "== $(hostname) $(date) mode $mode"
T=/tmp/UTORID/incipit; mkdir -p $T data/incipit
U=https://huggingface.co/datasets/adamtwiss/incipit-data/resolve/main/cal2/cb15
for f in cb15_00 cb15_01 cb15_02 cb15_03 cb15_04 cb15_05 cb15_31; do
  [ -s $T/$f.vf ] || curl -sfL -o $T/$f.vf $U/$f.vf
done
ls -la $T/*.vf
./.venv/bin/python convert_incipit.py --self-test $T/cb15_31.vf --games 2000 | tail -2
for f in cb15_00 cb15_01 cb15_02 cb15_03 cb15_04 cb15_05 cb15_31; do
  [ -s $T/$f.bin ] || ./.venv/bin/python convert_incipit.py $T/$f $T/$f.vf > $T/$f.log 2>&1 &
done
wait
cat $T/cb15_*.log
cat $T/cb15_0[0-5].bin > $T/inc_train.bin
cat $T/cb15_0[0-5].result > $T/inc_train.result
head -c $((200000 * 72)) $T/cb15_31.bin > data/incipit/inc_val.bin
head -c 200000 $T/cb15_31.result > data/incipit/inc_val.result
echo "train $(( $(stat -c %s $T/inc_train.bin) / 72 )) records, val $(( $(stat -c %s data/incipit/inc_val.bin) / 72 ))"
flag=""; [ "$mode" = calib ] && flag="--calib-only"
exec ./.venv/bin/python -u train_inc_head_cf.py --ckpt checkpoints/cf6m_bt4h_final.pt \
  --data $T/inc_train.bin --val data/incipit/inc_val.bin --out checkpoints/cf6m_inch $flag "$@"
