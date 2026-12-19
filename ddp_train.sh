#!/bin/bash
# ddp_train.sh - train_v2.py on several GPUs, one process per GPU, under Slurm.
#
# Slurm starts one task per GPU (srun); each gets RANK / LOCAL_RANK /
# WORLD_SIZE from Slurm's numbering, finds the others through the job's
# first node, and picks its GPU by LOCAL_RANK. Arguments go straight to
# train_v2.py.
#
#   # 2 GPUs (one node: the general partition has MaxNodes=1, and each coral
#   # node has two A4000s, so two is the most one job can use)
#   sbatch -p general -N 1 --ntasks=2 --gres=gpu:2 --cpus-per-task=3 \
#     --mem=32G --time=12:00:00 -o logs/NAME.out ddp_train.sh --data ... ARGS
#
# SCRIPT=train_search.py (exported to the job, e.g. sbatch --export=ALL,SCRIPT=...)
# runs that trainer instead of train_v2.py.
#
# Give the job the GPUs with --gres=gpu:N, not --gpus-per-task: with the
# latter each process sees only its own GPU and NCCL fails ("invalid device
# ordinal") when it tries to reach the other one directly (Oct 17).
cd ~/chessbot || exit 1
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export NCCL_SOCKET_IFNAME=eth0 NCCL_IB_DISABLE=1
export OMP_NUM_THREADS=2
echo "ddp_train: $SLURM_NTASKS processes on $SLURM_JOB_NODELIST, master $MASTER_ADDR:$MASTER_PORT"
srun --kill-on-bad-exit=1 bash -c \
  'RANK=$SLURM_PROCID LOCAL_RANK=$SLURM_LOCALID WORLD_SIZE=$SLURM_NTASKS exec ./.venv/bin/python -u ${SCRIPT:-train_v2.py} "$@"' \
  _ "$@"
