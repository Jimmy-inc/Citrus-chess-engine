#!/bin/bash
# probe.sh ROLE RUN: one half of a two-node feasibility test. The general
# partition has MaxNodes=1, so the two halves are separate single-node jobs
# (ROLE A and ROLE B) that find each other through ~/chessbot/multinode/rdv/RUN.
#
#   A: inventory, single-node baselines (1 GPU, 2 GPUs), then serves the
#      network probe and is rank 0 of the cross-node run
#   B: inventory, then the network probe's client and rank 1
#
# Each half waits at most 35 minutes for the other and then gives up, so a
# half that never starts cannot hold a node. Submit both together:
#   for r in A B; do sbatch -p general --gres=gpu:2 -c 8 --mem=32G --time=0:50:00 \
#     -o logs/multinode_RUN_$r.out multinode/probe.sh $r RUN; done
ROLE=$1 RUN=$2
D=~/chessbot/multinode/rdv/$RUN; mkdir -p "$D"
cd ~/chessbot || exit 1
PY=./.venv/bin/python
NETPORT=$((28000 + ${RUN//[!0-9]/} % 1000))
DDPPORT=$((29000 + ${RUN//[!0-9]/} % 1000))
MYIP=$(hostname -I | awk '{print $1}')

echo "== $ROLE on $(hostname) ($MYIP), job $SLURM_JOB_ID, $(date)"
ip -br addr
for i in /sys/class/net/*; do echo "  $(basename $i): speed $(cat $i/speed 2>/dev/null || echo ?) Mb/s, mtu $(cat $i/mtu)"; done
echo "  infiniband: $(ls /sys/class/infiniband 2>/dev/null || echo none)"
nvidia-smi --query-gpu=name,pci.bus_id --format=csv,noheader
nvidia-smi topo -m 2>/dev/null | head -6

if [ "$ROLE" = A ]; then
  echo "== single-node baselines"
  BENCH_TAG=1gpu $PY multinode/ddp_bench.py
  BENCH_TAG=2gpu NCCL_IB_DISABLE=1 $PY -m torch.distributed.run --standalone --nproc_per_node 2 multinode/ddp_bench.py 2>&1 | grep -v "^W1\|OMP_NUM_THREADS\|\*\*\*"
fi

echo "$MYIP $(hostname)" > "$D/$ROLE.ready"
PEER=$([ "$ROLE" = A ] && echo B || echo A)
for i in $(seq 1 420); do [ -f "$D/$PEER.ready" ] && break; sleep 5; done
[ -f "$D/$PEER.ready" ] || { echo "== peer $PEER never started: giving up at $(date)"; exit 0; }
PEERIP=$(awk '{print $1}' "$D/$PEER.ready")
IFACE=$(ip -o -4 route get "$PEERIP" | sed 's/.* dev \([^ ]*\).*/\1/')
echo "== peer $PEER is $(cat "$D/$PEER.ready"); route via $IFACE; $(date)"
ping -c 5 -q "$PEERIP" 2>&1 | tail -2

echo "== raw TCP probe (port $NETPORT)"
if [ "$ROLE" = A ]; then timeout 300 $PY multinode/netprobe.py server $NETPORT
else timeout 300 $PY multinode/netprobe.py client "$PEERIP" $NETPORT; fi

echo "== cross-node DDP: 2 nodes x 2 GPUs (port $DDPPORT)"
MASTER=$([ "$ROLE" = A ] && echo "$MYIP" || echo "$PEERIP")
RANKN=$([ "$ROLE" = A ] && echo 0 || echo 1)
export NCCL_SOCKET_IFNAME=$IFACE GLOO_SOCKET_IFNAME=$IFACE NCCL_IB_DISABLE=1 NCCL_DEBUG=WARN
BENCH_TAG=2node timeout 900 $PY -m torch.distributed.run --nnodes 2 --nproc_per_node 2 \
  --node_rank $RANKN --master_addr "$MASTER" --master_port $DDPPORT multinode/ddp_bench.py 2>&1 \
  | grep -v "OMP_NUM_THREADS\|\*\*\*"
echo "== done $(date)"
