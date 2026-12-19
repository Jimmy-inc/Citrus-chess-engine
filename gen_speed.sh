#!/bin/bash
# gen_speed.sh - how many `v2cpp label` processes per GPU label fastest.
# For each PROCS:TREES in CONFIGS (default "1:1 2:1 3:1 4:1"), runs PROCS
# processes, each searching TREES positions in lockstep, on one GPU for
# SECONDS, then reports the positions/s they reached together. Output goes to data/searchlab_speed/,
# which is deleted at the end.
#   sbatch -p general --gres gpu --cpus-per-task=4 --mem=12G --time=0:30:00 \
#     -o logs/gen_speed.out gen_speed.sh [SECONDS] [SIMS] [CONFIGS]
cd ~/chessbot || exit 1
SECONDS_EACH=${1:-150}
SIMS=${2:-800}
CONFIGS=${3:-"1:1 2:1 3:1 4:1"}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=data/searchlab_speed
mkdir -p $D
echo "gen_speed on $(hostname), GPU ${CUDA_VISIBLE_DEVICES:-?}, $SIMS sims, $(nproc) cores"
for C in $CONFIGS; do
  P=${C%%:*}; T=${C##*:}
  rm -f $D/*
  pids=()
  for p in $(seq 0 $((P - 1))); do
    v2cpp/v2cpp label --ckpt checkpoints/mix_best.pt --evals data/evals_d22.bin --sims "$SIMS" \
      --first $((p * 1000000)) --count 1000000 --out $D/s$p.slab --report 100 --trees $T \
      > $D/s$p.log 2>&1 &
    pids+=($!)
  done
  sleep 30                     # loading and cuDNN warm-up
  start=$(cat $D/*.slab 2>/dev/null | wc -c)
  sleep "$SECONDS_EACH"
  end=$(cat $D/*.slab 2>/dev/null | wc -c)
  kill "${pids[@]}" 2>/dev/null; wait 2>/dev/null
  echo "procs=$P trees=$T: $(( (end - start) / 104 )) positions in ${SECONDS_EACH}s = $(( (end - start) / 104 / SECONDS_EACH )).$(( ((end - start) / 104 * 10 / SECONDS_EACH) % 10 )) positions/s"
done
rm -rf $D
