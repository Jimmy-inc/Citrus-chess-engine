#!/bin/bash
# loop/status.sh: the Gumbel loop at a glance.   ssh teach '~/chessbot/loop/status.sh'
cd ~/chessbot || exit 1
L=loop
echo "=== $(date '+%a %b %d %H:%M')"
echo
echo "--- GPUs (node: in use / 2)"
sinfo -N -p general -h -O "NodeList:10,GresUsed:10" | sed 's/gpu://'
n_act=$(squeue -u $USER -h -n $(seq -s, -f "gl_actor_%g" 0 11) -t R | wc -l)
others=$(squeue -h -o "%u" | grep -vc "^$USER$")
echo "our actors running: $n_act | other users' jobs: $others"
echo
echo "--- controller (last decisions)"
tail -3 $L/logs/controller.out
echo
LRN=$(ls -t $L/logs/learner_*.out 2>/dev/null | head -1)
if [ -n "$LRN" ]; then
    echo "--- learner ($LRN)"
    grep -a '^step' "$LRN" | tail -1
    echo "publishes (yardstick: top = Stockfish's move %, value error; held-out: KL, value error):"
    grep -a '"event"' "$LRN" | tail -4 | python3 -c '
import json, sys
for l in sys.stdin:
    e = json.loads(l)
    extra = ""
    if "val_kl" in e:
        extra = "  held-out KL %s  value err %s" % (e["val_kl"], e["val_value_err"])
    print("  step %9s  top %5.2f%%  value err %.4f%s" % (format(e["step"], ","), e["yard_top"], e["yard_value_err"], extra))'
else
    echo "--- learner (no log file found)"
fi
echo
echo "--- actors (labels/s each, last report)"
tot=0
for f in $(ls -t $L/logs/actor_*.out 2>/dev/null | head -$n_act); do
  r=$(grep -a "positions/s" $f | tail -1 | sed -E 's/.* ([0-9.]+) positions\/s.*/\1/')
  [ -n "$r" ] && tot=$(python3 -c "print(round($tot + $r))")
done
echo "  total ~$tot labels/s from $n_act actors; label chunks on disk: $(ls $L/labels/*.glab 2>/dev/null | wc -l)"
echo
echo "--- strength checks vs l12wk_cos (loop/evals.txt)"
if [ -s $L/evals.txt ]; then cat $L/evals.txt; else echo "  none yet (first after learner step 100,000)"; fi
running_eval=$(squeue -u $USER -h -n gl_eval -o "%i")
[ -n "$running_eval" ] && echo "  running now: $(grep -a 'games' $L/logs/eval_$running_eval.out 2>/dev/null | tail -1)"
echo
echo "--- disk"
quota -s | tail -1 | awk '{print "  used " $2 " of " $3}'
