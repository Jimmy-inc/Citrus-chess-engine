#!/bin/bash
# cpuct_status.sh: the cpuct tune so far (cf_cpuct.sh), both seeds pooled,
# each value from its own side against 2.5.   ssh teach chessbot/cpuct_status.sh
tag=${1:-cf_cpuct}; vals=${2:-"1.5 2.0 3.0 3.5 4.0"}
cd ~/chessbot/logs || exit 1
echo "cpuct tune $tag, bot setup, 0.5 s a move, each value vs 2.5 ($(date '+%a %H:%M'))"
for c in $vals; do
  # each log's last progress line ("  N games  ... +W =D -L ..."); not simply its last
  # line, which is a header in a job that has just started and Slurm's
  # message in a cancelled one
  for f in ${tag}_${c}_s*.out; do [ -f "$f" ] && grep -E '^ +[0-9]+ games ' "$f" | tail -n 1; done | awk -v c="$c" '
    { w += substr($4, 2); d += substr($5, 2); l += substr($6, 2) }
    END {
      n = w + d + l
      if (n == 0) { printf "  cpuct %s: no games yet\n", c; exit }
      s = (w + d / 2) / n
      # 95% interval from the per-game score variance
      v = (w * (1 - s) ^ 2 + d * (0.5 - s) ^ 2 + l * s ^ 2) / n
      e = 1.96 * sqrt(v / n)
      lo = s - e; hi = s + e
      printf "  cpuct %s: %3d games  +%d =%d -%d  %5.1f%%  Elo %+4.0f (%+.0f to %+.0f)\n", c, n, w, d, l, 100 * s,
        (s > 0 && s < 1) ? -400 * log(1 / s - 1) / log(10) : 0,
        (lo > 0 && lo < 1) ? -400 * log(1 / lo - 1) / log(10) : -999,
        (hi > 0 && hi < 1) ? -400 * log(1 / hi - 1) / log(10) : 999
    }'
done
running=$(squeue -u "$USER" -h -o "%j" | grep -c "^$tag")
echo "cpuct jobs still running: $running"
