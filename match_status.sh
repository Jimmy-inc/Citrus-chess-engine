#!/bin/bash
# match_status.sh TAG [JOBPREFIX]: a sharded match so far (logs/TAG_s*.out), pooled, from
# A's side.   ssh teach chessbot/match_status.sh TAG
cd ~/chessbot/logs || exit 1
tag=$1
for f in ${tag}_s*.out; do [ -f "$f" ] && grep -E '^ +[0-9]+ games ' "$f" | tail -n 1; done | awk -v t="$tag" '
  { w += substr($4, 2); d += substr($5, 2); l += substr($6, 2); shards++ }
  END {
    n = w + d + l
    if (n == 0) { print t ": no games yet"; exit }
    s = (w + d / 2) / n
    v = (w * (1 - s) ^ 2 + d * (0.5 - s) ^ 2 + l * s ^ 2) / n
    e = 1.96 * sqrt(v / n); lo = s - e; hi = s + e
    printf "%s: %d games over %d shards  +%d =%d -%d  %.1f%%  Elo %+.0f (%+.0f to %+.0f)\n", t, n, shards, w, d, l, 100 * s,
      -400 * log(1 / s - 1) / log(10), -400 * log(1 / lo - 1) / log(10), -400 * log(1 / hi - 1) / log(10)
  }'
prefix=${2:-${tag%%_vs_*}}
echo "jobs still running (names starting $prefix): $(squeue -u "$USER" -h -o "%j" | grep -c "^$prefix")"
