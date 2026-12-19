#!/bin/bash
# Labels lich12's positions in data/wk12/*.pgn with label_all.py while the
# games are still being played: one pass over every file, then wait and pass
# again (label_all resumes where it stopped), until no wk12 game job is left
# and a final pass has taken everything.
#
#   sbatch -p general -c 2 --mem=4G ... --wrap "cd ~/chessbot && ./wk12_label.sh 0 24 2"
#
# wk12_ctl.sh submits these, one per shard, wherever cores are spare.
# A shard that has labelled everything leaves data/wk12/labels/done_SHARD.
#
# SHARD NSHARDS WORKERS: this job takes every NSHARDS-th game of each file.
# A file being appended to may end in a half-written game, so each pass
# labels a snapshot that stops before the last game while game jobs run.
cd "$(dirname "$0")" || exit 1
shard=$1 shards=$2 workers=$3
mkdir -p data/wk12/snap data/wk12/labels
while true; do
  running=$(squeue -h -u "$USER" -o %j | grep -c '^wk12\(nn\|sf\|cal\)')
  for pgn in data/wk12/*.pgn; do
    name=$(basename "$pgn" .pgn)
    snap=data/wk12/snap/${name}_$shard.pgn
    ./.venv/bin/python - "$pgn" "$snap" "$running" <<'EOF'
import os, sys
src, dst, running = sys.argv[1], sys.argv[2], int(sys.argv[3])
text = open(src).read()
if running:
    cut = text.rfind("[Event ")
    text = text[:max(cut, 0)]
with open(dst + ".tmp", "w") as f:
    f.write(text)
os.replace(dst + ".tmp", dst)
EOF
    [ -s "$snap" ] || continue
    ./.venv/bin/python -u label_all.py label --pgn "$snap" \
      --out "data/wk12/labels/${name}_$shard.bin" --shard "$shard/$shards" \
      --only lich12_final --workers "$workers" --engine ./stockfish19 --depth 18
  done
  [ "$running" = 0 ] && break
  sleep 300
done
touch "data/wk12/labels/done_$shard"
echo "all games labelled"
