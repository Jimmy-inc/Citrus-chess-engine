#!/bin/bash
# cf_engine_check2.sh: builds v2cpp_cf/ (the bot's v2cpp_bot/ sources plus the
# float16 fix in net.h: only floating-point tensors go to half, so cf6m's int64
# index buffers survive) and checks it before it replaces the bot's binary.
#   sbatch -p general --gres gpu:1 -c 4 --mem=16G --time=1:00:00 \
#     -o logs/cf_engine_check2.out cf_engine_check2.sh
cd ~/chessbot || exit 1
echo "== $(hostname) $(date)"
make -C v2cpp_cf -j4 2>&1 | tail -2 || exit 1
cat > run_engine_v2cpp_cf.sh <<'EOS'
#!/bin/bash
# Launcher for v2cpp_cf/ (v2cpp_bot/ + the Nov 23 float16 fix for nets with integer buffers).
cd "$(dirname "$0")" || exit 1
exec v2cpp_cf/v2cpp "$@"
EOS
chmod +x run_engine_v2cpp_cf.sh

# a few moves of one game, each searched for 2 s; prints each move's info line
search() {   # LAUNCHER CKPT [env]
  { echo uci; echo "setoption name Checkpoint value checkpoints/$2.pt"; echo "setoption name Backend value torch"
    echo isready; m=""
    for mv in e2e4 e7e5 g1f3 b8c6 f1b5 a7a6; do
      echo "position startpos moves$m"; echo "go movetime 2000"; sleep 2.5; m="$m $mv"
    done; echo quit; } | env $3 ./$1 2>&1 | grep -E "^info depth|error|not running" | sed 's/ pv .*//'
}
echo "== cf6m_swa, patched build, float16"; search run_engine_v2cpp_cf.sh cf6m_swa
echo "== cf6m_swa, patched build, float32"; search run_engine_v2cpp_cf.sh cf6m_swa V2CPP_FP32=1
echo "== l12wk_cos, bot's current build";   search run_engine_v2cpp_new.sh l12wk_cos_final
echo "== l12wk_cos, patched build";         search run_engine_v2cpp_cf.sh l12wk_cos_final

echo "== 6 games at 0.5 s: cf6m_swa (patched build) vs l12wk_cos (bot's build)"
./.venv/bin/python -u uci_match.py --a ./run_engine_v2cpp_cf.sh --a-opt Checkpoint=checkpoints/cf6m_swa.pt,Backend=torch \
  --b ./run_engine_v2cpp_new.sh --b-opt Checkpoint=checkpoints/l12wk_cos_final.pt,Backend=torch \
  --time 0.5 --games 6 --seed 1 --pgn data/cf_engine_check.pgn
echo "== done $(date)"
