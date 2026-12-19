#!/bin/bash
# cf_engine_check.sh: is the transformer (cf6m_swa) safe to put on the bot's
# engine? On one GPU node: (1) the TorchScript copy against the Python model on
# CUDA, on 4,096 Lichess positions; (2) the bot's engine (v2cpp_bot, torch
# backend) searching a few positions at 2 s, for speed and sane moves, next to
# l12wk_cos; (3) 6 games at 0.5 s a move against l12wk_cos, the bot's engine
# on both sides, so a crash or an illegal move shows here and not on Lichess.
#   sbatch -p general --gres gpu:1 -c 4 --mem=16G --time=1:00:00 \
#     -o logs/cf_engine_check.out cf_engine_check.sh
cd ~/chessbot || exit 1
PY=./.venv/bin/python
echo "== $(hostname) $(date)"; nvidia-smi --query-gpu=name --format=csv,noheader

echo "== 1. TorchScript vs Python, CUDA"
$PY - <<'EOF'
import numpy as np, torch, search_v2
from train_v2 import EVAL_RECORD, to_device
dev = torch.device("cuda")
recs = np.asarray(np.memmap("data/evals_d22_valtail.bin", dtype=EVAL_RECORD, mode="r")[:4096])
model, _ = search_v2.load("checkpoints/cf6m_swa.pt"); model.to(dev).eval()
ts = torch.jit.load("checkpoints/cf6m_swa.ts", map_location=dev).eval()
dp = dv = 0.0; same = n = 0
with torch.no_grad():
    for b in (1, 7, 64, 512):                     # odd batch sizes too: the trace must not fix one
        x, *_ = to_device(recs[:b], dev, 400.0)
        p1, v1 = model(x); p2, v2 = ts(x)
        print(f"  batch {b:4d}: max |policy diff| {(p1 - p2).abs().max().item():.2e}  max |value diff| {(v1.reshape(-1) - v2.reshape(-1)).abs().max().item():.2e}")
    for i in range(0, len(recs), 512):
        x, t, v, ok = to_device(recs[i:i+512], dev, 400.0)
        p1, v1 = model(x); p2, v2 = ts(x)
        same += (p1.argmax(1) == p2.argmax(1)).sum().item(); n += len(x)
        dv = max(dv, (v1.reshape(-1) - v2.reshape(-1)).abs().max().item())
print(f"  4,096 positions: same top move {same}/{n}, max |value diff| {dv:.2e}")
EOF

echo "== 2. the bot's engine, 2 s a move"
for ck in cf6m_swa l12wk_cos_final; do
  echo "-- $ck"
  { echo uci; echo "setoption name Checkpoint value checkpoints/$ck.pt"; echo "setoption name Backend value torch"
    echo isready
    for pos in "startpos" "fen r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3" \
               "fen 8/5k2/3p4/1p1Pp2p/pP2Pp1P/P4P1K/8/8 b - - 99 50" "fen 8/8/8/4k3/8/8/8/R3K3 w - - 0 1"; do
      echo "position $pos"; echo "go movetime 2000"; sleep 2.6
    done; echo quit; } | ./run_engine_v2cpp_new.sh 2>&1 | grep -E "^bestmove|info string loaded|error|Error" ; done
for ck in cf6m_swa l12wk_cos_final; do
  echo "-- $ck: last info line of a 2 s search from the start"
  { echo uci; echo "setoption name Checkpoint value checkpoints/$ck.pt"; echo "setoption name Backend value torch"
    echo isready; echo "position startpos"; echo "go movetime 2000"; sleep 2.6; echo quit; } \
    | ./run_engine_v2cpp_new.sh 2>&1 | grep "^info" | grep nps | tail -1
done

echo "== 3. 6 games at 0.5 s against l12wk_cos"
$PY -u uci_match.py --a ./run_engine_v2cpp_new.sh --a-opt Checkpoint=checkpoints/cf6m_swa.pt,Backend=torch \
  --b ./run_engine_v2cpp_new.sh --b-opt Checkpoint=checkpoints/l12wk_cos_final.pt,Backend=torch \
  --time 0.5 --games 6 --seed 1 --pgn data/cf_engine_check.pgn
echo "== done $(date)"
