#!/bin/bash
# Fine-tunes the ChessFormer (cf6m, default its SWA average) on Stockfish 19's
# own moves and evals from four fishtest tests (data/sf19/sf19_base.bin,
# made by convert_fishtest.py --side base --every 1), by the recipe that
# turned lich12 into l12wk_cos (wk12_ft.sh ... cosine): 2 GPUs, 512 a GPU,
# 25% of every batch from the new records and the rest fresh rehearsal from
# cf6m's own Lichess data, lr 1e-4 with 200 warmup steps then cosine to 1e-5,
# for as many steps as show each new record about twice. Only the current
# position (17 planes), no history. Then leaves NAME_final.pt without the
# optimizer state.
#
#   cf_sf19_ft.sh NAME [INIT.pt]
#   sbatch -p general -N 1 --ntasks=2 --gres=gpu:2 --cpus-per-task=3 \
#     --mem=32G --time=12:00:00 -o logs/NAME.out cf_sf19_ft.sh NAME
cd ~/chessbot || exit 1
name=$1 init=${2:-checkpoints/cf6m_swa.pt}
extra=data/sf19/sf19_base.bin
records=$(( $(stat -c %s "$extra") / 72 ))
steps=$(( records * 2 / 256 ))             # 256 new records a step (128 a GPU)
echo "cf_sf19_ft: $init + $records Stockfish 19 records -> $steps steps, lr 1e-4 cosine to 1e-5"
./ddp_train.sh --data data/evals_new.bin,data/evals_d22.bin \
  --val data/evals_d22_valtail.bin --extra "$extra" --extra-frac 0.25 \
  --init "$init" --out "checkpoints/$name" \
  --lr 1e-4 --batch 512 --steps "$steps" --warmup 200 \
  --lr-schedule cosine --decay-from 200 --lr-min 1e-5 \
  --keep-steps $((steps / 4)),$((steps / 2)),$((steps * 3 / 4)) || exit 1
./.venv/bin/python - "$name" <<'EOF' || exit 1
import sys, torch
name = sys.argv[1]
blob = torch.load(f"checkpoints/{name}_latest.pt", map_location="cpu", weights_only=False)
blob.pop("opt", None)
blob.pop("scaler", None)
torch.save(blob, f"checkpoints/{name}_final.pt")
print(f"checkpoints/{name}_final.pt: step {blob['step']}")
EOF
