#!/bin/bash
# Fine-tunes a net (default lich12_final) on the wk12 weakness set on 2 GPUs:
# 25% of every batch from the weakness records, the rest fresh rehearsal from
# lich12's own training data, for as many steps as it takes to show each
# weakness record about twice (mix_best's fine-tune showed its set ~2.2
# times). Then leaves a playable copy: NAME_final.pt without the optimizer
# state, and NAME_final.ts for v2cpp.
#
#   wk12_ft.sh NAME constant|cosine [INIT.pt]
#   sbatch -p general -N 1 --ntasks=2 --gres=gpu:2 --cpus-per-task=3 \
#     --mem=32G --time=4:00:00 -o logs/NAME.out wk12_ft.sh NAME cosine
cd ~/chessbot || exit 1
name=$1 schedule=$2 init=${3:-checkpoints/lich12_final.pt}
weak=data/weak_wk12_oldsame.bin
records=$(( $(stat -c %s "$weak") / 72 ))
steps=$(( records * 2 / 256 ))             # 256 weakness records a step
decay=()
[ "$schedule" = cosine ] && decay=(--decay-from 200 --lr-min 1e-5)
echo "wk12_ft: $init + $records weakness records -> $steps steps, lr schedule $schedule"
./ddp_train.sh --data data/evals_new.bin,data/evals_d22.bin \
  --val data/evals_d22_valtail.bin --extra "$weak" --extra-frac 0.25 \
  --init "$init" --out "checkpoints/$name" \
  --lr 1e-4 --batch 512 --steps "$steps" --warmup 200 \
  --lr-schedule "$schedule" "${decay[@]}" \
  --keep-steps $((steps / 4)),$((steps / 2)),$((steps * 3 / 4)) \
  --channels-last --compile || exit 1
./.venv/bin/python - "$name" <<'EOF' || exit 1
import sys, torch
name = sys.argv[1]
blob = torch.load(f"checkpoints/{name}_latest.pt", map_location="cpu", weights_only=False)
blob.pop("opt", None)
blob.pop("scaler", None)
torch.save(blob, f"checkpoints/{name}_final.pt")
print(f"checkpoints/{name}_final.pt: step {blob['step']}")
EOF
./.venv/bin/python export_torchscript.py --ckpt "checkpoints/${name}_final.pt"
