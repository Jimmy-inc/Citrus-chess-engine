#!/bin/bash
# The gw fine-tune pair (Nov 13), both from l10h5_best on the gauntlet-engine
# weakness set (data/weak_gw_oldsame.bin), on 2 GPUs:
#
#   A  the recipe that made l10wk_cos (wk12_ft.sh): 25% of each batch from the
#      weakness set, the rest fresh rehearsal from the Lichess evals, lr 1e-4
#      cosine to 1e-5, enough steps to show each weakness record about twice
#   B  two-stage (ValizadehAslani et al. 2022, Shi et al. 2022). Stage 1: the
#      stem and blocks 1-9 frozen, weights and BatchNorm statistics
#      (train_v2.py --freeze 9), so only block 10 and the two heads move; half
#      of each batch from the weakness set (the papers' class balancing: the
#      rare kind as common as the ordinary kind), lr 3e-4 (the papers' stage
#      1 used a higher rate than their stage 2) cosine to 1e-4, one pass over
#      the weakness set. Stage 2: A's recipe exactly, from stage 1's result
#
#   gw_ft.sh A|B
#   sbatch -p general -N 1 --ntasks=2 --gres=gpu:2 --cpus-per-task=3 \
#     --mem=32G --time=4:00:00 -o logs/gwA.out gw_ft.sh A
#
# Writes checkpoints/gwA_final.pt (.ts) or gwB1_final.pt and gwB_final.pt (.ts).
cd ~/chessbot || exit 1
weak=data/weak_gw_oldsame.bin
init=checkpoints/l10h5_best.pt
records=$(( $(stat -c %s "$weak") / 72 ))

finish() {   # NAME: weights-only copy of the run, and a TorchScript export
  ./.venv/bin/python - "$1" <<'EOF' || exit 1
import sys, torch
name = sys.argv[1]
blob = torch.load(f"checkpoints/{name}_latest.pt", map_location="cpu", weights_only=False)
blob.pop("opt", None)
blob.pop("scaler", None)
torch.save(blob, f"checkpoints/{name}_final.pt")
print(f"checkpoints/{name}_final.pt: step {blob['step']}")
EOF
  # The resumable copy is 187 MB (weights + AdamW state) against 62 MB for
  # the weights; keeping it filled the quota on Nov 13 and killed gwB.
  rm -f "checkpoints/$1_latest.pt"
}

standard() {   # NAME INIT: A's recipe
  local steps=$(( records * 2 / 256 ))     # 256 weakness records a step
  echo "gw_ft $1: $2 + $records weakness records -> $steps steps, cosine 1e-4 -> 1e-5"
  ./ddp_train.sh --data data/evals_new.bin,data/evals_d22.bin \
    --val data/evals_d22_valtail.bin --extra "$weak" --extra-frac 0.25 \
    --init "$2" --out "checkpoints/$1" \
    --lr 1e-4 --batch 512 --steps "$steps" --warmup 200 \
    --lr-schedule cosine --decay-from 200 --lr-min 1e-5 \
    --keep-steps $((steps / 4)),$((steps / 2)),$((steps * 3 / 4)) \
    --channels-last --compile || exit 1
  finish "$1"
  ./.venv/bin/python export_torchscript.py --ckpt "checkpoints/$1_final.pt" || exit 1
}

case $1 in
  A) standard gwA "$init" ;;
  B)
    steps=$(( records / 512 ))             # 512 weakness records a step: one pass
    echo "gw_ft B stage 1: $init, stem + blocks 1-9 frozen, 50% weakness, $steps steps, cosine 3e-4 -> 1e-4"
    ./ddp_train.sh --data data/evals_new.bin,data/evals_d22.bin \
      --val data/evals_d22_valtail.bin --extra "$weak" --extra-frac 0.5 \
      --init "$init" --out checkpoints/gwB1 --freeze 9 \
      --lr 3e-4 --batch 512 --steps "$steps" --warmup 200 \
      --lr-schedule cosine --decay-from 200 --lr-min 1e-4 \
      --channels-last --compile || exit 1
    finish gwB1
    standard gwB checkpoints/gwB1_final.pt ;;
  B2) standard gwB checkpoints/gwB1_final.pt ;;   # stage 2 alone; resumes gwB_latest.pt
  *) echo "usage: gw_ft.sh A|B|B2"; exit 1 ;;
esac
