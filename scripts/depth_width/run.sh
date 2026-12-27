#!/usr/bin/env bash
# Execute from the repository root on one free GPU. No process management.
set -euo pipefail
: "${OUT:?Set OUT to a new directory outside the repository}"
export D=${D:-/root/datasets/gsm8k_sft_rsi_study/data_exp_d}
export H=${H:-/root/datasets/gsm8k_opd_rsi_synergy}
export MODELS=${MODELS:-/root/models}
export HF_HUB_OFFLINE=1 TORCH_COMPILE_DISABLE=1 USE_HUB_KERNELS=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
case "${1:-all}" in
  all)
    mkdir "$OUT"
    python -m scripts.depth_width.prepare --out "$OUT/splits" --data "$D" --old "$H" --models "$MODELS"
    bash scripts/depth_width/sft.sh
    ;;
  after-sft) ;;
  *) echo 'Usage: run.sh [all|after-sft]' >&2; exit 2;;
esac

args=(--out "$OUT" --data "$D")
python -m scripts.depth_width.transform "${args[@]}"
for name in original shallow deep; do
    python -m scripts.depth_width.evaluate "${args[@]}" --name "$name" --phase pre
done
for name in original shallow deep; do
    bash scripts/depth_width/opd.sh "$name"
    python -m scripts.depth_width.evaluate "${args[@]}" --name "$name" --phase post
done
variant=$(python -m scripts.depth_width.analysis lock --out "$OUT")
for name in original "$variant"; do
    python -m scripts.depth_width.evaluate "${args[@]}" --name "$name" --phase post --split final
done
python -m scripts.depth_width.analysis compare --out "$OUT"
