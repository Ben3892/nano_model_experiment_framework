#!/usr/bin/env bash
# Run from the repository root with a free A800. No process management.
set -euo pipefail
: "${OUT:?Set OUT to a fresh experiment path}"
OLD=${OLD:-/root/datasets/gsm8k_qwen35_depth_width_20261227_bce016b7}
D=${D:-/root/datasets/gsm8k_sft_rsi_study/data_exp_d}
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0 TORCH_COMPILE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
args=(--old "$OLD" --data "$D" --out "$OUT")
case "${1:-all}" in
  all|prepare)
    python -m scripts.progressive.prepare "${args[@]}"
    if [[ ${1:-all} == prepare ]]; then exit 0; fi
    ;;
  train) test -s "$OUT/splits/manifest.json" ;;
  *) exit 2 ;;
esac
for arm in A B; do
    python -u -m scripts.progressive.train "${args[@]}" --arm "$arm"
done
if [[ ${1:-all} == all ]]; then
    python -m scripts.progressive.analysis --old "$OLD" --out "$OUT"
fi
