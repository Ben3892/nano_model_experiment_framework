#!/usr/bin/env bash
# Run from the repo root on a free GPU. All original model and data directories are read-only inputs.
set -euo pipefail
: "${OUT:?Set OUT to a new experiment directory}"
OLD=${OLD:-/root/datasets/gsm8k_qwen35_depth_width_20261227_bce016b7}
PREV=${PREV:-/root/datasets/gsm8k_qwen35_ffn_only_20261228_60ee7a39}
D=${D:-/root/datasets/gsm8k_sft_rsi_study/data_exp_d}
export HF_HUB_OFFLINE=1 TORCH_COMPILE_DISABLE=1 USE_HUB_KERNELS=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
args=(--prev "$PREV" --old "$OLD" --data "$D" --out "$OUT")
case "${1:-all}" in
    all|prepare)
        CUDA_VISIBLE_DEVICES="" python -m scripts.nonuniform.prepare "${args[@]}"
        if [[ ${1:-all} == prepare ]]; then exit 0; fi
        ;;
    train) test -s "$OUT/splits/manifest.json" ;;
    *) exit 2 ;;
esac

python -u -m scripts.nonuniform.study "${args[@]}"
for w in original A B; do
    python -u -m scripts.nonuniform.study "${args[@]}" --arm "$w" --phase pre
done
for w in A B; do
    python -u -m src.opd.run_opd \
        --teacher-checkpoint "$OLD/teacher/checkpoint" --student-checkpoint "$OUT/$w/checkpoint" \
        --train-data "$D/rsi/rollout.jsonl" --valid-data "$D/sft_valid.jsonl" \
        --replay-data "$D/rsi/replay.jsonl" --sft-alpha 0.15 \
        --trajectory-mode mixed --student-ratio 0.5 --objective forward_kl \
        --distill-temperature 1.5 --rollout-temperature 0.8 --rollout-top-k 40 \
        --max-new-tokens 192 --steps 60 --seq-len 384 --batch-size 4 --grad-accum-steps 4 \
        --rollout-batch-size 16 --eval-batches 32 --lr 2e-5 --lr-schedule cosine --warmup-steps 6 \
        --amp bf16 --student-device cuda:0 --teacher-device cuda:0 \
        --gradient-checkpointing --loss-chunk-size 256 --seed 42 --output "$OUT/$w/opd"
    python -u -m scripts.nonuniform.study "${args[@]}" --arm "$w" --phase post
done
if [[ ${1:-all} == all ]]; then
    python -m scripts.nonuniform.analysis --prev "$PREV" --out "$OUT"
fi
