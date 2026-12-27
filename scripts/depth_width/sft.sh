#!/usr/bin/env bash
set -euo pipefail
: "${OUT:?Set OUT to a fresh experiment directory}"
D=${D:-/root/datasets/gsm8k_sft_rsi_study/data_exp_d}
H=${H:-/root/datasets/gsm8k_opd_rsi_synergy}
models=${MODELS:-/root/models}
shared=(--stage sft --arch hf --device cuda:0 --amp bf16 --seq-len 384
        --lr-schedule cosine --eval-batches all --seed 42 --valid-data "$D/sft_valid.jsonl")
python -m src.train "${shared[@]}" --hf-model "$models/Qwen3.5-4B-Base" \
    --gradient-checkpointing --batch-size 2 --grad-accum-steps 8 \
    --steps 74 --lr 2e-5 --warmup-steps 8 --train-data "$H/teacher_sft_train.jsonl" \
    --output "$OUT/teacher"
python -m src.train "${shared[@]}" --hf-model "$models/Qwen3.5-0.8B-Base" \
    --batch-size 8 --grad-accum-steps 2 --steps 36 --lr 3e-5 --warmup-steps 4 \
    --train-data "$D/sft_train.jsonl" --output "$OUT/seed"
