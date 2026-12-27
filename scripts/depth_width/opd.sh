#!/usr/bin/env bash
set -euo pipefail
: "${OUT:?Set OUT to the experiment directory}"
D=${D:-/root/datasets/gsm8k_sft_rsi_study/data_exp_d}
case "$1" in
  original) init="$OUT/seed/checkpoint";;
  shallow|deep) init="$OUT/$1/checkpoint";;
  *) exit 2;;
esac
python -m src.opd.run_opd \
    --teacher-checkpoint "$OUT/teacher/checkpoint" --student-checkpoint "$init" \
    --train-data "$D/rsi/rollout.jsonl" --valid-data "$D/sft_valid.jsonl" \
    --replay-data "$D/rsi/replay.jsonl" --sft-alpha 0.15 \
    --trajectory-mode mixed --student-ratio 0.5 --objective forward_kl \
    --distill-temperature 1.5 --rollout-temperature 0.8 --rollout-top-k 40 \
    --max-new-tokens 192 --steps 60 --seq-len 384 --batch-size 4 --grad-accum-steps 4 \
    --rollout-batch-size 16 --eval-batches 32 --lr 2e-5 --lr-schedule cosine --warmup-steps 6 \
    --amp bf16 --student-device cuda:0 --teacher-device cuda:0 \
    --gradient-checkpointing --loss-chunk-size 256 --seed 42 --output "$OUT/$1/opd"
