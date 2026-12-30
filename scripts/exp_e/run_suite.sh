#!/usr/bin/env bash
# Parameterized end-to-end runner for Exp E: P1-2 (Ridge 0-step), P1-3 (E2 2x2 + E1 384-tok), P1-4 (E3 probe).
set -euo pipefail

: "${EXP_E_DIR:?Set EXP_E_DIR to frozen Exp E dataset directory}"
: "${RESULTS_DIR:?Set RESULTS_DIR to lightweight output results directory}"
: "${TMP_DIR:?Set TMP_DIR to temporary checkpoint scratch directory}"
: "${SEED_CKPT:?Set SEED_CKPT to 0.8B Seed SFT checkpoint directory}"
: "${TEACHER_CKPT:?Set TEACHER_CKPT to 4B Teacher SFT checkpoint directory}"
: "${TOKENIZER_DIR:?Set TOKENIZER_DIR to Qwen3.5 tokenizer/model directory}"

PY="${PY:-python}"
DEVICE="${DEVICE:-cuda:0}"
AMP="${AMP:-bf16}"

mkdir -p "${RESULTS_DIR}/exp1_ridge" "${RESULTS_DIR}/exp2_e2" "${RESULTS_DIR}/exp3_e3" "${TMP_DIR}"

echo "=== [Exp 1 / P1-2 Stage 1] Uniform 3072 Ridge down_proj 0-step screening ==="
"${PY}" -u -m scripts.exp_e.ridge_screen \
  --seed-checkpoint "${SEED_CKPT}" \
  --calib-fit "${EXP_E_DIR}/calib_fit.jsonl" \
  --calib-val "${EXP_E_DIR}/calib_val.jsonl" \
  --dev-v2 "${EXP_E_DIR}/dev_v2.jsonl" \
  --results-dir "${RESULTS_DIR}/exp1_ridge" \
  --tmp-ckpt-dir "${TMP_DIR}/exp1_ridge" \
  --width 3072 \
  --alphas 1e-4 1e-3 1e-2 1e-1 \
  --device "${DEVICE}" --amp "${AMP}" \
  --seq-len 384 --max-new-tokens 192 --batch-size 8 \
  --eval-samples 6 --sample-temperature 0.6 --top-k 40 \
  --rollout-batch-size 200 --eval-seed 10042
rm -rf "${TMP_DIR}/exp1_ridge"

echo "=== [Exp 2 / P1-3] Cross-Scale OPD (O) + E2 3-seed 2x2 + E1 384-token control ==="
"${PY}" -u -m src.opd.run_opd \
  --teacher-checkpoint "${TEACHER_CKPT}" \
  --student-checkpoint "${SEED_CKPT}" \
  --train-data "${EXP_E_DIR}/rollout.jsonl" \
  --valid-data "${EXP_E_DIR}/sft_valid.jsonl" \
  --replay-data "${EXP_E_DIR}/replay.jsonl" \
  --sft-alpha 0.15 --replay-fraction 0.0 \
  --trajectory-mode student_on_policy \
  --objective forward_kl --distill-temperature 1.5 \
  --rollout-temperature 0.8 --rollout-top-k 40 \
  --max-new-tokens 192 --steps 60 --seq-len 384 \
  --batch-size 4 --grad-accum-steps 4 --rollout-batch-size 16 \
  --eval-batches 32 --lr 2e-5 --lr-schedule cosine --warmup-steps 6 \
  --amp "${AMP}" --student-device "${DEVICE}" --teacher-device "${DEVICE}" \
  --gradient-checkpointing --loss-chunk-size 256 --seed 42 \
  --output "${TMP_DIR}/exp2_O_opd"

mkdir -p "${RESULTS_DIR}/exp2_e2/opd_O" "${RESULTS_DIR}/exp2_e2/frozen_data" "${RESULTS_DIR}/exp2_e2/train_logs"
cp "${TMP_DIR}/exp2_O_opd/summary.json" "${RESULTS_DIR}/exp2_e2/opd_O/summary.json"
cp "${TMP_DIR}/exp2_O_opd/opd_config.json" "${RESULTS_DIR}/exp2_e2/opd_O/opd_config.json"
cp "${TMP_DIR}/exp2_O_opd/metrics.jsonl" "${RESULTS_DIR}/exp2_e2/opd_O/metrics.jsonl"
O_CKPT="${TMP_DIR}/exp2_O_opd/checkpoint"

# Evaluate S and O on dev_v2 at standard 192-token and relaxed 384-token budgets.
for pair in "S:${SEED_CKPT}" "O:${O_CKPT}"; do
  tag="${pair%%:*}"
  ckpt="${pair#*:}"
  "${PY}" -u -m scripts.exp_e.eval_suite \
    --checkpoint "${ckpt}" --split "${EXP_E_DIR}/dev_v2.jsonl" \
    --output-prefix "${RESULTS_DIR}/exp2_e2/dev_v2_${tag}" \
    --device "${DEVICE}" --amp "${AMP}" --seq-len 384 --max-new-tokens 192 \
    --eval-samples 6 --sample-temperature 0.6 --top-k 40 --rollout-batch-size 200 --seed 10042
  "${PY}" -u -m scripts.exp_e.eval_suite \
    --checkpoint "${ckpt}" --split "${EXP_E_DIR}/dev_v2.jsonl" \
    --output-prefix "${RESULTS_DIR}/exp2_e2/dev_v2_len384_${tag}" \
    --device "${DEVICE}" --amp "${AMP}" --seq-len 576 --max-new-tokens 384 \
    --eval-samples 6 --sample-temperature 0.6 --top-k 40 --rollout-batch-size 200 --seed 10042 \
    --skip-gold-nll
done

# Freeze rollout pools from S and O on rollout.jsonl (800).
for pair in "S:${SEED_CKPT}" "O:${O_CKPT}"; do
  tag="${pair%%:*}"
  ckpt="${pair#*:}"
  "${PY}" -u -m scripts.exp_e.e2_crossover rollout \
    --checkpoint "${ckpt}" --rollout-jsonl "${EXP_E_DIR}/rollout.jsonl" \
    --output-jsonl "${RESULTS_DIR}/exp2_e2/frozen_data/rollouts_${tag}.jsonl" \
    --meta-json "${RESULTS_DIR}/exp2_e2/frozen_data/rollouts_${tag}.meta.json" \
    --samples 6 --temperature 0.8 --top-k 40 --seq-len 384 --max-new-tokens 192 \
    --rollout-batch-size 200 --seed 42 --device "${DEVICE}" --amp "${AMP}"
done

"${PY}" -u -m scripts.exp_e.e2_crossover freeze-datasets \
  --rollout-jsonl "${EXP_E_DIR}/rollout.jsonl" \
  --replay-jsonl "${EXP_E_DIR}/replay.jsonl" \
  --monitor-jsonl "${EXP_E_DIR}/monitor.jsonl" \
  --rollouts-s "${RESULTS_DIR}/exp2_e2/frozen_data/rollouts_S.jsonl" \
  --rollouts-o "${RESULTS_DIR}/exp2_e2/frozen_data/rollouts_O.jsonl" \
  --s-meta "${RESULTS_DIR}/exp2_e2/frozen_data/rollouts_S.meta.json" \
  --o-meta "${RESULTS_DIR}/exp2_e2/frozen_data/rollouts_O.meta.json" \
  --tokenizer "${TOKENIZER_DIR}" \
  --output-dir "${RESULTS_DIR}/exp2_e2/frozen_data" \
  --replay-fraction 0.4 --max-correct-per-prompt 1 \
  --max-fresh-supervised-tokens 200000 --seed 42

FROZEN="${RESULTS_DIR}/exp2_e2/frozen_data"

run_rsi_arm() {
  local arm_name="$1"
  local init_ckpt="$2"
  local train_file="$3"
  local seed="$4"
  local do_len384="$5"
  local run_tag="${arm_name}_seed${seed}"
  local work="${TMP_DIR}/exp2_arms/${run_tag}"
  rm -rf "${work}"
  echo "--- Training E2 arm ${run_tag} ---"
  "${PY}" -u -m src.train \
    --stage sft --arch hf --init-from "${init_ckpt}" \
    --train-data "${train_file}" --valid-data "${FROZEN}/monitor_sft.jsonl" \
    --device "${DEVICE}" --amp "${AMP}" \
    --seq-len 384 --batch-size 8 --grad-accum-steps 2 \
    --steps 35 --lr 1e-5 --lr-schedule cosine --warmup-steps 4 \
    --eval-batches all --seed "${seed}" \
    --output "${work}"
  mkdir -p "${RESULTS_DIR}/exp2_e2/train_logs/${run_tag}"
  cp "${work}/summary.json" "${RESULTS_DIR}/exp2_e2/train_logs/${run_tag}/summary.json"
  cp "${work}/metrics.jsonl" "${RESULTS_DIR}/exp2_e2/train_logs/${run_tag}/metrics.jsonl"

  "${PY}" -u -m scripts.exp_e.eval_suite \
    --checkpoint "${work}/checkpoint" --split "${EXP_E_DIR}/dev_v2.jsonl" \
    --output-prefix "${RESULTS_DIR}/exp2_e2/dev_v2_${run_tag}" \
    --device "${DEVICE}" --amp "${AMP}" --seq-len 384 --max-new-tokens 192 \
    --eval-samples 6 --sample-temperature 0.6 --top-k 40 --rollout-batch-size 200 --seed 10042

  if [[ "${do_len384}" == "1" ]]; then
    "${PY}" -u -m scripts.exp_e.eval_suite \
      --checkpoint "${work}/checkpoint" --split "${EXP_E_DIR}/dev_v2.jsonl" \
      --output-prefix "${RESULTS_DIR}/exp2_e2/dev_v2_len384_${run_tag}" \
      --device "${DEVICE}" --amp "${AMP}" --seq-len 576 --max-new-tokens 384 \
      --eval-samples 6 --sample-temperature 0.6 --top-k 40 --rollout-batch-size 200 --seed 10042 \
      --skip-gold-nll
  fi
  rm -rf "${work}"
}

for seed in 42 43 44; do
  len_flag=0
  if [[ "${seed}" == "42" ]]; then
    len_flag=1
  fi
  run_rsi_arm "A" "${SEED_CKPT}" "${FROZEN}/D_S.jsonl" "${seed}" "${len_flag}"
  run_rsi_arm "B" "${SEED_CKPT}" "${FROZEN}/D_O.jsonl" "${seed}" "0"
  run_rsi_arm "C" "${O_CKPT}"    "${FROZEN}/D_S.jsonl" "${seed}" "0"
  run_rsi_arm "D" "${O_CKPT}"    "${FROZEN}/D_O.jsonl" "${seed}" "${len_flag}"
done

# Seed-42 length-matched intersection controls (coverage vs quality separation).
run_rsi_arm "E_inter_O" "${O_CKPT}" "${FROZEN}/D_inter_O.jsonl" 42 "0"
run_rsi_arm "E_inter_S" "${O_CKPT}" "${FROZEN}/D_inter_S.jsonl" 42 "0"

rm -rf "${TMP_DIR}/exp2_O_opd"

"${PY}" -u -m scripts.exp_e.e2_crossover analyze \
  --dev-v2 "${EXP_E_DIR}/dev_v2.jsonl" \
  --results-dir "${RESULTS_DIR}/exp2_e2" \
  --seeds 42 43 44 --eval-samples 6

echo "=== [Exp 3 / P1-4] E3 100-question same-prefix Teacher vs Student continuation probe ==="
"${PY}" -u -m scripts.exp_e.e3_prefix_probe \
  --rollout-jsonl "${EXP_E_DIR}/rollout.jsonl" \
  --student-rollouts "${FROZEN}/rollouts_S.jsonl" \
  --student-checkpoint "${SEED_CKPT}" \
  --teacher-checkpoint "${TEACHER_CKPT}" \
  --results-dir "${RESULTS_DIR}/exp3_e3" \
  --repeats 3 --max-new-tokens 192 --seq-len 576 \
  --temperature 0.6 --top-k 40 \
  --student-batch-size 128 --teacher-batch-size 64 \
  --seed 20261230 --device "${DEVICE}" --amp "${AMP}"

echo "=== Exp E GPU suite complete ==="
