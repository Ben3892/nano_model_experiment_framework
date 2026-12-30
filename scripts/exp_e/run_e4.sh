#!/usr/bin/env bash
# Parameterized end-to-end runner for PR #8 E4 (P2-1): 4-arm x 3-seed equal-GPU-time & equal-step routing on dev_v2.
set -euo pipefail

: "${EXP_E_DIR:?Set EXP_E_DIR to frozen Exp E dataset directory}"
: "${RESULTS_DIR:?Set RESULTS_DIR to lightweight E4 output results directory}"
: "${TMP_DIR:?Set TMP_DIR to temporary checkpoint scratch directory}"
: "${SEED_CKPT:?Set SEED_CKPT to 0.8B Seed SFT checkpoint directory}"
: "${TEACHER_CKPT:?Set TEACHER_CKPT to 4B Teacher SFT checkpoint directory}"
: "${TOKENIZER_DIR:?Set TOKENIZER_DIR to Qwen3.5 tokenizer/model directory}"

PY="${PY:-python}"
DEVICE="${DEVICE:-cuda:0}"
AMP="${AMP:-bf16}"
N_BASE_STEPS="${N_BASE_STEPS:-40}"
SAFETY_FACTOR="${SAFETY_FACTOR:-1.05}"
SEEDS="${SEEDS:-42 43 44}"
ROLLOUT_O_JSONL="${ROLLOUT_O_JSONL:-}"
ROLLOUT_O_META="${ROLLOUT_O_META:-}"
PERSIST_CKPT_DIR="${PERSIST_CKPT_DIR:-}"

mkdir -p "${RESULTS_DIR}/opd_O" "${RESULTS_DIR}/teacher_probe" "${RESULTS_DIR}/routed_data" "${RESULTS_DIR}/train_logs" "${TMP_DIR}"

# 1. Build (or reuse) cross-scale OPD base checkpoint O (4B Teacher -> 0.8B Seed SFT, 60 steps).
if [[ -z "${O_CKPT:-}" ]]; then
  echo "=== [E4 Step 1] Training cross-scale OPD base model O (60 steps, seed 42) ==="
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
    --output "${TMP_DIR}/opd_O"

  cp "${TMP_DIR}/opd_O/summary.json" "${RESULTS_DIR}/opd_O/summary.json"
  cp "${TMP_DIR}/opd_O/opd_config.json" "${RESULTS_DIR}/opd_O/opd_config.json"
  cp "${TMP_DIR}/opd_O/metrics.jsonl" "${RESULTS_DIR}/opd_O/metrics.jsonl"
  O_CKPT="${TMP_DIR}/opd_O/checkpoint"
fi

echo "=== [E4 Step 1b] Evaluating OPD base model O on dev_v2 ==="
"${PY}" -u -m scripts.exp_e.eval_suite \
  --checkpoint "${O_CKPT}" --split "${EXP_E_DIR}/dev_v2.jsonl" \
  --output-prefix "${RESULTS_DIR}/dev_v2_O" \
  --device "${DEVICE}" --amp "${AMP}" --seq-len 384 --max-new-tokens 192 \
  --eval-samples 6 --sample-temperature 0.6 --top-k 40 --rollout-batch-size 200 --seed 10042

# 2. Reuse frozen rollouts_O.jsonl if provided, otherwise generate student O rollouts now.
if [[ -z "${ROLLOUT_O_JSONL}" || ! -f "${ROLLOUT_O_JSONL}" ]]; then
  echo "=== [E4 Step 2] Generating student O k=6 rollouts on rollout.jsonl (800) ==="
  ROLLOUT_O_JSONL="${RESULTS_DIR}/routed_data/rollouts_O.jsonl"
  ROLLOUT_O_META="${RESULTS_DIR}/routed_data/rollouts_O.meta.json"
  "${PY}" -u -m scripts.exp_e.e2_crossover rollout \
    --checkpoint "${O_CKPT}" --rollout-jsonl "${EXP_E_DIR}/rollout.jsonl" \
    --output-jsonl "${ROLLOUT_O_JSONL}" --meta-json "${ROLLOUT_O_META}" \
    --samples 6 --temperature 0.8 --top-k 40 --seq-len 384 --max-new-tokens 192 \
    --rollout-batch-size 200 --seed 42 --device "${DEVICE}" --amp "${AMP}"
fi

# 3. Frozen 4B Teacher independent 0%-prefix probing (timed strictly on 0/6 subset -> T_probe_T).
echo "=== [E4 Step 3] Frozen 4B Teacher 0%-prefix probing (k=3, T=0.6, top_k=40) ==="
"${PY}" -u -m scripts.exp_e.e4_routing teacher-probe \
  --teacher-checkpoint "${TEACHER_CKPT}" \
  --rollout-jsonl "${EXP_E_DIR}/rollout.jsonl" \
  --student-rollouts "${ROLLOUT_O_JSONL}" \
  --output-dir "${RESULTS_DIR}/teacher_probe" \
  --samples 3 --temperature 0.6 --top-k 40 \
  --seq-len 384 --max-new-tokens 192 --rollout-batch-size 128 \
  --student-repeats 6 --seed 42 --device "${DEVICE}" --amp "${AMP}"

# 4. Build routed SFT datasets for all 4 arms (including per-seed Arm 2 random-matched draws).
echo "=== [E4 Step 4] Building E4 routed datasets (Arm 1 / Arm 2 / Arm 3 / Arm 4) ==="
# shellcheck disable=SC2086
"${PY}" -u -m scripts.exp_e.e4_routing build-datasets \
  --rollout-jsonl "${EXP_E_DIR}/rollout.jsonl" \
  --replay-jsonl "${EXP_E_DIR}/replay.jsonl" \
  --monitor-jsonl "${EXP_E_DIR}/monitor.jsonl" \
  --student-rollouts "${ROLLOUT_O_JSONL}" \
  --teacher-rollouts "${RESULTS_DIR}/teacher_probe/rollouts_teacher_all.jsonl" \
  --tokenizer "${TOKENIZER_DIR}" \
  --output-dir "${RESULTS_DIR}/routed_data" \
  --seq-len 384 --student-repeats 6 \
  --replay-fraction 0.4 --stable-keep-rate 0.10 \
  --routing-seed 42 --random-matched-seeds ${SEEDS} \
  --student-meta "${ROLLOUT_O_META}" \
  --teacher-meta "${RESULTS_DIR}/teacher_probe/rollouts_teacher_0of6.meta.json"

ROUTED="${RESULTS_DIR}/routed_data"

persist_inference_ckpt() {
  local src_ckpt="$1"
  local dst_name="$2"
  if [[ -n "${PERSIST_CKPT_DIR}" ]]; then
    local dst="${PERSIST_CKPT_DIR}/${dst_name}"
    rm -rf "${dst}"
    mkdir -p "${dst}"
    for f in config.json generation_config.json merges.txt model.safetensors nano_checkpoint.json tokenizer_config.json tokenizer.json vocab.json; do
      if [[ -f "${src_ckpt}/${f}" ]]; then
        cp "${src_ckpt}/${f}" "${dst}/${f}"
      fi
    done
  fi
}

persist_inference_ckpt "${O_CKPT}" "opd_O"

run_e4_arm() {
  local arm_key="$1"
  local train_file="$2"
  local steps="$3"
  local seed="$4"
  local keep_ckpt="$5"
  local run_tag="${arm_key}_seed${seed}"
  local work="${TMP_DIR}/e4_arms/${run_tag}"
  rm -rf "${work}"
  echo "--- Training E4 ${run_tag} (steps=${steps}, seed=${seed}) ---"
  "${PY}" -u -m src.train \
    --stage sft --arch hf --init-from "${O_CKPT}" \
    --train-data "${train_file}" --valid-data "${ROUTED}/monitor_sft.jsonl" \
    --device "${DEVICE}" --amp "${AMP}" \
    --seq-len 384 --batch-size 8 --grad-accum-steps 2 \
    --steps "${steps}" --lr 1e-5 --lr-schedule cosine --warmup-steps 4 \
    --eval-batches all --seed "${seed}" \
    --output "${work}"
  mkdir -p "${RESULTS_DIR}/train_logs/${run_tag}"
  cp "${work}/summary.json" "${RESULTS_DIR}/train_logs/${run_tag}/summary.json"
  cp "${work}/metrics.jsonl" "${RESULTS_DIR}/train_logs/${run_tag}/metrics.jsonl"

  "${PY}" -u -m scripts.exp_e.eval_suite \
    --checkpoint "${work}/checkpoint" --split "${EXP_E_DIR}/dev_v2.jsonl" \
    --output-prefix "${RESULTS_DIR}/dev_v2_${run_tag}" \
    --device "${DEVICE}" --amp "${AMP}" --seq-len 384 --max-new-tokens 192 \
    --eval-samples 6 --sample-temperature 0.6 --top-k 40 --rollout-batch-size 200 --seed 10042

  if [[ "${keep_ckpt}" == "1" ]]; then
    persist_inference_ckpt "${work}/checkpoint" "${run_tag}"
  fi
  rm -rf "${work}"
}

# 5. Calibrate exact marginal seconds/step (1-step vs N_BASE_STEPS on Arm 4 seed 42) -> N_EQTIME.
echo "=== [E4 Step 5] Timing 1-step SFT overhead baseline + Arm 4 (seed 42) for equal-GPU-time budget ==="
rm -rf "${TMP_DIR}/timing_1step"
"${PY}" -u -m src.train \
  --stage sft --arch hf --init-from "${O_CKPT}" \
  --train-data "${ROUTED}/arm4_student_teacher.jsonl" --valid-data "${ROUTED}/monitor_sft.jsonl" \
  --device "${DEVICE}" --amp "${AMP}" \
  --seq-len 384 --batch-size 8 --grad-accum-steps 2 \
  --steps 1 --lr 1e-5 --lr-schedule cosine --warmup-steps 0 \
  --eval-batches all --seed 42 \
  --output "${TMP_DIR}/timing_1step"
cp "${TMP_DIR}/timing_1step/summary.json" "${RESULTS_DIR}/train_logs/timing_1step_summary.json"
rm -rf "${TMP_DIR}/timing_1step"

FIRST_SEED="${SEEDS%% *}"
run_e4_arm "arm4" "${ROUTED}/arm4_student_teacher.jsonl" "${N_BASE_STEPS}" "${FIRST_SEED}" "1"

"${PY}" -u -m scripts.exp_e.e4_routing compute-budget \
  --n-base-steps "${N_BASE_STEPS}" \
  --teacher-probe-meta "${RESULTS_DIR}/teacher_probe/rollouts_teacher_0of6.meta.json" \
  --short-train-summary "${RESULTS_DIR}/train_logs/timing_1step_summary.json" \
  --base-train-summary "${RESULTS_DIR}/train_logs/arm4_seed${FIRST_SEED}/summary.json" \
  --safety-factor "${SAFETY_FACTOR}" \
  --output-json "${RESULTS_DIR}/e4_budget_plan.json"

N_EQTIME=$("${PY}" -c "import json; print(json.load(open('${RESULTS_DIR}/e4_budget_plan.json'))['equal_gpu_time_plan']['n_equal_time_steps'])")
echo "=== Equal-GPU-time step budget locked: N_base=${N_BASE_STEPS}, N_eqtime=${N_EQTIME} ==="

# 6. Run all remaining arms across all seeds (equal-step + equal-GPU-time for Arm 1 & Arm 3).
for seed in ${SEEDS}; do
  if [[ "${seed}" != "${FIRST_SEED}" ]]; then
    run_e4_arm "arm4" "${ROUTED}/arm4_student_teacher.jsonl" "${N_BASE_STEPS}" "${seed}" "1"
  fi
  run_e4_arm "arm2"        "${ROUTED}/arm2_random_matched_seed${seed}.jsonl" "${N_BASE_STEPS}" "${seed}" "1"
  run_e4_arm "arm1_eqstep" "${ROUTED}/arm1_baseline_fixed.jsonl"             "${N_BASE_STEPS}" "${seed}" "0"
  run_e4_arm "arm3_eqstep" "${ROUTED}/arm3_student_only.jsonl"               "${N_BASE_STEPS}" "${seed}" "0"
  run_e4_arm "arm1_eqtime" "${ROUTED}/arm1_baseline_fixed.jsonl"             "${N_EQTIME}"     "${seed}" "1"
  run_e4_arm "arm3_eqtime" "${ROUTED}/arm3_student_only.jsonl"               "${N_EQTIME}"     "${seed}" "1"
done

# 7. Run synchronized 10,000-draw stratified bootstrap, E1 decompositions, cost ledger & P2-1 gates.
echo "=== [E4 Step 7] Analyzing 3-seed E4 results & P2-1 gating verdict ==="
OPD_SUMMARY_ARG=()
if [[ -f "${RESULTS_DIR}/opd_O/summary.json" ]]; then
  OPD_SUMMARY_ARG=(--opd-o-summary "${RESULTS_DIR}/opd_O/summary.json")
fi
# shellcheck disable=SC2086
"${PY}" -u -m scripts.exp_e.e4_routing analyze \
  --dev-v2 "${EXP_E_DIR}/dev_v2.jsonl" \
  --results-dir "${RESULTS_DIR}" \
  --student-probe-meta "${ROLLOUT_O_META}" \
  --teacher-probe-meta "${RESULTS_DIR}/teacher_probe/rollouts_teacher_0of6.meta.json" \
  "${OPD_SUMMARY_ARG[@]}" \
  --seeds ${SEEDS} --eval-samples 6

echo "=== E4 GPU suite complete ==="
