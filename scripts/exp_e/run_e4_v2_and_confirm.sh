#!/usr/bin/env bash
# Parameterized end-to-end runner for E4-v2 (two-stage synthesis on dev_v2) and P2-2 (locked confirm_v2).
set -euo pipefail

: "${EXP_E_DIR:?Set EXP_E_DIR to frozen Exp E dataset directory}"
: "${E4_V1_DIR:?Set E4_V1_DIR to completed E4-v1 results directory}"
: "${V2_DIR:?Set V2_DIR to E4-v2 output directory}"
: "${CONFIRM_DIR:?Set CONFIRM_DIR to P2-2 locked confirm_v2 output directory}"
: "${TMP_DIR:?Set TMP_DIR to temporary checkpoint scratch directory}"
: "${SEED_CKPT:?Set SEED_CKPT to 0.8B Seed SFT checkpoint directory}"
: "${TEACHER_CKPT:?Set TEACHER_CKPT to 4B Teacher SFT checkpoint directory}"
: "${O_CKPT:?Set O_CKPT to persisted cross-scale OPD base checkpoint O}"
: "${TOKENIZER_DIR:?Set TOKENIZER_DIR to Qwen3.5 tokenizer directory}"
: "${ROLLOUT_O_JSONL:?Set ROLLOUT_O_JSONL to frozen student O rollouts JSONL}"
: "${ROLLOUT_O_META:?Set ROLLOUT_O_META to frozen student O rollouts metadata JSON}"

PY="${PY:-python}"
DEVICE="${DEVICE:-cuda:0}"
AMP="${AMP:-bf16}"
SEEDS="${SEEDS:-42 43 44}"
EXPECTED_CONFIRM_SHA="${EXPECTED_CONFIRM_SHA:-5762c55755586dd10dcf6332155b1cab508e69c2e61e38412a71094231b5ce42}"
V2B_R1_STEPS="${V2B_R1_STEPS:-100}"
V2B_R2_STEPS="${V2B_R2_STEPS:-100}"
CONFIRM_BATCH_SIZE="${CONFIRM_BATCH_SIZE:-150}"
RUN_V2="${RUN_V2:-1}"
RUN_V2A_ONLY="${RUN_V2A_ONLY:-0}"
RUN_CONFIRM="${RUN_CONFIRM:-1}"

if [[ "${RUN_V2}" == "1" || "${RUN_V2A_ONLY}" == "1" ]]; then
mkdir -p "${V2_DIR}/teacher_probe_k1" "${V2_DIR}/v2a_data" "${V2_DIR}/v2b_data" \
  "${V2_DIR}/rerolls" "${V2_DIR}/train_logs" "${V2_DIR}/checkpoints" "${TMP_DIR}"

persist_inference_ckpt() {
  local src_ckpt="$1"
  local dst_dir="$2"
  rm -rf "${dst_dir}"
  mkdir -p "${dst_dir}"
  for f in config.json generation_config.json merges.txt model.safetensors nano_checkpoint.json tokenizer_config.json tokenizer.json vocab.json; do
    if [[ -f "${src_ckpt}/${f}" ]]; then
      cp "${src_ckpt}/${f}" "${dst_dir}/${f}"
    fi
  done
}

# 1. Fast Greedy Teacher k=1 probe on O's 384 0/6 unsolved blind-spot questions (reuse if present).
if [[ ! -f "${V2_DIR}/teacher_probe_k1/rollouts_teacher_k1_0of6.meta.json" ]]; then
echo "=== [E4-v2 Step 1] Fast greedy (k=1, T=0) frozen 4B Teacher probe on O's 0/6 subset ==="
"${PY}" -u -m scripts.exp_e.e4_v2_synthesis teacher-probe-greedy \
  --teacher-checkpoint "${TEACHER_CKPT}" \
  --rollout-jsonl "${EXP_E_DIR}/rollout.jsonl" \
  --student-rollouts "${ROLLOUT_O_JSONL}" \
  --output-dir "${V2_DIR}/teacher_probe_k1" \
  --seq-len 384 --max-new-tokens 192 --rollout-batch-size 128 \
  --student-repeats 6 --seed 42 --device "${DEVICE}" --amp "${AMP}"
fi

# 2. Build E4-v2A Phase 1 (k=1 teacher + student boundary) and Phase 2 (pure Arm 3) datasets.
if [[ ! -f "${V2_DIR}/v2a_data/v2a_data_manifest.json" ]]; then
echo "=== [E4-v2 Step 2] Building E4-v2A two-phase curriculum datasets ==="
"${PY}" -u -m scripts.exp_e.e4_v2_synthesis build-v2a-data \
  --rollout-jsonl "${EXP_E_DIR}/rollout.jsonl" \
  --replay-jsonl "${EXP_E_DIR}/replay.jsonl" \
  --monitor-jsonl "${EXP_E_DIR}/monitor.jsonl" \
  --student-rollouts "${ROLLOUT_O_JSONL}" \
  --teacher-k1-rollouts "${V2_DIR}/teacher_probe_k1/rollouts_teacher_k1_0of6.jsonl" \
  --tokenizer "${TOKENIZER_DIR}" \
  --output-dir "${V2_DIR}/v2a_data" \
  --seq-len 384 --student-repeats 6 \
  --replay-fraction 0.4 --stable-keep-rate 0.10 --routing-seed 42 \
  --student-meta "${ROLLOUT_O_META}" \
  --teacher-meta "${V2_DIR}/teacher_probe_k1/rollouts_teacher_k1_0of6.meta.json"
fi

# 3. Compute strict <= min-seed(Arm 3 eqtime) step budget for E4-v2A.
TARGET_V2A_S=$("${PY}" -c "
import json
d = json.load(open('${E4_V1_DIR}/e4_analysis_summary.json'))
vals = [v['T_total_seconds'] for v in d['cost_ledger']['by_arm']['arm3_eqtime']['per_seed'].values()]
print(f'{min(vals):.3f}')
")
echo "=== [E4-v2 Step 3] Planning E4-v2A budget strictly under min-seed Arm 3 eqtime (${TARGET_V2A_S}s) ==="
"${PY}" -u -m scripts.exp_e.e4_v2_synthesis plan-v2a-budget \
  --target-total-seconds "${TARGET_V2A_S}" \
  --student-probe-meta "${ROLLOUT_O_META}" \
  --teacher-k1-probe-meta "${V2_DIR}/teacher_probe_k1/rollouts_teacher_k1_0of6.meta.json" \
  --e4-budget-plan "${E4_V1_DIR}/e4_budget_plan.json" \
  --safety-buffer-seconds 15.0 --step-time-safety-factor 1.22 \
  --fixed-overhead-override 40.0 --phase1-fraction 0.60 --max-total-steps 200 \
  --output-json "${V2_DIR}/v2a_budget_plan.json"

P1_STEPS=$("${PY}" -c "import json; print(json.load(open('${V2_DIR}/v2a_budget_plan.json'))['phase1_steps'])")
P2_STEPS=$("${PY}" -c "import json; print(json.load(open('${V2_DIR}/v2a_budget_plan.json'))['phase2_steps'])")
echo "Locked E4-v2A curriculum: Phase 1 = ${P1_STEPS} steps, Phase 2 = ${P2_STEPS} steps"

# 4. Run E4-v2A across 3 seeds and evaluate on dev_v2.
for seed in ${SEEDS}; do
  run_tag="e4_v2a_seed${seed}"
  work="${TMP_DIR}/${run_tag}"
  rm -rf "${work}"
  echo "=== [E4-v2 Step 4] Training ${run_tag} (${P1_STEPS} + ${P2_STEPS} steps, in-memory switch) ==="
  "${PY}" -u -m scripts.exp_e.e4_v2_synthesis train-curriculum \
    --arch hf --init-from "${O_CKPT}" \
    --phase1-data "${V2_DIR}/v2a_data/v2a_phase1_k1_student_teacher.jsonl" \
    --phase2-data "${V2_DIR}/v2a_data/v2a_phase2_student_only.jsonl" \
    --valid-data "${V2_DIR}/v2a_data/monitor_sft.jsonl" \
    --phase1-steps "${P1_STEPS}" --phase2-steps "${P2_STEPS}" \
    --seq-len 384 --batch-size 8 --grad-accum-steps 2 \
    --lr 1e-5 --lr-schedule cosine --warmup-steps 4 \
    --eval-batches all --seed "${seed}" \
    --device "${DEVICE}" --amp "${AMP}" \
    --output "${work}"

  mkdir -p "${V2_DIR}/train_logs/${run_tag}"
  cp "${work}/summary.json" "${V2_DIR}/train_logs/${run_tag}/summary.json"
  cp "${work}/metrics.jsonl" "${V2_DIR}/train_logs/${run_tag}/metrics.jsonl"

  "${PY}" -u -m scripts.exp_e.eval_suite \
    --checkpoint "${work}/checkpoint" --split "${EXP_E_DIR}/dev_v2.jsonl" \
    --output-prefix "${V2_DIR}/dev_v2_${run_tag}" \
    --device "${DEVICE}" --amp "${AMP}" --seq-len 384 --max-new-tokens 192 \
    --eval-samples 6 --sample-temperature 0.6 --top-k 40 --rollout-batch-size 200 --seed 10042

  persist_inference_ckpt "${work}/checkpoint" "${V2_DIR}/checkpoints/${run_tag}"
  rm -rf "${work}"
done

# 5. Run E4-v2B (Round 1 on Arm 4 -> Student k=6 Re-Rollout -> Round 2 pure student routed) across 3 seeds.
if [[ "${RUN_V2A_ONLY}" != "1" ]]; then
ROUTED_V1="${E4_V1_DIR}/routed_data"
for seed in ${SEEDS}; do
  r1_tag="e4_v2b_r1_seed${seed}"
  r2_tag="e4_v2b_r2_seed${seed}"
  work_r1="${TMP_DIR}/${r1_tag}"
  work_r2="${TMP_DIR}/${r2_tag}"
  rm -rf "${work_r1}" "${work_r2}"

  echo "=== [E4-v2 Step 5a] Training ${r1_tag} (${V2B_R1_STEPS} steps on Arm 4 data) ==="
  "${PY}" -u -m src.train \
    --stage sft --arch hf --init-from "${O_CKPT}" \
    --train-data "${ROUTED_V1}/arm4_student_teacher.jsonl" \
    --valid-data "${ROUTED_V1}/monitor_sft.jsonl" \
    --device "${DEVICE}" --amp "${AMP}" \
    --seq-len 384 --batch-size 8 --grad-accum-steps 2 \
    --steps "${V2B_R1_STEPS}" --lr 1e-5 --lr-schedule cosine --warmup-steps 4 \
    --eval-batches all --seed "${seed}" \
    --output "${work_r1}"
  mkdir -p "${V2_DIR}/train_logs/${r1_tag}"
  cp "${work_r1}/summary.json" "${V2_DIR}/train_logs/${r1_tag}/summary.json"
  cp "${work_r1}/metrics.jsonl" "${V2_DIR}/train_logs/${r1_tag}/metrics.jsonl"

  "${PY}" -u -m scripts.exp_e.eval_suite \
    --checkpoint "${work_r1}/checkpoint" --split "${EXP_E_DIR}/dev_v2.jsonl" \
    --output-prefix "${V2_DIR}/dev_v2_${r1_tag}" \
    --device "${DEVICE}" --amp "${AMP}" --seq-len 384 --max-new-tokens 192 \
    --eval-samples 6 --sample-temperature 0.6 --top-k 40 --rollout-batch-size 200 --seed 10042

  echo "=== [E4-v2 Step 5b] Re-rolling Round-1 student ${r1_tag} on rollout.jsonl (k=6) ==="
  "${PY}" -u -m scripts.exp_e.e2_crossover rollout \
    --checkpoint "${work_r1}/checkpoint" \
    --rollout-jsonl "${EXP_E_DIR}/rollout.jsonl" \
    --output-jsonl "${V2_DIR}/rerolls/${r1_tag}.jsonl" \
    --meta-json "${V2_DIR}/rerolls/${r1_tag}.meta.json" \
    --samples 6 --temperature 0.8 --top-k 40 --seq-len 384 --max-new-tokens 192 \
    --rollout-batch-size 200 --seed $((seed + 1000)) --device "${DEVICE}" --amp "${AMP}"

  "${PY}" -u -m scripts.exp_e.e4_v2_synthesis build-r2-data \
    --rollout-jsonl "${EXP_E_DIR}/rollout.jsonl" \
    --replay-jsonl "${EXP_E_DIR}/replay.jsonl" \
    --r0-student-rollouts "${ROLLOUT_O_JSONL}" \
    --r1-student-rollouts "${V2_DIR}/rerolls/${r1_tag}.jsonl" \
    --r0-teacher-rollouts "${E4_V1_DIR}/teacher_probe/rollouts_teacher_0of6.jsonl" \
    --tokenizer "${TOKENIZER_DIR}" \
    --output-jsonl "${V2_DIR}/v2b_data/e4_v2b_r2_seed${seed}.jsonl" \
    --manifest-json "${V2_DIR}/v2b_data/e4_v2b_r2_seed${seed}.manifest.json" \
    --mode student_routed --arm-label "e4_v2b_r2_seed${seed}" \
    --seq-len 384 --student-repeats 6 --replay-fraction 0.4 --stable-keep-rate 0.10 --routing-seed "${seed}"

  echo "=== [E4-v2 Step 5c] Training ${r2_tag} (${V2B_R2_STEPS} steps, 100% student on-policy routed) ==="
  "${PY}" -u -m src.train \
    --stage sft --arch hf --init-from "${work_r1}/checkpoint" \
    --train-data "${V2_DIR}/v2b_data/e4_v2b_r2_seed${seed}.jsonl" \
    --valid-data "${ROUTED_V1}/monitor_sft.jsonl" \
    --device "${DEVICE}" --amp "${AMP}" \
    --seq-len 384 --batch-size 8 --grad-accum-steps 2 \
    --steps "${V2B_R2_STEPS}" --lr 1e-5 --lr-schedule cosine --warmup-steps 4 \
    --eval-batches all --seed $((seed + 200)) \
    --output "${work_r2}"
  mkdir -p "${V2_DIR}/train_logs/${r2_tag}"
  cp "${work_r2}/summary.json" "${V2_DIR}/train_logs/${r2_tag}/summary.json"
  cp "${work_r2}/metrics.jsonl" "${V2_DIR}/train_logs/${r2_tag}/metrics.jsonl"

  "${PY}" -u -m scripts.exp_e.eval_suite \
    --checkpoint "${work_r2}/checkpoint" --split "${EXP_E_DIR}/dev_v2.jsonl" \
    --output-prefix "${V2_DIR}/dev_v2_e4_v2b_seed${seed}" \
    --device "${DEVICE}" --amp "${AMP}" --seq-len 384 --max-new-tokens 192 \
    --eval-samples 6 --sample-temperature 0.6 --top-k 40 --rollout-batch-size 200 --seed 10042

  persist_inference_ckpt "${work_r2}/checkpoint" "${V2_DIR}/checkpoints/e4_v2b_seed${seed}"
  rm -rf "${work_r1}" "${work_r2}"
done

# 6. Plan and run strictly equal-total-GPU-time two-round baseline `Arm 1-v2B eqtime`.
echo "=== [E4-v2 Step 6a] Computing nominal Round-1 equal-GPU-time budget for Arm 1-v2B ==="
"${PY}" -u -m scripts.exp_e.e4_v2_synthesis plan-v2b-budget \
  --n-r1-v2b "${V2B_R1_STEPS}" --n-r2-v2b "${V2B_R2_STEPS}" \
  --teacher-k3-probe-meta "${E4_V1_DIR}/teacher_probe/rollouts_teacher_0of6.meta.json" \
  --e4-budget-plan "${E4_V1_DIR}/e4_budget_plan.json" \
  --safety-factor 1.05 --output-json "${V2_DIR}/v2b_budget_plan_nominal.json"

ARM1_R1_STEPS=$("${PY}" -c "import json; print(json.load(open('${V2_DIR}/v2b_budget_plan_nominal.json'))['n_r1_arm1'])")
echo "Locked Arm 1-v2B Round-1 steps = ${ARM1_R1_STEPS}"

# Run Arm 1-v2B Round 1 + reroll on ALL 3 seeds first, then lock exact equal-GPU-time Round 2 steps.
for seed in ${SEEDS}; do
  r1_tag="arm1_v2b_r1_seed${seed}"
  work_r1="${TMP_DIR}/${r1_tag}"
  rm -rf "${work_r1}"

  echo "=== [E4-v2 Step 6b] Training ${r1_tag} (${ARM1_R1_STEPS} steps on Arm 1 fixed data) ==="
  "${PY}" -u -m src.train \
    --stage sft --arch hf --init-from "${O_CKPT}" \
    --train-data "${ROUTED_V1}/arm1_baseline_fixed.jsonl" \
    --valid-data "${ROUTED_V1}/monitor_sft.jsonl" \
    --device "${DEVICE}" --amp "${AMP}" \
    --seq-len 384 --batch-size 8 --grad-accum-steps 2 \
    --steps "${ARM1_R1_STEPS}" --lr 1e-5 --lr-schedule cosine --warmup-steps 4 \
    --eval-batches all --seed "${seed}" \
    --output "${work_r1}"
  mkdir -p "${V2_DIR}/train_logs/${r1_tag}"
  cp "${work_r1}/summary.json" "${V2_DIR}/train_logs/${r1_tag}/summary.json"
  cp "${work_r1}/metrics.jsonl" "${V2_DIR}/train_logs/${r1_tag}/metrics.jsonl"

  "${PY}" -u -m scripts.exp_e.eval_suite \
    --checkpoint "${work_r1}/checkpoint" --split "${EXP_E_DIR}/dev_v2.jsonl" \
    --output-prefix "${V2_DIR}/dev_v2_${r1_tag}" \
    --device "${DEVICE}" --amp "${AMP}" --seq-len 384 --max-new-tokens 192 \
    --eval-samples 6 --sample-temperature 0.6 --top-k 40 --rollout-batch-size 200 --seed 10042

  echo "=== [E4-v2 Step 6c] Re-rolling Round-1 fixed baseline ${r1_tag} on rollout.jsonl (k=6) ==="
  "${PY}" -u -m scripts.exp_e.e2_crossover rollout \
    --checkpoint "${work_r1}/checkpoint" \
    --rollout-jsonl "${EXP_E_DIR}/rollout.jsonl" \
    --output-jsonl "${V2_DIR}/rerolls/${r1_tag}.jsonl" \
    --meta-json "${V2_DIR}/rerolls/${r1_tag}.meta.json" \
    --samples 6 --temperature 0.8 --top-k 40 --seq-len 384 --max-new-tokens 192 \
    --rollout-batch-size 200 --seed $((seed + 1000)) --device "${DEVICE}" --amp "${AMP}"

  "${PY}" -u -m scripts.exp_e.e4_v2_synthesis build-r2-data \
    --rollout-jsonl "${EXP_E_DIR}/rollout.jsonl" \
    --replay-jsonl "${EXP_E_DIR}/replay.jsonl" \
    --r0-student-rollouts "${ROLLOUT_O_JSONL}" \
    --r1-student-rollouts "${V2_DIR}/rerolls/${r1_tag}.jsonl" \
    --r0-teacher-rollouts "${E4_V1_DIR}/teacher_probe/rollouts_teacher_0of6.jsonl" \
    --tokenizer "${TOKENIZER_DIR}" \
    --output-jsonl "${V2_DIR}/v2b_data/arm1_v2b_r2_seed${seed}.jsonl" \
    --manifest-json "${V2_DIR}/v2b_data/arm1_v2b_r2_seed${seed}.manifest.json" \
    --mode baseline_fixed --arm-label "arm1_v2b_r2_seed${seed}" \
    --seq-len 384 --student-repeats 6 --replay-fraction 0.4 --routing-seed "${seed}"
done

# Compute locked uniform Round-2 steps for Arm 1-v2B so T_total(Arm 1-v2B) >= T_total(E4-v2B) on 3/3 seeds.
read -r V2B_MAX_T ARM1_MIN_SOFAR < <("${PY}" -c "
import json
t_s = float(json.load(open('${ROLLOUT_O_META}'))['elapsed_seconds'])
t_t3 = float(json.load(open('${E4_V1_DIR}/teacher_probe/rollouts_teacher_0of6.meta.json'))['elapsed_seconds'])
seeds = [int(x) for x in '${SEEDS}'.split()]
v2b_tots = []
a1_sofar = []
for s in seeds:
    r1 = float(json.load(open(f'${V2_DIR}/train_logs/e4_v2b_r1_seed{s}/summary.json'))['elapsed_seconds'])
    rr = float(json.load(open(f'${V2_DIR}/rerolls/e4_v2b_r1_seed{s}.meta.json'))['elapsed_seconds'])
    r2 = float(json.load(open(f'${V2_DIR}/train_logs/e4_v2b_r2_seed{s}/summary.json'))['elapsed_seconds'])
    v2b_tots.append(t_s + t_t3 + r1 + rr + r2)
    a1_r1 = float(json.load(open(f'${V2_DIR}/train_logs/arm1_v2b_r1_seed{s}/summary.json'))['elapsed_seconds'])
    a1_rr = float(json.load(open(f'${V2_DIR}/rerolls/arm1_v2b_r1_seed{s}.meta.json'))['elapsed_seconds'])
    a1_sofar.append(t_s + a1_r1 + a1_rr)
print(f'{max(v2b_tots):.3f} {min(a1_sofar):.3f}')
")
echo "=== [E4-v2 Step 6d] Locking uniform Round-2 steps (max_v2b=${V2B_MAX_T}s, min_arm1_sofar=${ARM1_MIN_SOFAR}s) ==="
"${PY}" -u -m scripts.exp_e.e4_v2_synthesis plan-v2b-budget \
  --n-r1-v2b "${V2B_R1_STEPS}" --n-r2-v2b "${V2B_R2_STEPS}" \
  --teacher-k3-probe-meta "${E4_V1_DIR}/teacher_probe/rollouts_teacher_0of6.meta.json" \
  --e4-budget-plan "${E4_V1_DIR}/e4_budget_plan.json" \
  --safety-factor 1.05 \
  --v2b-max-total-seconds "${V2B_MAX_T}" \
  --arm1-elapsed-before-r2-seconds "${ARM1_MIN_SOFAR}" \
  --r2-safety-buffer-seconds 20.0 \
  --output-json "${V2_DIR}/v2b_budget_plan_locked.json"

ARM1_R2_STEPS=$("${PY}" -c "import json; print(json.load(open('${V2_DIR}/v2b_budget_plan_locked.json'))['n_r2_arm1'])")
echo "Locked Arm 1-v2B Round-2 steps = ${ARM1_R2_STEPS}"

for seed in ${SEEDS}; do
  r1_tag="arm1_v2b_r1_seed${seed}"
  r2_tag="arm1_v2b_r2_seed${seed}"
  work_r1="${TMP_DIR}/${r1_tag}"
  work_r2="${TMP_DIR}/${r2_tag}"
  rm -rf "${work_r2}"

  echo "=== [E4-v2 Step 6e] Training ${r2_tag} (${ARM1_R2_STEPS} steps on Arm 1 Round-2 fixed data) ==="
  "${PY}" -u -m src.train \
    --stage sft --arch hf --init-from "${work_r1}/checkpoint" \
    --train-data "${V2_DIR}/v2b_data/arm1_v2b_r2_seed${seed}.jsonl" \
    --valid-data "${ROUTED_V1}/monitor_sft.jsonl" \
    --device "${DEVICE}" --amp "${AMP}" \
    --seq-len 384 --batch-size 8 --grad-accum-steps 2 \
    --steps "${ARM1_R2_STEPS}" --lr 1e-5 --lr-schedule cosine --warmup-steps 4 \
    --eval-batches all --seed $((seed + 200)) \
    --output "${work_r2}"
  mkdir -p "${V2_DIR}/train_logs/${r2_tag}"
  cp "${work_r2}/summary.json" "${V2_DIR}/train_logs/${r2_tag}/summary.json"
  cp "${work_r2}/metrics.jsonl" "${V2_DIR}/train_logs/${r2_tag}/metrics.jsonl"

  "${PY}" -u -m scripts.exp_e.eval_suite \
    --checkpoint "${work_r2}/checkpoint" --split "${EXP_E_DIR}/dev_v2.jsonl" \
    --output-prefix "${V2_DIR}/dev_v2_arm1_v2b_eqtime_seed${seed}" \
    --device "${DEVICE}" --amp "${AMP}" --seq-len 384 --max-new-tokens 192 \
    --eval-samples 6 --sample-temperature 0.6 --top-k 40 --rollout-batch-size 200 --seed 10042

  persist_inference_ckpt "${work_r2}/checkpoint" "${V2_DIR}/checkpoints/arm1_v2b_eqtime_seed${seed}"
  rm -rf "${work_r1}" "${work_r2}"
done
fi

# 7. Analyze E4-v2A and E4-v2B vs equal-GPU-time baselines on dev_v2 (confirm_v2 still untouched!).
echo "=== [E4-v2 Step 7] Analyzing E4-v2 dev_v2 win-win gates & fairness audit ==="
# shellcheck disable=SC2086
"${PY}" -u -m scripts.exp_e.e4_v2_synthesis analyze-v2 \
  --dev-v2 "${EXP_E_DIR}/dev_v2.jsonl" \
  --e4-v1-results-dir "${E4_V1_DIR}" \
  --v2-results-dir "${V2_DIR}" \
  --student-probe-meta "${ROLLOUT_O_META}" \
  --teacher-k3-probe-meta "${E4_V1_DIR}/teacher_probe/rollouts_teacher_0of6.meta.json" \
  --teacher-k1-probe-meta "${V2_DIR}/teacher_probe_k1/rollouts_teacher_k1_0of6.meta.json" \
  --seeds ${SEEDS} --eval-samples 6
fi

if [[ "${RUN_CONFIRM}" == "1" ]]; then
  echo "=== [P2-2 Step 8] Writing immutable final_lock.json BEFORE reading confirm_v2.jsonl ==="
  mkdir -p "${CONFIRM_DIR}"
  "${PY}" -u - <<PY
import json
from pathlib import Path

v2_sum = json.loads(Path("${V2_DIR}/e4_v2_analysis_summary.json").read_text(encoding="utf-8"))
prim_cand = v2_sum["win_win_gates"]["primary_candidate"]
prim_base = "arm1_eqtime" if prim_cand == "e4_v2a" else "arm1_v2b_eqtime"
seeds = [int(x) for x in "${SEEDS}".split()]

entries = [
    {"arm": "S", "seed": None, "role": "anchor_baseline", "description": "0.8B Seed SFT baseline (24L x 3584)", "checkpoint": "${SEED_CKPT}"},
    {"arm": "O", "seed": None, "role": "anchor_opd", "description": "4B -> 0.8B cross-scale student-on-policy OPD base", "checkpoint": "${O_CKPT}"},
    {"arm": "teacher_4b", "seed": None, "role": "anchor_ceiling", "description": "Frozen Qwen3.5-4B Teacher ceiling reference", "checkpoint": "${TEACHER_CKPT}"},
]
for s in seeds:
    entries.append({"arm": "arm1_eqtime", "seed": s, "role": "e4_v1_baseline", "description": "E4-v1 single-round equal-GPU-time fixed OPD->RSI (263 steps)", "checkpoint": f"${E4_V1_DIR}/checkpoints/arm1_eqtime_seed{s}"})
for s in seeds:
    entries.append({"arm": "arm3_eqtime", "seed": s, "role": "e4_v1_sharpening_frontier", "description": "E4-v1 single-round student-only routing (263 steps)", "checkpoint": f"${E4_V1_DIR}/checkpoints/arm3_eqtime_seed{s}"})
for s in seeds:
    entries.append({"arm": "arm4", "seed": s, "role": "e4_v1_coverage_frontier", "description": "E4-v1 single-round teacher-rescue routing (40 steps)", "checkpoint": f"${E4_V1_DIR}/checkpoints/arm4_seed{s}"})
for s in seeds:
    entries.append({"arm": "e4_v2a", "seed": s, "role": "e4_v2_candidate_single_round", "description": "E4-v2A fast k=1 greedy teacher + in-memory 2-phase curriculum (<=533.8s)", "checkpoint": f"${V2_DIR}/checkpoints/e4_v2a_seed{s}"})
for s in seeds:
    entries.append({"arm": "e4_v2b", "seed": s, "role": "e4_v2_candidate_two_round", "description": "E4-v2B two-round self-bootstrapping synthesis (Arm4 R1 -> reroll -> student-routed R2)", "checkpoint": f"${V2_DIR}/checkpoints/e4_v2b_seed{s}"})
for s in seeds:
    entries.append({"arm": "arm1_v2b_eqtime", "seed": s, "role": "e4_v2_baseline_two_round", "description": "Equal-GPU-time two-round fixed OPD->RSI baseline", "checkpoint": f"${V2_DIR}/checkpoints/arm1_v2b_eqtime_seed{s}"})

spec = {
    "decode_protocol": {
        "seq_len": 384,
        "max_new_tokens": 192,
        "eval_samples": 6,
        "sample_temperature": 0.6,
        "top_k": 40,
        "rollout_batch_size": int("${CONFIRM_BATCH_SIZE}"),
        "seed": 10042,
        "amp": "${AMP}",
        "verifier": "gsm8k",
        "compute_gold_nll": True,
    },
    "primary_hypothesis": {
        "candidate_arm": prim_cand,
        "baseline_arm": prim_base,
        "contrast_name": f"{prim_cand}_vs_{prim_base}",
        "min_pass1_gain": 0.010,
        "max_pass_k_regression": 0.010,
        "dev_v2_verdict": v2_sum["win_win_gates"]["verdict"],
    },
    "entries": entries,
}
Path("${CONFIRM_DIR}/lock_spec.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
PY

  "${PY}" -u -m scripts.exp_e.p2_2_confirm write-lock \
    --confirm-v2 "${EXP_E_DIR}/confirm_v2.jsonl" \
    --expected-confirm-sha256 "${EXPECTED_CONFIRM_SHA}" \
    --spec-json "${CONFIRM_DIR}/lock_spec.json" \
    --output-dir "${CONFIRM_DIR}" \
    --dev-v2-summary "${V2_DIR}/e4_v2_analysis_summary.json" \
    --e4-v1-summary "${E4_V1_DIR}/e4_analysis_summary.json"

  echo "=== [P2-2 Step 9] Executing SINGLE-SHOT locked confirm_v2 (300) evaluation ==="
  "${PY}" -u -m scripts.exp_e.p2_2_confirm run-confirm \
    --lock-json "${CONFIRM_DIR}/final_lock.json" \
    --results-dir "${CONFIRM_DIR}" \
    --device "${DEVICE}"
fi

echo "=== E4-v2 & P2-2 suite complete ==="
