#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage: bash scripts/gpu_smoke.sh OUTPUT [dry-run|bridge|grpo|opd|all]

Environment variables (override as needed):
  BRIDGE_ROOT    Path to Megatron-Bridge v0.7.0 checkout (default: ../Megatron-Bridge)
  HF_MODEL       Local HF reference model directory or Hub ID (default: Qwen/Qwen3-0.6B)
  TRAIN_DATA     verl training parquet path (default: runs/gsm8k/train.parquet)
  VALID_DATA     verl validation parquet path (default: runs/gsm8k/test.parquet)
  TEACHER_MODEL  HF teacher model directory for verl-opd (default: <OUTPUT>/bridge-export/hf)
  STEPS          Steps per stage (default: 4)
  GPUS           Single-node GPU count (default: 1)
  BATCH_SIZE     Global batch size (default: 8)
  SEED           Random seed (default: 42)
  PYTHON_BIN     Python executable (default: python)
EOF
  exit 2
}

(( $# == 1 || $# == 2 )) || usage
output_arg="$1"
mode="${2:-dry-run}"
case "$mode" in
  dry-run|bridge|grpo|opd|all) ;;
  *) usage ;;
esac

cd "$(dirname "$0")/.."
python_bin="${PYTHON_BIN:-python}"
bridge_root="${BRIDGE_ROOT:-../Megatron-Bridge}"
hf_model="${HF_MODEL:-Qwen/Qwen3-0.6B}"
train_data="${TRAIN_DATA:-runs/gsm8k/train.parquet}"
valid_data="${VALID_DATA:-runs/gsm8k/test.parquet}"
steps="${STEPS:-4}"
gpus="${GPUS:-1}"
batch_size="${BATCH_SIZE:-8}"
seed="${SEED:-42}"

output="$("$python_bin" -B -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve(strict=False))' "$output_arg")"
iter_name="$(printf 'iter_%07d' "$steps")"
pt_dir="$output/bridge-pt"
export_dir="$output/bridge-export"
grpo_dir="$output/verl-grpo"
opd_dir="$output/verl-opd"
teacher_model="${TEACHER_MODEL:-$export_dir/hf}"

extra_flags=()
if [[ "$mode" == dry-run ]]; then
  extra_flags=(--dry-run)
fi

run_bridge() {
  "$python_bin" -B scripts/external_train.py bridge-pretrain \
    --bridge-root "$bridge_root" --mock --steps "$steps" --seq-len 512 \
    --batch-size "$batch_size" --gpus "$gpus" --seed "$seed" \
    --output "$pt_dir" ${extra_flags[@]+"${extra_flags[@]}"}

  "$python_bin" -B scripts/external_train.py bridge-export \
    --bridge-root "$bridge_root" --hf-model "$hf_model" \
    --checkpoint "$pt_dir/checkpoints/$iter_name" --seed "$seed" \
    --output "$export_dir" ${extra_flags[@]+"${extra_flags[@]}"}
}

run_grpo() {
  "$python_bin" -B scripts/external_train.py verl-grpo \
    --model "$export_dir/hf" --train-data "$train_data" --valid-data "$valid_data" \
    --steps "$steps" --gpus "$gpus" --batch-size "$batch_size" --rollouts 4 --seed "$seed" \
    --output "$grpo_dir" ${extra_flags[@]+"${extra_flags[@]}"}
}

run_opd() {
  "$python_bin" -B scripts/external_train.py verl-opd \
    --teacher-model "$teacher_model" --student-model "$export_dir/hf" \
    --train-data "$train_data" --valid-data "$valid_data" \
    --steps "$steps" --gpus "$gpus" --batch-size "$batch_size" --rollouts 4 \
    --objective reverse_kl --temperature 1.0 --sft-alpha 0.0 --seed "$seed" \
    --output "$opd_dir" ${extra_flags[@]+"${extra_flags[@]}"}
}

case "$mode" in
  dry-run) run_bridge; run_grpo; run_opd ;;
  bridge) run_bridge ;;
  grpo) run_grpo ;;
  opd) run_opd ;;
  all) run_bridge; run_grpo; run_opd ;;
esac
