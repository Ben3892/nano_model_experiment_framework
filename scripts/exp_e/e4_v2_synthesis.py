"""E4-v2 Two-Stage Synthesis (Coverage Expansion + On-Policy Sharpening) driver and analysis.

Implements two complementary equal-total-GPU-time two-stage synthesis methods building on
the E4-v1 coverage-vs-sharpening Pareto frontier from cross-scale OPD base checkpoint O:

  1. `E4-v2A` (Single-Round <= 533.8s Budget Envelope):
     - Fast Greedy Teacher Rescue: frozen 4B Teacher probes O's 384 `0/6` blind-spot
       questions with k=1 greedy decoding (`T=0.0`, strictly timed as `T_probe_T_k1`).
     - Single-Process In-Memory Two-Phase Curriculum SFT (eliminates ~37s reload/resave
       overhead between phases so ~180-210 steps fit strictly inside the E4-v1 Arm 3/1
       equal-time budget <= 533.8s):
         * Phase 1 (Coverage Injection): 0/6 teacher k=1 rescues + 100% 1-4/6 student CoT
           + <=10% 5-6/6 student CoT + 40% gold replay.
         * Phase 2 (On-Policy Sharpening): seamless in-memory dataloader switch to pure
           on-policy student boundary set (Arm 3: 1-4/6 + <=10% 5-6/6 + 40% gold replay)
           under the same continuous cosine LR tail.

  2. `E4-v2B` (Two-Round Self-Bootstrapping Synthesis vs Equal-GPU-Time `Arm 1-v2B eqtime`):
     - Round 1: train from O on Arm 4 (k=3 teacher-rescued 0/6 + 1-4/6 + <=10% 5-6/6 +
       40% replay) for ~100 steps (~1.8+ epochs) to internalize newly unlocked hard items.
     - Student Re-Rollout: sample k=6 trajectories on rollout.jsonl (800) with the Round-1
       student (strictly timed as `T_reroll_v2b`), converting teacher-rescued 0/6 blind
       spots into 100% on-policy student-generated positives (`1-6/6`).
     - Round 2: train for ~100 steps on the expanded 100% student-generated boundary set
       (`1-4/6` + <=10% `5-6/6` + 40% gold replay; zero teacher demos in Round 2).
     - Strict Equal-GPU-Time Two-Round Control (`Arm 1-v2B eqtime`): O -> Round 1 fixed
       student RSI -> student k=6 re-rollout -> Round 2 fixed student RSI, converting all
       saved teacher-probe GPU seconds (plus any reroll timing delta) into extra training
       steps so `T_total(Arm 1-v2B eqtime) >= T_total(E4-v2B)` across 3/3 seeds.

Subcommands:
  - `teacher-probe-greedy`: Strictly timed k=1 greedy 4B Teacher probe on O's 0/6 subset.
  - `build-v2a-data`: Build Phase 1 (k=1 teacher + student) and Phase 2 (Arm 3) datasets.
  - `build-r2-data`: Build Round-2 100% student SFT dataset + internalization audit.
  - `plan-v2a-budget`: Compute exact Phase 1 + Phase 2 step budget fitting <= target time.
  - `plan-v2b-budget`: Compute exact Round 1 / Round 2 steps for equal-time Arm 1-v2B.
  - `train-curriculum`: Single-process in-memory two-phase curriculum SFT (`dense` or `hf`).
  - `analyze-v2`: Synchronized 10,000-draw stratified paired bootstrap, E1 decompositions,
    full GPU-time ledger, fairness audits, and Win-Win dual gating verdicts on `dev_v2`.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import torch

from scripts.exp_e.e4_routing import (
    ALL_TIERS,
    TIER_BOUNDARY,
    TIER_STABLE,
    TIER_UNSOLVED,
    _build_arm_rows_and_stats,
    classify_student_mastery_tiers,
    collect_first_verified_responses,
    stratified_deterministic_downsample,
    sync_e4_contrasts_bootstrap,
)
from scripts.exp_e.eval_suite import (
    BOOTSTRAP_SEED,
    DRAWS,
    _extract_paired_rows,
    e1_decomposition,
    enrich_sample_records,
)
from src.contracts import SCHEMA_VERSION, CheckpointRef, file_sha256, manifest_sha256
from src.datasets.gsm8k import _read_jsonl_strict, _write_jsonl
from src.experiment_data import IGNORE, load_rows, validate_rows
from src.models.hf_model import (
    HFCausalLM,
    is_hf_model,
    save_hf_checkpoint,
)
from src.models.registry import load_model_from_checkpoint
from src.rsi.data import as_sft
from src.rsi.evaluate import count_results, metrics, question_scores, sample
from src.train import (
    _autocast_context,
    _build_adamw,
    _forward_and_compute_loss,
    _state_to_cpu,
    build_lr_lambda,
    default_torch_config,
    hf_eval_batches,
    hf_sampler,
    load_torch_checkpoint_state,
    resolve_device,
    torch_eval_batches,
    torch_sampler,
    validate_hf_rows,
    write_json,
)


def run_fast_greedy_teacher_probe(
    *,
    teacher_checkpoint: Path,
    rollout_path: Path,
    student_rollouts_path: Path,
    output_dir: Path,
    seq_len: int = 384,
    max_new_tokens: int = 192,
    rollout_batch_size: int = 128,
    student_repeats: int = 6,
    seed: int = 42,
    device: str = "cuda:0",
    amp: str = "bf16",
) -> dict[str, Any]:
    """Run strictly timed k=1 greedy (T=0.0) frozen 4B Teacher probe on O's 0/6 subset."""
    from src.models.hf_model import hf_checkpoint_manifest

    output_dir.mkdir(parents=True, exist_ok=True)
    questions = _read_jsonl_strict(rollout_path)
    student_rollouts = _read_jsonl_strict(student_rollouts_path)
    tiers = classify_student_mastery_tiers(questions, student_rollouts, repeats=student_repeats)
    q_by_id = {q["id"]: q for q in questions}
    tier0_questions = [q_by_id[qid] for qid in tiers["ids_by_tier"][TIER_UNSOLVED]]

    ckpt_sha = hf_checkpoint_manifest(teacher_checkpoint)["sha256"]
    t_load0 = time.monotonic()
    teacher = HFCausalLM.from_pretrained(
        teacher_checkpoint, device=device, amp=amp, frozen=True, use_kernels=False
    ).eval()
    load_seconds = time.monotonic() - t_load0

    args_ns = SimpleNamespace(
        seq_len=seq_len,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        top_k=None,
        amp=amp,
        verifier="gsm8k",
        rollout_batch_size=rollout_batch_size,
        rollout_left_pad=True,
        record_generated_tokens=True,
    )

    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.monotonic()
    raw = sample(teacher, tier0_questions, 1, args_ns, seed, verifier="gsm8k")
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    t_probe = time.monotonic() - t0
    peak_mib = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
        if torch.cuda.is_available() and str(device).startswith("cuda")
        else None
    )

    enriched = enrich_sample_records(tier0_questions, raw)
    out_jsonl = output_dir / "rollouts_teacher_k1_0of6.jsonl"
    _write_jsonl(out_jsonl, enriched)
    scores = question_scores(tier0_questions, enriched, 1)
    rescued = sum(1 for s in scores if s["correct"] > 0)

    meta = {
        "subset": "tier_0of6_unsolved_k1_greedy",
        "teacher_checkpoint": str(teacher_checkpoint.resolve()),
        "teacher_sha256": ckpt_sha,
        "rollout_split": str(rollout_path.resolve()),
        "rollout_split_sha256": file_sha256(rollout_path),
        "student_rollouts_sha256": file_sha256(student_rollouts_path),
        "output_jsonl": str(out_jsonl.resolve()),
        "output_sha256": file_sha256(out_jsonl),
        "num_questions": len(tier0_questions),
        "samples": 1,
        "temperature": 0.0,
        "top_k": None,
        "seq_len": seq_len,
        "max_new_tokens": max_new_tokens,
        "rollout_batch_size": rollout_batch_size,
        "seed": seed,
        "metrics": metrics(scores),
        "counts": count_results(enriched),
        "rescued_questions": rescued,
        "rescue_rate": round(rescued / max(1, len(tier0_questions)), 6),
        "total_generated_tokens": int(sum(r["generated_tokens"] for r in enriched)),
        "mean_generated_tokens": round(
            sum(r["generated_tokens"] for r in enriched) / max(1, len(enriched)), 2
        ),
        "model_load_seconds": round(load_seconds, 3),
        "elapsed_seconds": round(t_probe, 3),
        "elapsed_including_load_seconds": round(t_probe + load_seconds, 3),
        "peak_mib": peak_mib,
    }
    meta_path = output_dir / "rollouts_teacher_k1_0of6.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


def build_v2a_curriculum_datasets(
    *,
    rollout_questions: Sequence[Mapping[str, Any]],
    replay_questions: Sequence[Mapping[str, Any]],
    monitor_questions: Sequence[Mapping[str, Any]],
    student_rollouts: Sequence[Mapping[str, Any]],
    teacher_k1_rollouts: Sequence[Mapping[str, Any]],
    output_dir: Path,
    token_counter: Callable[[str], int],
    prompt_token_counter: Optional[Callable[[str], int]] = None,
    seq_len: int = 384,
    student_repeats: int = 6,
    replay_fraction: float = 0.4,
    stable_keep_rate: float = 0.10,
    routing_seed: int = 42,
    student_generator_sha256: Optional[str] = None,
    teacher_generator_sha256: Optional[str] = None,
) -> dict[str, Any]:
    """Build Phase 1 (k=1 teacher rescues + student boundary) and Phase 2 (pure Arm 3) datasets."""
    if not (0.0 < replay_fraction < 1.0):
        raise ValueError(f"replay_fraction must be in (0, 1), got {replay_fraction}")
    if not (0.0 <= stable_keep_rate <= 0.10 + 1e-12):
        raise ValueError(f"stable_keep_rate must be <= 10%, got {stable_keep_rate}")
    output_dir.mkdir(parents=True, exist_ok=True)

    tiers = classify_student_mastery_tiers(
        rollout_questions, student_rollouts, repeats=student_repeats
    )
    tier_by_id = tiers["tier_by_id"]
    ids_by_tier = tiers["ids_by_tier"]
    family_by_id = {q["id"]: q["family"] for q in rollout_questions}

    student_verified, student_filter_stats = collect_first_verified_responses(
        rollout_questions,
        student_rollouts,
        prompt_token_counter=prompt_token_counter,
        response_token_counter=token_counter,
        seq_len=seq_len if prompt_token_counter is not None else None,
    )
    teacher_verified, teacher_filter_stats = collect_first_verified_responses(
        rollout_questions,
        teacher_k1_rollouts,
        prompt_token_counter=prompt_token_counter,
        response_token_counter=token_counter,
        seq_len=seq_len if prompt_token_counter is not None else None,
    )

    tier0_ids = ids_by_tier[TIER_UNSOLVED]
    tier14_ids = [qid for qid in ids_by_tier[TIER_BOUNDARY] if qid in student_verified]
    tier56_ids = [qid for qid in ids_by_tier[TIER_STABLE] if qid in student_verified]
    tier0_rescued = [qid for qid in tier0_ids if qid in teacher_verified]
    tier0_skipped = [qid for qid in tier0_ids if qid not in teacher_verified]

    stable_kept_ids = stratified_deterministic_downsample(
        tier56_ids, family_by_id, keep_rate=stable_keep_rate, seed=routing_seed
    )

    # Phase 1: 0/6 k=1 teacher rescues + 100% 1-4/6 student + <=10% 5-6/6 student + 40% gold replay.
    p1_sources: dict[str, tuple[str, str]] = {}
    for qid in tier0_rescued:
        p1_sources[qid] = ("teacher", teacher_verified[qid])
    for qid in tier14_ids + stable_kept_ids:
        p1_sources[qid] = ("student", student_verified[qid])
    p1_rows, p1_stats = _build_arm_rows_and_stats(
        arm_name="v2a_phase1_k1_student_teacher",
        questions=rollout_questions,
        replay_questions=replay_questions,
        selected_sources=p1_sources,
        tier_by_id=tier_by_id,
        token_counter=token_counter,
        replay_fraction=replay_fraction,
        replay_seed=routing_seed,
    )

    # Phase 2: Pure on-policy student boundary (exact Arm 3 routing rule).
    p2_sources = {
        qid: ("student", student_verified[qid])
        for qid in tier14_ids + stable_kept_ids
    }
    p2_rows, p2_stats = _build_arm_rows_and_stats(
        arm_name="v2a_phase2_student_only",
        questions=rollout_questions,
        replay_questions=replay_questions,
        selected_sources=p2_sources,
        tier_by_id=tier_by_id,
        token_counter=token_counter,
        replay_fraction=replay_fraction,
        replay_seed=routing_seed,
    )

    files_to_write = {
        "v2a_phase1_k1_student_teacher.jsonl": p1_rows,
        "v2a_phase2_student_only.jsonl": p2_rows,
        "monitor_sft.jsonl": [as_sft(q) for q in monitor_questions],
    }
    files_sha: dict[str, str] = {}
    for fname, rows in sorted(files_to_write.items()):
        p = output_dir / fname
        _write_jsonl(p, rows)
        files_sha[fname] = file_sha256(p)

    manifest = {
        "routing_seed": int(routing_seed),
        "replay_fraction": float(replay_fraction),
        "stable_keep_rate_cap": float(stable_keep_rate),
        "stable_keep_actual_rate": round(len(stable_kept_ids) / max(1, len(tier56_ids)), 6),
        "seq_len": int(seq_len),
        "generators": {
            "student_O_sha256": student_generator_sha256,
            "teacher_4B_sha256": teacher_generator_sha256,
        },
        "student_tiers": {
            "total_prompts": len(rollout_questions),
            "tier_counts": tiers["tier_counts"],
            "hits_distribution": tiers["hits_distribution"],
            "student_filter_stats": student_filter_stats,
        },
        "teacher_k1_probe": {
            "tier0_total": len(tier0_ids),
            "tier0_teacher_k1_rescued": len(tier0_rescued),
            "tier0_unrescued_skipped": len(tier0_skipped),
            "tier0_k1_rescue_rate": round(len(tier0_rescued) / max(1, len(tier0_ids)), 6),
            "teacher_filter_stats": teacher_filter_stats,
        },
        "phase1": p1_stats,
        "phase2": p2_stats,
        "files_sha256": files_sha,
        "manifest_sha256": manifest_sha256(files_sha),
    }
    (output_dir / "v2a_data_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def build_round2_student_dataset(
    *,
    rollout_questions: Sequence[Mapping[str, Any]],
    replay_questions: Sequence[Mapping[str, Any]],
    r0_student_rollouts: Sequence[Mapping[str, Any]],
    r1_student_rollouts: Sequence[Mapping[str, Any]],
    output_jsonl: Path,
    manifest_json: Path,
    mode: str,
    token_counter: Callable[[str], int],
    prompt_token_counter: Optional[Callable[[str], int]] = None,
    r0_teacher_rollouts: Optional[Sequence[Mapping[str, Any]]] = None,
    seq_len: int = 384,
    student_repeats: int = 6,
    replay_fraction: float = 0.4,
    stable_keep_rate: float = 0.10,
    routing_seed: int = 42,
    arm_label: Optional[str] = None,
) -> dict[str, Any]:
    """Build 100% on-policy Round-2 student dataset and audit Round-1 internalization of 0/6 items."""
    if mode not in ("student_routed", "baseline_fixed"):
        raise ValueError(f"mode must be 'student_routed' or 'baseline_fixed', got {mode!r}")
    if not (0.0 < replay_fraction < 1.0):
        raise ValueError(f"replay_fraction must be in (0, 1), got {replay_fraction}")
    if mode == "student_routed" and not (0.0 <= stable_keep_rate <= 0.10 + 1e-12):
        raise ValueError(f"student_routed requires stable_keep_rate <= 10%, got {stable_keep_rate}")

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    manifest_json.parent.mkdir(parents=True, exist_ok=True)

    r0_tiers = classify_student_mastery_tiers(
        rollout_questions, r0_student_rollouts, repeats=student_repeats
    )
    r1_tiers = classify_student_mastery_tiers(
        rollout_questions, r1_student_rollouts, repeats=student_repeats
    )
    family_by_id = {q["id"]: q["family"] for q in rollout_questions}

    r1_verified, r1_filter_stats = collect_first_verified_responses(
        rollout_questions,
        r1_student_rollouts,
        prompt_token_counter=prompt_token_counter,
        response_token_counter=token_counter,
        seq_len=seq_len if prompt_token_counter is not None else None,
    )

    r1_tier14_ids = [qid for qid in r1_tiers["ids_by_tier"][TIER_BOUNDARY] if qid in r1_verified]
    r1_tier56_ids = [qid for qid in r1_tiers["ids_by_tier"][TIER_STABLE] if qid in r1_verified]

    if mode == "student_routed":
        kept_stable = stratified_deterministic_downsample(
            r1_tier56_ids, family_by_id, keep_rate=stable_keep_rate, seed=routing_seed
        )
        selected_ids = r1_tier14_ids + kept_stable
    else:
        kept_stable = list(r1_tier56_ids)
        selected_ids = r1_tier14_ids + r1_tier56_ids

    selected_sources = {qid: ("student", r1_verified[qid]) for qid in selected_ids}
    rows, stats = _build_arm_rows_and_stats(
        arm_name=arm_label or f"round2_{mode}",
        questions=rollout_questions,
        replay_questions=replay_questions,
        selected_sources=selected_sources,
        tier_by_id=r1_tiers["tier_by_id"],
        token_counter=token_counter,
        replay_fraction=replay_fraction,
        replay_seed=routing_seed,
    )
    if stats["teacher_examples"] != 0:
        raise RuntimeError("Round-2 dataset must be 100% student on-policy (teacher_examples == 0)")

    _write_jsonl(output_jsonl, rows)

    # Audit R0 -> R1 mastery transitions and internalization of O's 0/6 blind spots.
    transition_3x3: dict[str, dict[str, int]] = {
        t0: {t1: 0 for t1 in ALL_TIERS} for t0 in ALL_TIERS
    }
    for q in rollout_questions:
        qid = q["id"]
        transition_3x3[r0_tiers["tier_by_id"][qid]][r1_tiers["tier_by_id"][qid]] += 1

    r0_unsolved_set = set(r0_tiers["ids_by_tier"][TIER_UNSOLVED])
    r1_solved_set = set(r1_verified.keys())
    internalized_from_r0_zero = r0_unsolved_set & r1_solved_set

    internalization: dict[str, Any] = {
        "r0_tier_counts": r0_tiers["tier_counts"],
        "r1_tier_counts": r1_tiers["tier_counts"],
        "r0_solved_total": len(r0_tiers["ids_by_tier"][TIER_BOUNDARY])
        + len(r0_tiers["ids_by_tier"][TIER_STABLE]),
        "r1_solved_total": len(r1_solved_set),
        "net_solved_gain_vs_r0": len(r1_solved_set)
        - (
            len(r0_tiers["ids_by_tier"][TIER_BOUNDARY])
            + len(r0_tiers["ids_by_tier"][TIER_STABLE])
        ),
        "tier_transition_3x3": transition_3x3,
        "r0_0of6_total": len(r0_unsolved_set),
        "r0_0of6_now_solved_by_student": len(internalized_from_r0_zero),
        "r0_0of6_internalization_rate": round(
            len(internalized_from_r0_zero) / max(1, len(r0_unsolved_set)), 6
        ),
        "r0_0of6_selected_into_r2": len(internalized_from_r0_zero & set(selected_ids)),
    }

    if r0_teacher_rollouts is not None:
        t_verified, _ = collect_first_verified_responses(rollout_questions, r0_teacher_rollouts)
        teacher_rescued_0of6 = r0_unsolved_set & set(t_verified.keys())
        doubly_unsolved_0of6 = r0_unsolved_set - teacher_rescued_0of6
        rescued_now_solved = teacher_rescued_0of6 & r1_solved_set
        doubly_now_solved = doubly_unsolved_0of6 & r1_solved_set
        internalization["teacher_rescued_breakdown"] = {
            "teacher_rescued_0of6_total": len(teacher_rescued_0of6),
            "teacher_rescued_now_solved_by_student": len(rescued_now_solved),
            "teacher_rescued_internalization_rate": round(
                len(rescued_now_solved) / max(1, len(teacher_rescued_0of6)), 6
            ),
            "teacher_rescued_now_boundary_1to4": sum(
                1 for qid in rescued_now_solved if r1_tiers["tier_by_id"][qid] == TIER_BOUNDARY
            ),
            "teacher_rescued_now_stable_5to6": sum(
                1 for qid in rescued_now_solved if r1_tiers["tier_by_id"][qid] == TIER_STABLE
            ),
            "teacher_rescued_selected_into_r2": len(rescued_now_solved & set(selected_ids)),
            "doubly_unsolved_0of6_total": len(doubly_unsolved_0of6),
            "doubly_unsolved_now_cracked_by_student": len(doubly_now_solved),
            "doubly_unsolved_crack_rate": round(
                len(doubly_now_solved) / max(1, len(doubly_unsolved_0of6)), 6
            ),
        }

    manifest = {
        "mode": mode,
        "arm_label": arm_label or f"round2_{mode}",
        "routing_seed": int(routing_seed),
        "replay_fraction": float(replay_fraction),
        "stable_keep_rate_cap": float(stable_keep_rate) if mode == "student_routed" else 1.0,
        "stable_keep_actual_rate": round(len(kept_stable) / max(1, len(r1_tier56_ids)), 6),
        "r1_hits_distribution": r1_tiers["hits_distribution"],
        "r1_filter_stats": r1_filter_stats,
        "internalization_audit": internalization,
        "dataset_stats": stats,
        "output_jsonl": str(output_jsonl.resolve()),
        "output_sha256": file_sha256(output_jsonl),
    }
    manifest_json.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def compute_v2a_curriculum_budget(
    *,
    target_total_seconds: float,
    student_probe_seconds: float,
    teacher_k1_probe_seconds: float,
    fixed_overhead_seconds: float,
    marginal_seconds_per_step: float,
    safety_buffer_seconds: float = 10.0,
    step_time_safety_factor: float = 1.0,
    phase1_fraction: float = 0.55,
    max_total_steps: int = 210,
) -> dict[str, Any]:
    """Compute exact Phase 1 + Phase 2 step budget fitting strictly within `target_total_seconds`."""
    if not math.isfinite(target_total_seconds) or target_total_seconds <= 0.0:
        raise ValueError("target_total_seconds must be positive and finite")
    if not math.isfinite(marginal_seconds_per_step) or marginal_seconds_per_step <= 0.0:
        raise ValueError("marginal_seconds_per_step must be positive and finite")
    if not math.isfinite(step_time_safety_factor) or step_time_safety_factor < 1.0:
        raise ValueError("step_time_safety_factor must be finite and >= 1.0")
    if not (0.1 <= phase1_fraction <= 0.9):
        raise ValueError(f"phase1_fraction must be in [0.1, 0.9], got {phase1_fraction}")
    if safety_buffer_seconds < 0.0:
        raise ValueError("safety_buffer_seconds must be >= 0")

    effective_step_s = float(marginal_seconds_per_step) * float(step_time_safety_factor)
    max_train_seconds = (
        target_total_seconds
        - safety_buffer_seconds
        - student_probe_seconds
        - teacher_k1_probe_seconds
    )
    available_step_seconds = max_train_seconds - fixed_overhead_seconds
    if available_step_seconds < 2.0 * effective_step_s:
        raise ValueError(
            f"insufficient remaining step budget ({available_step_seconds:.2f}s) for 2-phase training"
        )
    raw_steps = int(math.floor(available_step_seconds / effective_step_s))
    total_steps = min(int(max_total_steps), raw_steps)
    phase1_steps = max(1, min(total_steps - 1, int(round(total_steps * phase1_fraction))))
    phase2_steps = total_steps - phase1_steps

    est_train_s = fixed_overhead_seconds + total_steps * effective_step_s
    est_total_s = student_probe_seconds + teacher_k1_probe_seconds + est_train_s
    return {
        "target_total_seconds": round(float(target_total_seconds), 3),
        "safety_buffer_seconds": round(float(safety_buffer_seconds), 3),
        "student_probe_seconds": round(float(student_probe_seconds), 3),
        "teacher_k1_probe_seconds": round(float(teacher_k1_probe_seconds), 3),
        "fixed_overhead_seconds": round(float(fixed_overhead_seconds), 3),
        "marginal_seconds_per_step": round(float(marginal_seconds_per_step), 6),
        "step_time_safety_factor": float(step_time_safety_factor),
        "effective_seconds_per_step": round(float(effective_step_s), 6),
        "max_allowed_train_seconds": round(float(max_train_seconds), 3),
        "raw_max_steps": raw_steps,
        "total_steps": total_steps,
        "phase1_steps": phase1_steps,
        "phase2_steps": phase2_steps,
        "phase1_fraction_actual": round(phase1_steps / float(total_steps), 4),
        "estimated_train_seconds": round(float(est_train_s), 3),
        "estimated_total_seconds": round(float(est_total_s), 3),
        "estimated_margin_under_target_seconds": round(
            float(target_total_seconds - est_total_s), 3
        ),
    }


def compute_v2b_equal_time_budget(
    *,
    n_r1_v2b: int,
    n_r2_v2b: int,
    teacher_probe_seconds: float,
    marginal_seconds_per_step: float,
    fixed_overhead_seconds: float,
    safety_factor: float = 1.05,
    v2b_max_total_seconds: Optional[float] = None,
    arm1_elapsed_before_r2_seconds: Optional[float] = None,
    r2_safety_buffer_seconds: float = 20.0,
) -> dict[str, Any]:
    """Compute Round-1 and Round-2 step budgets for equal-total-GPU-time `Arm 1-v2B eqtime`."""
    if n_r1_v2b < 1 or n_r2_v2b < 1:
        raise ValueError("n_r1_v2b and n_r2_v2b must be >= 1")
    if marginal_seconds_per_step <= 0.0 or teacher_probe_seconds < 0.0 or safety_factor < 1.0:
        raise ValueError("invalid timing parameters for v2b budget")

    delta_total = int(math.ceil((teacher_probe_seconds * safety_factor) / marginal_seconds_per_step))
    delta_r1 = int(math.ceil(delta_total / 2.0))
    delta_r2_nominal = delta_total - delta_r1
    n_r1_arm1 = int(n_r1_v2b + delta_r1)
    n_r2_arm1_nominal = int(n_r2_v2b + delta_r2_nominal)

    n_r2_arm1_locked = n_r2_arm1_nominal
    dynamic_adjustment = False
    if v2b_max_total_seconds is not None and arm1_elapsed_before_r2_seconds is not None:
        needed_r2_train = (
            float(v2b_max_total_seconds)
            + float(r2_safety_buffer_seconds)
            - float(arm1_elapsed_before_r2_seconds)
        )
        needed_r2_steps = int(
            math.ceil(max(0.0, needed_r2_train - fixed_overhead_seconds) / marginal_seconds_per_step)
        )
        if needed_r2_steps > n_r2_arm1_nominal:
            n_r2_arm1_locked = needed_r2_steps
            dynamic_adjustment = True

    return {
        "n_r1_v2b": int(n_r1_v2b),
        "n_r2_v2b": int(n_r2_v2b),
        "teacher_probe_seconds": round(float(teacher_probe_seconds), 3),
        "marginal_seconds_per_step": round(float(marginal_seconds_per_step), 6),
        "fixed_overhead_seconds": round(float(fixed_overhead_seconds), 3),
        "safety_factor": float(safety_factor),
        "delta_steps_nominal_total": delta_total,
        "n_r1_arm1": n_r1_arm1,
        "n_r2_arm1_nominal": n_r2_arm1_nominal,
        "n_r2_arm1": n_r2_arm1_locked,
        "dynamic_reroll_adjustment_applied": dynamic_adjustment,
        "v2b_max_total_seconds": (
            round(float(v2b_max_total_seconds), 3) if v2b_max_total_seconds is not None else None
        ),
        "arm1_elapsed_before_r2_seconds": (
            round(float(arm1_elapsed_before_r2_seconds), 3)
            if arm1_elapsed_before_r2_seconds is not None
            else None
        ),
        "r2_safety_buffer_seconds": round(float(r2_safety_buffer_seconds), 3),
    }


def train_in_memory_two_phase_sft(
    *,
    arch: str,
    init_from: Path,
    phase1_data: Path,
    phase2_data: Path,
    valid_data: Path,
    output_dir: Path,
    phase1_steps: int,
    phase2_steps: int,
    seq_len: int = 384,
    batch_size: int = 8,
    grad_accum_steps: int = 2,
    lr: float = 1e-5,
    lr_schedule: str = "cosine",
    warmup_steps: int = 4,
    eval_batches: int = 0,
    seed: int = 42,
    device: str = "cuda:0",
    amp: str = "bf16",
    num_threads: int = 4,
    loss_reduction: str = "token",
    gradient_checkpointing: bool = False,
    hf_dtype: str = "auto",
    hf_use_kernels: bool = False,
    save_trainer_state: bool = True,
) -> dict[str, Any]:
    """Single-process in-memory two-phase curriculum SFT (zero reload between Phase 1 & Phase 2)."""
    if phase1_steps < 1 or phase2_steps < 1:
        raise ValueError("phase1_steps and phase2_steps must both be >= 1")
    if arch not in ("dense", "hf"):
        raise ValueError(f"unsupported arch {arch!r}; expected 'dense' or 'hf'")

    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    dev = resolve_device(device)
    _autocast_context(dev, amp)
    torch.set_num_threads(num_threads)
    torch.manual_seed(seed)

    rows_p1 = load_rows("sft", "train", phase1_data)
    rows_p2 = load_rows("sft", "train", phase2_data)
    rows_val = load_rows("sft", "valid", valid_data)

    if arch == "hf":
        model = HFCausalLM.from_pretrained(
            init_from,
            dtype=hf_dtype,
            device=dev,
            amp=amp,
            frozen=False,
            use_kernels=hf_use_kernels,
        )
        config = model.config
        validate_hf_rows("sft", rows_p1, seq_len, batch_size, "phase1_train", model)
        validate_hf_rows("sft", rows_p2, seq_len, batch_size, "phase2_train", model)
        validate_hf_rows("sft", rows_val, seq_len, batch_size, "valid", model)
    else:
        state = load_torch_checkpoint_state(init_from)
        model = load_model_from_checkpoint(state)
        config = model.config
        expected_cfg = default_torch_config(
            seq_len,
            num_layers=config.num_layers,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            num_heads=config.num_heads,
        )
        if config != expected_cfg:
            raise ValueError("init_from dense checkpoint config does not match seq_len")
        validate_rows("sft", rows_p1, seq_len, batch_size, "phase1_train")
        validate_rows("sft", rows_p2, seq_len, batch_size, "phase2_train")
        validate_rows("sft", rows_val, seq_len, batch_size, "valid")

    model = model.to(dev)
    if gradient_checkpointing:
        if not is_hf_model(model):
            raise ValueError("gradient_checkpointing is only supported for arch='hf'")
        model.enable_gradient_checkpointing(use_reentrant=False)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    total_steps = int(phase1_steps + phase2_steps)
    optimizer = _build_adamw(model.parameters(), lr=lr, weight_decay=0.01, device=dev)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=build_lr_lambda(lr_schedule, warmup_steps, total_steps)
    )

    if arch == "hf":
        sampler_p1 = hf_sampler("sft", rows_p1, seq_len, batch_size, seed, model)
        sampler_p2 = hf_sampler("sft", rows_p2, seq_len, batch_size, seed + 10_000, model)
        validation = hf_eval_batches("sft", rows_val, seq_len, batch_size, eval_batches, model)
    else:
        sampler_p1 = torch_sampler("sft", rows_p1, seq_len, batch_size, seed)
        sampler_p2 = torch_sampler("sft", rows_p2, seq_len, batch_size, seed + 10_000)
        validation = torch_eval_batches("sft", rows_val, seq_len, batch_size, eval_batches)

    use_scaler = amp == "fp16" and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_scaler else None

    metrics_path = output_dir / "metrics.jsonl"
    metrics_lines: list[str] = []

    def _record(step: int, split: str, loss_val: float, *, phase: int, cur_lr: float) -> None:
        metrics_lines.append(
            json.dumps(
                {
                    "step": step,
                    "phase": phase,
                    "split": split,
                    "loss": round(float(loss_val), 6),
                    "lr": float(cur_lr),
                }
            )
        )

    @torch.no_grad()
    def _evaluate(step: int, phase: int) -> float:
        model.eval()
        total_loss = 0.0
        total_denom = 0
        for batch in validation:
            inputs, labels = batch[0].to(dev), batch[1].to(dev)
            attn_mask = batch[2].to(dev) if len(batch) > 2 else None
            with _autocast_context(dev, amp):
                _, batch_sum, batch_denom = _forward_and_compute_loss(
                    model, inputs, labels, attn_mask, loss_reduction
                )
            total_loss += batch_sum
            total_denom += batch_denom
        val = total_loss / max(1, total_denom)
        _record(step, "valid", val, phase=phase, cur_lr=optimizer.param_groups[0]["lr"])
        model.train()
        return val

    initial_valid = _evaluate(0, phase=1)
    p1_sup_tokens = 0
    p2_sup_tokens = 0
    phase1_end_valid: Optional[float] = None

    t_p1_start = time.monotonic()
    t_p2_start: Optional[float] = None
    phase1_elapsed = 0.0

    for step in range(1, total_steps + 1):
        in_phase1 = step <= phase1_steps
        phase = 1 if in_phase1 else 2
        active_sampler = sampler_p1 if in_phase1 else sampler_p2
        cur_lr = float(optimizer.param_groups[0]["lr"])

        optimizer.zero_grad(set_to_none=True)
        step_loss_sum = 0.0
        for _ in range(grad_accum_steps):
            batch = active_sampler()
            inputs, labels = batch[0].to(dev), batch[1].to(dev)
            attn_mask = batch[2].to(dev) if len(batch) > 2 else None
            n_sup = int(labels.ne(IGNORE).sum().item())
            if in_phase1:
                p1_sup_tokens += n_sup
            else:
                p2_sup_tokens += n_sup
            with _autocast_context(dev, amp):
                micro_loss, _, _ = _forward_and_compute_loss(
                    model, inputs, labels, attn_mask, loss_reduction
                )
            if not torch.isfinite(micro_loss):
                raise RuntimeError(f"non-finite training loss at step {step} (phase {phase})")
            step_loss_sum += float(micro_loss.item())
            scaled_loss = micro_loss / grad_accum_steps
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        if scaler is not None:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()
        _record(step, "train", step_loss_sum / grad_accum_steps, phase=phase, cur_lr=cur_lr)

        if step == phase1_steps:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            phase1_elapsed = time.monotonic() - t_p1_start
            phase1_end_valid = _evaluate(step, phase=1)
            t_p2_start = time.monotonic()

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    phase2_elapsed = (time.monotonic() - t_p2_start) if t_p2_start is not None else 0.0
    final_valid = _evaluate(total_steps, phase=2)
    peak_memory_mb = (
        round(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0), 2)
        if dev.type == "cuda"
        else None
    )

    metrics_path.write_text("\n".join(metrics_lines) + "\n", encoding="utf-8")

    if arch == "hf":
        checkpoint = output_dir / "checkpoint"
        trainer_state = None
        if save_trainer_state:
            trainer_state = {
                "arch": "hf",
                "stage": "sft",
                "step": total_steps,
                "optimizer": _state_to_cpu(optimizer.state_dict()),
                "scheduler": scheduler.state_dict(),
                "rng_state": torch.get_rng_state(),
                "train_generator_state": sampler_p2.generator.get_state(),
            }
            if dev.type == "cuda":
                trainer_state["cuda_rng_state"] = torch.cuda.get_rng_state(dev)
        ckpt_ref_obj, _ = save_hf_checkpoint(
            model, checkpoint, stage="sft", step=total_steps, trainer_state=trainer_state
        )
        ckpt_ref = ckpt_ref_obj.to_dict()
    else:
        checkpoint = output_dir / "checkpoint.pt"
        payload = {
            "arch": arch,
            "stage": "sft",
            "step": total_steps,
            "model_config": asdict(config),
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer": _state_to_cpu(optimizer.state_dict()),
            "scheduler": scheduler.state_dict(),
            "rng_state": torch.get_rng_state(),
            "train_generator_state": sampler_p2.generator.get_state(),
        }
        torch.save(payload, checkpoint)
        ckpt_ref = CheckpointRef(
            backend="torch",
            format="pt",
            path=str(checkpoint),
            step=total_steps,
            sha256=file_sha256(checkpoint),
            metadata={"arch": arch, "stage": "sft", "parameters": model.num_parameters()},
        ).to_dict()

    elapsed = round(time.monotonic() - started, 4)
    total_sup = int(p1_sup_tokens + p2_sup_tokens)
    train_slots = int(total_steps * batch_size * grad_accum_steps * seq_len)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "backend": "torch",
        "arch": arch,
        "stage": "sft_two_phase_curriculum",
        "status": "completed",
        "steps": total_steps,
        "phase1_steps": int(phase1_steps),
        "phase2_steps": int(phase2_steps),
        "seq_len": int(seq_len),
        "batch_size": int(batch_size),
        "grad_accum_steps": int(grad_accum_steps),
        "lr": float(lr),
        "lr_schedule": lr_schedule,
        "warmup_steps": int(warmup_steps),
        "seed": int(seed),
        "device": str(dev),
        "amp": amp,
        "parameters": model.num_parameters(),
        "phase1_data": str(phase1_data.resolve()),
        "phase1_data_sha256": file_sha256(phase1_data),
        "phase1_rows": len(rows_p1),
        "phase2_data": str(phase2_data.resolve()),
        "phase2_data_sha256": file_sha256(phase2_data),
        "phase2_rows": len(rows_p2),
        "valid_data": str(valid_data.resolve()),
        "phase1_supervised_tokens": int(p1_sup_tokens),
        "phase2_supervised_tokens": int(p2_sup_tokens),
        "supervised_tokens": total_sup,
        "train_token_slots": train_slots,
        "initial_valid_loss": initial_valid,
        "phase1_end_valid_loss": phase1_end_valid,
        "valid_loss": final_valid,
        "phase1_elapsed_seconds": round(phase1_elapsed, 4),
        "phase2_elapsed_seconds": round(phase2_elapsed, 4),
        "elapsed_seconds": elapsed,
        "peak_memory_mb": peak_memory_mb,
        "checkpoint": str(checkpoint),
        "checkpoint_ref": ckpt_ref,
    }
    write_json(output_dir / "summary.json", summary)
    return summary


def evaluate_v2_win_win_gates(
    contrasts: Mapping[str, Any],
    fairness_audit: Mapping[str, Any],
    *,
    min_pass1_gain: float = 0.010,
    max_pass_k_regression: float = 0.010,
) -> dict[str, Any]:
    """Evaluate dual Win-Win gates on `dev_v2` for E4-v2A (single-round) and E4-v2B (two-round)."""
    pooled = contrasts["pooled_3seed"]
    consistency = contrasts["seed_consistency"]

    def _gate_detail(
        cname: str,
        *,
        require_pass_k_strict_ci: bool = False,
        require_pass_k_non_degrading: bool = True,
    ) -> dict[str, Any]:
        c = pooled[cname]["all"]
        sc = consistency[cname]
        p1_d = float(c["pass1"]["delta"])
        p1_lo = float(c["pass1"]["ci95"][0])
        pk_d = float(c["pass_k"]["delta"])
        pk_lo = float(c["pass_k"]["ci95"][0])
        checks = {
            "pass1_ge_1pp": bool(p1_d >= min_pass1_gain),
            "pass1_ci_lower_gt_zero": bool(p1_lo > 0.0),
            "all_seeds_positive": bool(sc["all_positive"]),
            "pass_k_non_degrading": bool(pk_d >= -max_pass_k_regression),
            "pass_k_strict_positive": bool(pk_d > 0.0),
            "pass_k_ci_lower_gt_zero": bool(pk_lo > 0.0),
        }
        p1_passed = (
            checks["pass1_ge_1pp"]
            and checks["pass1_ci_lower_gt_zero"]
            and checks["all_seeds_positive"]
        )
        win_win = p1_passed
        if require_pass_k_strict_ci:
            win_win = win_win and checks["pass_k_ci_lower_gt_zero"]
        elif require_pass_k_non_degrading:
            win_win = win_win and checks["pass_k_non_degrading"]
        return {
            "contrast": cname,
            "pass1_delta": p1_d,
            "pass1_ci95": c["pass1"]["ci95"],
            "pass_k_delta": pk_d,
            "pass_k_ci95": c["pass_k"]["ci95"],
            "greedy_delta": float(c["greedy"]["delta"]),
            "no_eos_delta": float(c["no_eos"]["delta"]),
            "positive_seeds": f"{sc['positive_seeds']}/{sc['total_seeds']}",
            "checks": checks,
            "pass1_gate_passed": bool(p1_passed),
            "win_win_passed": bool(win_win),
        }

    g_v2a_vs_arm1 = _gate_detail("e4_v2a_vs_arm1_eqtime", require_pass_k_strict_ci=True)
    g_v2a_vs_arm3 = _gate_detail("e4_v2a_vs_arm3_eqtime", require_pass_k_strict_ci=True)
    g_v2b_vs_arm1_v2b = _gate_detail("e4_v2b_vs_arm1_v2b_eqtime", require_pass_k_strict_ci=False)
    g_v2b_vs_arm1 = _gate_detail("e4_v2b_vs_arm1_eqtime", require_pass_k_strict_ci=False)
    g_v2b_vs_arm3 = _gate_detail("e4_v2b_vs_arm3_eqtime", require_pass_k_strict_ci=False)

    v2a_budget_ok = bool(
        fairness_audit.get("v2a_le_arm3_eqtime_all_seeds", False)
        and fairness_audit.get("v2a_le_arm1_eqtime_all_seeds", False)
    )
    v2b_budget_ok = bool(fairness_audit.get("arm1_v2b_ge_v2b_all_seeds", False))

    v2a_full_pass = bool(g_v2a_vs_arm1["win_win_passed"] and v2a_budget_ok)
    v2b_full_pass = bool(g_v2b_vs_arm1_v2b["win_win_passed"] and v2b_budget_ok)

    if v2a_full_pass and v2b_full_pass:
        # Compare mean pass@1 directly when both clear their primary win-win gates.
        v2b_vs_v2a_p1 = float(pooled["e4_v2b_vs_e4_v2a"]["all"]["pass1"]["delta"])
        primary_candidate = "e4_v2b" if v2b_vs_v2a_p1 > 0.005 else "e4_v2a"
        verdict = "BOTH_V2A_AND_V2B_PASS_WIN_WIN"
    elif v2a_full_pass:
        primary_candidate = "e4_v2a"
        verdict = "PASS_E4_V2A_WIN_WIN"
    elif v2b_full_pass:
        primary_candidate = "e4_v2b"
        verdict = "PASS_E4_V2B_WIN_WIN"
    else:
        # Select highest-performing candidate by dev_v2 pass@1 + pass@6 balance for transparent lock-in.
        v2b_vs_v2a_p1 = float(pooled["e4_v2b_vs_e4_v2a"]["all"]["pass1"]["delta"])
        primary_candidate = "e4_v2b" if v2b_vs_v2a_p1 >= 0.0 else "e4_v2a"
        verdict = "PARTIAL_OR_FRONTIER_TRADEOFF_LOCK_SPECTRUM"

    return {
        "thresholds": {
            "min_pass1_gain": min_pass1_gain,
            "max_pass_k_regression": max_pass_k_regression,
        },
        "equal_gpu_time_fairness_passed": {
            "e4_v2a_le_arm3_and_arm1": v2a_budget_ok,
            "arm1_v2b_ge_e4_v2b": v2b_budget_ok,
        },
        "gates": {
            "e4_v2a_vs_arm1_eqtime": g_v2a_vs_arm1,
            "e4_v2a_vs_arm3_eqtime": g_v2a_vs_arm3,
            "e4_v2b_vs_arm1_v2b_eqtime": g_v2b_vs_arm1_v2b,
            "e4_v2b_vs_arm1_eqtime": g_v2b_vs_arm1,
            "e4_v2b_vs_arm3_eqtime": g_v2b_vs_arm3,
        },
        "e4_v2a_win_win_passed": v2a_full_pass,
        "e4_v2b_win_win_passed": v2b_full_pass,
        "primary_candidate": primary_candidate,
        "verdict": verdict,
    }


def analyze_e4_v2_experiment(
    *,
    dev_v2_path: Path,
    e4_v1_results_dir: Path,
    v2_results_dir: Path,
    student_probe_meta_path: Path,
    teacher_k3_probe_meta_path: Path,
    teacher_k1_probe_meta_path: Path,
    seeds: Sequence[int] = (42, 43, 44),
    eval_samples: int = 6,
    draws: int = DRAWS,
) -> dict[str, Any]:
    """Full 3-seed analysis of E4-v2A, E4-v2B, Arm 1-v2B eqtime vs E4-v1 baselines on dev_v2."""
    questions = _read_jsonl_strict(dev_v2_path)
    t_probe_s = float(json.loads(student_probe_meta_path.read_text(encoding="utf-8"))["elapsed_seconds"])
    t_probe_t_k3 = float(
        json.loads(teacher_k3_probe_meta_path.read_text(encoding="utf-8"))["elapsed_seconds"]
    )
    t_probe_t_k1 = float(
        json.loads(teacher_k1_probe_meta_path.read_text(encoding="utf-8"))["elapsed_seconds"]
    )

    def _load_eval(base_dir: Path, tag: str) -> dict[str, Any]:
        return json.loads((base_dir / f"dev_v2_{tag}.json").read_text(encoding="utf-8"))

    def _load_samples(doc: Mapping[str, Any]) -> list[dict[str, Any]]:
        return _read_jsonl_strict(Path(doc["sampled"]["samples_file"]))

    doc_o = _load_eval(e4_v1_results_dir, "O")
    o_rows = _extract_paired_rows(doc_o)
    samples_o = _load_samples(doc_o)

    v1_arms = ("arm1_eqtime", "arm3_eqtime", "arm4")
    v2_arms = ("e4_v2a", "e4_v2b", "arm1_v2b_eqtime")
    optional_r1_arms = []
    for opt in ("e4_v2b_r1", "arm1_v2b_r1"):
        if all((v2_results_dir / f"dev_v2_{opt}_seed{s}.json").is_file() for s in seeds):
            optional_r1_arms.append(opt)
    all_arms = list(v1_arms) + list(v2_arms) + optional_r1_arms

    docs_by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    arm_rows_by_seed: dict[int, dict[str, dict[str, dict[str, Any]]]] = {}
    for s in seeds:
        docs_by_seed[s] = {}
        arm_rows_by_seed[s] = {"O": o_rows}
        for arm in v1_arms:
            d = _load_eval(e4_v1_results_dir, f"{arm}_seed{s}")
            docs_by_seed[s][arm] = d
            arm_rows_by_seed[s][arm] = _extract_paired_rows(d)
        for arm in list(v2_arms) + optional_r1_arms:
            d = _load_eval(v2_results_dir, f"{arm}_seed{s}")
            docs_by_seed[s][arm] = d
            arm_rows_by_seed[s][arm] = _extract_paired_rows(d)

    def _brief(d: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "sampled_pass1": d["sampled"]["metrics"]["pass@1"],
            f"sampled_pass{eval_samples}": d["sampled"]["metrics"].get(f"pass@{eval_samples}"),
            "greedy_pass1": d["greedy"]["metrics"]["pass@1"],
            "gold_nll": d.get("gold_nll"),
            "counts": d["sampled"]["counts"],
            "mean_generated_tokens": d["sampled"]["mean_generated_tokens"],
            "by_family": d["sampled"]["by_family"],
        }

    # Build comprehensive per-seed GPU-time ledger for all single-round and two-round arms.
    cost_by_arm: dict[str, dict[str, Any]] = {}
    for arm in all_arms:
        per_seed_cost: dict[str, dict[str, Any]] = {}
        totals: list[float] = []
        sup_toks_all: list[int] = []
        slots_all: list[int] = []

        for s in seeds:
            sk = str(s)
            if arm in v1_arms:
                ts = json.loads(
                    (e4_v1_results_dir / "train_logs" / f"{arm}_seed{s}" / "summary.json").read_text(
                        encoding="utf-8"
                    )
                )
                tp = t_probe_t_k3 if arm == "arm4" else 0.0
                t_tr = float(ts["elapsed_seconds"])
                t_tot = t_probe_s + tp + t_tr
                entry = {
                    "steps": int(ts["steps"]),
                    "T_probe_S_seconds": round(t_probe_s, 3),
                    "T_probe_T_seconds": round(tp, 3),
                    "T_train_seconds": round(t_tr, 3),
                    "T_reroll_seconds": 0.0,
                    "T_total_seconds": round(t_tot, 3),
                    "supervised_tokens": int(ts["supervised_tokens"]),
                    "train_token_slots": int(ts["train_token_slots"]),
                }
            elif arm == "e4_v2a":
                ts = json.loads(
                    (v2_results_dir / "train_logs" / f"e4_v2a_seed{s}" / "summary.json").read_text(
                        encoding="utf-8"
                    )
                )
                t_tr = float(ts["elapsed_seconds"])
                t_tot = t_probe_s + t_probe_t_k1 + t_tr
                entry = {
                    "steps": int(ts["steps"]),
                    "phase1_steps": int(ts["phase1_steps"]),
                    "phase2_steps": int(ts["phase2_steps"]),
                    "T_probe_S_seconds": round(t_probe_s, 3),
                    "T_probe_T_k1_seconds": round(t_probe_t_k1, 3),
                    "T_train_seconds": round(t_tr, 3),
                    "T_reroll_seconds": 0.0,
                    "T_total_seconds": round(t_tot, 3),
                    "supervised_tokens": int(ts["supervised_tokens"]),
                    "train_token_slots": int(ts["train_token_slots"]),
                }
            elif arm == "e4_v2b_r1":
                ts1 = json.loads(
                    (v2_results_dir / "train_logs" / f"e4_v2b_r1_seed{s}" / "summary.json").read_text(
                        encoding="utf-8"
                    )
                )
                t_tr1 = float(ts1["elapsed_seconds"])
                t_tot = t_probe_s + t_probe_t_k3 + t_tr1
                entry = {
                    "steps": int(ts1["steps"]),
                    "T_probe_S_seconds": round(t_probe_s, 3),
                    "T_probe_T_k3_seconds": round(t_probe_t_k3, 3),
                    "T_train_R1_seconds": round(t_tr1, 3),
                    "T_total_seconds": round(t_tot, 3),
                    "supervised_tokens": int(ts1["supervised_tokens"]),
                    "train_token_slots": int(ts1["train_token_slots"]),
                }
            elif arm == "arm1_v2b_r1":
                ts1 = json.loads(
                    (v2_results_dir / "train_logs" / f"arm1_v2b_r1_seed{s}" / "summary.json").read_text(
                        encoding="utf-8"
                    )
                )
                t_tr1 = float(ts1["elapsed_seconds"])
                t_tot = t_probe_s + t_tr1
                entry = {
                    "steps": int(ts1["steps"]),
                    "T_probe_S_seconds": round(t_probe_s, 3),
                    "T_probe_T_seconds": 0.0,
                    "T_train_R1_seconds": round(t_tr1, 3),
                    "T_total_seconds": round(t_tot, 3),
                    "supervised_tokens": int(ts1["supervised_tokens"]),
                    "train_token_slots": int(ts1["train_token_slots"]),
                }
            elif arm in ("e4_v2b", "arm1_v2b_eqtime"):
                prefix = "e4_v2b" if arm == "e4_v2b" else "arm1_v2b"
                ts1 = json.loads(
                    (v2_results_dir / "train_logs" / f"{prefix}_r1_seed{s}" / "summary.json").read_text(
                        encoding="utf-8"
                    )
                )
                rr = json.loads(
                    (v2_results_dir / "rerolls" / f"{prefix}_r1_seed{s}.meta.json").read_text(
                        encoding="utf-8"
                    )
                )
                ts2 = json.loads(
                    (v2_results_dir / "train_logs" / f"{prefix}_r2_seed{s}" / "summary.json").read_text(
                        encoding="utf-8"
                    )
                )
                tp = t_probe_t_k3 if arm == "e4_v2b" else 0.0
                t_tr1 = float(ts1["elapsed_seconds"])
                t_rr = float(rr["elapsed_seconds"])
                t_tr2 = float(ts2["elapsed_seconds"])
                t_tot = t_probe_s + tp + t_tr1 + t_rr + t_tr2
                entry = {
                    "steps_r1": int(ts1["steps"]),
                    "steps_r2": int(ts2["steps"]),
                    "steps": int(ts1["steps"]) + int(ts2["steps"]),
                    "T_probe_S_seconds": round(t_probe_s, 3),
                    "T_probe_T_seconds": round(tp, 3),
                    "T_train_R1_seconds": round(t_tr1, 3),
                    "T_reroll_seconds": round(t_rr, 3),
                    "T_train_R2_seconds": round(t_tr2, 3),
                    "T_total_seconds": round(t_tot, 3),
                    "supervised_tokens": int(ts1["supervised_tokens"]) + int(ts2["supervised_tokens"]),
                    "train_token_slots": int(ts1["train_token_slots"]) + int(ts2["train_token_slots"]),
                }
            else:
                raise RuntimeError(f"unexpected arm {arm}")

            per_seed_cost[sk] = entry
            totals.append(entry["T_total_seconds"])
            sup_toks_all.append(entry["supervised_tokens"])
            slots_all.append(entry["train_token_slots"])

        cost_by_arm[arm] = {
            "mean_T_total_seconds": round(float(np.mean(totals)), 3),
            "mean_T_total_gpu_hours": round(float(np.mean(totals)) / 3600.0, 5),
            "mean_supervised_tokens": int(round(float(np.mean(sup_toks_all)))),
            "mean_train_token_slots": int(round(float(np.mean(slots_all)))),
            "per_seed": per_seed_cost,
        }

    # Strict equal-GPU-time fairness audits for BOTH E4-v2A and E4-v2B.
    fairness_per_seed: dict[str, Any] = {}
    v2a_le_a3_all = True
    v2a_le_a1_all = True
    a1v2b_ge_v2b_all = True
    for s in seeds:
        sk = str(s)
        t_v2a = cost_by_arm["e4_v2a"]["per_seed"][sk]["T_total_seconds"]
        t_a3 = cost_by_arm["arm3_eqtime"]["per_seed"][sk]["T_total_seconds"]
        t_a1 = cost_by_arm["arm1_eqtime"]["per_seed"][sk]["T_total_seconds"]
        t_v2b = cost_by_arm["e4_v2b"]["per_seed"][sk]["T_total_seconds"]
        t_a1v2b = cost_by_arm["arm1_v2b_eqtime"]["per_seed"][sk]["T_total_seconds"]
        ok_a3 = t_v2a <= t_a3
        ok_a1 = t_v2a <= t_a1
        ok_v2b = t_a1v2b >= t_v2b
        v2a_le_a3_all = v2a_le_a3_all and ok_a3
        v2a_le_a1_all = v2a_le_a1_all and ok_a1
        a1v2b_ge_v2b_all = a1v2b_ge_v2b_all and ok_v2b
        fairness_per_seed[sk] = {
            "T_total_e4_v2a": t_v2a,
            "T_total_arm3_eqtime": t_a3,
            "T_total_arm1_eqtime": t_a1,
            "v2a_le_arm3_eqtime": ok_a3,
            "v2a_le_arm1_eqtime": ok_a1,
            "arm3_minus_v2a_seconds": round(t_a3 - t_v2a, 3),
            "T_total_e4_v2b": t_v2b,
            "T_total_arm1_v2b_eqtime": t_a1v2b,
            "arm1_v2b_ge_e4_v2b": ok_v2b,
            "arm1_v2b_minus_e4_v2b_seconds": round(t_a1v2b - t_v2b, 3),
        }

    fairness_audit = {
        "per_seed": fairness_per_seed,
        "v2a_le_arm3_eqtime_all_seeds": v2a_le_a3_all,
        "v2a_le_arm1_eqtime_all_seeds": v2a_le_a1_all,
        "mean_v2a_le_arm3_eqtime": bool(
            cost_by_arm["e4_v2a"]["mean_T_total_seconds"]
            <= cost_by_arm["arm3_eqtime"]["mean_T_total_seconds"]
        ),
        "arm1_v2b_ge_v2b_all_seeds": a1v2b_ge_v2b_all,
        "mean_arm1_v2b_ge_v2b": bool(
            cost_by_arm["arm1_v2b_eqtime"]["mean_T_total_seconds"]
            >= cost_by_arm["e4_v2b"]["mean_T_total_seconds"]
        ),
    }

    o_pass1 = float(doc_o["sampled"]["metrics"]["pass@1"])
    arms_summary: dict[str, Any] = {"O": _brief(doc_o)}
    for arm in all_arms:
        p1s = [docs_by_seed[s][arm]["sampled"]["metrics"]["pass@1"] for s in seeds]
        pks = [
            docs_by_seed[s][arm]["sampled"]["metrics"].get(f"pass@{eval_samples}", 0.0)
            for s in seeds
        ]
        gs = [docs_by_seed[s][arm]["greedy"]["metrics"]["pass@1"] for s in seeds]
        nlls = [
            docs_by_seed[s][arm].get("gold_nll")
            for s in seeds
            if docs_by_seed[s][arm].get("gold_nll") is not None
        ]
        no_eos = [docs_by_seed[s][arm]["sampled"]["counts"].get("no_eos", 0) for s in seeds]
        mean_lens = [docs_by_seed[s][arm]["sampled"]["mean_generated_tokens"] for s in seeds]
        fams = sorted(docs_by_seed[seeds[0]][arm]["sampled"]["by_family"])
        by_fam_mean = {
            fam: {
                "mean_pass1": float(
                    np.mean([docs_by_seed[s][arm]["sampled"]["by_family"][fam]["pass@1"] for s in seeds])
                ),
                f"mean_pass{eval_samples}": float(
                    np.mean(
                        [
                            docs_by_seed[s][arm]["sampled"]["by_family"][fam].get(
                                f"pass@{eval_samples}", 0.0
                            )
                            for s in seeds
                        ]
                    )
                ),
            }
            for fam in fams
        }
        mean_p1 = float(np.mean(p1s))
        delta_vs_o_pp = (mean_p1 - o_pass1) * 100.0
        mean_hr = cost_by_arm[arm]["mean_T_total_gpu_hours"]
        arms_summary[arm] = {
            "per_seed": {str(s): _brief(docs_by_seed[s][arm]) for s in seeds},
            "mean_pass1": mean_p1,
            "std_pass1": float(np.std(p1s, ddof=1)) if len(p1s) > 1 else 0.0,
            f"mean_pass{eval_samples}": float(np.mean(pks)),
            "std_pass_k": float(np.std(pks, ddof=1)) if len(pks) > 1 else 0.0,
            "mean_greedy": float(np.mean(gs)),
            "mean_gold_nll": float(np.mean(nlls)) if nlls else None,
            "mean_no_eos": float(np.mean(no_eos)),
            "mean_generated_tokens": float(np.mean(mean_lens)),
            "by_family_mean": by_fam_mean,
            "mean_delta_vs_O_pass1_pp": round(delta_vs_o_pp, 4),
            "pp_gain_vs_O_per_post_opd_gpu_hour": round(delta_vs_o_pp / max(1e-9, mean_hr), 3),
        }

    contrasts_pairs = [
        # E4-v2A (single-round <= 533.8s) primary & mechanistic comparisons
        ("e4_v2a_vs_arm1_eqtime", "arm1_eqtime", "e4_v2a"),
        ("e4_v2a_vs_arm3_eqtime", "arm3_eqtime", "e4_v2a"),
        ("e4_v2a_vs_arm4", "arm4", "e4_v2a"),
        ("e4_v2a_vs_O", "O", "e4_v2a"),
        # E4-v2B (two-round self-bootstrapping) primary & cross-budget comparisons
        ("e4_v2b_vs_arm1_v2b_eqtime", "arm1_v2b_eqtime", "e4_v2b"),
        ("e4_v2b_vs_arm1_eqtime", "arm1_eqtime", "e4_v2b"),
        ("e4_v2b_vs_arm3_eqtime", "arm3_eqtime", "e4_v2b"),
        ("e4_v2b_vs_arm4", "arm4", "e4_v2b"),
        ("e4_v2b_vs_e4_v2a", "e4_v2a", "e4_v2b"),
        ("e4_v2b_vs_O", "O", "e4_v2b"),
        # Two-round fixed baseline vs single-round controls
        ("arm1_v2b_eqtime_vs_arm1_eqtime", "arm1_eqtime", "arm1_v2b_eqtime"),
        ("arm1_v2b_eqtime_vs_arm3_eqtime", "arm3_eqtime", "arm1_v2b_eqtime"),
        ("arm1_v2b_eqtime_vs_O", "O", "arm1_v2b_eqtime"),
    ]
    if "e4_v2b_r1" in optional_r1_arms:
        contrasts_pairs.extend([
            ("e4_v2b_r1_vs_arm4", "arm4", "e4_v2b_r1"),
            ("e4_v2b_vs_e4_v2b_r1", "e4_v2b_r1", "e4_v2b"),
        ])
    if "arm1_v2b_r1" in optional_r1_arms:
        contrasts_pairs.append(("arm1_v2b_eqtime_vs_arm1_v2b_r1", "arm1_v2b_r1", "arm1_v2b_eqtime"))

    contrasts = sync_e4_contrasts_bootstrap(
        arm_rows_by_seed, contrasts_pairs, draws=draws, seed=BOOTSTRAP_SEED
    )
    gates = evaluate_v2_win_win_gates(contrasts, fairness_audit)

    # E1 per-question coverage / stability / truncation decompositions across 3 seeds.
    e1_cross = [
        ("arm1_eqtime_to_e4_v2a", "arm1_eqtime", "e4_v2a"),
        ("arm3_eqtime_to_e4_v2a", "arm3_eqtime", "e4_v2a"),
        ("arm4_to_e4_v2a", "arm4", "e4_v2a"),
        ("arm1_v2b_eqtime_to_e4_v2b", "arm1_v2b_eqtime", "e4_v2b"),
        ("arm1_eqtime_to_e4_v2b", "arm1_eqtime", "e4_v2b"),
        ("arm3_eqtime_to_e4_v2b", "arm3_eqtime", "e4_v2b"),
        ("arm4_to_e4_v2b", "arm4", "e4_v2b"),
        ("e4_v2a_to_e4_v2b", "e4_v2a", "e4_v2b"),
    ]
    if "e4_v2b_r1" in optional_r1_arms:
        e1_cross.append(("e4_v2b_r1_to_e4_v2b", "e4_v2b_r1", "e4_v2b"))

    e1_by_seed: dict[str, Any] = {}
    for s in seeds:
        samples_s = {arm: _load_samples(docs_by_seed[s][arm]) for arm in all_arms}
        sec: dict[str, Any] = {}
        for arm in list(v2_arms) + optional_r1_arms:
            sec[f"O_to_{arm}"] = e1_decomposition(
                questions, samples_o, samples_s[arm], repeats=eval_samples
            )
        for label, a_key, b_key in e1_cross:
            sec[label] = e1_decomposition(
                questions, samples_s[a_key], samples_s[b_key], repeats=eval_samples
            )
        e1_by_seed[str(s)] = sec

    e1_mean: dict[str, Any] = {}
    for k in e1_by_seed[str(seeds[0])]:
        decs = [e1_by_seed[str(s)][k] for s in seeds]
        e1_mean[k] = {
            "all_identities_verified": all(
                d["correct_hits_delta"]["identity_verified"] for d in decs
            ),
            "mean_new_solvable": round(float(np.mean([d["new_solvable_questions"] for d in decs])), 2),
            "mean_lost_solvable": round(float(np.mean([d["lost_solvable_questions"] for d in decs])), 2),
            "mean_net_solvable_delta": round(float(np.mean([d["net_solvable_delta"] for d in decs])), 2),
            "mean_common_solvable": round(float(np.mean([d["common_solvable_questions"] for d in decs])), 2),
            "mean_hits_from_new": round(float(np.mean([d["correct_hits_delta"]["from_new_solvable"] for d in decs])), 2),
            "mean_hits_from_lost": round(float(np.mean([d["correct_hits_delta"]["from_lost_solvable"] for d in decs])), 2),
            "mean_hits_from_common": round(float(np.mean([d["correct_hits_delta"]["from_common_solvable"] for d in decs])), 2),
            "mean_hits_total_delta": round(float(np.mean([d["correct_hits_delta"]["total"] for d in decs])), 2),
            "mean_full_hit_regressed_6of6": round(
                float(np.mean([d["full_hit_regressed_questions"] for d in decs])), 2
            ),
            "mean_before_no_eos": round(
                float(np.mean([d["before_counts"].get("no_eos", 0) for d in decs])), 2
            ),
            "mean_after_no_eos": round(
                float(np.mean([d["after_counts"].get("no_eos", 0) for d in decs])), 2
            ),
        }

    out = {
        "dev_v2_sha256": file_sha256(dev_v2_path),
        "seeds": list(seeds),
        "eval_samples": eval_samples,
        "arms": arms_summary,
        "cost_ledger": {
            "student_probe_seconds_T_probe_S": round(t_probe_s, 3),
            "teacher_k3_probe_seconds_T_probe_T_k3": round(t_probe_t_k3, 3),
            "teacher_k1_probe_seconds_T_probe_T_k1": round(t_probe_t_k1, 3),
            "by_arm": cost_by_arm,
            "equal_gpu_time_fairness_audit": fairness_audit,
        },
        "contrasts": contrasts,
        "win_win_gates": gates,
        "e1_decompositions_mean": e1_mean,
        "e1_decompositions_per_seed": e1_by_seed,
    }
    (v2_results_dir / "e4_v2_analysis_summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tp = sub.add_parser("teacher-probe-greedy")
    p_tp.add_argument("--teacher-checkpoint", type=Path, required=True)
    p_tp.add_argument("--rollout-jsonl", type=Path, required=True)
    p_tp.add_argument("--student-rollouts", type=Path, required=True)
    p_tp.add_argument("--output-dir", type=Path, required=True)
    p_tp.add_argument("--seq-len", type=int, default=384)
    p_tp.add_argument("--max-new-tokens", type=int, default=192)
    p_tp.add_argument("--rollout-batch-size", type=int, default=128)
    p_tp.add_argument("--student-repeats", type=int, default=6)
    p_tp.add_argument("--seed", type=int, default=42)
    p_tp.add_argument("--device", type=str, default="cuda:0")
    p_tp.add_argument("--amp", choices=("none", "bf16", "fp16"), default="bf16")

    p_d1 = sub.add_parser("build-v2a-data")
    p_d1.add_argument("--rollout-jsonl", type=Path, required=True)
    p_d1.add_argument("--replay-jsonl", type=Path, required=True)
    p_d1.add_argument("--monitor-jsonl", type=Path, required=True)
    p_d1.add_argument("--student-rollouts", type=Path, required=True)
    p_d1.add_argument("--teacher-k1-rollouts", type=Path, required=True)
    p_d1.add_argument("--tokenizer", type=str, required=True)
    p_d1.add_argument("--output-dir", type=Path, required=True)
    p_d1.add_argument("--seq-len", type=int, default=384)
    p_d1.add_argument("--student-repeats", type=int, default=6)
    p_d1.add_argument("--replay-fraction", type=float, default=0.4)
    p_d1.add_argument("--stable-keep-rate", type=float, default=0.10)
    p_d1.add_argument("--routing-seed", type=int, default=42)
    p_d1.add_argument("--student-meta", type=Path, default=None)
    p_d1.add_argument("--teacher-meta", type=Path, default=None)

    p_d2 = sub.add_parser("build-r2-data")
    p_d2.add_argument("--rollout-jsonl", type=Path, required=True)
    p_d2.add_argument("--replay-jsonl", type=Path, required=True)
    p_d2.add_argument("--r0-student-rollouts", type=Path, required=True)
    p_d2.add_argument("--r1-student-rollouts", type=Path, required=True)
    p_d2.add_argument("--r0-teacher-rollouts", type=Path, default=None)
    p_d2.add_argument("--tokenizer", type=str, required=True)
    p_d2.add_argument("--output-jsonl", type=Path, required=True)
    p_d2.add_argument("--manifest-json", type=Path, required=True)
    p_d2.add_argument("--mode", choices=("student_routed", "baseline_fixed"), required=True)
    p_d2.add_argument("--arm-label", type=str, default=None)
    p_d2.add_argument("--seq-len", type=int, default=384)
    p_d2.add_argument("--student-repeats", type=int, default=6)
    p_d2.add_argument("--replay-fraction", type=float, default=0.4)
    p_d2.add_argument("--stable-keep-rate", type=float, default=0.10)
    p_d2.add_argument("--routing-seed", type=int, default=42)

    p_b1 = sub.add_parser("plan-v2a-budget")
    p_b1.add_argument("--target-total-seconds", type=float, required=True)
    p_b1.add_argument("--student-probe-meta", type=Path, required=True)
    p_b1.add_argument("--teacher-k1-probe-meta", type=Path, required=True)
    p_b1.add_argument("--e4-budget-plan", type=Path, required=True)
    p_b1.add_argument("--safety-buffer-seconds", type=float, default=10.0)
    p_b1.add_argument("--step-time-safety-factor", type=float, default=1.22)
    p_b1.add_argument("--fixed-overhead-override", type=float, default=None)
    p_b1.add_argument("--phase1-fraction", type=float, default=0.60)
    p_b1.add_argument("--max-total-steps", type=int, default=200)
    p_b1.add_argument("--output-json", type=Path, required=True)

    p_b2 = sub.add_parser("plan-v2b-budget")
    p_b2.add_argument("--n-r1-v2b", type=int, default=100)
    p_b2.add_argument("--n-r2-v2b", type=int, default=100)
    p_b2.add_argument("--teacher-k3-probe-meta", type=Path, required=True)
    p_b2.add_argument("--e4-budget-plan", type=Path, required=True)
    p_b2.add_argument("--safety-factor", type=float, default=1.05)
    p_b2.add_argument("--v2b-max-total-seconds", type=float, default=None)
    p_b2.add_argument("--arm1-elapsed-before-r2-seconds", type=float, default=None)
    p_b2.add_argument("--r2-safety-buffer-seconds", type=float, default=20.0)
    p_b2.add_argument("--output-json", type=Path, required=True)

    p_tr = sub.add_parser("train-curriculum")
    p_tr.add_argument("--arch", choices=("dense", "hf"), default="hf")
    p_tr.add_argument("--init-from", type=Path, required=True)
    p_tr.add_argument("--phase1-data", type=Path, required=True)
    p_tr.add_argument("--phase2-data", type=Path, required=True)
    p_tr.add_argument("--valid-data", type=Path, required=True)
    p_tr.add_argument("--output", type=Path, required=True)
    p_tr.add_argument("--phase1-steps", type=int, required=True)
    p_tr.add_argument("--phase2-steps", type=int, required=True)
    p_tr.add_argument("--seq-len", type=int, default=384)
    p_tr.add_argument("--batch-size", type=int, default=8)
    p_tr.add_argument("--grad-accum-steps", type=int, default=2)
    p_tr.add_argument("--lr", type=float, default=1e-5)
    p_tr.add_argument("--lr-schedule", choices=("constant", "cosine"), default="cosine")
    p_tr.add_argument("--warmup-steps", type=int, default=4)
    p_tr.add_argument("--eval-batches", type=str, default="all")
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--device", type=str, default="cuda:0")
    p_tr.add_argument("--amp", choices=("none", "bf16", "fp16"), default="bf16")
    p_tr.add_argument("--num-threads", type=int, default=4)
    p_tr.add_argument("--gradient-checkpointing", action="store_true", default=False)
    p_tr.add_argument("--skip-trainer-state", action="store_true", default=False)

    p_an = sub.add_parser("analyze-v2")
    p_an.add_argument("--dev-v2", type=Path, required=True)
    p_an.add_argument("--e4-v1-results-dir", type=Path, required=True)
    p_an.add_argument("--v2-results-dir", type=Path, required=True)
    p_an.add_argument("--student-probe-meta", type=Path, required=True)
    p_an.add_argument("--teacher-k3-probe-meta", type=Path, required=True)
    p_an.add_argument("--teacher-k1-probe-meta", type=Path, required=True)
    p_an.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p_an.add_argument("--eval-samples", type=int, default=6)
    p_an.add_argument("--draws", type=int, default=DRAWS)

    args = parser.parse_args(argv)
    if args.cmd == "teacher-probe-greedy":
        meta = run_fast_greedy_teacher_probe(
            teacher_checkpoint=args.teacher_checkpoint,
            rollout_path=args.rollout_jsonl,
            student_rollouts_path=args.student_rollouts,
            output_dir=args.output_dir,
            seq_len=args.seq_len,
            max_new_tokens=args.max_new_tokens,
            rollout_batch_size=args.rollout_batch_size,
            student_repeats=args.student_repeats,
            seed=args.seed,
            device=args.device,
            amp=args.amp,
        )
        print(json.dumps({
            "rescued_questions": meta["rescued_questions"],
            "num_questions": meta["num_questions"],
            "rescue_rate": meta["rescue_rate"],
            "T_probe_T_k1_seconds": meta["elapsed_seconds"],
            "mean_generated_tokens": meta["mean_generated_tokens"],
        }, indent=2))
        return 0

    if args.cmd == "build-v2a-data":
        from src.datasets.gsm8k import _load_tokenizer_counter
        count_prompt, count_text, _ = _load_tokenizer_counter(args.tokenizer)
        token_counter = lambda text: int(count_text(text)) + 1
        s_sha = (
            json.loads(args.student_meta.read_text(encoding="utf-8")).get("generator_sha256")
            if args.student_meta
            else None
        )
        t_sha = (
            json.loads(args.teacher_meta.read_text(encoding="utf-8")).get("teacher_sha256")
            if args.teacher_meta
            else None
        )
        manifest = build_v2a_curriculum_datasets(
            rollout_questions=_read_jsonl_strict(args.rollout_jsonl),
            replay_questions=_read_jsonl_strict(args.replay_jsonl),
            monitor_questions=_read_jsonl_strict(args.monitor_jsonl),
            student_rollouts=_read_jsonl_strict(args.student_rollouts),
            teacher_k1_rollouts=_read_jsonl_strict(args.teacher_k1_rollouts),
            output_dir=args.output_dir,
            token_counter=token_counter,
            prompt_token_counter=count_prompt,
            seq_len=args.seq_len,
            student_repeats=args.student_repeats,
            replay_fraction=args.replay_fraction,
            stable_keep_rate=args.stable_keep_rate,
            routing_seed=args.routing_seed,
            student_generator_sha256=s_sha,
            teacher_generator_sha256=t_sha,
        )
        print(json.dumps({
            "k1_rescued": manifest["teacher_k1_probe"]["tier0_teacher_k1_rescued"],
            "phase1_rows": manifest["phase1"]["total_rows"],
            "phase2_rows": manifest["phase2"]["total_rows"],
        }, indent=2))
        return 0

    if args.cmd == "build-r2-data":
        from src.datasets.gsm8k import _load_tokenizer_counter
        count_prompt, count_text, _ = _load_tokenizer_counter(args.tokenizer)
        token_counter = lambda text: int(count_text(text)) + 1
        t_rows = (
            _read_jsonl_strict(args.r0_teacher_rollouts)
            if args.r0_teacher_rollouts is not None
            else None
        )
        manifest = build_round2_student_dataset(
            rollout_questions=_read_jsonl_strict(args.rollout_jsonl),
            replay_questions=_read_jsonl_strict(args.replay_jsonl),
            r0_student_rollouts=_read_jsonl_strict(args.r0_student_rollouts),
            r1_student_rollouts=_read_jsonl_strict(args.r1_student_rollouts),
            r0_teacher_rollouts=t_rows,
            output_jsonl=args.output_jsonl,
            manifest_json=args.manifest_json,
            mode=args.mode,
            token_counter=token_counter,
            prompt_token_counter=count_prompt,
            seq_len=args.seq_len,
            student_repeats=args.student_repeats,
            replay_fraction=args.replay_fraction,
            stable_keep_rate=args.stable_keep_rate,
            routing_seed=args.routing_seed,
            arm_label=args.arm_label,
        )
        print(json.dumps({
            "arm_label": manifest["arm_label"],
            "r1_solved_total": manifest["internalization_audit"]["r1_solved_total"],
            "r0_0of6_now_solved": manifest["internalization_audit"]["r0_0of6_now_solved_by_student"],
            "r2_total_rows": manifest["dataset_stats"]["total_rows"],
        }, indent=2))
        return 0

    if args.cmd == "plan-v2a-budget":
        s_meta = json.loads(args.student_probe_meta.read_text(encoding="utf-8"))
        t1_meta = json.loads(args.teacher_k1_probe_meta.read_text(encoding="utf-8"))
        e4_bp = json.loads(args.e4_budget_plan.read_text(encoding="utf-8"))
        est = e4_bp["step_timing_estimate"]
        plan = compute_v2a_curriculum_budget(
            target_total_seconds=args.target_total_seconds,
            student_probe_seconds=float(s_meta["elapsed_seconds"]),
            teacher_k1_probe_seconds=float(t1_meta["elapsed_seconds"]),
            fixed_overhead_seconds=(
                float(args.fixed_overhead_override)
                if args.fixed_overhead_override is not None
                else float(est["estimated_fixed_overhead_seconds"])
            ),
            marginal_seconds_per_step=float(est["marginal_seconds_per_step"]),
            safety_buffer_seconds=args.safety_buffer_seconds,
            step_time_safety_factor=args.step_time_safety_factor,
            phase1_fraction=args.phase1_fraction,
            max_total_steps=args.max_total_steps,
        )
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output_json, plan)
        print(json.dumps(plan, indent=2))
        return 0

    if args.cmd == "plan-v2b-budget":
        t3_meta = json.loads(args.teacher_k3_probe_meta.read_text(encoding="utf-8"))
        e4_bp = json.loads(args.e4_budget_plan.read_text(encoding="utf-8"))
        est = e4_bp["step_timing_estimate"]
        plan = compute_v2b_equal_time_budget(
            n_r1_v2b=args.n_r1_v2b,
            n_r2_v2b=args.n_r2_v2b,
            teacher_probe_seconds=float(t3_meta["elapsed_seconds"]),
            marginal_seconds_per_step=float(est["marginal_seconds_per_step"]),
            fixed_overhead_seconds=float(est["estimated_fixed_overhead_seconds"]),
            safety_factor=args.safety_factor,
            v2b_max_total_seconds=args.v2b_max_total_seconds,
            arm1_elapsed_before_r2_seconds=args.arm1_elapsed_before_r2_seconds,
            r2_safety_buffer_seconds=args.r2_safety_buffer_seconds,
        )
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output_json, plan)
        print(json.dumps(plan, indent=2))
        return 0

    if args.cmd == "train-curriculum":
        eb = 0 if str(args.eval_batches).lower() == "all" else int(args.eval_batches)
        summary = train_in_memory_two_phase_sft(
            arch=args.arch,
            init_from=args.init_from,
            phase1_data=args.phase1_data,
            phase2_data=args.phase2_data,
            valid_data=args.valid_data,
            output_dir=args.output,
            phase1_steps=args.phase1_steps,
            phase2_steps=args.phase2_steps,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum_steps,
            lr=args.lr,
            lr_schedule=args.lr_schedule,
            warmup_steps=args.warmup_steps,
            eval_batches=eb,
            seed=args.seed,
            device=args.device,
            amp=args.amp,
            num_threads=args.num_threads,
            gradient_checkpointing=args.gradient_checkpointing,
            save_trainer_state=not args.skip_trainer_state,
        )
        print(json.dumps({
            "steps": summary["steps"],
            "phase1_steps": summary["phase1_steps"],
            "phase2_steps": summary["phase2_steps"],
            "initial_valid_loss": summary["initial_valid_loss"],
            "phase1_end_valid_loss": summary["phase1_end_valid_loss"],
            "valid_loss": summary["valid_loss"],
            "elapsed_seconds": summary["elapsed_seconds"],
            "peak_memory_mb": summary["peak_memory_mb"],
        }, indent=2))
        return 0

    out = analyze_e4_v2_experiment(
        dev_v2_path=args.dev_v2,
        e4_v1_results_dir=args.e4_v1_results_dir,
        v2_results_dir=args.v2_results_dir,
        student_probe_meta_path=args.student_probe_meta,
        teacher_k3_probe_meta_path=args.teacher_k3_probe_meta,
        teacher_k1_probe_meta_path=args.teacher_k1_probe_meta,
        seeds=args.seeds,
        eval_samples=args.eval_samples,
        draws=args.draws,
    )
    print(json.dumps({
        "verdict": out["win_win_gates"]["verdict"],
        "primary_candidate": out["win_win_gates"]["primary_candidate"],
        "fairness": out["win_win_gates"]["equal_gpu_time_fairness_passed"],
        "arms_pass1_pass6": {
            k: {
                "pass1": round(v["mean_pass1"] * 100.0, 2)
                if "mean_pass1" in v
                else round(v["sampled_pass1"] * 100.0, 2),
                f"pass{args.eval_samples}": round(v[f"mean_pass{args.eval_samples}"] * 100.0, 2)
                if f"mean_pass{args.eval_samples}" in v
                else round(v[f"sampled_pass{args.eval_samples}"] * 100.0, 2),
            }
            for k, v in out["arms"].items()
        },
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
