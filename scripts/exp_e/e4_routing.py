"""PR #8 E4 (Question-Level Adaptive Training Budget Routing) driver and analysis.

Implements the four-arm equal-GPU-time & equal-step controlled comparison starting from
the cross-scale OPD base checkpoint O (4B Teacher -> 0.8B Seed SFT, 24L x 3584):

  - Arm 1 (`arm1_baseline_fixed`): Standard OPD -> RSI baseline (all 1-6/6 student
    verified solutions, max 1/prompt, 40% gold replay; student probe only).
  - Arm 2 (`arm2_random_matched`): Exact-quota random allocation ablation matching Arm 4's
    teacher count M_T, student count M_S, disjoint unique prompt count M_T + M_S, replay
    ratio, and teacher probe budget without conditioning on student mastery tiers.
  - Arm 3 (`arm3_student_only`): Student-only tier routing (100% of 1-4/6 boundary
    questions + deterministic <=10% stratified downsampling of 5-6/6 stable questions,
    skipping 0/6; zero teacher probe cost).
  - Arm 4 (`arm4_student_teacher`): Full E2+E3 causal routing (0/6 hard blind-spot
    questions rescued via verified independent 4B teacher CoT demos + 100% of 1-4/6
    student CoT + <=10% downsampled 5-6/6 student CoT + 40% gold replay; doubly-unsolved
    questions skipped with zero noise injection).

Subcommands:
  - `teacher-probe`: Sample k=3 independent 0%-prefix CoT trajectories from the frozen
    4B teacher on O's 0/6 subset (strictly timed as T_probe_T) and optionally on 1-6/6
    questions to populate the non-degenerate random-matched control pool.
  - `build-datasets`: Pure-CPU deterministic construction of all four arms' SFT datasets
    (including per-seed random-matched draws for Arm 2) and full JSON manifest.
  - `compute-budget`: Compute exact equal-total-GPU-time compensation steps
    Delta_N = ceil(T_probe_T * safety_factor / t_pure_step) for Arm 1 and Arm 3.
  - `analyze`: Run synchronized 10,000-draw family-stratified paired bootstrap across
    seeds, E1 coverage/stability/truncation decompositions, full GPU-time ledger,
    and P2-1 (E4) gating verdict.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import time
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Optional, Sequence
import unicodedata

import numpy as np

from scripts.exp_e.e2_crossover import _build_replay_rows_for_target_tokens
from scripts.exp_e.eval_suite import (
    BOOTSTRAP_SEED,
    DRAWS,
    _extract_paired_rows,
    e1_decomposition,
    enrich_sample_records,
    stratified_paired_bootstrap,
)
from src.contracts import file_sha256, manifest_sha256
from src.datasets.gsm8k import _read_jsonl_strict, _write_jsonl
from src.rsi.data import as_sft
from src.rsi.evaluate import count_results, metrics, question_scores, sample

TIER_UNSOLVED = "0/6"
TIER_BOUNDARY = "1-4/6"
TIER_STABLE = "5-6/6"
ALL_TIERS = (TIER_UNSOLVED, TIER_BOUNDARY, TIER_STABLE)

ARM_KEYS_MAIN = (
    "arm1_eqtime",
    "arm1_eqstep",
    "arm2",
    "arm3_eqtime",
    "arm3_eqstep",
    "arm4",
)


def classify_student_mastery_tiers(
    questions: Sequence[Mapping[str, Any]],
    student_rollouts: Sequence[Mapping[str, Any]],
    *,
    repeats: int = 6,
) -> dict[str, Any]:
    """Partition rollout questions into 0/6, 1-4/6, and 5-6/6 mastery tiers."""
    q_ids = [q["id"] for q in questions]
    if not q_ids or len(q_ids) != len(set(q_ids)):
        raise ValueError("rollout questions must be non-empty with unique IDs")
    q_set = set(q_ids)

    attempts: Counter[str] = Counter()
    hits: Counter[str] = Counter()
    for row in student_rollouts:
        qid = row["id"]
        if qid not in q_set:
            raise ValueError(f"student rollout references unknown question ID: {qid}")
        attempts[qid] += 1
        if row["result"] == "correct":
            hits[qid] += 1

    missing = [qid for qid in q_ids if attempts[qid] != repeats]
    if missing:
        raise ValueError(
            f"expected exactly {repeats} rollouts per question; "
            f"{len(missing)} mismatches (first: {missing[0]} has {attempts[missing[0]]})"
        )

    tier_by_id: dict[str, str] = {}
    ids_by_tier: dict[str, list[str]] = {t: [] for t in ALL_TIERS}
    for qid in q_ids:
        c = hits[qid]
        if c == 0:
            tier = TIER_UNSOLVED
        elif c <= 4:
            tier = TIER_BOUNDARY
        else:
            tier = TIER_STABLE
        tier_by_id[qid] = tier
        ids_by_tier[tier].append(qid)

    hits_dist = dict(sorted(Counter(hits[qid] for qid in q_ids).items()))
    return {
        "repeats": repeats,
        "hits_by_id": {qid: int(hits[qid]) for qid in q_ids},
        "tier_by_id": tier_by_id,
        "ids_by_tier": ids_by_tier,
        "tier_counts": {t: len(ids_by_tier[t]) for t in ALL_TIERS},
        "hits_distribution": {str(k): int(v) for k, v in hits_dist.items()},
    }


def collect_first_verified_responses(
    questions: Sequence[Mapping[str, Any]],
    rollouts: Sequence[Mapping[str, Any]],
    *,
    prompt_token_counter: Optional[Callable[[str], int]] = None,
    response_token_counter: Optional[Callable[[str], int]] = None,
    seq_len: Optional[int] = None,
) -> tuple[dict[str, str], dict[str, int]]:
    """Select the first deduplicated verified response per question (optionally fitting `seq_len`)."""
    q_by_id = {q["id"]: q for q in questions}
    chosen: dict[str, str] = {}
    seen_per_q: dict[str, set[str]] = {}
    stats = {
        "total_correct_rollouts": 0,
        "duplicate_correct_dropped": 0,
        "overlength_correct_dropped": 0,
        "capped_correct_dropped": 0,
    }
    prompt_lens: dict[str, int] = {}
    if prompt_token_counter is not None and seq_len is not None:
        for qid, q in q_by_id.items():
            prompt_lens[qid] = int(prompt_token_counter(q["prompt"]))

    for row in rollouts:
        qid = row["id"]
        if qid not in q_by_id:
            raise ValueError(f"rollout references unknown question ID: {qid}")
        if row["result"] != "correct":
            continue
        stats["total_correct_rollouts"] += 1
        resp = unicodedata.normalize("NFC", row["response"].strip())
        seen = seen_per_q.setdefault(qid, set())
        if resp in seen:
            stats["duplicate_correct_dropped"] += 1
            continue
        seen.add(resp)
        if qid in chosen:
            stats["capped_correct_dropped"] += 1
            continue
        if (
            seq_len is not None
            and response_token_counter is not None
            and prompt_token_counter is not None
        ):
            if prompt_lens[qid] + int(response_token_counter(resp)) > seq_len:
                stats["overlength_correct_dropped"] += 1
                continue
        chosen[qid] = resp
    return chosen, stats


def stratified_deterministic_downsample(
    qids: Sequence[str],
    family_by_id: Mapping[str, str],
    *,
    keep_rate: float = 0.10,
    seed: int = 42,
) -> list[str]:
    """Deterministically downsample `qids` to `floor(len(qids) * keep_rate)` stratified by family."""
    if not (0.0 <= keep_rate <= 1.0):
        raise ValueError(f"keep_rate must be in [0, 1], got {keep_rate}")
    total = len(qids)
    target = int(math.floor(total * keep_rate + 1e-12))
    if target <= 0 or total == 0:
        return []
    if target >= total:
        return list(qids)

    by_fam: dict[str, list[str]] = {}
    for qid in qids:
        by_fam.setdefault(family_by_id[qid], []).append(qid)

    ordered_fams = sorted(by_fam)
    # Largest-remainder allocation across families so proportions match exactly.
    raw_quotas = {fam: target * (len(by_fam[fam]) / float(total)) for fam in ordered_fams}
    alloc = {fam: int(math.floor(raw_quotas[fam])) for fam in ordered_fams}
    remainder = target - sum(alloc.values())
    if remainder > 0:
        ranked = sorted(
            ordered_fams,
            key=lambda f: (-(raw_quotas[f] - alloc[f]), -len(by_fam[f]), f),
        )
        for fam in ranked[:remainder]:
            alloc[fam] += 1

    rng = random.Random(seed)
    kept_set: set[str] = set()
    for fam in ordered_fams:
        pool = list(by_fam[fam])
        rng.shuffle(pool)
        kept_set.update(pool[: alloc[fam]])

    # Preserve original dataset order.
    kept = [qid for qid in qids if qid in kept_set]
    if len(kept) != target:
        raise RuntimeError(f"stratified downsample produced {len(kept)} != target {target}")
    return kept


def _build_arm_rows_and_stats(
    *,
    arm_name: str,
    questions: Sequence[Mapping[str, Any]],
    replay_questions: Sequence[Mapping[str, Any]],
    selected_sources: Mapping[str, tuple[str, str]],
    tier_by_id: Mapping[str, str],
    token_counter: Callable[[str], int],
    replay_fraction: float,
    replay_seed: int,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Assemble SFT rows (`fresh + gold replay`) and detailed tier-by-source audit."""
    q_by_id = {q["id"]: q for q in questions}
    fresh_rows: list[dict[str, str]] = []
    source_counts: Counter[str] = Counter()
    source_tokens: Counter[str] = Counter()
    tier_source_counts: dict[str, dict[str, int]] = {
        t: {"student": 0, "teacher": 0} for t in ALL_TIERS
    }
    fresh_lens: list[int] = []
    selected_ids_ordered: list[str] = []

    for q in questions:
        qid = q["id"]
        if qid not in selected_sources:
            continue
        source, response = selected_sources[qid]
        if source not in ("student", "teacher"):
            raise ValueError(f"invalid supervision source {source!r}")
        tok = int(token_counter(response))
        fresh_rows.append({"prompt": q_by_id[qid]["prompt"], "response": response})
        selected_ids_ordered.append(qid)
        source_counts[source] += 1
        source_tokens[source] += tok
        tier_source_counts[tier_by_id[qid]][source] += 1
        fresh_lens.append(tok)

    fresh_tokens = int(sum(fresh_lens))
    target_replay_tokens = (
        int(round(fresh_tokens * replay_fraction / (1.0 - replay_fraction)))
        if fresh_tokens > 0 and replay_fraction > 0.0
        else 0
    )
    replay_rows, replay_tokens, replay_cycles = _build_replay_rows_for_target_tokens(
        replay_questions,
        target_replay_tokens,
        token_counter,
        seed=replay_seed,
    )

    stats = {
        "arm": arm_name,
        "fresh_examples": len(fresh_rows),
        "unique_fresh_prompts": len(selected_ids_ordered),
        "student_examples": int(source_counts["student"]),
        "teacher_examples": int(source_counts["teacher"]),
        "fresh_supervised_tokens": fresh_tokens,
        "student_supervised_tokens": int(source_tokens["student"]),
        "teacher_supervised_tokens": int(source_tokens["teacher"]),
        "fresh_mean_tokens": round(fresh_tokens / max(1, len(fresh_lens)), 2),
        "fresh_p50_tokens": int(np.median(fresh_lens)) if fresh_lens else 0,
        "fresh_p90_tokens": int(np.quantile(fresh_lens, 0.90)) if fresh_lens else 0,
        "replay_examples": len(replay_rows),
        "replay_supervised_tokens": int(replay_tokens),
        "replay_cycles": int(replay_cycles),
        "target_replay_fraction": float(replay_fraction),
        "actual_replay_fraction": round(
            replay_tokens / max(1, fresh_tokens + replay_tokens), 6
        ),
        "total_rows": len(fresh_rows) + len(replay_rows),
        "tier_by_source": tier_source_counts,
        "selected_ids_count": len(selected_ids_ordered),
    }
    return fresh_rows + replay_rows, stats


def build_e4_routed_datasets(
    *,
    rollout_questions: Sequence[Mapping[str, Any]],
    replay_questions: Sequence[Mapping[str, Any]],
    monitor_questions: Sequence[Mapping[str, Any]],
    student_rollouts: Sequence[Mapping[str, Any]],
    teacher_rollouts: Sequence[Mapping[str, Any]],
    output_dir: Path,
    token_counter: Callable[[str], int],
    prompt_token_counter: Optional[Callable[[str], int]] = None,
    seq_len: int = 384,
    student_repeats: int = 6,
    replay_fraction: float = 0.4,
    stable_keep_rate: float = 0.10,
    routing_seed: int = 42,
    random_matched_seeds: Sequence[int] = (42, 43, 44),
    student_generator_sha256: Optional[str] = None,
    teacher_generator_sha256: Optional[str] = None,
) -> dict[str, Any]:
    """Build deterministic SFT datasets for all 4 E4 arms and emit an audited manifest."""
    if not (0.0 < replay_fraction < 1.0):
        raise ValueError(f"replay_fraction must be in (0, 1), got {replay_fraction}")
    if not (0.0 <= stable_keep_rate <= 0.10 + 1e-12):
        raise ValueError(
            f"E4 requires stable 5-6/6 keep rate <= 10%, got {stable_keep_rate}"
        )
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
        teacher_rollouts,
        prompt_token_counter=prompt_token_counter,
        response_token_counter=token_counter,
        seq_len=seq_len if prompt_token_counter is not None else None,
    )

    # Tier breakdown of verified responses.
    tier0_ids = ids_by_tier[TIER_UNSOLVED]
    tier14_ids = [qid for qid in ids_by_tier[TIER_BOUNDARY] if qid in student_verified]
    tier56_ids = [qid for qid in ids_by_tier[TIER_STABLE] if qid in student_verified]
    tier0_teacher_rescued = [qid for qid in tier0_ids if qid in teacher_verified]
    tier0_both_unsolved = [qid for qid in tier0_ids if qid not in teacher_verified]

    stable_kept_ids = stratified_deterministic_downsample(
        tier56_ids,
        family_by_id,
        keep_rate=stable_keep_rate,
        seed=routing_seed,
    )
    stable_kept_set = set(stable_kept_ids)

    # Arm 1: Baseline-Fixed (all 1-6/6 verified student responses, 1/prompt, no teacher).
    arm1_sources = {
        qid: ("student", student_verified[qid])
        for qid in tier14_ids + tier56_ids
    }
    arm1_rows, arm1_stats = _build_arm_rows_and_stats(
        arm_name="arm1_baseline_fixed",
        questions=rollout_questions,
        replay_questions=replay_questions,
        selected_sources=arm1_sources,
        tier_by_id=tier_by_id,
        token_counter=token_counter,
        replay_fraction=replay_fraction,
        replay_seed=routing_seed,
    )

    # Arm 3: Student-Only-Routing (100% 1-4/6 + <=10% 5-6/6; 0/6 skipped; zero teacher).
    arm3_sources = {
        qid: ("student", student_verified[qid])
        for qid in tier14_ids + stable_kept_ids
    }
    arm3_rows, arm3_stats = _build_arm_rows_and_stats(
        arm_name="arm3_student_only",
        questions=rollout_questions,
        replay_questions=replay_questions,
        selected_sources=arm3_sources,
        tier_by_id=tier_by_id,
        token_counter=token_counter,
        replay_fraction=replay_fraction,
        replay_seed=routing_seed,
    )

    # Arm 4: Student+Teacher-Routing (0/6 teacher-rescued + 100% 1-4/6 + <=10% 5-6/6).
    arm4_sources: dict[str, tuple[str, str]] = {}
    for qid in tier0_teacher_rescued:
        arm4_sources[qid] = ("teacher", teacher_verified[qid])
    for qid in tier14_ids + stable_kept_ids:
        arm4_sources[qid] = ("student", student_verified[qid])
    arm4_rows, arm4_stats = _build_arm_rows_and_stats(
        arm_name="arm4_student_teacher",
        questions=rollout_questions,
        replay_questions=replay_questions,
        selected_sources=arm4_sources,
        tier_by_id=tier_by_id,
        token_counter=token_counter,
        replay_fraction=replay_fraction,
        replay_seed=routing_seed,
    )

    m_teacher = arm4_stats["teacher_examples"]
    m_student = arm4_stats["student_examples"]
    all_student_pool = [q["id"] for q in rollout_questions if q["id"] in student_verified]
    all_teacher_pool = [q["id"] for q in rollout_questions if q["id"] in teacher_verified]
    if len(all_student_pool) < m_student:
        raise ValueError("student verified pool smaller than Arm 4 student quota")
    if len(all_teacher_pool) < m_teacher:
        raise ValueError("teacher verified pool smaller than Arm 4 teacher quota")

    # Arm 2: Random-Matched per seed (exact M_T teacher + M_S student on disjoint questions,
    # sampled uniformly from eligible pools WITHOUT conditioning on 0/6 vs 1-4/6 vs 5-6/6).
    arm2_by_seed: dict[str, dict[str, Any]] = {}
    files_to_write: dict[str, list[dict[str, str]]] = {
        "arm1_baseline_fixed.jsonl": arm1_rows,
        "arm3_student_only.jsonl": arm3_rows,
        "arm4_student_teacher.jsonl": arm4_rows,
        "monitor_sft.jsonl": [as_sft(q) for q in monitor_questions],
    }

    for draw_seed in random_matched_seeds:
        rng = random.Random(int(draw_seed) + 7000)
        # Step 1: Uniformly draw M_S student-supervised questions from ALL 1-6/6 student-solvable
        # questions (eliminating 5-6/6 downsampling and 1-4/6 boundary priority).
        student_candidates = list(all_student_pool)
        rng.shuffle(student_candidates)
        chosen_s = student_candidates[:m_student]
        chosen_s_set = set(chosen_s)

        # Step 2: From all remaining teacher-solvable questions (0/6 rescued UNION unselected 1-6/6
        # teacher-solvable), uniformly draw M_T teacher-supervised questions (routing part of the
        # teacher budget onto student-solvable questions and leaving part of 0/6 unrescued).
        remaining_teacher_pool = [qid for qid in all_teacher_pool if qid not in chosen_s_set]
        if len(remaining_teacher_pool) < m_teacher:
            raise RuntimeError(
                f"remaining teacher pool ({len(remaining_teacher_pool)}) < M_T ({m_teacher}); "
                "this should be mathematically impossible because tier0_teacher_rescued is disjoint from all_student_pool"
            )
        rng.shuffle(remaining_teacher_pool)
        chosen_t = remaining_teacher_pool[:m_teacher]

        arm2_sources: dict[str, tuple[str, str]] = {}
        for qid in chosen_t:
            arm2_sources[qid] = ("teacher", teacher_verified[qid])
        for qid in chosen_s:
            arm2_sources[qid] = ("student", student_verified[qid])

        arm2_rows, arm2_stats = _build_arm_rows_and_stats(
            arm_name=f"arm2_random_matched_seed{draw_seed}",
            questions=rollout_questions,
            replay_questions=replay_questions,
            selected_sources=arm2_sources,
            tier_by_id=tier_by_id,
            token_counter=token_counter,
            replay_fraction=replay_fraction,
            replay_seed=routing_seed,
        )
        # Verify exact quota match with Arm 4 and genuine non-degeneracy.
        if arm2_stats["teacher_examples"] != m_teacher:
            raise RuntimeError("Arm 2 teacher quota mismatch")
        if arm2_stats["student_examples"] != m_student:
            raise RuntimeError("Arm 2 student quota mismatch")
        if arm2_stats["unique_fresh_prompts"] != arm4_stats["unique_fresh_prompts"]:
            raise RuntimeError("Arm 2 unique fresh prompt count mismatch")

        teacher_on_already_solved = (
            arm2_stats["tier_by_source"][TIER_BOUNDARY]["teacher"]
            + arm2_stats["tier_by_source"][TIER_STABLE]["teacher"]
        )
        unrescued_0of6 = m_teacher - arm2_stats["tier_by_source"][TIER_UNSOLVED]["teacher"]
        stable_retained_arm2 = (
            arm2_stats["tier_by_source"][TIER_STABLE]["student"]
            + arm2_stats["tier_by_source"][TIER_STABLE]["teacher"]
        )
        arm2_stats["randomization_audit"] = {
            "draw_seed": int(draw_seed),
            "remaining_teacher_pool_size": len(remaining_teacher_pool),
            "teacher_demos_diverted_to_student_solvable": int(teacher_on_already_solved),
            "tier0_rescues_dropped_relative_to_arm4": int(unrescued_0of6),
            "tier56_total_retained": int(stable_retained_arm2),
            "tier56_retained_fraction": round(
                stable_retained_arm2 / max(1, len(tier56_ids)), 4
            ),
            "non_degenerate_teacher_swap": bool(
                teacher_on_already_solved > 0
                or len(remaining_teacher_pool) == m_teacher
            ),
        }

        fname = f"arm2_random_matched_seed{draw_seed}.jsonl"
        files_to_write[fname] = arm2_rows
        arm2_by_seed[str(draw_seed)] = arm2_stats

    files_sha: dict[str, str] = {}
    for fname, rows in sorted(files_to_write.items()):
        p = output_dir / fname
        _write_jsonl(p, rows)
        files_sha[fname] = file_sha256(p)

    manifest = {
        "routing_seed": int(routing_seed),
        "random_matched_seeds": [int(s) for s in random_matched_seeds],
        "replay_fraction": float(replay_fraction),
        "stable_keep_rate_cap": float(stable_keep_rate),
        "stable_keep_actual_rate": round(
            len(stable_kept_ids) / max(1, len(tier56_ids)), 6
        ),
        "seq_len": int(seq_len),
        "generators": {
            "student_O_sha256": student_generator_sha256,
            "teacher_4B_sha256": teacher_generator_sha256,
        },
        "student_tiers": {
            "total_prompts": len(rollout_questions),
            "tier_counts": tiers["tier_counts"],
            "hits_distribution": tiers["hits_distribution"],
            "student_verified_prompts": len(student_verified),
            "student_filter_stats": student_filter_stats,
        },
        "teacher_probe": {
            "tier0_total": len(tier0_ids),
            "tier0_teacher_rescued": len(tier0_teacher_rescued),
            "tier0_both_unsolved_skipped": len(tier0_both_unsolved),
            "tier0_rescue_rate": round(
                len(tier0_teacher_rescued) / max(1, len(tier0_ids)), 6
            ),
            "all_teacher_verified_prompts": len(teacher_verified),
            "teacher_verified_on_solved_pool": len(
                set(teacher_verified) & (set(tier14_ids) | set(tier56_ids))
            ),
            "teacher_filter_stats": teacher_filter_stats,
        },
        "random_matched_construction_protocol": (
            "Match Arm 4 exact quotas (M_T teacher demos, M_S student demos, M_T + M_S "
            "disjoint unique fresh prompts, 40% gold replay) while eliminating mastery-tier "
            "targeting: (1) sample M_S prompts uniformly from all 1-6/6 student-solvable "
            "questions without 5-6/6 downsampling; (2) sample M_T prompts uniformly from all "
            "remaining teacher-solvable prompts (0/6 rescued union unselected 1-6/6 "
            "teacher-solvable), diverting teacher demos onto already-solved prompts and "
            "dropping a matched share of 0/6 rescues."
        ),
        "stable_kept_ids_count": len(stable_kept_set),
        "arms": {
            "arm1_baseline_fixed": arm1_stats,
            "arm3_student_only": arm3_stats,
            "arm4_student_teacher": arm4_stats,
            "arm2_random_matched_by_seed": arm2_by_seed,
        },
        "files_sha256": files_sha,
        "manifest_sha256": manifest_sha256(files_sha),
    }
    (output_dir / "e4_routing_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def compute_equal_gpu_time_steps(
    *,
    n_base_steps: int,
    teacher_probe_seconds: float,
    seconds_per_step: float,
    safety_factor: float = 1.0,
) -> dict[str, Any]:
    """Convert saved teacher probe GPU time into extra training steps Delta_N for Arm 1 & Arm 3."""
    if isinstance(n_base_steps, bool) or n_base_steps < 1:
        raise ValueError(f"n_base_steps must be a positive integer, got {n_base_steps}")
    if not math.isfinite(teacher_probe_seconds) or teacher_probe_seconds < 0.0:
        raise ValueError(f"teacher_probe_seconds must be finite >= 0, got {teacher_probe_seconds}")
    if not math.isfinite(seconds_per_step) or seconds_per_step <= 0.0:
        raise ValueError(f"seconds_per_step must be finite > 0, got {seconds_per_step}")
    if not math.isfinite(safety_factor) or safety_factor < 1.0:
        raise ValueError(f"safety_factor must be finite >= 1.0, got {safety_factor}")

    delta_steps = int(math.ceil((teacher_probe_seconds * safety_factor) / seconds_per_step))
    return {
        "n_base_steps": int(n_base_steps),
        "teacher_probe_seconds": round(float(teacher_probe_seconds), 4),
        "seconds_per_step": round(float(seconds_per_step), 6),
        "safety_factor": float(safety_factor),
        "delta_steps": delta_steps,
        "n_equal_time_steps": int(n_base_steps + delta_steps),
        "compensated_train_seconds_est": round(delta_steps * seconds_per_step, 3),
    }


def estimate_pure_seconds_per_step(
    *,
    steps_short: int,
    elapsed_short: float,
    steps_long: int,
    elapsed_long: float,
) -> dict[str, Any]:
    """Estimate marginal GPU seconds per SFT step by subtracting fixed load/eval/save overhead."""
    if steps_long <= steps_short or steps_short < 1:
        raise ValueError("require 1 <= steps_short < steps_long")
    if elapsed_short <= 0.0 or elapsed_long <= 0.0:
        raise ValueError("elapsed timings must be positive")
    slope = (elapsed_long - elapsed_short) / float(steps_long - steps_short)
    avg_long = elapsed_long / float(steps_long)
    if slope <= 0.0:
        # Defensive fallback if OS jitter makes short run slower than long run.
        effective = avg_long
        used_fallback = True
    else:
        effective = slope
        used_fallback = False
    fixed_overhead = max(0.0, elapsed_long - effective * steps_long)
    return {
        "steps_short": int(steps_short),
        "elapsed_short_seconds": round(float(elapsed_short), 4),
        "steps_long": int(steps_long),
        "elapsed_long_seconds": round(float(elapsed_long), 4),
        "marginal_seconds_per_step": round(float(effective), 6),
        "average_seconds_per_step": round(float(avg_long), 6),
        "estimated_fixed_overhead_seconds": round(float(fixed_overhead), 4),
        "used_fallback_average": used_fallback,
    }


def run_teacher_probe(
    *,
    teacher_checkpoint: Path,
    rollout_path: Path,
    student_rollouts_path: Path,
    output_dir: Path,
    samples: int = 3,
    temperature: float = 0.6,
    top_k: int = 40,
    seq_len: int = 384,
    max_new_tokens: int = 192,
    rollout_batch_size: int = 128,
    student_repeats: int = 6,
    seed: int = 42,
    also_probe_solved: bool = True,
    device: str = "cuda:0",
    amp: str = "bf16",
) -> dict[str, Any]:
    """Run frozen 4B Teacher independent 0%-prefix probing on O's 0/6 subset (and optional 1-6/6 pool)."""
    import torch
    from src.models.hf_model import HFCausalLM, hf_checkpoint_manifest

    output_dir.mkdir(parents=True, exist_ok=True)
    questions = _read_jsonl_strict(rollout_path)
    student_rollouts = _read_jsonl_strict(student_rollouts_path)
    tiers = classify_student_mastery_tiers(questions, student_rollouts, repeats=student_repeats)
    q_by_id = {q["id"]: q for q in questions}

    tier0_questions = [q_by_id[qid] for qid in tiers["ids_by_tier"][TIER_UNSOLVED]]
    solved_ids = tiers["ids_by_tier"][TIER_BOUNDARY] + tiers["ids_by_tier"][TIER_STABLE]
    solved_questions = [q_by_id[qid] for qid in solved_ids]

    ckpt_sha = hf_checkpoint_manifest(teacher_checkpoint)["sha256"]
    t_load0 = time.monotonic()
    teacher = HFCausalLM.from_pretrained(
        teacher_checkpoint, device=device, amp=amp, frozen=True, use_kernels=False
    ).eval()
    load_seconds = time.monotonic() - t_load0

    args_ns = SimpleNamespace(
        seq_len=seq_len,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        amp=amp,
        verifier="gsm8k",
        rollout_batch_size=rollout_batch_size,
        rollout_left_pad=True,
        record_generated_tokens=True,
    )

    # Pass 1: Strictly isolated timing on 0/6 unsolved subset -> exact Arm 4 T_probe_T.
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.monotonic()
    raw_0of6 = sample(teacher, tier0_questions, samples, args_ns, seed, verifier="gsm8k")
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    t_probe_0of6 = time.monotonic() - t0
    peak_mib_0of6 = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
        if torch.cuda.is_available() and str(device).startswith("cuda")
        else None
    )

    enriched_0of6 = enrich_sample_records(tier0_questions, raw_0of6)
    p_0of6 = output_dir / "rollouts_teacher_0of6.jsonl"
    _write_jsonl(p_0of6, enriched_0of6)
    scores_0of6 = question_scores(tier0_questions, enriched_0of6, samples)
    hits_0of6 = dict(sorted(Counter(s["correct"] for s in scores_0of6).items()))
    rescued_0of6 = sum(1 for s in scores_0of6 if s["correct"] > 0)

    meta_0of6 = {
        "subset": "tier_0of6_unsolved",
        "teacher_checkpoint": str(teacher_checkpoint.resolve()),
        "teacher_sha256": ckpt_sha,
        "rollout_split": str(rollout_path.resolve()),
        "rollout_split_sha256": file_sha256(rollout_path),
        "student_rollouts_sha256": file_sha256(student_rollouts_path),
        "output_jsonl": str(p_0of6.resolve()),
        "output_sha256": file_sha256(p_0of6),
        "num_questions": len(tier0_questions),
        "samples": samples,
        "temperature": temperature,
        "top_k": top_k,
        "seq_len": seq_len,
        "max_new_tokens": max_new_tokens,
        "rollout_batch_size": rollout_batch_size,
        "seed": seed,
        "metrics": metrics(scores_0of6),
        "counts": count_results(enriched_0of6),
        "rescued_questions": rescued_0of6,
        "rescue_rate": round(rescued_0of6 / max(1, len(tier0_questions)), 6),
        "hits_distribution": {str(k): int(v) for k, v in hits_0of6.items()},
        "total_generated_tokens": int(sum(r["generated_tokens"] for r in enriched_0of6)),
        "mean_generated_tokens": round(
            sum(r["generated_tokens"] for r in enriched_0of6) / max(1, len(enriched_0of6)), 2
        ),
        "model_load_seconds": round(load_seconds, 3),
        "elapsed_seconds": round(t_probe_0of6, 3),
        "elapsed_including_load_seconds": round(t_probe_0of6 + load_seconds, 3),
        "peak_mib": peak_mib_0of6,
    }
    (output_dir / "rollouts_teacher_0of6.meta.json").write_text(
        json.dumps(meta_0of6, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    all_records = list(enriched_0of6)
    meta_solved: Optional[dict[str, Any]] = None
    if also_probe_solved and solved_questions:
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        t1 = time.monotonic()
        raw_solved = sample(
            teacher, solved_questions, samples, args_ns, seed + 1000, verifier="gsm8k"
        )
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        t_probe_solved = time.monotonic() - t1
        enriched_solved = enrich_sample_records(solved_questions, raw_solved)
        p_solved = output_dir / "rollouts_teacher_solved.jsonl"
        _write_jsonl(p_solved, enriched_solved)
        scores_solved = question_scores(solved_questions, enriched_solved, samples)
        meta_solved = {
            "subset": "tier_1to6_solved_for_arm2_ablation_pool",
            "teacher_sha256": ckpt_sha,
            "output_jsonl": str(p_solved.resolve()),
            "output_sha256": file_sha256(p_solved),
            "num_questions": len(solved_questions),
            "samples": samples,
            "temperature": temperature,
            "top_k": top_k,
            "seed": seed + 1000,
            "metrics": metrics(scores_solved),
            "counts": count_results(enriched_solved),
            "solved_questions": sum(1 for s in scores_solved if s["correct"] > 0),
            "total_generated_tokens": int(sum(r["generated_tokens"] for r in enriched_solved)),
            "elapsed_seconds": round(t_probe_solved, 3),
        }
        (output_dir / "rollouts_teacher_solved.meta.json").write_text(
            json.dumps(meta_solved, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        all_records.extend(enriched_solved)

    # Order merged teacher rollouts consistently by question order in rollout.jsonl.
    q_rank = {q["id"]: idx for idx, q in enumerate(questions)}
    all_records.sort(key=lambda r: (q_rank[r["id"]], int(r["sample"])))
    p_all = output_dir / "rollouts_teacher_all.jsonl"
    _write_jsonl(p_all, all_records)
    return {
        "meta_0of6": meta_0of6,
        "meta_solved": meta_solved,
        "rollouts_all_jsonl": str(p_all.resolve()),
        "rollouts_all_sha256": file_sha256(p_all),
    }


def sync_e4_contrasts_bootstrap(
    arm_rows_by_seed: Mapping[int, Mapping[str, Mapping[str, dict[str, Any]]]],
    contrasts_pairs: Sequence[tuple[str, str, str]],
    *,
    draws: int = DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Synchronized stratified paired bootstrap across E4 arms (`cand - base`) per seed & 3-seed pooled."""
    seeds = sorted(arm_rows_by_seed)
    ref_seed_arms = arm_rows_by_seed[seeds[0]]
    first_arm = next(iter(ref_seed_arms.values()))
    qids_sorted = sorted(first_arm)

    families: dict[str, list[str]] = {}
    for qid in qids_sorted:
        families.setdefault(first_arm[qid]["family"], []).append(qid)
    ordered_fams = sorted(families)

    rng = np.random.default_rng(seed)
    fam_indices = {
        fam: rng.integers(len(families[fam]), size=(draws, len(families[fam])))
        for fam in ordered_fams
    }

    has_nll = all(
        arm_rows_by_seed[s][arm][q]["nll_sum"] is not None
        for s in seeds
        for arm in arm_rows_by_seed[s]
        for q in qids_sorted
    )

    def _eval_table(table: Mapping[str, Mapping[str, dict[str, Any]]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for cname, base_key, cand_key in contrasts_pairs:
            if base_key not in table or cand_key not in table:
                continue

            def _subset(sub_fams: Sequence[str]) -> dict[str, Any]:
                n_total = sum(len(families[f]) for f in sub_fams)
                res: dict[str, Any] = {"n": n_total}
                for metric in ("pass1", "pass_k", "greedy", "no_eos", "tokens"):
                    deltas_all = []
                    boot_sum = np.zeros(draws, dtype=np.float64)
                    for fam in sub_fams:
                        qs = families[fam]
                        arr = np.array(
                            [table[cand_key][q][metric] - table[base_key][q][metric] for q in qs],
                            dtype=np.float64,
                        )
                        deltas_all.append(arr)
                        boot_sum += arr[fam_indices[fam]].sum(axis=1)
                    obs = float(np.concatenate(deltas_all).mean())
                    boot_vals = boot_sum / float(n_total)
                    res[metric] = {
                        "delta": obs,
                        "ci95": [
                            float(np.quantile(boot_vals, 0.025)),
                            float(np.quantile(boot_vals, 0.975)),
                        ],
                    }
                if has_nll:
                    num_all, den_all = [], []
                    boot_num = np.zeros(draws, dtype=np.float64)
                    boot_den = np.zeros(draws, dtype=np.float64)
                    for fam in sub_fams:
                        qs = families[fam]
                        dn = np.array(
                            [table[cand_key][q]["nll_sum"] - table[base_key][q]["nll_sum"] for q in qs],
                            dtype=np.float64,
                        )
                        wt = np.array(
                            [table[base_key][q]["gold_tokens"] for q in qs],
                            dtype=np.float64,
                        )
                        num_all.append(dn)
                        den_all.append(wt)
                        boot_num += dn[fam_indices[fam]].sum(axis=1)
                        boot_den += wt[fam_indices[fam]].sum(axis=1)
                    obs_nll = float(np.concatenate(num_all).sum() / np.concatenate(den_all).sum())
                    boot_nll = boot_num / boot_den
                    res["gold_nll"] = {
                        "delta": obs_nll,
                        "ci95": [
                            float(np.quantile(boot_nll, 0.025)),
                            float(np.quantile(boot_nll, 0.975)),
                        ],
                    }
                return res

            out[cname] = {
                "baseline": base_key,
                "candidate": cand_key,
                "all": _subset(ordered_fams),
                "by_family": {fam: _subset([fam]) for fam in ordered_fams},
            }
        return out

    per_seed = {str(s): _eval_table(arm_rows_by_seed[s]) for s in seeds}

    # Pooled across seeds: average per-question metrics across seeds, then run identical bootstrap.
    arm_keys = sorted(ref_seed_arms)
    pooled_table: dict[str, dict[str, dict[str, Any]]] = {arm: {} for arm in arm_keys}
    for arm in arm_keys:
        for qid in qids_sorted:
            entry: dict[str, Any] = {
                "family": ref_seed_arms[arm][qid]["family"],
                **{
                    m: float(sum(arm_rows_by_seed[s][arm][qid][m] for s in seeds) / len(seeds))
                    for m in ("pass1", "pass_k", "greedy", "no_eos", "tokens")
                },
            }
            if has_nll:
                entry["nll_sum"] = float(
                    sum(arm_rows_by_seed[s][arm][qid]["nll_sum"] for s in seeds) / len(seeds)
                )
                entry["gold_tokens"] = int(ref_seed_arms[arm][qid]["gold_tokens"])
            else:
                entry["nll_sum"] = None
                entry["gold_tokens"] = 0
            pooled_table[arm][qid] = entry

    pooled = _eval_table(pooled_table)

    seed_consistency: dict[str, Any] = {}
    for cname in pooled:
        vals = [per_seed[str(s)][cname]["all"]["pass1"]["delta"] for s in seeds]
        all_pos = all(v > 0.0 for v in vals)
        all_neg = all(v < 0.0 for v in vals)
        seed_consistency[cname] = {
            "per_seed_pass1": {str(s): v for s, v in zip(seeds, vals, strict=True)},
            "positive_seeds": sum(v > 0.0 for v in vals),
            "total_seeds": len(vals),
            "all_positive": all_pos,
            "all_negative": all_neg,
            "direction_consistent": bool(all_pos or all_neg),
        }

    return {
        "seeds": seeds,
        "draws": draws,
        "seed": seed,
        "per_seed": per_seed,
        "pooled_3seed": pooled,
        "seed_consistency": seed_consistency,
    }


def evaluate_e4_gates(
    contrasts: Mapping[str, Any],
    *,
    min_gain_vs_baseline: float = 0.010,
    min_gain_vs_random: float = 0.010,
    min_gain_vs_student_only: float = 0.005,
    max_pass_k_regression: float = 0.010,
) -> dict[str, Any]:
    """Evaluate formal P2-1 (E4) pre-registered statistical gates and select the winning arm."""
    pooled = contrasts["pooled_3seed"]
    consistency = contrasts["seed_consistency"]

    def _check_gate(
        cname: str,
        *,
        min_pass1: float,
        require_all_seeds_positive: bool,
        check_pass_k: bool,
    ) -> dict[str, Any]:
        c = pooled[cname]["all"]
        sc = consistency[cname]
        p1_delta = float(c["pass1"]["delta"])
        p1_lo = float(c["pass1"]["ci95"][0])
        pk_delta = float(c["pass_k"]["delta"])
        checks = {
            "pass1_meets_threshold": bool(p1_delta >= min_pass1),
            "pass1_ci_lower_gt_zero": bool(p1_lo > 0.0),
            "pass_k_non_degrading_strict": bool(pk_delta >= 0.0),
            "pass_k_within_tolerance": bool(pk_delta >= -max_pass_k_regression),
            "all_seeds_positive": bool(sc["all_positive"]),
        }
        passed = checks["pass1_meets_threshold"] and checks["pass1_ci_lower_gt_zero"]
        if check_pass_k:
            passed = passed and checks["pass_k_within_tolerance"]
        if require_all_seeds_positive:
            passed = passed and checks["all_seeds_positive"]
        return {
            "contrast": cname,
            "pass1_delta": p1_delta,
            "pass1_ci95": c["pass1"]["ci95"],
            "pass_k_delta": pk_delta,
            "pass_k_ci95": c["pass_k"]["ci95"],
            "positive_seeds": f"{sc['positive_seeds']}/{sc['total_seeds']}",
            "checks": checks,
            "passed": bool(passed),
        }

    g_arm4_vs_arm1 = _check_gate(
        "arm4_vs_arm1_eqtime",
        min_pass1=min_gain_vs_baseline,
        require_all_seeds_positive=True,
        check_pass_k=True,
    )
    g_arm4_vs_arm2 = _check_gate(
        "arm4_vs_arm2",
        min_pass1=min_gain_vs_random,
        require_all_seeds_positive=True,
        check_pass_k=True,
    )
    g_arm4_vs_arm3 = _check_gate(
        "arm4_vs_arm3_eqtime",
        min_pass1=min_gain_vs_student_only,
        require_all_seeds_positive=False,
        check_pass_k=False,
    )
    g_arm3_vs_arm1 = _check_gate(
        "arm3_eqtime_vs_arm1_eqtime",
        min_pass1=min_gain_vs_baseline,
        require_all_seeds_positive=True,
        check_pass_k=True,
    )

    arm4_primary_all_passed = (
        g_arm4_vs_arm1["passed"]
        and g_arm4_vs_arm2["passed"]
        and g_arm4_vs_arm3["passed"]
    )

    # Secondary equal-step checks (informational robustness audit).
    eqstep_audit = {}
    for cname in ("arm4_vs_arm1_eqstep", "arm4_vs_arm3_eqstep", "arm3_eqstep_vs_arm1_eqstep"):
        if cname in pooled:
            eqstep_audit[cname] = {
                "pass1_delta": pooled[cname]["all"]["pass1"]["delta"],
                "pass1_ci95": pooled[cname]["all"]["pass1"]["ci95"],
                "pass_k_delta": pooled[cname]["all"]["pass_k"]["delta"],
                "positive_seeds": (
                    f"{consistency[cname]['positive_seeds']}/{consistency[cname]['total_seeds']}"
                ),
            }

    if arm4_primary_all_passed:
        winner = "arm4_student_teacher"
        verdict = "PASS_ARM4_FULL_ROUTING"
        recommendation = (
            "Arm 4 (Student+Teacher-Routing) clears all pre-registered equal-GPU-time gates "
            "against Baseline-Fixed, Random-Matched, and Student-Only-Routing; lock Arm 4 "
            "as primary candidate for P2-2 confirm_v2 evaluation."
        )
    elif g_arm3_vs_arm1["passed"] and not g_arm4_vs_arm3["passed"]:
        winner = "arm3_student_only"
        verdict = "PASS_ARM3_STUDENT_ONLY"
        recommendation = (
            "Arm 3 (Student-Only-Routing) significantly beats Baseline-Fixed with zero teacher "
            "probe cost while Arm 4 does not add >= +0.5 pp (CI > 0) over Arm 3; prefer the "
            "cheaper Arm 3 for P2-2 confirm_v2 lock-in per research plan."
        )
    elif g_arm4_vs_arm1["passed"] and g_arm4_vs_arm2["passed"]:
        winner = "arm4_student_teacher_marginal_over_arm3"
        verdict = "PARTIAL_ARM4_BEATS_BASE_AND_RANDOM"
        recommendation = (
            "Arm 4 beats Baseline-Fixed and Random-Matched by >= +1.0 pp (CI > 0, 3/3 seeds) "
            "at equal GPU time, but net margin over Arm 3 is below the +0.5 pp CI>0 gate; "
            "review Arm 4 vs Arm 3 efficiency before P2-2 lock-in."
        )
    else:
        winner = "arm1_baseline_fixed"
        verdict = "NO_ROUTING_GATE_PASSED_KEEP_BASELINE"
        recommendation = (
            "Neither routing arm cleared all pre-registered equal-GPU-time gates; retain "
            "Baseline-Fixed (OPD -> RSI) and inspect equal-step vs equal-time diagnostics "
            "before deciding P2-2."
        )

    return {
        "thresholds": {
            "min_gain_vs_baseline": min_gain_vs_baseline,
            "min_gain_vs_random": min_gain_vs_random,
            "min_gain_vs_student_only": min_gain_vs_student_only,
            "max_pass_k_regression": max_pass_k_regression,
        },
        "gates": {
            "arm4_vs_arm1_eqtime": g_arm4_vs_arm1,
            "arm4_vs_arm2": g_arm4_vs_arm2,
            "arm4_vs_arm3_eqtime": g_arm4_vs_arm3,
            "arm3_eqtime_vs_arm1_eqtime": g_arm3_vs_arm1,
        },
        "arm4_all_primary_gates_passed": arm4_primary_all_passed,
        "equal_step_robustness_audit": eqstep_audit,
        "winner": winner,
        "verdict": verdict,
        "recommendation": recommendation,
    }


def analyze_e4_experiment(
    *,
    dev_v2_path: Path,
    results_dir: Path,
    student_probe_meta_path: Path,
    teacher_probe_meta_path: Path,
    opd_o_summary_path: Optional[Path] = None,
    seeds: Sequence[int] = (42, 43, 44),
    eval_samples: int = 6,
    draws: int = DRAWS,
) -> dict[str, Any]:
    """Aggregate all E4 arms across 3 seeds: metrics, GPU-time ledger, bootstrap CIs, E1, gates."""
    questions = _read_jsonl_strict(dev_v2_path)
    student_probe_meta = json.loads(student_probe_meta_path.read_text(encoding="utf-8"))
    teacher_probe_meta = json.loads(teacher_probe_meta_path.read_text(encoding="utf-8"))
    t_probe_s = float(student_probe_meta["elapsed_seconds"])
    t_probe_t = float(teacher_probe_meta["elapsed_seconds"])
    t_opd_o = (
        float(json.loads(opd_o_summary_path.read_text(encoding="utf-8"))["elapsed_seconds"])
        if opd_o_summary_path and opd_o_summary_path.is_file()
        else None
    )

    def _load_eval(tag: str) -> dict[str, Any]:
        return json.loads((results_dir / f"dev_v2_{tag}.json").read_text(encoding="utf-8"))

    def _load_samples(doc: Mapping[str, Any]) -> list[dict[str, Any]]:
        return _read_jsonl_strict(Path(doc["sampled"]["samples_file"]))

    def _load_train_summary(tag: str) -> dict[str, Any]:
        return json.loads(
            (results_dir / "train_logs" / tag / "summary.json").read_text(encoding="utf-8")
        )

    doc_o = _load_eval("O")
    o_rows = _extract_paired_rows(doc_o)
    samples_o = _load_samples(doc_o)

    docs_by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    train_by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    arm_rows_by_seed: dict[int, dict[str, dict[str, dict[str, Any]]]] = {}

    for s in seeds:
        docs_by_seed[s] = {}
        train_by_seed[s] = {}
        arm_rows_by_seed[s] = {"O": o_rows}
        for arm in ARM_KEYS_MAIN:
            tag = f"{arm}_seed{s}"
            d = _load_eval(tag)
            docs_by_seed[s][arm] = d
            train_by_seed[s][arm] = _load_train_summary(tag)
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

    # Build full GPU-time & token ledger.
    uses_teacher_probe = {
        "arm1_eqtime": False,
        "arm1_eqstep": False,
        "arm2": True,
        "arm3_eqtime": False,
        "arm3_eqstep": False,
        "arm4": True,
    }
    o_pass1 = float(doc_o["sampled"]["metrics"]["pass@1"])
    arms_summary: dict[str, Any] = {"O": _brief(doc_o)}
    cost_ledger: dict[str, Any] = {
        "shared_upstream_opd_O_seconds": round(t_opd_o, 3) if t_opd_o is not None else None,
        "student_probe_seconds_T_probe_S": round(t_probe_s, 3),
        "teacher_probe_0of6_seconds_T_probe_T": round(t_probe_t, 3),
        "student_probe_generated_tokens": int(student_probe_meta.get("total_generated_tokens", 0)),
        "teacher_probe_0of6_generated_tokens": int(
            teacher_probe_meta.get("total_generated_tokens", 0)
        ),
        "by_arm": {},
    }

    for arm in ARM_KEYS_MAIN:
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

        per_seed_cost: dict[str, Any] = {}
        totals_s: list[float] = []
        trains_s: list[float] = []
        sup_toks: list[int] = []
        slots: list[int] = []
        steps_list: list[int] = []
        tp = t_probe_t if uses_teacher_probe[arm] else 0.0
        for s in seeds:
            ts = train_by_seed[s][arm]
            t_tr = float(ts["elapsed_seconds"])
            t_tot = t_probe_s + tp + t_tr
            totals_s.append(t_tot)
            trains_s.append(t_tr)
            sup_toks.append(int(ts["supervised_tokens"]))
            slots.append(int(ts["train_token_slots"]))
            steps_list.append(int(ts["steps"]))
            per_seed_cost[str(s)] = {
                "steps": int(ts["steps"]),
                "T_probe_S_seconds": round(t_probe_s, 3),
                "T_probe_T_seconds": round(tp, 3),
                "T_train_seconds": round(t_tr, 3),
                "T_total_seconds": round(t_tot, 3),
                "T_total_gpu_hours": round(t_tot / 3600.0, 5),
                "train_token_slots": int(ts["train_token_slots"]),
                "supervised_tokens": int(ts["supervised_tokens"]),
                "peak_memory_mb": ts.get("peak_memory_mb"),
            }

        mean_p1 = float(np.mean(p1s))
        mean_tot_s = float(np.mean(totals_s))
        mean_tot_hr = mean_tot_s / 3600.0
        delta_vs_o_pp = (mean_p1 - o_pass1) * 100.0

        arms_summary[arm] = {
            "per_seed": {str(s): _brief(docs_by_seed[s][arm]) for s in seeds},
            "mean_pass1": mean_p1,
            "std_pass1": float(np.std(p1s, ddof=1)) if len(p1s) > 1 else 0.0,
            f"mean_pass{eval_samples}": float(np.mean(pks)),
            "mean_greedy": float(np.mean(gs)),
            "mean_gold_nll": float(np.mean(nlls)) if nlls else None,
            "mean_no_eos": float(np.mean(no_eos)),
            "mean_generated_tokens": float(np.mean(mean_lens)),
            "mean_delta_vs_O_pass1_pp": round(delta_vs_o_pp, 4),
            "pp_gain_vs_O_per_post_opd_gpu_hour": round(
                delta_vs_o_pp / max(1e-9, mean_tot_hr), 3
            ),
        }
        cost_ledger["by_arm"][arm] = {
            "uses_teacher_probe": uses_teacher_probe[arm],
            "steps": steps_list[0] if len(set(steps_list)) == 1 else steps_list,
            "mean_T_train_seconds": round(float(np.mean(trains_s)), 3),
            "mean_T_total_seconds": round(mean_tot_s, 3),
            "mean_T_total_gpu_hours": round(mean_tot_hr, 5),
            "mean_train_token_slots": int(round(float(np.mean(slots)))),
            "mean_supervised_tokens": int(round(float(np.mean(sup_toks)))),
            "per_seed": per_seed_cost,
        }

    # Verify equal-total-GPU-time fairness condition: T_total(Arm 1/3 eqtime) >= T_total(Arm 4).
    fairness_audit: dict[str, Any] = {"per_seed": {}}
    arm1_ge_arm4_all = True
    arm3_ge_arm4_all = True
    for s in seeds:
        sk = str(s)
        t4 = cost_ledger["by_arm"]["arm4"]["per_seed"][sk]["T_total_seconds"]
        t1 = cost_ledger["by_arm"]["arm1_eqtime"]["per_seed"][sk]["T_total_seconds"]
        t3 = cost_ledger["by_arm"]["arm3_eqtime"]["per_seed"][sk]["T_total_seconds"]
        t2 = cost_ledger["by_arm"]["arm2"]["per_seed"][sk]["T_total_seconds"]
        ok1 = t1 >= t4
        ok3 = t3 >= t4
        arm1_ge_arm4_all = arm1_ge_arm4_all and ok1
        arm3_ge_arm4_all = arm3_ge_arm4_all and ok3
        fairness_audit["per_seed"][sk] = {
            "T_total_arm4": t4,
            "T_total_arm1_eqtime": t1,
            "T_total_arm3_eqtime": t3,
            "T_total_arm2": t2,
            "arm1_eqtime_ge_arm4": ok1,
            "arm3_eqtime_ge_arm4": ok3,
            "arm1_minus_arm4_seconds": round(t1 - t4, 3),
            "arm3_minus_arm4_seconds": round(t3 - t4, 3),
        }
    mean_t4 = cost_ledger["by_arm"]["arm4"]["mean_T_total_seconds"]
    mean_t1 = cost_ledger["by_arm"]["arm1_eqtime"]["mean_T_total_seconds"]
    mean_t3 = cost_ledger["by_arm"]["arm3_eqtime"]["mean_T_total_seconds"]
    fairness_audit["mean_arm1_eqtime_ge_arm4"] = bool(mean_t1 >= mean_t4)
    fairness_audit["mean_arm3_eqtime_ge_arm4"] = bool(mean_t3 >= mean_t4)
    fairness_audit["all_seeds_arm1_eqtime_ge_arm4"] = arm1_ge_arm4_all
    fairness_audit["all_seeds_arm3_eqtime_ge_arm4"] = arm3_ge_arm4_all
    cost_ledger["equal_gpu_time_fairness_audit"] = fairness_audit

    contrasts_pairs = [
        # Primary equal-GPU-time comparisons
        ("arm4_vs_arm1_eqtime", "arm1_eqtime", "arm4"),
        ("arm4_vs_arm2", "arm2", "arm4"),
        ("arm4_vs_arm3_eqtime", "arm3_eqtime", "arm4"),
        ("arm3_eqtime_vs_arm1_eqtime", "arm1_eqtime", "arm3_eqtime"),
        ("arm2_vs_arm1_eqtime", "arm1_eqtime", "arm2"),
        # Equal-step pure-algorithm comparisons
        ("arm4_vs_arm1_eqstep", "arm1_eqstep", "arm4"),
        ("arm4_vs_arm3_eqstep", "arm3_eqstep", "arm4"),
        ("arm3_eqstep_vs_arm1_eqstep", "arm1_eqstep", "arm3_eqstep"),
        ("arm2_vs_arm1_eqstep", "arm1_eqstep", "arm2"),
        # Extra-step budget sensitivity on Arm 1 & Arm 3
        ("arm1_eqtime_vs_arm1_eqstep", "arm1_eqstep", "arm1_eqtime"),
        ("arm3_eqtime_vs_arm3_eqstep", "arm3_eqstep", "arm3_eqtime"),
        # Gains over shared OPD base O
        ("arm1_eqtime_vs_O", "O", "arm1_eqtime"),
        ("arm1_eqstep_vs_O", "O", "arm1_eqstep"),
        ("arm2_vs_O", "O", "arm2"),
        ("arm3_eqtime_vs_O", "O", "arm3_eqtime"),
        ("arm3_eqstep_vs_O", "O", "arm3_eqstep"),
        ("arm4_vs_O", "O", "arm4"),
    ]
    contrasts = sync_e4_contrasts_bootstrap(
        arm_rows_by_seed, contrasts_pairs, draws=draws, seed=BOOTSTRAP_SEED
    )
    gates = evaluate_e4_gates(contrasts)

    # E1 per-question coverage / stability / truncation decompositions.
    e1_by_seed: dict[str, Any] = {}
    e1_pairs_vs_o = list(ARM_KEYS_MAIN)
    e1_cross_pairs = [
        ("arm1_eqtime_to_arm4", "arm1_eqtime", "arm4"),
        ("arm1_eqstep_to_arm4", "arm1_eqstep", "arm4"),
        ("arm2_to_arm4", "arm2", "arm4"),
        ("arm3_eqtime_to_arm4", "arm3_eqtime", "arm4"),
        ("arm3_eqstep_to_arm4", "arm3_eqstep", "arm4"),
        ("arm1_eqtime_to_arm3_eqtime", "arm1_eqtime", "arm3_eqtime"),
    ]
    for s in seeds:
        samples_s = {arm: _load_samples(docs_by_seed[s][arm]) for arm in ARM_KEYS_MAIN}
        sec: dict[str, Any] = {}
        for arm in e1_pairs_vs_o:
            sec[f"O_to_{arm}"] = e1_decomposition(
                questions, samples_o, samples_s[arm], repeats=eval_samples
            )
        for label, a_key, b_key in e1_cross_pairs:
            sec[label] = e1_decomposition(
                questions, samples_s[a_key], samples_s[b_key], repeats=eval_samples
            )
        e1_by_seed[str(s)] = sec

    # Mean E1 summary across seeds for every transition key.
    e1_mean_summary: dict[str, Any] = {}
    all_e1_keys = list(e1_by_seed[str(seeds[0])].keys())
    for k in all_e1_keys:
        decs = [e1_by_seed[str(s)][k] for s in seeds]
        e1_mean_summary[k] = {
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
        "cost_ledger": cost_ledger,
        "contrasts": contrasts,
        "p2_1_gates": gates,
        "e1_decompositions_mean": e1_mean_summary,
        "e1_decompositions_per_seed": e1_by_seed,
    }
    (results_dir / "e4_analysis_summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tp = sub.add_parser("teacher-probe")
    p_tp.add_argument("--teacher-checkpoint", type=Path, required=True)
    p_tp.add_argument("--rollout-jsonl", type=Path, required=True)
    p_tp.add_argument("--student-rollouts", type=Path, required=True)
    p_tp.add_argument("--output-dir", type=Path, required=True)
    p_tp.add_argument("--samples", type=int, default=3)
    p_tp.add_argument("--temperature", type=float, default=0.6)
    p_tp.add_argument("--top-k", type=int, default=40)
    p_tp.add_argument("--seq-len", type=int, default=384)
    p_tp.add_argument("--max-new-tokens", type=int, default=192)
    p_tp.add_argument("--rollout-batch-size", type=int, default=128)
    p_tp.add_argument("--student-repeats", type=int, default=6)
    p_tp.add_argument("--seed", type=int, default=42)
    p_tp.add_argument("--skip-solved-pool", action="store_true", default=False)
    p_tp.add_argument("--device", type=str, default="cuda:0")
    p_tp.add_argument("--amp", choices=("none", "bf16", "fp16"), default="bf16")

    p_bd = sub.add_parser("build-datasets")
    p_bd.add_argument("--rollout-jsonl", type=Path, required=True)
    p_bd.add_argument("--replay-jsonl", type=Path, required=True)
    p_bd.add_argument("--monitor-jsonl", type=Path, required=True)
    p_bd.add_argument("--student-rollouts", type=Path, required=True)
    p_bd.add_argument("--teacher-rollouts", type=Path, required=True)
    p_bd.add_argument("--tokenizer", type=str, required=True)
    p_bd.add_argument("--output-dir", type=Path, required=True)
    p_bd.add_argument("--seq-len", type=int, default=384)
    p_bd.add_argument("--student-repeats", type=int, default=6)
    p_bd.add_argument("--replay-fraction", type=float, default=0.4)
    p_bd.add_argument("--stable-keep-rate", type=float, default=0.10)
    p_bd.add_argument("--routing-seed", type=int, default=42)
    p_bd.add_argument("--random-matched-seeds", type=int, nargs="+", default=[42, 43, 44])
    p_bd.add_argument("--student-meta", type=Path, default=None)
    p_bd.add_argument("--teacher-meta", type=Path, default=None)

    p_cb = sub.add_parser("compute-budget")
    p_cb.add_argument("--n-base-steps", type=int, required=True)
    p_cb.add_argument("--teacher-probe-meta", type=Path, required=True)
    p_cb.add_argument("--short-train-summary", type=Path, required=True)
    p_cb.add_argument("--base-train-summary", type=Path, required=True)
    p_cb.add_argument("--safety-factor", type=float, default=1.05)
    p_cb.add_argument("--output-json", type=Path, required=True)

    p_an = sub.add_parser("analyze")
    p_an.add_argument("--dev-v2", type=Path, required=True)
    p_an.add_argument("--results-dir", type=Path, required=True)
    p_an.add_argument("--student-probe-meta", type=Path, required=True)
    p_an.add_argument("--teacher-probe-meta", type=Path, required=True)
    p_an.add_argument("--opd-o-summary", type=Path, default=None)
    p_an.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p_an.add_argument("--eval-samples", type=int, default=6)
    p_an.add_argument("--draws", type=int, default=DRAWS)

    args = parser.parse_args(argv)
    if args.cmd == "teacher-probe":
        res = run_teacher_probe(
            teacher_checkpoint=args.teacher_checkpoint,
            rollout_path=args.rollout_jsonl,
            student_rollouts_path=args.student_rollouts,
            output_dir=args.output_dir,
            samples=args.samples,
            temperature=args.temperature,
            top_k=args.top_k,
            seq_len=args.seq_len,
            max_new_tokens=args.max_new_tokens,
            rollout_batch_size=args.rollout_batch_size,
            student_repeats=args.student_repeats,
            seed=args.seed,
            also_probe_solved=not args.skip_solved_pool,
            device=args.device,
            amp=args.amp,
        )
        print(json.dumps({
            "tier0_rescued": res["meta_0of6"]["rescued_questions"],
            "tier0_total": res["meta_0of6"]["num_questions"],
            "tier0_rescue_rate": res["meta_0of6"]["rescue_rate"],
            "T_probe_T_seconds": res["meta_0of6"]["elapsed_seconds"],
            "solved_pool_probed": res["meta_solved"]["num_questions"] if res["meta_solved"] else 0,
        }, indent=2))
        return 0

    if args.cmd == "build-datasets":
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
        manifest = build_e4_routed_datasets(
            rollout_questions=_read_jsonl_strict(args.rollout_jsonl),
            replay_questions=_read_jsonl_strict(args.replay_jsonl),
            monitor_questions=_read_jsonl_strict(args.monitor_jsonl),
            student_rollouts=_read_jsonl_strict(args.student_rollouts),
            teacher_rollouts=_read_jsonl_strict(args.teacher_rollouts),
            output_dir=args.output_dir,
            token_counter=token_counter,
            prompt_token_counter=count_prompt,
            seq_len=args.seq_len,
            student_repeats=args.student_repeats,
            replay_fraction=args.replay_fraction,
            stable_keep_rate=args.stable_keep_rate,
            routing_seed=args.routing_seed,
            random_matched_seeds=args.random_matched_seeds,
            student_generator_sha256=s_sha,
            teacher_generator_sha256=t_sha,
        )
        print(json.dumps({
            "student_tiers": manifest["student_tiers"]["tier_counts"],
            "teacher_rescue": {
                "rescued": manifest["teacher_probe"]["tier0_teacher_rescued"],
                "skipped_both_zero": manifest["teacher_probe"]["tier0_both_unsolved_skipped"],
                "rescue_rate": manifest["teacher_probe"]["tier0_rescue_rate"],
            },
            "arms_fresh_examples": {
                "arm1": manifest["arms"]["arm1_baseline_fixed"]["fresh_examples"],
                "arm3": manifest["arms"]["arm3_student_only"]["fresh_examples"],
                "arm4": manifest["arms"]["arm4_student_teacher"]["fresh_examples"],
                "arm2_seed42": manifest["arms"]["arm2_random_matched_by_seed"][
                    str(args.random_matched_seeds[0])
                ]["fresh_examples"],
            },
        }, indent=2))
        return 0

    if args.cmd == "compute-budget":
        tp_meta = json.loads(args.teacher_probe_meta.read_text(encoding="utf-8"))
        s_short = json.loads(args.short_train_summary.read_text(encoding="utf-8"))
        s_base = json.loads(args.base_train_summary.read_text(encoding="utf-8"))
        step_est = estimate_pure_seconds_per_step(
            steps_short=int(s_short["steps"]),
            elapsed_short=float(s_short["elapsed_seconds"]),
            steps_long=int(s_base["steps"]),
            elapsed_long=float(s_base["elapsed_seconds"]),
        )
        budget = compute_equal_gpu_time_steps(
            n_base_steps=args.n_base_steps,
            teacher_probe_seconds=float(tp_meta["elapsed_seconds"]),
            seconds_per_step=float(step_est["marginal_seconds_per_step"]),
            safety_factor=args.safety_factor,
        )
        payload = {"step_timing_estimate": step_est, "equal_gpu_time_plan": budget}
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(json.dumps(payload, indent=2))
        return 0

    out = analyze_e4_experiment(
        dev_v2_path=args.dev_v2,
        results_dir=args.results_dir,
        student_probe_meta_path=args.student_probe_meta,
        teacher_probe_meta_path=args.teacher_probe_meta,
        opd_o_summary_path=args.opd_o_summary,
        seeds=args.seeds,
        eval_samples=args.eval_samples,
        draws=args.draws,
    )
    print(json.dumps({
        "verdict": out["p2_1_gates"]["verdict"],
        "winner": out["p2_1_gates"]["winner"],
        "primary_contrasts_pass1": {
            k: {
                "delta_pp": round(out["contrasts"]["pooled_3seed"][k]["all"]["pass1"]["delta"] * 100.0, 2),
                "ci95_pp": [
                    round(x * 100.0, 2)
                    for x in out["contrasts"]["pooled_3seed"][k]["all"]["pass1"]["ci95"]
                ],
                "positive_seeds": out["contrasts"]["seed_consistency"][k]["positive_seeds"],
            }
            for k in (
                "arm4_vs_arm1_eqtime",
                "arm4_vs_arm2",
                "arm4_vs_arm3_eqtime",
                "arm4_vs_arm1_eqstep",
                "arm3_eqtime_vs_arm1_eqtime",
            )
            if k in out["contrasts"]["pooled_3seed"]
        },
        "equal_gpu_time_fairness": {
            "mean_arm1_ge_arm4": out["cost_ledger"]["equal_gpu_time_fairness_audit"]["mean_arm1_eqtime_ge_arm4"],
            "mean_arm3_ge_arm4": out["cost_ledger"]["equal_gpu_time_fairness_audit"]["mean_arm3_eqtime_ge_arm4"],
        },
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
