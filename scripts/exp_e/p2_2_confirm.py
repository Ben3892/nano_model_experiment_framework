"""P2-2 Final Lock-In Protocol and Single-Shot `confirm_v2 (300)` Holdout Evaluator.

Enforces strict pre-registration discipline for the one-time `confirm_v2.jsonl` holdout:

  1. `write-lock` (MUST run BEFORE reading `confirm_v2.jsonl` questions):
     - Verifies `confirm_v2.jsonl` permission mode (`0444`) and exact SHA-256 digest
       without parsing or evaluating on the holdout.
     - Hashes every locked model checkpoint (single-seed anchors + 3-seed arms) via
       `hf_checkpoint_manifest` (or `file_sha256` for `.pt` checkpoints).
     - Freezes the `dev_v2` gate verdict, pre-registered primary hypothesis, and exact
       decode protocol into read-only (`0444`) `final_lock.json` + `final_lock.sha256`.

  2. `run-confirm` (Single-Shot Locked Inference):
     - Refuses to run unless `final_lock.json` matches `final_lock.sha256`.
     - Refuses to run if `p2_2_confirm_summary.json` already exists (single-shot guard).
     - Re-verifies every locked checkpoint's SHA-256 and `confirm_v2.jsonl` `0444` seal
       both before and after inference.
     - Evaluates every locked checkpoint once under the locked decode protocol (`T=0.6,
       k=6` sampled + `T=0.0` greedy + per-question gold NLL) and persists full
       `*.samples.jsonl` + JSON records.

  3. `analyze-confirm` (Pure-CPU Deterministic Final Leaderboard & Attribution):
     - Builds the full-spectrum `confirm_v2 (300)` leaderboard (`0.8B Seed SFT` ->
       `Cross-Scale OPD` -> `Fixed OPD->RSI` -> `Student-Only Routing` -> `Teacher
       Rescue` -> `E4-v2 Two-Stage Synthesis` -> `4B Teacher` ceiling).
     - Runs 10,000-draw synchronized `family`-stratified paired Bootstrap (95% CI)
       across all key arm contrasts and full E1 coverage/stability/truncation
       decompositions (asserting 100% conservation identities).
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import stat
import time
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from scripts.exp_e.e4_routing import sync_e4_contrasts_bootstrap
from scripts.exp_e.eval_suite import (
    BOOTSTRAP_SEED,
    DRAWS,
    _extract_paired_rows,
    e1_decomposition,
    evaluate_model_on_split,
)
from src.contracts import file_sha256, manifest_sha256
from src.datasets.gsm8k import _read_jsonl_strict
from src.models.hf_model import HFCausalLM, hf_checkpoint_manifest, is_hf_checkpoint_dir

DEFAULT_CONFIRM_V2_SHA256 = "5762c55755586dd10dcf6332155b1cab508e69c2e61e38412a71094231b5ce42"


def verify_confirm_seal(confirm_path: Path, expected_sha256: str) -> dict[str, Any]:
    """Verify `confirm_v2.jsonl` is read-only (`0444`) and matches expected SHA-256."""
    if not confirm_path.is_file():
        raise FileNotFoundError(f"locked confirm split missing: {confirm_path}")
    mode = stat.S_IMODE(confirm_path.stat().st_mode)
    if mode != 0o444:
        raise PermissionError(
            f"{confirm_path.name} mode is {oct(mode)}, expected strict read-only 0o444"
        )
    actual_sha = file_sha256(confirm_path)
    if actual_sha != expected_sha256:
        raise ValueError(
            f"{confirm_path.name} SHA-256 mismatch: expected {expected_sha256}, got {actual_sha}"
        )
    return {
        "path": str(confirm_path.resolve()),
        "mode_octal": oct(mode),
        "size_bytes": int(confirm_path.stat().st_size),
        "sha256": actual_sha,
        "verified": True,
    }


def checkpoint_digest(checkpoint_path: Path) -> str:
    """Return canonical SHA-256 digest for either an HF directory or single `.pt` file."""
    if is_hf_checkpoint_dir(checkpoint_path):
        return str(hf_checkpoint_manifest(checkpoint_path)["sha256"])
    if checkpoint_path.is_file():
        return file_sha256(checkpoint_path)
    raise FileNotFoundError(f"checkpoint not found or incomplete: {checkpoint_path}")


def create_final_lock(
    *,
    confirm_v2_path: Path,
    expected_confirm_sha256: str,
    entries: Sequence[Mapping[str, Any]],
    output_dir: Path,
    decode_protocol: Mapping[str, Any],
    primary_hypothesis: Mapping[str, Any],
    dev_v2_summary_path: Optional[Path] = None,
    e4_v1_summary_path: Optional[Path] = None,
    make_readonly: bool = True,
) -> dict[str, Any]:
    """Hash all locked checkpoints and write immutable `final_lock.json` before confirm_v2 eval."""
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = output_dir / "final_lock.json"
    sha_path = output_dir / "final_lock.sha256"
    if lock_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing immutable lock file: {lock_path}"
        )

    seal = verify_confirm_seal(confirm_v2_path, expected_confirm_sha256)
    if not entries:
        raise ValueError("final lock requires at least one model entry")

    locked_entries: list[dict[str, Any]] = []
    seen_tags: set[str] = set()
    hash_map: dict[str, str] = {
        "__confirm_v2_sha256__": seal["sha256"],
        "__decode_protocol__": json.dumps(dict(decode_protocol), sort_keys=True),
    }

    for item in entries:
        arm = str(item["arm"]).strip()
        seed = item.get("seed")
        if seed is not None:
            seed = int(seed)
            tag = f"{arm}_seed{seed}"
        else:
            tag = arm
        if not arm or tag in seen_tags:
            raise ValueError(f"invalid or duplicate lock entry tag: {tag!r}")
        seen_tags.add(tag)

        ckpt_path = Path(item["checkpoint"]).resolve()
        ckpt_sha = checkpoint_digest(ckpt_path)
        locked_entries.append({
            "tag": tag,
            "arm": arm,
            "seed": seed,
            "role": str(item.get("role", "candidate")),
            "description": str(item.get("description", "")),
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": ckpt_sha,
        })
        hash_map[tag] = ckpt_sha

    dev_ref: dict[str, Any] = {}
    if dev_v2_summary_path is not None and dev_v2_summary_path.is_file():
        dev_doc = json.loads(dev_v2_summary_path.read_text(encoding="utf-8"))
        dev_ref["e4_v2_summary_path"] = str(dev_v2_summary_path.resolve())
        dev_ref["e4_v2_summary_sha256"] = file_sha256(dev_v2_summary_path)
        dev_ref["dev_v2_verdict"] = dev_doc.get("win_win_gates", {}).get("verdict")
        dev_ref["dev_v2_primary_candidate"] = dev_doc.get("win_win_gates", {}).get(
            "primary_candidate"
        )
    if e4_v1_summary_path is not None and e4_v1_summary_path.is_file():
        dev_ref["e4_v1_summary_path"] = str(e4_v1_summary_path.resolve())
        dev_ref["e4_v1_summary_sha256"] = file_sha256(e4_v1_summary_path)

    lock_doc = {
        "protocol_version": "p2_2_confirm_v2_single_shot_v1",
        "locked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "confirm_v2_seal_pre_lock": seal,
        "decode_protocol": dict(decode_protocol),
        "primary_hypothesis": dict(primary_hypothesis),
        "dev_v2_provenance": dev_ref,
        "num_locked_checkpoints": len(locked_entries),
        "entries": locked_entries,
        "lock_manifest_sha256": manifest_sha256(hash_map),
    }

    lock_path.write_text(
        json.dumps(lock_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    lock_file_sha = file_sha256(lock_path)
    sha_path.write_text(f"{lock_file_sha}  final_lock.json\n", encoding="utf-8")
    if make_readonly:
        os.chmod(lock_path, 0o444)
        os.chmod(sha_path, 0o444)

    return {
        "lock_path": str(lock_path.resolve()),
        "lock_file_sha256": lock_file_sha,
        "lock_manifest_sha256": lock_doc["lock_manifest_sha256"],
        "num_locked_checkpoints": len(locked_entries),
        "locked_at_utc": lock_doc["locked_at_utc"],
    }


def verify_final_lock(lock_path: Path, sha_path: Optional[Path] = None) -> dict[str, Any]:
    """Load `final_lock.json` and verify its SHA-256 digest and locked manifest integrity."""
    if not lock_path.is_file():
        raise FileNotFoundError(f"final_lock.json not found: {lock_path}")
    actual_file_sha = file_sha256(lock_path)
    expected_sha_file = sha_path or (lock_path.parent / "final_lock.sha256")
    if not expected_sha_file.is_file():
        raise FileNotFoundError(f"final_lock.sha256 missing: {expected_sha_file}")
    recorded_sha = expected_sha_file.read_text(encoding="utf-8").strip().split()[0]
    if actual_file_sha != recorded_sha:
        raise ValueError(
            f"final_lock.json tampered! expected {recorded_sha}, got {actual_file_sha}"
        )

    doc = json.loads(lock_path.read_text(encoding="utf-8"))
    hash_map = {
        "__confirm_v2_sha256__": doc["confirm_v2_seal_pre_lock"]["sha256"],
        "__decode_protocol__": json.dumps(doc["decode_protocol"], sort_keys=True),
    }
    for entry in doc["entries"]:
        hash_map[entry["tag"]] = entry["checkpoint_sha256"]
    recomputed = manifest_sha256(hash_map)
    if recomputed != doc["lock_manifest_sha256"]:
        raise ValueError(
            f"lock_manifest_sha256 mismatch: expected {doc['lock_manifest_sha256']}, got {recomputed}"
        )
    doc["_lock_file_sha256"] = actual_file_sha
    return doc


def analyze_confirm_results(
    *,
    lock_path: Path,
    results_dir: Path,
    draws: int = DRAWS,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Build full-spectrum `confirm_v2 (300)` leaderboard, paired 95% CIs, and E1 decompositions."""
    lock_doc = verify_final_lock(lock_path)
    confirm_path = Path(lock_doc["confirm_v2_seal_pre_lock"]["path"])
    expected_confirm_sha = lock_doc["confirm_v2_seal_pre_lock"]["sha256"]
    seal_post = verify_confirm_seal(confirm_path, expected_confirm_sha)

    questions = _read_jsonl_strict(confirm_path)
    eval_samples = int(lock_doc["decode_protocol"].get("eval_samples", 6))

    # Group locked entries by arm.
    entries_by_arm: dict[str, list[dict[str, Any]]] = {}
    arm_order: list[str] = []
    for e in lock_doc["entries"]:
        arm = e["arm"]
        if arm not in entries_by_arm:
            entries_by_arm[arm] = []
            arm_order.append(arm)
        entries_by_arm[arm].append(e)

    docs_by_tag: dict[str, dict[str, Any]] = {}
    for e in lock_doc["entries"]:
        tag = e["tag"]
        eval_file = results_dir / f"confirm_v2_{tag}.json"
        if not eval_file.is_file():
            raise FileNotFoundError(f"missing confirm_v2 evaluation file: {eval_file}")
        doc = json.loads(eval_file.read_text(encoding="utf-8"))
        if doc.get("split_sha256") != expected_confirm_sha:
            raise ValueError(f"split_sha256 mismatch in {eval_file}")
        if doc.get("checkpoint_sha256") != e["checkpoint_sha256"]:
            raise ValueError(
                f"checkpoint_sha256 mismatch for {tag}: "
                f"locked {e['checkpoint_sha256']}, evaluated {doc.get('checkpoint_sha256')}"
            )
        docs_by_tag[tag] = doc

    # Identify multi-seed set (e.g. [42, 43, 44]) and replicate single-seed anchors across seeds
    # for unified synchronized paired bootstrap.
    multi_seeds_set: set[int] = set()
    for items in entries_by_arm.values():
        for e in items:
            if e["seed"] is not None:
                multi_seeds_set.add(int(e["seed"]))
    seeds = sorted(multi_seeds_set) if multi_seeds_set else [42]

    arm_rows_by_seed: dict[int, dict[str, dict[str, dict[str, Any]]]] = {s: {} for s in seeds}
    leaderboard: dict[str, Any] = {}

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

    for arm in arm_order:
        items = entries_by_arm[arm]
        if len(items) == 1 and items[0]["seed"] is None:
            d = docs_by_tag[items[0]["tag"]]
            rows_paired = _extract_paired_rows(d)
            for s in seeds:
                arm_rows_by_seed[s][arm] = rows_paired
            fams = sorted(d["sampled"]["by_family"])
            leaderboard[arm] = {
                "is_multiseed": False,
                "role": items[0]["role"],
                "description": items[0]["description"],
                "checkpoint_sha256": items[0]["checkpoint_sha256"],
                "mean_pass1": d["sampled"]["metrics"]["pass@1"],
                "std_pass1": 0.0,
                f"mean_pass{eval_samples}": d["sampled"]["metrics"].get(f"pass@{eval_samples}"),
                "std_pass_k": 0.0,
                "mean_greedy": d["greedy"]["metrics"]["pass@1"],
                "mean_gold_nll": d.get("gold_nll"),
                "mean_no_eos": float(d["sampled"]["counts"].get("no_eos", 0)),
                "mean_generated_tokens": d["sampled"]["mean_generated_tokens"],
                "by_family_mean": {
                    fam: {
                        "mean_pass1": d["sampled"]["by_family"][fam]["pass@1"],
                        f"mean_pass{eval_samples}": d["sampled"]["by_family"][fam].get(
                            f"pass@{eval_samples}", 0.0
                        ),
                    }
                    for fam in fams
                },
                "single_run": _brief(d),
            }
        else:
            seed_to_doc = {int(e["seed"]): docs_by_tag[e["tag"]] for e in items}
            for s in seeds:
                if s not in seed_to_doc:
                    raise ValueError(f"arm {arm} missing seed {s}")
                arm_rows_by_seed[s][arm] = _extract_paired_rows(seed_to_doc[s])
            p1s = [seed_to_doc[s]["sampled"]["metrics"]["pass@1"] for s in seeds]
            pks = [
                seed_to_doc[s]["sampled"]["metrics"].get(f"pass@{eval_samples}", 0.0)
                for s in seeds
            ]
            gs = [seed_to_doc[s]["greedy"]["metrics"]["pass@1"] for s in seeds]
            nlls = [
                seed_to_doc[s].get("gold_nll")
                for s in seeds
                if seed_to_doc[s].get("gold_nll") is not None
            ]
            no_eos = [seed_to_doc[s]["sampled"]["counts"].get("no_eos", 0) for s in seeds]
            lens = [seed_to_doc[s]["sampled"]["mean_generated_tokens"] for s in seeds]
            fams = sorted(seed_to_doc[seeds[0]]["sampled"]["by_family"])
            leaderboard[arm] = {
                "is_multiseed": True,
                "seeds": seeds,
                "role": items[0]["role"],
                "description": items[0]["description"],
                "checkpoint_sha256_by_seed": {
                    str(int(e["seed"])): e["checkpoint_sha256"] for e in items
                },
                "mean_pass1": float(np.mean(p1s)),
                "std_pass1": float(np.std(p1s, ddof=1)) if len(p1s) > 1 else 0.0,
                f"mean_pass{eval_samples}": float(np.mean(pks)),
                "std_pass_k": float(np.std(pks, ddof=1)) if len(pks) > 1 else 0.0,
                "mean_greedy": float(np.mean(gs)),
                "mean_gold_nll": float(np.mean(nlls)) if nlls else None,
                "mean_no_eos": float(np.mean(no_eos)),
                "mean_generated_tokens": float(np.mean(lens)),
                "by_family_mean": {
                    fam: {
                        "mean_pass1": float(
                            np.mean(
                                [seed_to_doc[s]["sampled"]["by_family"][fam]["pass@1"] for s in seeds]
                            )
                        ),
                        f"mean_pass{eval_samples}": float(
                            np.mean(
                                [
                                    seed_to_doc[s]["sampled"]["by_family"][fam].get(
                                        f"pass@{eval_samples}", 0.0
                                    )
                                    for s in seeds
                                ]
                            )
                        ),
                    }
                    for fam in fams
                },
                "per_seed": {str(s): _brief(seed_to_doc[s]) for s in seeds},
            }

    # Build full-spectrum synchronized contrasts (filtered to arms present in final_lock.json).
    candidate_contrasts = [
        ("O_vs_S", "S", "O"),
        ("teacher_4b_vs_S", "S", "teacher_4b"),
        ("teacher_4b_vs_O", "O", "teacher_4b"),
        ("arm1_eqtime_vs_S", "S", "arm1_eqtime"),
        ("arm1_eqtime_vs_O", "O", "arm1_eqtime"),
        ("arm3_eqtime_vs_S", "S", "arm3_eqtime"),
        ("arm3_eqtime_vs_O", "O", "arm3_eqtime"),
        ("arm3_eqtime_vs_arm1_eqtime", "arm1_eqtime", "arm3_eqtime"),
        ("arm4_vs_S", "S", "arm4"),
        ("arm4_vs_O", "O", "arm4"),
        ("arm4_vs_arm1_eqtime", "arm1_eqtime", "arm4"),
        ("arm4_vs_arm3_eqtime", "arm3_eqtime", "arm4"),
        ("e4_v2a_vs_S", "S", "e4_v2a"),
        ("e4_v2a_vs_O", "O", "e4_v2a"),
        ("e4_v2a_vs_arm1_eqtime", "arm1_eqtime", "e4_v2a"),
        ("e4_v2a_vs_arm3_eqtime", "arm3_eqtime", "e4_v2a"),
        ("e4_v2a_vs_arm4", "arm4", "e4_v2a"),
        ("e4_v2b_vs_S", "S", "e4_v2b"),
        ("e4_v2b_vs_O", "O", "e4_v2b"),
        ("e4_v2b_vs_arm1_v2b_eqtime", "arm1_v2b_eqtime", "e4_v2b"),
        ("e4_v2b_vs_arm1_eqtime", "arm1_eqtime", "e4_v2b"),
        ("e4_v2b_vs_arm3_eqtime", "arm3_eqtime", "e4_v2b"),
        ("e4_v2b_vs_arm4", "arm4", "e4_v2b"),
        ("e4_v2b_vs_e4_v2a", "e4_v2a", "e4_v2b"),
        ("arm1_v2b_eqtime_vs_O", "O", "arm1_v2b_eqtime"),
        ("arm1_v2b_eqtime_vs_arm1_eqtime", "arm1_eqtime", "arm1_v2b_eqtime"),
        ("arm1_v2b_eqtime_vs_arm3_eqtime", "arm3_eqtime", "arm1_v2b_eqtime"),
        ("e4_v2a_vs_teacher_4b", "teacher_4b", "e4_v2a"),
        ("e4_v2b_vs_teacher_4b", "teacher_4b", "e4_v2b"),
    ]
    present = set(arm_order)
    # Also ensure the pre-registered primary hypothesis pair is included even if custom-named.
    prim = lock_doc.get("primary_hypothesis", {})
    if prim.get("baseline_arm") in present and prim.get("candidate_arm") in present:
        prim_pair = (
            str(prim.get("contrast_name", f"{prim['candidate_arm']}_vs_{prim['baseline_arm']}")),
            str(prim["baseline_arm"]),
            str(prim["candidate_arm"]),
        )
        if all(c[0] != prim_pair[0] for c in candidate_contrasts):
            candidate_contrasts.insert(0, prim_pair)

    active_contrasts = [
        (name, base, cand)
        for name, base, cand in candidate_contrasts
        if base in present and cand in present
    ]
    contrasts = sync_e4_contrasts_bootstrap(
        arm_rows_by_seed, active_contrasts, draws=draws, seed=bootstrap_seed
    )

    # E1 per-question coverage / stability / truncation decompositions on confirm_v2 (300).
    def _samples_for(arm: str, seed: int) -> list[dict[str, Any]]:
        items = entries_by_arm[arm]
        if len(items) == 1 and items[0]["seed"] is None:
            doc = docs_by_tag[items[0]["tag"]]
        else:
            tag = f"{arm}_seed{seed}"
            doc = docs_by_tag[tag]
        return _read_jsonl_strict(Path(doc["sampled"]["samples_file"]))

    e1_pairs = [
        ("S_to_O", "S", "O"),
        ("S_to_teacher_4b", "S", "teacher_4b"),
        ("O_to_arm1_eqtime", "O", "arm1_eqtime"),
        ("O_to_arm3_eqtime", "O", "arm3_eqtime"),
        ("O_to_arm4", "O", "arm4"),
        ("O_to_e4_v2a", "O", "e4_v2a"),
        ("O_to_e4_v2b", "O", "e4_v2b"),
        ("O_to_arm1_v2b_eqtime", "O", "arm1_v2b_eqtime"),
        ("O_to_teacher_4b", "O", "teacher_4b"),
        ("arm1_eqtime_to_arm3_eqtime", "arm1_eqtime", "arm3_eqtime"),
        ("arm1_eqtime_to_arm4", "arm1_eqtime", "arm4"),
        ("arm1_eqtime_to_e4_v2a", "arm1_eqtime", "e4_v2a"),
        ("arm3_eqtime_to_e4_v2a", "arm3_eqtime", "e4_v2a"),
        ("arm4_to_e4_v2a", "arm4", "e4_v2a"),
        ("arm1_v2b_eqtime_to_e4_v2b", "arm1_v2b_eqtime", "e4_v2b"),
        ("arm1_eqtime_to_e4_v2b", "arm1_eqtime", "e4_v2b"),
        ("arm3_eqtime_to_e4_v2b", "arm3_eqtime", "e4_v2b"),
        ("arm4_to_e4_v2b", "arm4", "e4_v2b"),
        ("e4_v2a_to_e4_v2b", "e4_v2a", "e4_v2b"),
    ]
    active_e1 = [(lbl, a, b) for lbl, a, b in e1_pairs if a in present and b in present]

    e1_by_seed: dict[str, Any] = {}
    for s in seeds:
        sec: dict[str, Any] = {}
        for lbl, a, b in active_e1:
            sec[lbl] = e1_decomposition(
                questions, _samples_for(a, s), _samples_for(b, s), repeats=eval_samples
            )
        e1_by_seed[str(s)] = sec

    e1_mean: dict[str, Any] = {}
    for lbl, _, _ in active_e1:
        decs = [e1_by_seed[str(s)][lbl] for s in seeds]
        e1_mean[lbl] = {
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

    # Evaluate pre-registered primary hypothesis verdict on confirm_v2.
    prim_verdict: dict[str, Any] = {"primary_hypothesis": prim}
    prim_cname = str(
        prim.get(
            "contrast_name",
            f"{prim.get('candidate_arm', '')}_vs_{prim.get('baseline_arm', '')}",
        )
    )
    if prim_cname in contrasts["pooled_3seed"]:
        c_all = contrasts["pooled_3seed"][prim_cname]["all"]
        sc = contrasts["seed_consistency"][prim_cname]
        min_gain = float(prim.get("min_pass1_gain", 0.010))
        max_pk_reg = float(prim.get("max_pass_k_regression", 0.010))
        p1_d = float(c_all["pass1"]["delta"])
        p1_lo = float(c_all["pass1"]["ci95"][0])
        pk_d = float(c_all["pass_k"]["delta"])
        confirmed = bool(
            p1_d >= min_gain
            and p1_lo > 0.0
            and sc["all_positive"]
            and pk_d >= -max_pk_reg
        )
        prim_verdict.update({
            "contrast_name": prim_cname,
            "pass1_delta": p1_d,
            "pass1_ci95": c_all["pass1"]["ci95"],
            "pass_k_delta": pk_d,
            "pass_k_ci95": c_all["pass_k"]["ci95"],
            "greedy_delta": float(c_all["greedy"]["delta"]),
            "positive_seeds": f"{sc['positive_seeds']}/{sc['total_seeds']}",
            "confirmed_strict_gate": confirmed,
        })

    summary = {
        "protocol_version": lock_doc["protocol_version"],
        "final_lock_path": str(lock_path.resolve()),
        "final_lock_file_sha256": lock_doc["_lock_file_sha256"],
        "final_lock_manifest_sha256": lock_doc["lock_manifest_sha256"],
        "locked_at_utc": lock_doc["locked_at_utc"],
        "analyzed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "confirm_v2_seal_post_eval": seal_post,
        "num_questions": len(questions),
        "family_counts": dict(sorted(Counter(q["family"] for q in questions).items())),
        "eval_samples": eval_samples,
        "seeds": seeds,
        "leaderboard": leaderboard,
        "contrasts": contrasts,
        "primary_hypothesis_result": prim_verdict,
        "e1_decompositions_mean": e1_mean,
        "e1_decompositions_per_seed": e1_by_seed,
    }
    summary_path = results_dir / "p2_2_confirm_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def run_locked_confirm_eval(
    *,
    lock_path: Path,
    results_dir: Path,
    device: str = "cuda:0",
    draws: int = DRAWS,
) -> dict[str, Any]:
    """Execute the single-shot locked inference sweep over `confirm_v2.jsonl (300)`."""
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "p2_2_confirm_summary.json"
    if summary_path.exists():
        raise FileExistsError(
            f"Single-shot guard: {summary_path} already exists! "
            "confirm_v2.jsonl must only be evaluated once under a final lock."
        )

    lock_doc = verify_final_lock(lock_path)
    confirm_path = Path(lock_doc["confirm_v2_seal_pre_lock"]["path"])
    expected_confirm_sha = lock_doc["confirm_v2_seal_pre_lock"]["sha256"]
    verify_confirm_seal(confirm_path, expected_confirm_sha)

    # Verify ALL locked checkpoint hashes BEFORE opening confirm_v2.jsonl.
    for entry in lock_doc["entries"]:
        ckpt = Path(entry["checkpoint"])
        actual_sha = checkpoint_digest(ckpt)
        if actual_sha != entry["checkpoint_sha256"]:
            raise ValueError(
                f"Locked checkpoint {entry['tag']} drifted before confirm eval: "
                f"expected {entry['checkpoint_sha256']}, got {actual_sha}"
            )

    proto = lock_doc["decode_protocol"]
    amp = str(proto.get("amp", "bf16"))
    seq_len = int(proto.get("seq_len", 384))
    max_new_tokens = int(proto.get("max_new_tokens", 192))
    eval_samples = int(proto.get("eval_samples", 6))
    sample_temperature = float(proto.get("sample_temperature", 0.6))
    top_k = int(proto.get("top_k", 40))
    rollout_batch_size = int(proto.get("rollout_batch_size", 150))
    seed = int(proto.get("seed", 10042))
    compute_gold_nll = bool(proto.get("compute_gold_nll", True))

    rows = _read_jsonl_strict(confirm_path)
    t_sweep0 = time.monotonic()

    import gc
    import torch

    for idx, entry in enumerate(lock_doc["entries"], 1):
        tag = entry["tag"]
        ckpt = Path(entry["checkpoint"])
        out_prefix = results_dir / f"confirm_v2_{tag}"
        eval_json = Path(f"{out_prefix}.json")
        if eval_json.is_file():
            # Allow seamless crash recovery for unfinished sweeps while enforcing exact SHA match.
            existing = json.loads(eval_json.read_text(encoding="utf-8"))
            if (
                existing.get("checkpoint_sha256") == entry["checkpoint_sha256"]
                and existing.get("split_sha256") == expected_confirm_sha
            ):
                print(
                    f"[P2-2 {idx}/{len(lock_doc['entries'])}] Reusing verified completed eval for {tag}",
                    flush=True,
                )
                continue
            raise ValueError(f"stale or mismatched eval artifact exists for {tag}: {eval_json}")

        print(
            f"[P2-2 {idx}/{len(lock_doc['entries'])}] Evaluating locked checkpoint {tag} "
            f"(sha={entry['checkpoint_sha256'][:12]}...) on confirm_v2 ({len(rows)} Qs)...",
            flush=True,
        )
        model = HFCausalLM.from_pretrained(
            ckpt, device=device, amp=amp, frozen=True, use_kernels=False
        ).eval()
        doc = evaluate_model_on_split(
            model,
            rows,
            split_path=confirm_path,
            checkpoint_path=ckpt,
            output_prefix=out_prefix,
            seq_len=seq_len,
            max_new_tokens=max_new_tokens,
            eval_samples=eval_samples,
            sample_temperature=sample_temperature,
            top_k=top_k,
            rollout_batch_size=rollout_batch_size,
            seed=seed,
            amp=amp,
            compute_gold_nll=compute_gold_nll,
            allow_confirm_unlock=True,
        )
        print(
            f"  -> {tag}: pass@1={doc['sampled']['metrics']['pass@1']*100:.2f}%, "
            f"pass@{eval_samples}={doc['sampled']['metrics'].get(f'pass@{eval_samples}', 0.0)*100:.2f}%, "
            f"greedy={doc['greedy']['metrics']['pass@1']*100:.2f}%, "
            f"gold_nll={doc.get('gold_nll')}, no_eos={doc['sampled']['counts'].get('no_eos', 0)}, "
            f"elapsed={doc['elapsed_seconds']}s",
            flush=True,
        )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    sweep_elapsed = round(time.monotonic() - t_sweep0, 2)
    summary = analyze_confirm_results(
        lock_path=lock_path, results_dir=results_dir, draws=draws
    )
    summary["confirm_sweep_wallclock_seconds"] = sweep_elapsed
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    verify_confirm_seal(confirm_path, expected_confirm_sha)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_wl = sub.add_parser("write-lock")
    p_wl.add_argument("--confirm-v2", type=Path, required=True)
    p_wl.add_argument("--expected-confirm-sha256", type=str, default=DEFAULT_CONFIRM_V2_SHA256)
    p_wl.add_argument("--spec-json", type=Path, required=True)
    p_wl.add_argument("--output-dir", type=Path, required=True)
    p_wl.add_argument("--dev-v2-summary", type=Path, default=None)
    p_wl.add_argument("--e4-v1-summary", type=Path, default=None)
    p_wl.add_argument("--allow-writable-lock", action="store_true", default=False)

    p_rc = sub.add_parser("run-confirm")
    p_rc.add_argument("--lock-json", type=Path, required=True)
    p_rc.add_argument("--results-dir", type=Path, required=True)
    p_rc.add_argument("--device", type=str, default="cuda:0")
    p_rc.add_argument("--draws", type=int, default=DRAWS)

    p_ac = sub.add_parser("analyze-confirm")
    p_ac.add_argument("--lock-json", type=Path, required=True)
    p_ac.add_argument("--results-dir", type=Path, required=True)
    p_ac.add_argument("--draws", type=int, default=DRAWS)

    args = parser.parse_args(argv)
    if args.cmd == "write-lock":
        spec = json.loads(args.spec_json.read_text(encoding="utf-8"))
        info = create_final_lock(
            confirm_v2_path=args.confirm_v2,
            expected_confirm_sha256=args.expected_confirm_sha256,
            entries=spec["entries"],
            output_dir=args.output_dir,
            decode_protocol=spec["decode_protocol"],
            primary_hypothesis=spec["primary_hypothesis"],
            dev_v2_summary_path=args.dev_v2_summary,
            e4_v1_summary_path=args.e4_v1_summary,
            make_readonly=not args.allow_writable_lock,
        )
        print(json.dumps(info, indent=2))
        return 0

    if args.cmd == "run-confirm":
        summary = run_locked_confirm_eval(
            lock_path=args.lock_json,
            results_dir=args.results_dir,
            device=args.device,
            draws=args.draws,
        )
        print(json.dumps({
            "confirm_v2_sha256": summary["confirm_v2_seal_post_eval"]["sha256"],
            "confirm_v2_mode": summary["confirm_v2_seal_post_eval"]["mode_octal"],
            "leaderboard_pass1_pass6": {
                arm: {
                    "pass1": round(v["mean_pass1"] * 100.0, 2),
                    "pass6": round(v[f"mean_pass{summary['eval_samples']}"] * 100.0, 2),
                    "greedy": round(v["mean_greedy"] * 100.0, 2),
                }
                for arm, v in summary["leaderboard"].items()
            },
            "primary_hypothesis_result": summary["primary_hypothesis_result"],
        }, indent=2))
        return 0

    summary = analyze_confirm_results(
        lock_path=args.lock_json, results_dir=args.results_dir, draws=args.draws
    )
    print(json.dumps({
        "confirm_v2_sha256": summary["confirm_v2_seal_post_eval"]["sha256"],
        "leaderboard_pass1_pass6": {
            arm: {
                "pass1": round(v["mean_pass1"] * 100.0, 2),
                "pass6": round(v[f"mean_pass{summary['eval_samples']}"] * 100.0, 2),
                "greedy": round(v["mean_greedy"] * 100.0, 2),
            }
            for arm, v in summary["leaderboard"].items()
        },
        "primary_hypothesis_result": summary["primary_hypothesis_result"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
