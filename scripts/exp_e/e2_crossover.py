"""PR #8 E2 (2x2 Weight x Data Decoupling) + E1 Coverage/Stability/Length-Relaxation driver.

Subcommands:
  - `rollout`: Sample k=6 responses on rollout.jsonl (800) with a frozen checkpoint (S or O).
  - `freeze-datasets`: Build D_S, D_O, and length-matched intersection sets D_inter_O / D_inter_S.
  - `analyze`: Compute 3-seed stratified paired bootstrap 95% CIs for weight main effects
    (C-A, D-B), data main effects (B-A, D-C), synergy interaction ((D-C)-(B-A)),
    coverage vs quality (D-E_O, E_O-E_S), E1 decompositions, and E1 384-token retention.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Optional, Sequence
import unicodedata

import numpy as np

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
from src.models.hf_model import HFCausalLM, hf_checkpoint_manifest
from src.rsi.data import as_sft, select_sft
from src.rsi.evaluate import count_results, metrics, question_scores, sample


def run_frozen_rollout(
    *,
    checkpoint: Path,
    rollout_path: Path,
    output_jsonl: Path,
    meta_json: Path,
    samples: int = 6,
    temperature: float = 0.8,
    top_k: int = 40,
    seq_len: int = 384,
    max_new_tokens: int = 192,
    rollout_batch_size: int = 200,
    seed: int = 42,
    device: str = "cuda:0",
    amp: str = "bf16",
) -> dict[str, Any]:
    """Generate and freeze k=6 rollouts for a generator checkpoint on rollout.jsonl."""
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    questions = _read_jsonl_strict(rollout_path)
    ckpt_sha = hf_checkpoint_manifest(checkpoint)["sha256"]
    model = HFCausalLM.from_pretrained(
        checkpoint, device=device, amp=amp, frozen=True, use_kernels=False
    ).eval()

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
    t0 = time.monotonic()
    raw_records = sample(model, questions, samples, args_ns, seed, verifier="gsm8k")
    elapsed = time.monotonic() - t0
    enriched = enrich_sample_records(questions, raw_records)
    _write_jsonl(output_jsonl, enriched)

    scores = question_scores(questions, enriched, samples)
    hits_dist = dict(sorted(Counter(s["correct"] for s in scores).items()))
    meta = {
        "generator_checkpoint": str(checkpoint.resolve()),
        "generator_sha256": ckpt_sha,
        "rollout_split": str(rollout_path.resolve()),
        "rollout_split_sha256": file_sha256(rollout_path),
        "rollouts_jsonl": str(output_jsonl.resolve()),
        "rollouts_sha256": file_sha256(output_jsonl),
        "samples": samples,
        "temperature": temperature,
        "top_k": top_k,
        "seq_len": seq_len,
        "max_new_tokens": max_new_tokens,
        "seed": seed,
        "metrics": metrics(scores),
        "counts": count_results(enriched),
        "hits_distribution": {str(k): v for k, v in hits_dist.items()},
        "total_generated_tokens": int(sum(r["generated_tokens"] for r in enriched)),
        "mean_generated_tokens": float(
            sum(r["generated_tokens"] for r in enriched) / max(1, len(enriched))
        ),
        "elapsed_seconds": round(elapsed, 3),
    }
    meta_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


def _collect_unique_verified(
    questions: Sequence[Mapping[str, Any]],
    rollouts: Sequence[Mapping[str, Any]],
) -> dict[str, list[str]]:
    by_id: dict[str, list[str]] = {q["id"]: [] for q in questions}
    seen: dict[str, set[str]] = {q["id"]: set() for q in questions}
    for row in rollouts:
        qid = row["id"]
        if qid not in by_id:
            raise ValueError(f"unknown question ID in rollouts: {qid}")
        if row["result"] != "correct":
            continue
        resp = unicodedata.normalize("NFC", row["response"].strip())
        if resp not in seen[qid]:
            seen[qid].add(resp)
            by_id[qid].append(resp)
    return by_id


def _build_replay_rows_for_target_tokens(
    replay: Sequence[Mapping[str, Any]],
    target_replay_tokens: int,
    token_counter: Callable[[str], int],
    *,
    seed: int = 42,
    max_replay_cycles: int = 256,
) -> tuple[list[dict[str, str]], int, int]:
    replay_tokens = 0
    replay_rows: list[dict[str, str]] = []
    replay_cycles = 0
    if target_replay_tokens <= 0 or not replay:
        return replay_rows, replay_tokens, replay_cycles
    pool = [(as_sft(q), int(token_counter(as_sft(q)["response"]))) for q in replay]
    min_cost = min(cost for _, cost in pool)
    while replay_tokens + min_cost <= target_replay_tokens and replay_cycles < max_replay_cycles:
        offset = (seed + replay_cycles) % len(pool)
        added = False
        for row, cost in pool[offset:] + pool[:offset]:
            if replay_tokens + cost <= target_replay_tokens:
                replay_rows.append(row)
                replay_tokens += cost
                added = True
        if not added:
            break
        replay_cycles += 1
    return replay_rows, replay_tokens, replay_cycles


def freeze_e2_datasets(
    *,
    rollout_questions: Sequence[Mapping[str, Any]],
    replay_questions: Sequence[Mapping[str, Any]],
    monitor_questions: Sequence[Mapping[str, Any]],
    rollouts_s: Sequence[Mapping[str, Any]],
    rollouts_o: Sequence[Mapping[str, Any]],
    output_dir: Path,
    token_counter: Callable[[str], int],
    replay_fraction: float = 0.4,
    max_correct_per_prompt: int = 1,
    max_fresh_supervised_tokens: int = 200_000,
    seed: int = 42,
    s_generator_sha256: Optional[str] = None,
    o_generator_sha256: Optional[str] = None,
) -> dict[str, Any]:
    """Freeze D_S, D_O, and length-matched intersection controls D_inter_O & D_inter_S."""
    output_dir.mkdir(parents=True, exist_ok=True)

    rows_ds, stats_ds = select_sft(
        rollout_questions,
        rollouts_s,
        replay_questions,
        replay_fraction,
        seed,
        max_fresh_supervised_tokens,
        token_counter=token_counter,
        max_correct_per_prompt=max_correct_per_prompt,
        deduplicate=True,
    )
    rows_do, stats_do = select_sft(
        rollout_questions,
        rollouts_o,
        replay_questions,
        replay_fraction,
        seed,
        max_fresh_supervised_tokens,
        token_counter=token_counter,
        max_correct_per_prompt=max_correct_per_prompt,
        deduplicate=True,
    )

    verified_s = _collect_unique_verified(rollout_questions, rollouts_s)
    verified_o = _collect_unique_verified(rollout_questions, rollouts_o)
    pos_s = {q["id"] for q in rollout_questions if verified_s[q["id"]]}
    pos_o = {q["id"] for q in rollout_questions if verified_o[q["id"]]}
    inter_ids = [q["id"] for q in rollout_questions if q["id"] in pos_s and q["id"] in pos_o]

    fresh_inter_s: list[dict[str, str]] = []
    fresh_inter_o: list[dict[str, str]] = []
    len_s_list: list[int] = []
    len_o_list: list[int] = []
    abs_diffs: list[int] = []
    q_by_id = {q["id"]: q for q in rollout_questions}

    for qid in inter_ids:
        cand_s = [(r, int(token_counter(r))) for r in verified_s[qid]]
        cand_o = [(r, int(token_counter(r))) for r in verified_o[qid]]
        best_pair = min(
            ((abs(ls - lo), i, j, rs, ls, ro, lo)
             for i, (rs, ls) in enumerate(cand_s)
             for j, (ro, lo) in enumerate(cand_o)),
            key=lambda x: (x[0], x[1], x[2]),
        )
        diff, _, _, rs, ls, ro, lo = best_pair
        prompt = q_by_id[qid]["prompt"]
        fresh_inter_s.append({"prompt": prompt, "response": rs})
        fresh_inter_o.append({"prompt": prompt, "response": ro})
        len_s_list.append(ls)
        len_o_list.append(lo)
        abs_diffs.append(diff)

    avg_fresh_inter_tokens = int(round(0.5 * (sum(len_s_list) + sum(len_o_list))))
    target_inter_replay = int(round(avg_fresh_inter_tokens * replay_fraction / (1.0 - replay_fraction)))
    shared_inter_replay, inter_replay_tokens, inter_replay_cycles = _build_replay_rows_for_target_tokens(
        replay_questions, target_inter_replay, token_counter, seed=seed
    )

    rows_inter_o = fresh_inter_o + shared_inter_replay
    rows_inter_s = fresh_inter_s + shared_inter_replay
    monitor_sft = [as_sft(q) for q in monitor_questions]

    paths = {
        "D_S.jsonl": output_dir / "D_S.jsonl",
        "D_O.jsonl": output_dir / "D_O.jsonl",
        "D_inter_O.jsonl": output_dir / "D_inter_O.jsonl",
        "D_inter_S.jsonl": output_dir / "D_inter_S.jsonl",
        "monitor_sft.jsonl": output_dir / "monitor_sft.jsonl",
    }
    _write_jsonl(paths["D_S.jsonl"], rows_ds)
    _write_jsonl(paths["D_O.jsonl"], rows_do)
    _write_jsonl(paths["D_inter_O.jsonl"], rows_inter_o)
    _write_jsonl(paths["D_inter_S.jsonl"], rows_inter_s)
    _write_jsonl(paths["monitor_sft.jsonl"], monitor_sft)

    def _fresh_len_stats(rows_full: Sequence[Mapping[str, str]], n_fresh: int) -> dict[str, Any]:
        lens = [int(token_counter(r["response"])) for r in rows_full[:n_fresh]]
        if not lens:
            return {"count": 0, "mean": 0.0, "p50": 0, "p90": 0}
        return {
            "count": len(lens),
            "mean": round(sum(lens) / len(lens), 2),
            "p50": int(np.median(lens)),
            "p90": int(np.quantile(lens, 0.90)),
        }

    files_sha = {name: file_sha256(p) for name, p in sorted(paths.items())}
    manifest = {
        "seed": seed,
        "replay_fraction": replay_fraction,
        "max_correct_per_prompt": max_correct_per_prompt,
        "generators": {
            "S_sha256": s_generator_sha256,
            "O_sha256": o_generator_sha256,
        },
        "coverage": {
            "total_rollout_prompts": len(rollout_questions),
            "S_positive_prompts": len(pos_s),
            "O_positive_prompts": len(pos_o),
            "intersection_prompts": len(inter_ids),
            "O_only_prompts": len(pos_o - pos_s),
            "S_only_prompts": len(pos_s - pos_o),
            "neither_prompts": len(rollout_questions) - len(pos_s | pos_o),
        },
        "D_S": {
            "stats": stats_ds,
            "total_rows": len(rows_ds),
            "fresh_length_stats": _fresh_len_stats(rows_ds, stats_ds["fresh_examples"]),
            "positive_ids": sorted(pos_s),
        },
        "D_O": {
            "stats": stats_do,
            "total_rows": len(rows_do),
            "fresh_length_stats": _fresh_len_stats(rows_do, stats_do["fresh_examples"]),
            "positive_ids": sorted(pos_o),
        },
        "D_inter": {
            "intersection_count": len(inter_ids),
            "fresh_tokens_S": int(sum(len_s_list)),
            "fresh_tokens_O": int(sum(len_o_list)),
            "mean_tokens_S": round(sum(len_s_list) / max(1, len(len_s_list)), 2),
            "mean_tokens_O": round(sum(len_o_list) / max(1, len(len_o_list)), 2),
            "mean_abs_token_diff": round(sum(abs_diffs) / max(1, len(abs_diffs)), 2),
            "shared_replay_examples": len(shared_inter_replay),
            "shared_replay_tokens": inter_replay_tokens,
            "shared_replay_cycles": inter_replay_cycles,
            "total_rows_each": len(rows_inter_o),
            "intersection_ids": inter_ids,
        },
        "files_sha256": files_sha,
        "manifest_sha256": manifest_sha256(files_sha),
    }
    (output_dir / "frozen_datasets_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def _sync_contrast_bootstrap(
    arm_rows_by_seed: Mapping[int, Mapping[str, Mapping[str, dict[str, Any]]]],
    *,
    draws: int = DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Synchronized stratified paired bootstrap over 2x2 arms (A, B, C, D) per seed and pooled."""
    seeds = sorted(arm_rows_by_seed)
    ref_arms = arm_rows_by_seed[seeds[0]]
    qids_sorted = sorted(ref_arms["A"])
    families: dict[str, list[str]] = {}
    for qid in qids_sorted:
        fam = ref_arms["A"][qid]["family"]
        families.setdefault(fam, []).append(qid)
    ordered_fams = sorted(families)

    rng = np.random.default_rng(seed)
    fam_indices = {
        fam: rng.integers(len(families[fam]), size=(draws, len(families[fam])))
        for fam in ordered_fams
    }

    def _eval_contrasts_on_table(table: Mapping[str, Mapping[str, dict[str, Any]]]) -> dict[str, Any]:
        # Build per-question vector for each arm and metric.
        contrasts_spec = {
            "weight_effect_on_DS__C_minus_A": lambda t, q, m: t["C"][q][m] - t["A"][q][m],
            "weight_effect_on_DO__D_minus_B": lambda t, q, m: t["D"][q][m] - t["B"][q][m],
            "weight_main_effect_avg": lambda t, q, m: 0.5 * ((t["C"][q][m] - t["A"][q][m]) + (t["D"][q][m] - t["B"][q][m])),
            "data_effect_from_S__B_minus_A": lambda t, q, m: t["B"][q][m] - t["A"][q][m],
            "data_effect_from_O__D_minus_C": lambda t, q, m: t["D"][q][m] - t["C"][q][m],
            "data_main_effect_avg": lambda t, q, m: 0.5 * ((t["B"][q][m] - t["A"][q][m]) + (t["D"][q][m] - t["C"][q][m])),
            "synergy_interaction__(D-C)-(B-A)": lambda t, q, m: (t["D"][q][m] - t["C"][q][m]) - (t["B"][q][m] - t["A"][q][m]),
            "total_D_minus_A": lambda t, q, m: t["D"][q][m] - t["A"][q][m],
        }
        result: dict[str, Any] = {}
        n_total = len(qids_sorted)
        for cname, fn in contrasts_spec.items():
            c_out: dict[str, Any] = {}
            for metric in ("pass1", "pass_k", "greedy", "no_eos"):
                deltas_all = []
                boot_sum = np.zeros(draws, dtype=np.float64)
                for fam in ordered_fams:
                    f_qids = families[fam]
                    vals = np.array([fn(table, q, metric) for q in f_qids], dtype=np.float64)
                    deltas_all.append(vals)
                    boot_sum += vals[fam_indices[fam]].sum(axis=1)
                obs = float(np.concatenate(deltas_all).mean())
                boot_vals = boot_sum / float(n_total)
                c_out[metric] = {
                    "delta": obs,
                    "ci95": [float(np.quantile(boot_vals, 0.025)), float(np.quantile(boot_vals, 0.975))],
                }
            result[cname] = c_out
        return result

    per_seed = {
        str(s): _eval_contrasts_on_table(arm_rows_by_seed[s]) for s in seeds
    }

    # Pooled across seeds: per-question average across all seeds, then stratified paired bootstrap.
    pooled_table: dict[str, dict[str, dict[str, Any]]] = {arm: {} for arm in ("A", "B", "C", "D")}
    for arm in ("A", "B", "C", "D"):
        for qid in qids_sorted:
            pooled_table[arm][qid] = {
                "family": ref_arms[arm][qid]["family"],
                **{
                    m: float(sum(arm_rows_by_seed[s][arm][qid][m] for s in seeds) / len(seeds))
                    for m in ("pass1", "pass_k", "greedy", "no_eos")
                },
            }
    pooled = _eval_contrasts_on_table(pooled_table)

    # Check sign consistency across seeds for each contrast on pass1.
    seed_sign_consistency: dict[str, Any] = {}
    for cname in pooled:
        vals = [per_seed[str(s)][cname]["pass1"]["delta"] for s in seeds]
        all_pos = all(v > 0 for v in vals)
        all_neg = all(v < 0 for v in vals)
        seed_sign_consistency[cname] = {
            "per_seed_pass1": {str(s): v for s, v in zip(seeds, vals, strict=True)},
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
        "seed_sign_consistency": seed_sign_consistency,
    }


def analyze_length_relaxation(
    docs_192: Mapping[str, Mapping[str, Any]],
    docs_384: Mapping[str, Mapping[str, Any]],
    *,
    pairs: Sequence[tuple[str, str]] = (("O", "D"), ("S", "D"), ("A", "D"), ("S", "O"), ("S", "A")),
    draws: int = DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compare 192-token vs 384-token (seq_len=576) performance and quantify gain retention."""
    summary: dict[str, Any] = {"per_model": {}, "pair_retention": {}}
    for name in sorted(set(docs_192) & set(docs_384)):
        d192, d384 = docs_192[name], docs_384[name]
        pair_len = stratified_paired_bootstrap(d192, d384, draws=draws, seed=seed)
        summary["per_model"][name] = {
            "len192": {
                "sampled_pass1": d192["sampled"]["metrics"]["pass@1"],
                "sampled_pass6": d192["sampled"]["metrics"].get("pass@6"),
                "greedy_pass1": d192["greedy"]["metrics"]["pass@1"],
                "counts": d192["sampled"]["counts"],
                "mean_generated_tokens": d192["sampled"]["mean_generated_tokens"],
            },
            "len384": {
                "sampled_pass1": d384["sampled"]["metrics"]["pass@1"],
                "sampled_pass6": d384["sampled"]["metrics"].get("pass@6"),
                "greedy_pass1": d384["greedy"]["metrics"]["pass@1"],
                "counts": d384["sampled"]["counts"],
                "mean_generated_tokens": d384["sampled"]["mean_generated_tokens"],
            },
            "delta_384_minus_192": pair_len["all"],
        }

    for base_name, cand_name in pairs:
        if not (
            base_name in docs_192 and cand_name in docs_192
            and base_name in docs_384 and cand_name in docs_384
        ):
            continue
        p192 = stratified_paired_bootstrap(docs_192[base_name], docs_192[cand_name], draws=draws, seed=seed)
        p384 = stratified_paired_bootstrap(docs_384[base_name], docs_384[cand_name], draws=draws, seed=seed)
        d192_val = p192["all"]["pass1"]["delta"]
        d384_val = p384["all"]["pass1"]["delta"]
        retained = (d384_val / d192_val) if abs(d192_val) > 1e-9 else None

        # Paired bootstrap on shift = (cand_384 - base_384) - (cand_192 - base_192)
        b192 = _extract_paired_rows(docs_192[base_name])
        c192 = _extract_paired_rows(docs_192[cand_name])
        b384 = _extract_paired_rows(docs_384[base_name])
        c384 = _extract_paired_rows(docs_384[cand_name])
        fams: dict[str, list[str]] = {}
        for q in sorted(b192):
            fams.setdefault(b192[q]["family"], []).append(q)
        rng = np.random.default_rng(seed)
        boot_sum = np.zeros(draws, dtype=np.float64)
        shift_all = []
        for fam in sorted(fams):
            qs = fams[fam]
            arr = np.array(
                [(c384[q]["pass1"] - b384[q]["pass1"]) - (c192[q]["pass1"] - b192[q]["pass1"]) for q in qs],
                dtype=np.float64,
            )
            shift_all.append(arr)
            idx = rng.integers(len(qs), size=(draws, len(qs)))
            boot_sum += arr[idx].sum(axis=1)
        shift_obs = float(np.concatenate(shift_all).mean())
        shift_boot = boot_sum / float(len(b192))

        summary["pair_retention"][f"{base_name}_to_{cand_name}"] = {
            "pass1_delta_192": d192_val,
            "pass1_ci95_192": p192["all"]["pass1"]["ci95"],
            "pass1_delta_384": d384_val,
            "pass1_ci95_384": p384["all"]["pass1"]["ci95"],
            "retained_fraction": float(retained) if retained is not None else None,
            "gain_shift_384_minus_192": {
                "delta": shift_obs,
                "ci95": [float(np.quantile(shift_boot, 0.025)), float(np.quantile(shift_boot, 0.975))],
            },
            "no_eos_delta_192": p192["all"]["no_eos"]["delta"],
            "no_eos_delta_384": p384["all"]["no_eos"]["delta"],
        }
    return summary


def analyze_e2_experiment(
    *,
    dev_v2_path: Path,
    results_dir: Path,
    seeds: Sequence[int] = (42, 43, 44),
    eval_samples: int = 6,
) -> dict[str, Any]:
    """Aggregate all E2 2x2 arms, intersection controls, E1 decompositions, and E1 384-token evals."""
    questions = _read_jsonl_strict(dev_v2_path)

    def _load(name: str) -> dict[str, Any]:
        return json.loads((results_dir / f"{name}.json").read_text(encoding="utf-8"))

    def _load_samples(doc: Mapping[str, Any]) -> list[dict[str, Any]]:
        return _read_jsonl_strict(Path(doc["sampled"]["samples_file"]))

    doc_s = _load("dev_v2_S")
    doc_o = _load("dev_v2_O")
    docs_by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    arm_rows_by_seed: dict[int, dict[str, dict[str, dict[str, Any]]]] = {}
    for s in seeds:
        docs_by_seed[s] = {}
        arm_rows_by_seed[s] = {}
        for arm in ("A", "B", "C", "D"):
            d = _load(f"dev_v2_{arm}_seed{s}")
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

    arms_summary: dict[str, Any] = {
        "S": _brief(doc_s),
        "O": _brief(doc_o),
    }
    for arm in ("A", "B", "C", "D"):
        p1s = [docs_by_seed[s][arm]["sampled"]["metrics"]["pass@1"] for s in seeds]
        pks = [docs_by_seed[s][arm]["sampled"]["metrics"].get(f"pass@{eval_samples}", 0.0) for s in seeds]
        gs = [docs_by_seed[s][arm]["greedy"]["metrics"]["pass@1"] for s in seeds]
        no_eos = [docs_by_seed[s][arm]["sampled"]["counts"].get("no_eos", 0) for s in seeds]
        arms_summary[arm] = {
            "per_seed": {str(s): _brief(docs_by_seed[s][arm]) for s in seeds},
            "mean_pass1": float(np.mean(p1s)),
            "std_pass1": float(np.std(p1s, ddof=1)) if len(p1s) > 1 else 0.0,
            f"mean_pass{eval_samples}": float(np.mean(pks)),
            "mean_greedy": float(np.mean(gs)),
            "mean_no_eos": float(np.mean(no_eos)),
        }

    contrasts = _sync_contrast_bootstrap(arm_rows_by_seed)

    # Gain relative to each arm's own initialization (per seed and pooled via doc_s/doc_o).
    init_deltas: dict[str, Any] = {}
    init_deltas["O_minus_S"] = stratified_paired_bootstrap(doc_s, doc_o)
    for s in seeds:
        init_deltas[f"seed{s}"] = {
            "A_minus_S": stratified_paired_bootstrap(doc_s, docs_by_seed[s]["A"])["all"],
            "B_minus_S": stratified_paired_bootstrap(doc_s, docs_by_seed[s]["B"])["all"],
            "C_minus_O": stratified_paired_bootstrap(doc_o, docs_by_seed[s]["C"])["all"],
            "D_minus_O": stratified_paired_bootstrap(doc_o, docs_by_seed[s]["D"])["all"],
        }

    # Optional intersection controls on seed 42 (E_O and E_S).
    intersection_controls: dict[str, Any] = {}
    eo_path = results_dir / "dev_v2_E_inter_O_seed42.json"
    es_path = results_dir / "dev_v2_E_inter_S_seed42.json"
    if eo_path.is_file():
        doc_eo = json.loads(eo_path.read_text(encoding="utf-8"))
        intersection_controls["E_inter_O_seed42"] = _brief(doc_eo)
        intersection_controls["D_minus_E_inter_O_seed42__coverage_effect"] = (
            stratified_paired_bootstrap(doc_eo, docs_by_seed[42]["D"])["all"]
        )
        intersection_controls["E_inter_O_minus_O_seed42"] = (
            stratified_paired_bootstrap(doc_o, doc_eo)["all"]
        )
        if es_path.is_file():
            doc_es = json.loads(es_path.read_text(encoding="utf-8"))
            intersection_controls["E_inter_S_seed42"] = _brief(doc_es)
            intersection_controls["E_inter_O_minus_E_inter_S_seed42__quality_effect"] = (
                stratified_paired_bootstrap(doc_es, doc_eo)["all"]
            )

    # E1 per-question decompositions (seed 42 primary + all seeds for A->D and O->D).
    samples_s = _load_samples(doc_s)
    samples_o = _load_samples(doc_o)
    e1_reports: dict[str, Any] = {
        "S_to_O": e1_decomposition(questions, samples_s, samples_o, repeats=eval_samples),
    }
    for s in seeds:
        sa = _load_samples(docs_by_seed[s]["A"])
        sd = _load_samples(docs_by_seed[s]["D"])
        e1_reports[f"S_to_A_seed{s}"] = e1_decomposition(questions, samples_s, sa, repeats=eval_samples)
        e1_reports[f"O_to_D_seed{s}"] = e1_decomposition(questions, samples_o, sd, repeats=eval_samples)
        e1_reports[f"A_to_D_seed{s}"] = e1_decomposition(questions, sa, sd, repeats=eval_samples)
        e1_reports[f"S_to_D_seed{s}"] = e1_decomposition(questions, samples_s, sd, repeats=eval_samples)

    # Optional E1 384-token length-relaxation control (seed 42).
    len_relax_report: Optional[dict[str, Any]] = None
    docs_384: dict[str, dict[str, Any]] = {}
    for key, fname in (
        ("S", "dev_v2_len384_S.json"),
        ("O", "dev_v2_len384_O.json"),
        ("A", "dev_v2_len384_A_seed42.json"),
        ("D", "dev_v2_len384_D_seed42.json"),
    ):
        p = results_dir / fname
        if p.is_file():
            docs_384[key] = json.loads(p.read_text(encoding="utf-8"))
    if docs_384:
        docs_192 = {
            "S": doc_s,
            "O": doc_o,
            "A": docs_by_seed[42]["A"],
            "D": docs_by_seed[42]["D"],
        }
        len_relax_report = analyze_length_relaxation(docs_192, docs_384)

    out = {
        "dev_v2_sha256": file_sha256(dev_v2_path),
        "seeds": list(seeds),
        "arms": arms_summary,
        "contrasts_2x2": contrasts,
        "init_deltas": init_deltas,
        "intersection_controls": intersection_controls,
        "e1_decompositions": e1_reports,
        "e1_length_relaxation_384": len_relax_report,
    }
    (results_dir / "e2_analysis_summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_roll = sub.add_parser("rollout")
    p_roll.add_argument("--checkpoint", type=Path, required=True)
    p_roll.add_argument("--rollout-jsonl", type=Path, required=True)
    p_roll.add_argument("--output-jsonl", type=Path, required=True)
    p_roll.add_argument("--meta-json", type=Path, required=True)
    p_roll.add_argument("--samples", type=int, default=6)
    p_roll.add_argument("--temperature", type=float, default=0.8)
    p_roll.add_argument("--top-k", type=int, default=40)
    p_roll.add_argument("--seq-len", type=int, default=384)
    p_roll.add_argument("--max-new-tokens", type=int, default=192)
    p_roll.add_argument("--rollout-batch-size", type=int, default=200)
    p_roll.add_argument("--seed", type=int, default=42)
    p_roll.add_argument("--device", type=str, default="cuda:0")
    p_roll.add_argument("--amp", choices=("none", "bf16", "fp16"), default="bf16")

    p_frz = sub.add_parser("freeze-datasets")
    p_frz.add_argument("--rollout-jsonl", type=Path, required=True)
    p_frz.add_argument("--replay-jsonl", type=Path, required=True)
    p_frz.add_argument("--monitor-jsonl", type=Path, required=True)
    p_frz.add_argument("--rollouts-s", type=Path, required=True)
    p_frz.add_argument("--rollouts-o", type=Path, required=True)
    p_frz.add_argument("--tokenizer", type=str, required=True)
    p_frz.add_argument("--output-dir", type=Path, required=True)
    p_frz.add_argument("--replay-fraction", type=float, default=0.4)
    p_frz.add_argument("--max-correct-per-prompt", type=int, default=1)
    p_frz.add_argument("--max-fresh-supervised-tokens", type=int, default=200_000)
    p_frz.add_argument("--seed", type=int, default=42)
    p_frz.add_argument("--s-meta", type=Path, default=None)
    p_frz.add_argument("--o-meta", type=Path, default=None)

    p_ana = sub.add_parser("analyze")
    p_ana.add_argument("--dev-v2", type=Path, required=True)
    p_ana.add_argument("--results-dir", type=Path, required=True)
    p_ana.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p_ana.add_argument("--eval-samples", type=int, default=6)

    args = parser.parse_args(argv)
    if args.cmd == "rollout":
        meta = run_frozen_rollout(
            checkpoint=args.checkpoint,
            rollout_path=args.rollout_jsonl,
            output_jsonl=args.output_jsonl,
            meta_json=args.meta_json,
            samples=args.samples,
            temperature=args.temperature,
            top_k=args.top_k,
            seq_len=args.seq_len,
            max_new_tokens=args.max_new_tokens,
            rollout_batch_size=args.rollout_batch_size,
            seed=args.seed,
            device=args.device,
            amp=args.amp,
        )
        print(json.dumps({
            "rollouts_jsonl": meta["rollouts_jsonl"],
            "metrics": meta["metrics"],
            "counts": meta["counts"],
            "hits_distribution": meta["hits_distribution"],
        }, indent=2))
        return 0

    if args.cmd == "freeze-datasets":
        from src.datasets.gsm8k import _load_tokenizer_counter
        _, count_text, _ = _load_tokenizer_counter(args.tokenizer)
        token_counter = lambda text: int(count_text(text)) + 1
        s_sha = json.loads(args.s_meta.read_text())["generator_sha256"] if args.s_meta else None
        o_sha = json.loads(args.o_meta.read_text())["generator_sha256"] if args.o_meta else None
        manifest = freeze_e2_datasets(
            rollout_questions=_read_jsonl_strict(args.rollout_jsonl),
            replay_questions=_read_jsonl_strict(args.replay_jsonl),
            monitor_questions=_read_jsonl_strict(args.monitor_jsonl),
            rollouts_s=_read_jsonl_strict(args.rollouts_s),
            rollouts_o=_read_jsonl_strict(args.rollouts_o),
            output_dir=args.output_dir,
            token_counter=token_counter,
            replay_fraction=args.replay_fraction,
            max_correct_per_prompt=args.max_correct_per_prompt,
            max_fresh_supervised_tokens=args.max_fresh_supervised_tokens,
            seed=args.seed,
            s_generator_sha256=s_sha,
            o_generator_sha256=o_sha,
        )
        print(json.dumps({
            "coverage": manifest["coverage"],
            "D_S_rows": manifest["D_S"]["total_rows"],
            "D_O_rows": manifest["D_O"]["total_rows"],
            "D_inter": {k: v for k, v in manifest["D_inter"].items() if k != "intersection_ids"},
        }, indent=2))
        return 0

    out = analyze_e2_experiment(
        dev_v2_path=args.dev_v2,
        results_dir=args.results_dir,
        seeds=args.seeds,
        eval_samples=args.eval_samples,
    )
    print(json.dumps({
        "pooled_3seed": {
            k: v["pass1"] for k, v in out["contrasts_2x2"]["pooled_3seed"].items()
        },
        "seed_sign_consistency": out["contrasts_2x2"]["seed_sign_consistency"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
