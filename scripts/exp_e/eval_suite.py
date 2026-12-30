"""Unified Exp E evaluation (with `*.samples.jsonl` + gold NLL), stratified bootstrap, and E1 decomposition."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch

from src.contracts import file_sha256
from src.datasets.gsm8k import _read_jsonl_strict, _write_jsonl
from src.models.hf_model import HFCausalLM, hf_checkpoint_manifest
from src.models.qwen35_ridge import evaluate_gold_nll
from src.rsi.evaluate import count_results, metrics, question_scores, sample

DRAWS = 10_000
BOOTSTRAP_SEED = 42
LOCKED_SPLIT_NAMES = frozenset({"confirm_v2.jsonl", "confirm_v2"})


def _guard_not_locked_confirm(split_path: Path, *, allow_confirm_unlock: bool = False) -> None:
    if not allow_confirm_unlock and split_path.name in LOCKED_SPLIT_NAMES:
        raise PermissionError(
            f"Refusing to evaluate on locked holdout {split_path.name}! "
            "confirm_v2.jsonl is strictly reserved for P2-2 final lock-in."
        )


def enrich_sample_records(
    questions: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Attach `family` and explicit `ended` flag to every sampled record."""
    family_by_id = {q["id"]: q["family"] for q in questions}
    enriched: list[dict[str, Any]] = []
    for row in records:
        qid = row["id"]
        if qid not in family_by_id:
            raise ValueError(f"sample record references unknown question id: {qid}")
        result = row["result"]
        entry = {
            "id": qid,
            "family": family_by_id[qid],
            "sample": int(row["sample"]),
            "response": row["response"],
            "generated_tokens": int(row.get("generated_tokens", 0)),
            "ended": bool(result != "no_eos"),
            "result": result,
        }
        enriched.append(entry)
    return enriched


def evaluate_model_on_split(
    model: HFCausalLM,
    rows: Sequence[Mapping[str, Any]],
    *,
    split_path: Path,
    checkpoint_path: Path,
    output_prefix: Path,
    seq_len: int = 384,
    max_new_tokens: int = 192,
    eval_samples: int = 6,
    sample_temperature: float = 0.6,
    top_k: int = 40,
    rollout_batch_size: int = 200,
    seed: int = 10042,
    amp: str = "bf16",
    compute_gold_nll: bool = True,
    gold_nll_seq_len: int = 384,
    allow_confirm_unlock: bool = False,
) -> dict[str, Any]:
    """Evaluate a loaded `HFCausalLM` on a split and persist JSON + `*.samples.jsonl`."""
    _guard_not_locked_confirm(split_path, allow_confirm_unlock=allow_confirm_unlock)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_start = time.monotonic()
    has_gold_response = all(isinstance(r.get("response"), str) and r["response"].strip() for r in rows)
    gold_nll_val: Optional[float] = None
    gold_losses_list: Optional[list[tuple[float, int]]] = None
    gold_tokens_total = 0
    if compute_gold_nll and has_gold_response:
        gold_nll_val, gold_losses_list = evaluate_gold_nll(
            model,
            rows,
            seq_len=max(gold_nll_seq_len, seq_len),
            batch_size=8,
            amp_bf16=(amp == "bf16"),
        )
        gold_tokens_total = sum(n for _, n in gold_losses_list)

    ckpt_sha = hf_checkpoint_manifest(checkpoint_path)["sha256"]
    doc: dict[str, Any] = {
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": ckpt_sha,
        "split": str(split_path.resolve()),
        "split_name": split_path.stem,
        "split_sha256": file_sha256(split_path),
        "num_questions": len(rows),
        "decode_protocol": {
            "seq_len": seq_len,
            "max_new_tokens": max_new_tokens,
            "eval_samples": eval_samples,
            "sample_temperature": sample_temperature,
            "top_k": top_k,
            "rollout_batch_size": rollout_batch_size,
            "seed": seed,
            "amp": amp,
            "verifier": "gsm8k",
        },
        "gold_nll": gold_nll_val,
        "gold_tokens": gold_tokens_total,
    }

    modes = [
        ("greedy", 1, 0.0, None),
        ("sampled", eval_samples, sample_temperature, top_k),
    ]
    for mode_name, repeats, temp, mode_top_k in modes:
        args_ns = SimpleNamespace(
            seq_len=seq_len,
            max_new_tokens=max_new_tokens,
            temperature=temp,
            top_k=mode_top_k,
            amp=amp,
            verifier="gsm8k",
            rollout_batch_size=rollout_batch_size,
            rollout_left_pad=True,
            record_generated_tokens=True,
        )
        t0 = time.monotonic()
        raw_records = sample(model, rows, repeats, args_ns, seed, verifier="gsm8k")
        elapsed = time.monotonic() - t0
        enriched_records = enrich_sample_records(rows, raw_records)
        samples_file = Path(f"{output_prefix}.{mode_name}.samples.jsonl")
        _write_jsonl(samples_file, enriched_records)

        scores = question_scores(rows, enriched_records, repeats)
        for i, score in enumerate(scores):
            group = enriched_records[i * repeats : (i + 1) * repeats]
            if [r["id"] for r in group] != [score["id"]] * repeats:
                raise RuntimeError("Incomplete or reordered responses in evaluation")
            score["no_eos"] = sum(r["result"] == "no_eos" for r in group)
            score["unparseable"] = sum(r["result"] == "unparseable" for r in group)
            score["too_long"] = sum(r["result"] == "too_long" for r in group)
            score["wrong"] = sum(r["result"] == "wrong" for r in group)
            score["tokens"] = sum(r["generated_tokens"] for r in group)
            if gold_losses_list is not None:
                score["nll_sum"], score["gold_tokens"] = gold_losses_list[i]

        by_family: dict[str, Any] = {}
        for fam in sorted({s["family"] for s in scores}):
            fam_scores = [s for s in scores if s["family"] == fam]
            by_family[fam] = metrics(fam_scores)

        gen_lens = [r["generated_tokens"] for r in enriched_records]
        doc[mode_name] = {
            "samples_file": str(samples_file.resolve()),
            "samples_sha256": file_sha256(samples_file),
            "repeats": repeats,
            "temperature": temp,
            "top_k": mode_top_k,
            "seed": seed,
            "metrics": metrics(scores),
            "by_family": by_family,
            "counts": count_results(enriched_records),
            "total_generated_tokens": int(sum(gen_lens)),
            "mean_generated_tokens": float(sum(gen_lens) / max(1, len(gen_lens))),
            "p90_generated_tokens": int(np.quantile(gen_lens, 0.90)) if gen_lens else 0,
            "seconds": round(elapsed, 4),
            "scores": scores,
        }

    doc["elapsed_seconds"] = round(time.monotonic() - t_start, 4)
    if device.type == "cuda":
        doc["peak_mib"] = round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)

    json_path = Path(f"{output_prefix}.json")
    json_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return doc


def _extract_paired_rows(doc: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    sampled_scores = doc["sampled"]["scores"]
    greedy_scores = doc["greedy"]["scores"]
    for s, g in zip(sampled_scores, greedy_scores, strict=True):
        if s["id"] != g["id"] or s["id"] in result:
            raise ValueError("mismatched or duplicate question IDs between sampled and greedy scores")
        k = int(s["samples"])
        entry = {
            "family": s["family"],
            "pass1": float(s["correct"]) / float(k),
            "pass_k": float(s["correct"] > 0),
            "greedy": float(g["correct"]),
            "no_eos": float(s.get("no_eos", 0)) / float(k),
            "tokens": float(s.get("tokens", 0)) / float(k),
            "nll_sum": float(s["nll_sum"]) if "nll_sum" in s else None,
            "gold_tokens": int(s["gold_tokens"]) if "gold_tokens" in s else 0,
        }
        result[s["id"]] = entry
    return result


def stratified_paired_bootstrap(
    base_doc: Mapping[str, Any],
    cand_doc: Mapping[str, Any],
    *,
    draws: int = DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Stratified question-cluster paired bootstrap (`candidate - baseline`) by `family`."""
    if base_doc.get("split_sha256") != cand_doc.get("split_sha256"):
        raise ValueError("cannot pair evaluations from different split SHA-256 digests")
    a = _extract_paired_rows(base_doc)
    b = _extract_paired_rows(cand_doc)
    if a.keys() != b.keys():
        raise ValueError("question ID sets differ between baseline and candidate")

    has_nll = all(a[q]["nll_sum"] is not None and b[q]["nll_sum"] is not None for q in a)
    families: dict[str, list[str]] = {}
    for qid in sorted(a):
        if a[qid]["family"] != b[qid]["family"]:
            raise ValueError(f"family mismatch on {qid}")
        if has_nll and a[qid]["gold_tokens"] != b[qid]["gold_tokens"]:
            raise ValueError(f"gold_tokens mismatch on {qid}")
        families.setdefault(a[qid]["family"], []).append(qid)
    rng = np.random.default_rng(seed)

    # Pre-draw stratified question indices per family so all metrics share identical bootstrap draws.
    ordered_fams = sorted(families)
    fam_indices: dict[str, np.ndarray] = {}
    for fam in ordered_fams:
        n_f = len(families[fam])
        fam_indices[fam] = rng.integers(n_f, size=(draws, n_f))

    def _summarize_subset(subset_fams: Sequence[str]) -> dict[str, Any]:
        sub_qids = [q for fam in subset_fams for q in families[fam]]
        n_total = len(sub_qids)
        out: dict[str, Any] = {"n": n_total}
        for field in ("pass1", "pass_k", "greedy", "no_eos", "tokens"):
            deltas_all = []
            boot_sum = np.zeros(draws, dtype=np.float64)
            for fam in subset_fams:
                qids = families[fam]
                d = np.array([b[q][field] - a[q][field] for q in qids], dtype=np.float64)
                deltas_all.append(d)
                boot_sum += d[fam_indices[fam]].sum(axis=1)
            obs = float(np.concatenate(deltas_all).mean())
            boot_vals = boot_sum / float(n_total)
            out[field] = {
                "delta": obs,
                "ci95": [float(np.quantile(boot_vals, 0.025)), float(np.quantile(boot_vals, 0.975))],
            }
        if has_nll:
            num_all = []
            den_all = []
            boot_num = np.zeros(draws, dtype=np.float64)
            boot_den = np.zeros(draws, dtype=np.float64)
            for fam in subset_fams:
                qids = families[fam]
                dn = np.array([b[q]["nll_sum"] - a[q]["nll_sum"] for q in qids], dtype=np.float64)
                wt = np.array([a[q]["gold_tokens"] for q in qids], dtype=np.float64)
                num_all.append(dn)
                den_all.append(wt)
                boot_num += dn[fam_indices[fam]].sum(axis=1)
                boot_den += wt[fam_indices[fam]].sum(axis=1)
            obs_nll = float(np.concatenate(num_all).sum() / np.concatenate(den_all).sum())
            boot_nll = boot_num / boot_den
            out["gold_nll"] = {
                "delta": obs_nll,
                "ci95": [float(np.quantile(boot_nll, 0.025)), float(np.quantile(boot_nll, 0.975))],
            }
        return out

    report: dict[str, Any] = {
        "draws": draws,
        "seed": seed,
        "direction": "candidate_minus_baseline",
        "all": _summarize_subset(ordered_fams),
        "by_family": {fam: _summarize_subset([fam]) for fam in ordered_fams},
    }
    return report


def e1_decomposition(
    questions: Sequence[Mapping[str, Any]],
    before_samples: Sequence[Mapping[str, Any]],
    after_samples: Sequence[Mapping[str, Any]],
    *,
    repeats: int = 6,
) -> dict[str, Any]:
    """PR #8 E1 exact per-question coverage/stability/truncation decomposition & 7x7 transition matrix."""
    ids = [q["id"] for q in questions]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("empty question list or duplicate question IDs")
    expected = {(qid, s) for qid in ids for s in range(repeats)}
    valid_statuses = {"correct", "wrong", "no_eos", "too_long", "unparseable"}

    def _tally(rows: Sequence[Mapping[str, Any]], label: str):
        seen: set[tuple[str, int]] = set()
        hits: Counter[str] = Counter()
        counts: Counter[str] = Counter()
        gen_tokens: list[int] = []
        for row in rows:
            key = (row["id"], row["sample"])
            if type(key[1]) is not int or key not in expected or key in seen:
                raise ValueError(f"{label}: unexpected or duplicate sample key {key}")
            status = row["result"]
            if status not in valid_statuses:
                raise ValueError(f"{label}: unknown result status {status!r}")
            seen.add(key)
            hits[key[0]] += int(status == "correct")
            counts[status] += 1
            if "generated_tokens" in row:
                gen_tokens.append(int(row["generated_tokens"]))
        if seen != expected:
            raise ValueError(f"{label}: missing {len(expected - seen)} samples")
        return hits, dict(sorted(counts.items())), gen_tokens

    a_hits, a_counts, a_lens = _tally(before_samples, "before")
    b_hits, b_counts, b_lens = _tally(after_samples, "after")

    new_q = [q for q in ids if a_hits[q] == 0 < b_hits[q]]
    lost_q = [q for q in ids if b_hits[q] == 0 < a_hits[q]]
    common_q = [q for q in ids if a_hits[q] > 0 and b_hits[q] > 0]
    neither_q = [q for q in ids if a_hits[q] == 0 and b_hits[q] == 0]

    delta_new = sum(b_hits[q] for q in new_q)
    delta_lost = -sum(a_hits[q] for q in lost_q)
    delta_common = sum(b_hits[q] - a_hits[q] for q in common_q)
    total_delta = sum(b_hits.values()) - sum(a_hits.values())
    if delta_new + delta_lost + delta_common != total_delta:
        raise RuntimeError("E1 accounting identity violated")

    matrix = [[0] * (repeats + 1) for _ in range(repeats + 1)]
    for q in ids:
        matrix[a_hits[q]][b_hits[q]] += 1

    def _bucket(c: int) -> str:
        if c == 0:
            return "0"
        if c <= 2:
            return "1-2"
        if c <= 4:
            return "3-4"
        return "5-6"

    bucket_names = ("0", "1-2", "3-4", "5-6")
    bucket_matrix = {ba: {bb: 0 for bb in bucket_names} for ba in bucket_names}
    for q in ids:
        bucket_matrix[_bucket(a_hits[q])][_bucket(b_hits[q])] += 1

    total_attempts = len(ids) * repeats
    return {
        "num_questions": len(ids),
        "repeats": repeats,
        "total_attempts": total_attempts,
        "before_counts": a_counts,
        "after_counts": b_counts,
        "before_pass1": sum(a_hits.values()) / total_attempts,
        "after_pass1": sum(b_hits.values()) / total_attempts,
        "before_pass_k": sum(a_hits[q] > 0 for q in ids) / len(ids),
        "after_pass_k": sum(b_hits[q] > 0 for q in ids) / len(ids),
        "before_mean_tokens": sum(a_lens) / len(a_lens) if a_lens else None,
        "after_mean_tokens": sum(b_lens) / len(b_lens) if b_lens else None,
        "new_solvable_questions": len(new_q),
        "lost_solvable_questions": len(lost_q),
        "common_solvable_questions": len(common_q),
        "neither_solvable_questions": len(neither_q),
        "net_solvable_delta": len(new_q) - len(lost_q),
        "correct_hits_delta": {
            "total": total_delta,
            "from_new_solvable": delta_new,
            "from_lost_solvable": delta_lost,
            "from_common_solvable": delta_common,
            "identity_verified": (delta_new + delta_lost + delta_common == total_delta),
        },
        "full_hit_regressed_questions": sum(a_hits[q] == repeats and b_hits[q] < repeats for q in ids),
        "transition_matrix_full": matrix,
        "transition_matrix_buckets": bucket_matrix,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--amp", choices=("none", "bf16", "fp16"), default="bf16")
    parser.add_argument("--seq-len", type=int, default=384)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--eval-samples", type=int, default=6)
    parser.add_argument("--sample-temperature", type=float, default=0.6)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--rollout-batch-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=10042)
    parser.add_argument("--skip-gold-nll", action="store_true", default=False)
    parser.add_argument("--allow-confirm-unlock", action="store_true", default=False)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    _guard_not_locked_confirm(args.split, allow_confirm_unlock=args.allow_confirm_unlock)
    rows = _read_jsonl_strict(args.split)
    model = HFCausalLM.from_pretrained(
        args.checkpoint,
        device=args.device,
        amp=args.amp,
        frozen=True,
        use_kernels=False,
    ).eval()
    doc = evaluate_model_on_split(
        model,
        rows,
        split_path=args.split,
        checkpoint_path=args.checkpoint,
        output_prefix=args.output_prefix,
        seq_len=args.seq_len,
        max_new_tokens=args.max_new_tokens,
        eval_samples=args.eval_samples,
        sample_temperature=args.sample_temperature,
        top_k=args.top_k,
        rollout_batch_size=args.rollout_batch_size,
        seed=args.seed,
        amp=args.amp,
        compute_gold_nll=not args.skip_gold_nll,
        allow_confirm_unlock=args.allow_confirm_unlock,
    )
    print(json.dumps({
        "output_prefix": str(args.output_prefix),
        "gold_nll": doc["gold_nll"],
        "greedy_pass1": doc["greedy"]["metrics"]["pass@1"],
        "sampled_pass1": doc["sampled"]["metrics"]["pass@1"],
        "sampled_pass_k": doc["sampled"]["metrics"].get(f"pass@{args.eval_samples}"),
        "sampled_counts": doc["sampled"]["counts"],
        "elapsed_seconds": doc["elapsed_seconds"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
