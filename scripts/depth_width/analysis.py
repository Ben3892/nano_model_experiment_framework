"""Validate controlled budgets, lock the dev decision, and report paired uncertainty."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from src.contracts import file_sha256
from src.datasets.gsm8k import _read_jsonl_strict
from src.models.qwen35_surgery import CANDIDATES

DRAWS = 10_000
SEED = 42


def read(path):
    return json.loads(path.read_text())


def paired(base, candidate, draws=DRAWS, seed=SEED):
    """Cluster resampling: keep all six attempts for each sampled question together."""
    fields = ("pass1", "pass6", "greedy", "no_eos", "nll_sum", "gold_tokens")

    def rows(doc):
        result = {}
        for s, g in zip(doc["sampled"]["scores"], doc["greedy"]["scores"], strict=True):
            if s["samples"] != 6 or g["samples"] != 1 or s["id"] != g["id"] or s["id"] in result:
                raise ValueError("Invalid paired sample")
            result[s["id"]] = (s["family"], (s["correct"] / 6, float(s["correct"] > 0),
                                            g["correct"], s["no_eos"] / 6, s["nll_sum"], s["gold_tokens"]))
        return result

    a, b = rows(base), rows(candidate)
    if (base["split_sha256"] != candidate["split_sha256"] or a.keys() != b.keys()
            or any(a[k][0] != b[k][0] or a[k][1][-1] != b[k][1][-1] for k in a)):
        raise ValueError("Cannot compare scores from different questions")
    rng = np.random.default_rng(seed)
    report = {}
    for group in ("all", "complex"):
        ids = [k for k in a if group == "all" or a[k][0].endswith("_complex")]
        if not ids:
            raise ValueError("Empty stratum")
        idx = rng.integers(len(ids), size=(draws, len(ids)))
        differences = np.array([b[k][1] for k in ids]) - np.array([a[k][1] for k in ids])
        weights = np.array([a[k][1][-1] for k in ids])
        estimates = {}
        for field, delta in zip(fields[:-1], differences.T[:-1], strict=True):
            if field == "nll_sum":
                field = "gold_nll"
                value = delta.sum() / weights.sum()
                simulated = delta[idx].sum(1) / weights[idx].sum(1)
            else:
                value = delta.mean()
                simulated = delta[idx].mean(1)
            estimates[field] = {"delta": float(value), "ci95": np.quantile(simulated, [.025, .975]).tolist()}
        report[group] = {"n": len(ids), **estimates}
    return report


def rank(scores):
    """Sort by integer successes (1200 attempts), then greedy, retaining input order on ties."""
    order = sorted(CANDIDATES, key=lambda k: (scores[k]["sampled"], scores[k]["greedy"]), reverse=True)
    return order[0], next(k for k in order if k != "original")


def audit(out):
    seed_sha = read(out / "seed/summary.json")["checkpoint_ref"]["sha256"]
    teacher_sha = read(out / "teacher/summary.json")["checkpoint_ref"]["sha256"]
    splits = read(out / "splits/manifest.json")
    teachers, alignments, structures, initial = set(), set(), set(), set()
    common = None
    responses = {}
    evidence = {}
    for name in CANDIDATES:
        arm = out / name
        mapping = read(arm / "mapping.json")
        summary = read(arm / "opd/summary.json")
        config = read(arm / "opd/opd_config.json")
        steps = [s for s in _read_jsonl_strict(arm / "opd/metrics.jsonl") if s["split"] == "train"]
        init = mapping["checkpoint_sha256"]
        if not (mapping["seed_sha256"] == seed_sha and summary["student"]["init_checkpoint_ref"]["sha256"] == init
                and summary["teacher"]["checkpoint_ref"]["sha256"] == teacher_sha
                and summary["extra"]["teacher_weights_unchanged"] and summary["teacher"]["frozen"]
                and summary["tokenizer_alignment"]["mode"] == "exact_vocab"
                and [r["step"] for r in steps] == list(range(1, 61))
                and all(s["student_init_sha256"] == init and s["student_trajectories"] == 8
                        and s["teacher_trajectories"] == 8 and s["anchor_tokens"] > 0
                        and s["supervised_tokens"] == s["student_generated_tokens"] + s["teacher_generated_tokens"]
                        for s in steps)):
            raise ValueError(f"Checkpoint or budget mismatch for {name}")
        for phase, sha in (("pre", init), ("post", summary["checkpoint"]["sha256"])):
            doc = read(arm / f"dev_{phase}.json")
            if not (doc["split_sha256"] == splits["files"]["dev.jsonl"] and doc["sha256"] == sha
                    and doc["structure"] == mapping["structure"] and len(doc["sampled"]["scores"]) == 200):
                raise ValueError("Unexpected dev checkpoint, layout or data")
        order = [config["training"], config["trajectory_source"], config["distillation_loss"],
                 [(r["data_order_sha256"], r["lr"], r["anchor_tokens"]) for r in steps]]
        if common is not None and common != order:
            raise ValueError("Prompt order, replay, LR or budgets differ across arms")
        common = order
        teachers.add(summary["teacher"]["weights_sha256"])
        alignments.add(summary["tokenizer_alignment"]["vocab_sha256"])
        structures.add(mapping["structure"]["sha256"])
        initial.add(init)
        responses[name] = [r["student_responses_sha256"] for r in steps]
        evidence[name] = {field: sum(s[field] for s in steps) for field in
                          ("student_generated_tokens", "teacher_generated_tokens", "prompt_tokens",
                           "anchor_tokens", "supervised_tokens", "rollout_seconds", "step_seconds")}
    if len(teachers) != 1 or len(alignments) != 1 or len(initial) != 3 or len(structures) != 3:
        raise ValueError("Inconsistent teacher/vocabulary or reused student")
    for i, a in enumerate(CANDIDATES):
        for b in list(CANDIDATES)[i + 1:]:
            if responses[a] == responses[b]:
                raise ValueError(f"Identical student rollouts for {a}, {b}")
    return {"teacher_sha256": teachers.pop(), "vocab_sha256": alignments.pop(),
            "matched_order_lr_anchor": True, "budget": evidence}


def lock(out):
    evidence = audit(out)
    docs = {k: read(out / k / "dev_post.json") for k in CANDIDATES}
    scores = {k: {mode: sum(r["correct"] for r in d[mode]["scores"]) for mode in ("sampled", "greedy")}
              for k, d in docs.items()}
    best, variant = rank(scores)
    selection = {
        "utc": datetime.now(timezone.utc).isoformat(), "dev_winner": best,
        "best_variant": variant, "successes": scores,
        "rule": "post-OPD dev sampled pass@1, then greedy, then original/shallow/deep",
        "checkpoints": {k: doc["sha256"] for k, doc in docs.items()},
        "dev_files": {k: file_sha256(out / k / "dev_post.json") for k in docs},
        "final_sha256": read(out / "splits/manifest.json")["files"]["final.jsonl"], **evidence,
    }
    with (out / "selection.json").open("x") as f:
        json.dump(selection, f, indent=2, allow_nan=False)
    print(variant)


def compare(out):
    selection = read(out / "selection.json")
    report = {"seed": SEED, "draws": DRAWS, "direction": "candidate minus reference"}
    for phase in ("pre", "post"):
        base = read(out / "original" / f"dev_{phase}.json")
        for name in ("shallow", "deep"):
            report[f"dev_{phase}_{name}_vs_original"] = paired(base, read(out / name / f"dev_{phase}.json"))
    for name in CANDIDATES:
        if selection["dev_files"][name] != file_sha256(out / name / "dev_post.json"):
            raise ValueError("Dev evidence changed since selection")
        report[f"dev_{name}_post_vs_pre"] = paired(read(out / name / "dev_pre.json"), read(out / name / "dev_post.json"))
    finals = []
    for name in ("original", selection["best_variant"]):
        doc = read(out / name / "final_post.json")
        if (doc["selection_sha256"] != file_sha256(out / "selection.json")
                or doc["sha256"] != selection["checkpoints"][name]
                or doc["split_sha256"] != selection["final_sha256"]):
            raise ValueError("Holdout does not match selection lock")
        finals.append(doc)
    report["final_variant_vs_original"] = paired(*finals)
    (out / "paired.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("lock", "compare"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    (lock if args.action == "lock" else compare)(args.out)
