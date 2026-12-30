"""Audit both full runs and apply the preregistered dev decision."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.depth_width.analysis import DRAWS, SEED, paired
from scripts.progressive.prepare import ARMS, PARAMETERS, read, write
from src.contracts import file_sha256
from src.datasets.gsm8k import _read_jsonl_strict
from src.models.qwen35_progressive import gate_value
from src.rsi.evaluate import count_results, metrics, verify


def thresholds(a, b, lower):
    """Compare counts at the 3 pp and 1 pp boundaries without float rounding."""
    def count(doc, key):
        return sum(q[key] for q in doc["sampled"]["scores"])

    return {
        "pass1_gain_at_least_3pp": count(b, "correct") - count(a, "correct") >= 36,
        "paired_lower_positive": lower > 0,
        "gold_nll_not_higher": b["gold_nll"] <= a["gold_nll"],
        "sampled_no_eos_increase_at_most_1pp": count(b, "no_eos") - count(a, "no_eos") <= 12,
        "throughput_at_least_95pct": b["fixed_decode"]["tokens_per_second"]
        >= 0.95 * a["fixed_decode"]["tokens_per_second"],
    }


def compare(a, b):
    estimates = paired(a, b)
    # Also report the greedy truncation rate, using the same question resamples.
    rng = np.random.default_rng(SEED)
    right = {r["id"]: r["no_eos"] for r in b["greedy"]["scores"]}
    for group, stats in estimates.items():
        delta = np.array([right[r["id"]] - r["no_eos"] for r in a["greedy"]["scores"]
                          if group == "all" or r["family"].endswith("_complex")])
        idx = rng.integers(len(delta), size=(DRAWS, len(delta)))
        stats["greedy_no_eos"] = dict(delta=float(delta.mean()),
                                      ci95=np.quantile(delta[idx].mean(1), [.025, .975]).tolist())
    checks = thresholds(a, b, estimates["all"]["pass1"]["ci95"][0])
    return dict(direction="B-A", draws=DRAWS, seed=SEED, estimates=estimates,
                checks=checks, continue_research=all(checks.values()))


def train_order(rows):
    return [(r["step"], r["lr"], r["data_order_sha256"], r["anchor_tokens"],
             r["teacher_responses_sha256"]) for r in rows if r["split"] == "train"]


def audit_responses(dev, path, run):
    """Re-score saved responses using the recorded EOS status, without re-tokenizing."""
    records = _read_jsonl_strict(path)
    repeats = run["repeats"]
    if len(records) != repeats * len(dev) or count_results(records) != run["counts"]:
        raise ValueError(f"Invalid response counts: {path}")
    for index, (q, score) in enumerate(zip(dev, run["scores"], strict=True)):
        group = records[index * repeats:(index + 1) * repeats]
        for i, row in enumerate(group):
            result = verify(row["response"], q["answer"], row["result"] != "no_eos", "gsm8k")
            if (row["id"], row["sample"], row["result"]) != (q["id"], i, result):
                raise ValueError(f"Unexpected verdict or sample order: {path}")
        if not (score["id"] == q["id"] and score["family"] == q["family"]
                and score["correct"] == sum(r["result"] == "correct" for r in group)
                and score["no_eos"] == sum(r["result"] == "no_eos" for r in group)
                and score["tokens"] == sum(r["generated_tokens"] for r in group)):
            raise ValueError(f"Per-question score mismatch: {path}")
    if (run["metrics"] != metrics(run["scores"])
            or run["complex"] != metrics([q for q in run["scores"] if q["family"].endswith("_complex")])
            or run["tokens"] != sum(r["generated_tokens"] for r in records)):
        raise ValueError(f"Wrong aggregate: {path}")


def audit_arm(out, arm, manifest, reference, order):
    folder = out / arm
    opd = folder / "opd"
    cfg = read(opd / "opd_config.json")
    summary = read(opd / "summary.json")
    rows = _read_jsonl_strict(opd / "metrics.jsonl")
    layout = read(folder / "mapping.json")
    plan = read(folder / "schedule.json")
    doc = read(folder / "dev_post.json")
    for key in ("training", "trajectory_source", "distillation_loss", "tokenizer_alignment",
                "device_placement"):
        if cfg[key] != reference[key]:
            raise ValueError(f"Different training configuration: {key}")
    ckpts = manifest["checkpoints"]
    if not (summary["steps"] == 60 and summary["teacher"]["frozen"]
            and summary["extra"]["teacher_weights_unchanged"]
            and summary["teacher"]["weights_sha256"] == reference["teacher"]["weights_sha256"]
            and summary["teacher"]["checkpoint_ref"]["sha256"] == ckpts["teacher"]["sha256"]
            and summary["student"]["init_checkpoint_ref"]["sha256"] == ckpts["shallow"]["sha256"]
            and plan["checkpoints"] == ckpts and plan["arm"] == arm
            and layout["mapping_sha256"] == plan["mapping_sha256"] == manifest["mapping_sha256"]
            and layout["trainable"] == layout["structure"]["parameters"] == PARAMETERS
            and layout["structure"] == doc["structure"] and doc["sha256"] == summary["checkpoint"]["sha256"]
            and doc["split_sha256"] == manifest["files"]["dev.jsonl"]):
        raise ValueError(f"Checkpoint, teacher, mapping or dev mismatch in {arm}")
    train = [r for r in rows if r["split"] == "train"]
    valid = [r for r in rows if r["split"] == "valid"]
    if (train_order(rows) != order or [r["step"] for r in train] != list(range(1, 61))
            or [r["step"] for r in valid] != [0, 16, 60] or len(rows) != 63):
        raise ValueError(f"Invalid steps, data order, teacher rollouts or replay in {arm}")
    for r in train:
        i = r["step"]
        gate = r["schedule"]
        if not (r["student_init_sha256"] == ckpts["shallow"]["sha256"]
                and r["student_trajectories"] == r["teacher_trajectories"] == 8
                and r["replay_trajectories"] == 0 and r["anchor_tokens"] > 0
                and r["supervised_tokens"] == r["student_generated_tokens"] + r["teacher_generated_tokens"]
                and gate["arm"] == arm and gate["z"] == plan["z"][i - 1] == gate_value(arm, i)):
            raise ValueError(f"Unexpected step {arm}/{i}")
    dev_path = out / "splits/dev.jsonl"
    if file_sha256(dev_path) != doc["split_sha256"]:
        raise ValueError("Changed dev data")
    for mode, temp, k, repeats in (("sampled", .6, 40, 6), ("greedy", 0., None, 1)):
        run = doc[mode]
        config = run["config"]
        if not (run["seed"] == 10042 and run["repeats"] == repeats and len(run["scores"]) == 200
                and config["temperature"] == temp and config["top_k"] == k
                and config["max_new_tokens"] == 192 and config["verifier"] == "gsm8k"):
            raise ValueError(f"Different {mode} evaluation protocol")
        audit_responses(_read_jsonl_strict(dev_path), folder / f"dev_post_{mode}.jsonl", run)
    if [doc["fixed_decode"][k] for k in ("batch", "prefix", "generated")] != [32, 48, 64]:
        raise ValueError("Different throughput protocol")
    budget = {k: sum(row[k] for row in train) for k in (
        "student_trajectories", "teacher_trajectories", "student_generated_tokens", "teacher_generated_tokens",
        "prompt_tokens", "supervised_tokens", "anchor_tokens", "rollout_seconds", "step_seconds")}
    return doc, layout, [r["student_responses_sha256"] for r in train], dict(
        budget=budget, valid=valid, elapsed_seconds=summary["elapsed_seconds"],
        peak_mib=summary["peak_memory_mb"], teacher_sha256=summary["teacher"]["weights_sha256"])


def analyze(old, out):
    manifest = read(out / "splits/manifest.json")
    ref = old / "shallow/opd"
    cfg = read(ref / "opd_config.json")
    order = train_order(_read_jsonl_strict(ref / "metrics.jsonl"))
    a, b = [audit_arm(out, arm, manifest, cfg, order) for arm in ARMS]
    for k in ("structure", "training_init_sha256", "frozen_unchanged_sha256", "training_parameters"):
        if a[1][k] != b[1][k]:
            raise ValueError(f"Initial or frozen weights differ: {k}")
    different = sum(x != y for x, y in zip(a[2], b[2], strict=True))
    if not different or a[0]["sha256"] == b[0]["sha256"]:
        raise ValueError("Identical student trajectories or final weights")
    result = compare(a[0], b[0])
    result.update(A=a[3], B=b[3], different_student_steps=different,
                  matched_order_lr_teacher_replay=True)
    write(out / "comparison.json", result)
    print(result["estimates"]["all"], result["checks"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    analyze(**vars(parser.parse_args()))
