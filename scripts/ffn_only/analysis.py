"""Audit single-variable controls and compute paired effects for the 24-layer sweep."""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from scripts.depth_width.analysis import DRAWS, SEED, paired
from scripts.ffn_only.prepare import WIDTHS, read, write
from scripts.progressive.analysis import audit_responses, train_order
from src.contracts import file_sha256, manifest_sha256
from src.datasets.gsm8k import _read_jsonl_strict


def bootstrap_delta(values, rng):
    values = np.asarray(values, dtype=np.float64)
    indices = rng.integers(len(values), size=(DRAWS, len(values)))
    return dict(delta=float(values.mean()), ci95=np.quantile(
        values[indices].mean(axis=1), [.025, .975]).tolist())


def effects(a, b):
    stats = paired(a, b)
    rng = np.random.default_rng(SEED)
    right = {r["id"]: r["no_eos"] for r in b["greedy"]["scores"]}
    for group, results in stats.items():
        results["greedy_no_eos"] = bootstrap_delta([
            right[q["id"]] - q["no_eos"] for q in a["greedy"]["scores"]
            if group == "all" or q["family"].endswith("_complex")], rng)
    return stats


def gain_difference(base, arm):
    """Difference in pass@1 gains. Resample the same question in all four cells."""
    def delta(pair):
        before, after = pair
        left = {r["id"]: r["correct"] for r in before["sampled"]["scores"]}
        return {r["id"]: r["correct"] - left[r["id"]] for r in after["sampled"]["scores"]}

    x, y = delta(base), delta(arm)
    if x.keys() != y.keys():
        raise ValueError("Mismatched gain cohorts")
    return bootstrap_delta([(y[i] - x[i]) / 6 for i in x], np.random.default_rng(SEED))


def audit_eval(folder, phase, digest, mapping, dev, dev_sha):
    doc = read(folder / f"dev_{phase}.json")
    if (doc["split_sha256"] != dev_sha or doc["sha256"] != digest or doc["phase"] != phase
            or doc["structure"] != mapping["structure"] or doc["split"] != "dev"):
        raise ValueError("Wrong split, model, phase or weights")
    for mode, t, k, n in (("sampled", .6, 40, 6), ("greedy", 0., None, 1)):
        run = doc[mode]
        cfg = run["config"]
        if not (run["seed"] == 10042 and run["repeats"] == n and len(run["scores"]) == 200
                and cfg["temperature"] == t and cfg["top_k"] == k
                and cfg["max_new_tokens"] == 192 and cfg["verifier"] == "gsm8k"):
            raise ValueError("Changed dev protocol")
        audit_responses(dev, folder / f"dev_{phase}_{mode}.jsonl", run)
    if [doc["fixed_decode"][k] for k in ("batch", "prefix", "generated")] != [32, 48, 64]:
        raise ValueError("Changed throughput protocol")
    return doc


def audit_training(folder, mapping, manifest, reference, order):
    opd = folder / "opd"
    cfg = read(opd / "opd_config.json")
    summary = read(opd / "summary.json")
    log = _read_jsonl_strict(opd / "metrics.jsonl")
    rows = [r for r in log if r["split"] == "train"]
    if (len(log) != 62 or train_order(log) != order or [r["step"] for r in rows] != list(range(1, 61))
            or [r["step"] for r in log if r["split"] == "valid"] != [0, 60]):
        raise ValueError(f"Inconsistent LR, replay, teacher responses, order or steps at {folder}")
    for key in ("training", "distillation_loss", "trajectory_source", "tokenizer_alignment",
                "device_placement"):
        if cfg[key] != reference[key]:
            raise ValueError(f"Different training config: {key}")
    if not (summary["steps"] == 60 and summary["extra"]["teacher_weights_unchanged"]
            and summary["teacher"]["frozen"] and summary["teacher"]["weights_sha256"]
            == reference["teacher"]["weights_sha256"]
            and summary["teacher"]["checkpoint_ref"]["sha256"] == manifest["checkpoints"]["teacher"]["sha256"]
            and summary["student"]["init_checkpoint_ref"]["sha256"] == mapping["checkpoint_sha256"]
            and summary["student"]["parameters"] == mapping["structure"]["parameters"]):
        raise ValueError("Teacher, geometry or checkpoint changed")
    for r in rows:
        if not ("schedule" not in r and r["student_init_sha256"] == mapping["checkpoint_sha256"]
                and r["student_trajectories"] == r["teacher_trajectories"] == 8
                and r["replay_trajectories"] == 0 and r["anchor_tokens"] > 0
                and r["supervised_tokens"] == r["student_generated_tokens"] + r["teacher_generated_tokens"]):
            raise ValueError(f"Uncontrolled OPD step {r['step']}")
    budget = {k: sum(r[k] for r in rows) for k in (
        "student_trajectories", "teacher_trajectories", "student_generated_tokens", "teacher_generated_tokens",
        "prompt_tokens", "supervised_tokens", "anchor_tokens", "rollout_seconds", "step_seconds")}
    budget.update(elapsed_seconds=summary["elapsed_seconds"], peak_mib=summary["peak_memory_mb"])
    return summary["checkpoint"]["sha256"], budget, [r["student_responses_sha256"] for r in rows]


def analyze(old, out):
    manifest = read(out / "splits/manifest.json")
    dev_path = out / "splits/dev.jsonl"
    dev_sha = file_sha256(dev_path)
    if dev_sha != manifest["files"]["dev.jsonl"]:
        raise ValueError("Dev data changed")
    dev = _read_jsonl_strict(dev_path)
    ref = old / "original/opd"
    config = read(ref / "opd_config.json")
    order = train_order(_read_jsonl_strict(ref / "metrics.jsonl"))
    arms, traces, docs = {}, {}, {}
    for w in WIDTHS:
        folder = out / str(w)
        m = read(folder / "mapping.json")
        if (m["seed_sha256"] != manifest["checkpoints"]["seed"]["sha256"]
                or m["structure"]["intermediate_size"] != w or m["layer_sources"] != list(range(24))
                or m["zero_residual_layers"] or m["rescaled_parameters"]
                or manifest_sha256({"ids": m["channel_sources"]}) != manifest["channel_sha256"][str(w)]):
            raise ValueError(f"Unexpected transfer at {w}")
        sha, budget, traces[w] = audit_training(folder, m, manifest, config, order)
        pre = audit_eval(folder, "pre", m["checkpoint_sha256"], m, dev, dev_sha)
        post = audit_eval(folder, "post", sha, m, dev, dev_sha)
        docs[w] = (pre, post)
        arms[w] = dict(parameters=m["budget"], tokens_and_cost=budget, recovery=effects(pre, post))
        if w != WIDTHS[0]:
            base = docs[WIDTHS[0]]
            arms[w].update(initial_difference=effects(base[0], pre), post_difference=effects(base[1], post),
                           pass1_gain_difference=gain_difference(base, (pre, post)))
    different = {f"{a}/{b}": sum(x != y for x, y in zip(traces[a], traces[b], strict=True))
                 for a, b in combinations(WIDTHS, 2)}
    if not all(different.values()):
        raise ValueError("Identical student traces across widths")
    result = dict(draws=DRAWS, seed=SEED, reference_width=WIDTHS[0], arms=arms,
                  teacher_sha256=config["teacher"]["weights_sha256"], matched_order_lr_teacher_replay=True,
                  steps_with_different_student_responses=different)
    write(out / "comparison.json", result)
    print("Paired post-OPD pass@1 relative to 3584",
          {w: arms[w]["post_difference"]["all"]["pass1"] for w in WIDTHS[1:]})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--old", type=Path, required=True)
    analyze(**vars(p.parse_args()))
