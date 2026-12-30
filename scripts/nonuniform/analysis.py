"""Check the physical budgets and replay the signed allocation and paired dev analysis."""
import argparse
from collections import Counter
import csv
import math
from pathlib import Path

import torch

from scripts.depth_width.analysis import DRAWS, SEED
from scripts.ffn_only.analysis import audit_eval, audit_training, effects, gain_difference
from scripts.nonuniform.allocate import allocate
from scripts.nonuniform.prepare import BUDGET, PARAMETERS, WIDTHS, read, write
from scripts.nonuniform.study import check_lock
from scripts.progressive.analysis import train_order
from src.contracts import file_sha256
from src.datasets.gsm8k import _read_jsonl_strict
from src.models.hf_model import hf_checkpoint_manifest
from src.models.qwen35_surgery import channel_map


def check_disk(path, digest, widths):
    """Inspect physical tensors, independent of the model's declared parameter count."""
    from safetensors import safe_open

    files = hf_checkpoint_manifest(path)
    config = read(path / "config.json")
    if (files["sha256"] != digest or files["nano_checkpoint"]["sha256"] != digest
            or config.get("ffn_intermediate_sizes", [config["intermediate_size"]] * 24) != widths):
        raise ValueError(f"Wrong checkpoint or width metadata: {path}")
    with safe_open(path / "model.safetensors", framework="pt") as f:
        shapes = {k: f.get_slice(k).get_shape() for k in f.keys()}
    total = sum(math.prod(shape) for shape in shapes.values())
    if total != PARAMETERS or sum(widths) != BUDGET:
        raise ValueError("Unexpected physical parameter count")
    for i, w in enumerate(widths):
        for name in ("gate", "up", "down"):
            if shapes[f"model.layers.{i}.mlp.{name}_proj.weight"] != (
                    [1024, w] if name == "down" else [w, 1024]):
                raise ValueError(f"Wrong physical shape at layer {i}")
    return dict(parameters=total, tensors=len(shapes), sha256=digest,
                model_sha256=files["files_sha256"]["model.safetensors"])


def allocation_table(cal, out):
    curves = [{int(w): d for w, d in row.items()} for row in cal["delta_nll"]]
    if (len(curves) != 24 or any(sorted(row) != list(WIDTHS) or row[3584] != 0 for row in curves)
            or allocate(curves, 3072) != cal["solution"]):
        raise ValueError("Could not reproduce the locked allocation")
    with (out / "layers.csv").open("x", newline="") as f:
        table = csv.writer(f)
        table.writerow(["layer", "attention", "A_width", "B_width", "B_removed", "B_minus_A",
                        *[f"delta_nll_{w}" for w in WIDTHS], "B_minus_A_delta_nll"])
        for i, row in enumerate(curves):
            w = cal["solution"]["B"][i]
            table.writerow([i, "full" if i % 4 == 3 else "linear", 3072, w, 3584-w, w-3072,
                            *[row[n] for n in WIDTHS], row[w]-row[3072]])


def verify_nll(doc):
    rows = doc["sampled"]["scores"]
    total = sum(s["gold_tokens"] for s in rows)
    if total != doc["gold_tokens"] or sum(s["nll_sum"] for s in rows) / total != doc["gold_nll"]:
        raise ValueError("Inconsistent dev NLL")


def greedy_transitions(a, b):
    """Distinguish a change in truncation from a change in correct answers."""
    def group(q):
        return "no_eos" if q["no_eos"] else "correct" if q["correct"] else "other"

    right = {q["id"]: q for q in b["greedy"]["scores"]}
    counts = {"all": Counter(), "complex": Counter()}
    for left in a["greedy"]["scores"]:
        key = group(left) + "_to_" + group(right[left["id"]])
        counts["all"][key] += 1
        if left["family"].endswith("_complex"):
            counts["complex"][key] += 1
    return counts


def analyze(prev, out):
    check_lock(out)
    cal = read(out / "calibration.json")
    sol = cal["solution"]
    scores = torch.load(prev / "importance.pt", map_location="cpu", weights_only=True)
    manifest = read(out / "splits/manifest.json")
    dev_path = out / "splits/dev.jsonl"
    dev, sha = _read_jsonl_strict(dev_path), file_sha256(dev_path)
    if sha != manifest["files"]["dev.jsonl"] or file_sha256(prev / "importance.pt") != manifest["importance_sha256"]:
        raise ValueError("Wrong data or channel scores")
    orig = out / "original"
    ref = audit_eval(orig, "pre", manifest["checkpoints"]["seed"]["sha256"],
                     read(orig / "mapping.json"), dev, sha)
    verify_nll(ref)
    previous = prev / "3072/opd"
    cfg = read(previous / "opd_config.json")
    order = train_order(_read_jsonl_strict(previous / "metrics.jsonl"))
    docs, traces, arms = {}, {}, {}
    for arm in ("A", "B"):
        folder = out / arm
        m = read(folder / "mapping.json")
        widths = sol[arm]
        channels = [channel_map(row, w).tolist() for row, w in zip(scores, widths, strict=True)]
        if (m["widths"] != widths or m["channel_sources"] != channels or m["layer_sources"] != list(range(24))
                or m["seed_sha256"] != manifest["checkpoints"]["seed"]["sha256"]
                or m["structure"]["parameters"] != PARAMETERS or m["zeroed_parameters"] or m["rescaled_parameters"]):
            raise ValueError(f"Unexpected surgery: {arm}")
        digest, budget, traces[arm] = audit_training(folder, m, manifest, cfg, order)
        pre = audit_eval(folder, "pre", m["checkpoint_sha256"], m, dev, sha)
        post = audit_eval(folder, "post", digest, m, dev, sha)
        verify_nll(pre)
        verify_nll(post)
        docs[arm] = pre, post
        before = check_disk(folder / "checkpoint", pre["sha256"], widths)
        after = check_disk(folder / "opd/checkpoint", post["sha256"], widths)
        if before["model_sha256"] == after["model_sha256"]:
            raise ValueError("No student weight update")
        joint = m["train64_nll"] - cal["baseline_nll"]
        arms[arm] = dict(tokens_and_cost=budget, disk_pre=before, disk_post=after,
                         actual_train64_delta=joint, residual_vs_additive=joint-sol["objective_"+arm],
                         initial=effects(ref, pre), recovery=effects(pre, post), post_vs_seed=effects(ref, post))
    different = sum(a != b for a, b in zip(traces["A"], traces["B"], strict=True))
    if not different:
        raise ValueError("Student responses identical for all steps")
    # Check the archival control only after all current checkpoints have been scored.
    prior = read(prev / "3072/dev_pre.json")
    control = docs["A"][0]
    history = dict(
        same_initial_weights=arms["A"]["disk_pre"]["model_sha256"] ==
        read(prev / "3072/checkpoint/nano_checkpoint.json")["files_sha256"]["model.safetensors"],
        same_initial_dev=all(control[k]["scores"] == prior[k]["scores"] for k in ("greedy", "sampled")),
        matching_student_steps=[r["step"] for r in _read_jsonl_strict(previous / "metrics.jsonl")
                                if r["split"] == "train" and r["student_responses_sha256"] == traces["A"][r["step"]-1]])
    stats = dict(draws=DRAWS, seed=SEED, arms=arms, teacher_sha256=cfg["teacher"]["weights_sha256"],
                 lock_sha256=file_sha256(out / "lock.json"), matched_order_lr_teacher_replay=True,
                 different_student_steps=different, historical_uniform_check=history, direction="B-A",
                 pre=effects(docs["A"][0], docs["B"][0]), post=effects(docs["A"][1], docs["B"][1]),
                 pass1_gain_difference=gain_difference(docs["A"], docs["B"]))
    allocation_table(cal, out)
    write(out / "greedy_transitions.json", {
        phase: greedy_transitions(docs["A"][i], docs["B"][i]) for i, phase in enumerate(("pre", "post"))})
    write(out / "comparison.json", stats)
    print("Paired pass@1", stats["pre"]["all"]["pass1"], stats["post"]["all"]["pass1"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("prev", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    analyze(**vars(parser.parse_args()))
