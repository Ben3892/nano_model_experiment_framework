"""Authenticate the prior experiment and fix the three nested channel maps on CPU."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import torch

from scripts.depth_width.prepare import check_splits
from scripts.progressive.prepare import ARCHIVE_SHA, read, write
from src.contracts import file_sha256, manifest_sha256
from src.datasets.gsm8k import _read_jsonl_strict
from src.models.hf_model import hf_checkpoint_manifest
from src.models.qwen35_surgery import channel_map

WIDTHS = (3584, 3072, 2560)


def nested_maps(scores, widths, deep):
    """Ignore inserted copies when matching source IDs in the historical deep arm."""
    if (scores.ndim != 2 or widths[0] != scores.shape[1] or not torch.isfinite(scores).all()
            or (scores < 0).any() or any(a <= b for a, b in zip(widths, widths[1:]))):
        raise ValueError("Invalid scores or widths")
    maps = {w: [channel_map(row, w).tolist() for row in scores] for w in widths}
    for large, small in zip(widths, widths[1:]):
        if any(not set(y) < set(x) for x, y in zip(maps[large], maps[small], strict=True)):
            raise ValueError("Channels are not nested")
    orig = [(j, ids) for i, (j, ids) in enumerate(zip(
        deep["layer_sources"], deep["channel_sources"], strict=True))
        if i not in deep["zero_residual_layers"]]
    if orig != list(enumerate(maps[widths[-1]])):
        raise ValueError("Historical deep mapping differs on original layers")
    return maps


def prepare(old, data, out):
    index = old / "evidence.sha256"
    if file_sha256(index) != ARCHIVE_SHA:
        raise ValueError("Unexpected archive")
    expected = {line[66:]: line[:64] for line in index.read_text().splitlines()}
    for key in ("seed/checkpoint/nano_checkpoint.json", "teacher/checkpoint/nano_checkpoint.json",
                "splits/manifest.json", "calibration.json", "deep/mapping.json",
                "original/opd/opd_config.json", "original/opd/metrics.jsonl"):
        if file_sha256(old / key) != expected[key]:
            raise ValueError(f"Changed evidence {key}")
    records = {}
    for name, step in (("seed", 36), ("teacher", 74)):
        m = hf_checkpoint_manifest(old / name / "checkpoint")
        meta = m["nano_checkpoint"]
        if (m["sha256"] != meta["sha256"] or meta["step"] != step or meta["stage"] != "sft"
                or m["files_sha256"] != meta["files_sha256"]):
            raise ValueError(f"Invalid checkpoint {name}")
        records[name] = {k: meta[k] for k in ("sha256", "step", "tokenizer_sha256")}
        print(name, records[name])
    deep = read(old / "deep/mapping.json")
    if (records["seed"]["tokenizer_sha256"] != records["teacher"]["tokenizer_sha256"]
            or deep["seed_sha256"] != records["seed"]["sha256"]):
        raise ValueError("Seed or vocabulary mismatch")

    manifest = read(old / "splits/manifest.json")
    groups = {}
    for name, sha in manifest["exp_d"].items():
        if file_sha256(data / name) != sha:
            raise ValueError(f"Changed Exp D file {name}")
        split = Path(name).stem
        groups[split] = _read_jsonl_strict(data / name)
        if len(groups[split]) != manifest["sizes"][split]:
            raise ValueError(split)
    dev = old / "splits/dev.jsonl"
    if (file_sha256(dev) != manifest["files"][dev.name]
            or [r["prompt"] for r in _read_jsonl_strict(dev)] != [r["prompt"] for r in groups["dev"]]):
        raise ValueError("Dev file mismatch")
    cal = read(old / "calibration.json")
    scores = torch.load(old / "importance.pt", map_location="cpu", weights_only=True)
    if (cal["train_sha256"] != manifest["exp_d"]["sft_train.jsonl"] or cal["row_count"] != 64
            or cal["selection"] != "first 64, source order" or scores.shape != (24, 3584)):
        raise ValueError("Unexpected calibration source")
    maps = nested_maps(scores, WIDTHS, deep)
    # The old index covers calibration.json and the deep map but omits importance.pt.
    # Pin the observed digest and require independent score reproduction on the GPU.
    evidence = dict(archive_sha256=ARCHIVE_SHA, checkpoints=records, exp_d=manifest["exp_d"],
                    overlap=check_splits(groups), files={dev.name: file_sha256(dev)},
                    historical_deep_map=deep["mapping_sha256"], original_layers_matched=24,
                    importance_sha256=file_sha256(old / "importance.pt"),
                    channel_sha256={str(w): manifest_sha256({"ids": maps[w]}) for w in WIDTHS})
    splits = out / "splits"
    splits.mkdir(parents=True)
    shutil.copyfile(dev, splits / dev.name)
    write(splits / "manifest.json", evidence)
    print("Verified", len(groups), "disjoint splits, 24 nested maps and historical deep alignment")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("old", "data", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    prepare(**vars(parser.parse_args()))
