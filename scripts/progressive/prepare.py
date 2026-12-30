"""Verify the archived depth/width study before any A/B GPU work."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import torch

from scripts.depth_width.prepare import check_splits
from src.contracts import file_sha256, manifest_sha256
from src.datasets.gsm8k import _read_jsonl_strict
from src.models.hf_model import hf_checkpoint_manifest

ARCHIVE_SHA = "d942435295b534b774d3a48d613e077eabe2d559bc2a379e2bc3ba54b1013991"
ARMS = ("A", "B")
GROUP = 2
PARAMETERS = 748_017_504


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def verify_projection(old, mapping):
    """Check every retained FP32 tensor against the source, including split down columns."""
    from safetensors import safe_open

    sources = mapping["layer_sources"]
    if sources != [*range(8), *range(12, 24)] or len(mapping["channel_sources"]) != 20:
        raise ValueError("Unexpected layer map")
    with safe_open(old / "seed/checkpoint/model.safetensors", framework="pt") as seed, \
            safe_open(old / "shallow/checkpoint/model.safetensors", framework="pt") as shallow:
        count = 0
        for key in shallow.keys():
            parts = key.split(".")
            if parts[1] == "layers":
                i = int(parts[2])
                parts[2] = str(sources[i])
            source = seed.get_tensor("model.language_model." + ".".join(parts[1:]))
            if ".mlp." in key:
                ids = mapping["channel_sources"][i]
                if (len(ids) != 4864 or ids[:3584] != list(range(3584))
                        or len(set(ids[3584:])) != 1280 or min(ids) < 0 or max(ids) >= 3584):
                    raise ValueError("Invalid widening indices")
                idx = torch.tensor(ids)
                if ".down_proj." in key:
                    source = source.index_select(1, idx) / torch.bincount(idx)[idx]
                else:
                    source = source.index_select(0, idx)
            if not torch.equal(source, shallow.get_tensor(key)):
                raise ValueError(f"Source tensor mismatch at {key}")
            count += source.numel()
        if count != PARAMETERS:
            raise ValueError(f"Unexpected parameter count {count}")
        return len(shallow.keys())


def prepare(old, data, out):
    index = old / "evidence.sha256"
    if file_sha256(index) != ARCHIVE_SHA:
        raise ValueError("Unexpected archive")
    expected = {line[66:]: line[:64] for line in index.read_text().splitlines()}
    for key in ("seed/checkpoint/nano_checkpoint.json", "teacher/checkpoint/nano_checkpoint.json",
                "shallow/checkpoint/nano_checkpoint.json", "splits/manifest.json",
                "shallow/mapping.json", "shallow/opd/opd_config.json", "shallow/opd/metrics.jsonl"):
        if file_sha256(old / key) != expected[key]:
            raise ValueError(f"Changed evidence {key}")
    records = {}
    for name, step in (("seed", 36), ("teacher", 74), ("shallow", 36)):
        m = hf_checkpoint_manifest(old / name / "checkpoint")
        meta = m["nano_checkpoint"]
        if (m["sha256"] != meta["sha256"] or meta["step"] != step or meta["stage"] != "sft"
                or m["files_sha256"] != meta["files_sha256"]):
            raise ValueError(f"Invalid checkpoint {name}")
        records[name] = {k: meta[k] for k in ("sha256", "step", "tokenizer_sha256")}
        print(name, records[name])
    mapping = read(old / "shallow/mapping.json")
    fields = {k: v for k, v in mapping.items() if k not in {
        "mapping_sha256", "seed_sha256", "checkpoint_sha256", "checks", "elapsed_seconds", "peak_mib"}}
    if (manifest_sha256(fields) != mapping["mapping_sha256"]
            or mapping["seed_sha256"] != records["seed"]["sha256"]
            or mapping["checkpoint_sha256"] != records["shallow"]["sha256"]
            or len({v["tokenizer_sha256"] for v in records.values()}) != 1):
        raise ValueError("Seed, map, vocabulary or shallow digest mismatch")
    tensor_count = verify_projection(old, mapping)
    manifest = read(old / "splits/manifest.json")
    rows = {}
    for name, sha in manifest["exp_d"].items():
        if file_sha256(data / name) != sha:
            raise ValueError(f"Changed Exp D file {name}")
        split = Path(name).stem
        rows[split] = _read_jsonl_strict(data / name)
        if len(rows[split]) != manifest["sizes"][split]:
            raise ValueError(split)
    dev = old / "splits/dev.jsonl"
    if (file_sha256(dev) != manifest["files"][dev.name]
            or [r["prompt"] for r in _read_jsonl_strict(dev)] != [r["prompt"] for r in rows["dev"]]):
        raise ValueError("Dev file mismatch")
    evidence = dict(archive_sha256=ARCHIVE_SHA, checkpoints=records, exp_d=manifest["exp_d"],
                    mapping_sha256=mapping["mapping_sha256"], matched_tensors=tensor_count,
                    overlap=check_splits(rows), files={dev.name: file_sha256(dev)})
    splits = out / "splits"
    splits.mkdir(parents=True)
    shutil.copyfile(dev, splits / dev.name)
    write(splits / "manifest.json", evidence)
    print("Verified", tensor_count, "tensors and", len(rows), "disjoint splits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("old", "data", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    prepare(**vars(parser.parse_args()))
