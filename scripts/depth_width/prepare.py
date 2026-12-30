"""Rebuild Exp D locally and reserve unused GSM8K test questions before selection."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.contracts import file_sha256
from src.datasets.gsm8k import (
    _prompt_dedup_key, _read_jsonl_strict, _write_jsonl, build_gsm8k_dataset,
    clean_gsm8k_solution, normalize_text_for_jsonl,
)


def keys(rows):
    return {_prompt_dedup_key(row["prompt"]) for row in rows}


def check_splits(groups):
    sets = {name: keys(rows) for name, rows in groups.items()}
    if any(len(sets[k]) != len(groups[k]) for k in groups):
        raise ValueError("Repeated question inside split")
    pairs = {f"{a}/{b}": len(sets[a] & sets[b]) for a, b in combinations(sets, 2)}
    if any(pairs.values()):
        raise ValueError(f"Overlap: {pairs}")
    return pairs


def prepare(out, data, old, models):
    manifest = json.loads((data / "manifest.json").read_text())
    raw = {k: Path(v["path"]) for k, v in manifest["source_files"].items()}
    for k, path in raw.items():
        if file_sha256(path) != manifest["source_files"][k]["sha256"]:
            raise ValueError(f"Raw data changed: {path}")
    out.mkdir(parents=True, exist_ok=False)
    groups = {}
    # Reuse the *same* token budget, verifier, normalization, stratification and seed.
    # An unrestricted blind_size makes the whole unused suffix available in order.
    with TemporaryDirectory(dir=out) as temp:
        rebuilt = Path(temp)
        build_gsm8k_dataset(
            train_file=raw["train"], test_file=raw["test"], output_dir=rebuilt,
            tokenizer_path=models / "Qwen3.5-0.8B-Base", seed=42, seq_len=384,
            max_new_tokens=192, sft_train_size=384, sft_valid_size=128,
            rollout_size=800, replay_size=400, monitor_size=96, dev_size=200,
        )
        for name, sha in manifest["files_sha256"].items():
            if file_sha256(data / name) != sha:
                raise ValueError(f"Exp D digest changed: {name}")
            rows = _read_jsonl_strict(data / name)
            rebuilt_rows = _read_jsonl_strict(rebuilt / name)
            if rows != rebuilt_rows[:len(rows)] or len(rows) != manifest["splits"][Path(name).stem]:
                raise ValueError(f"Exp D rebuild failed: {name}")
            groups[Path(name).stem] = rows
        remainder = _read_jsonl_strict(rebuilt / "rsi/blind.jsonl")[len(groups["blind"]):]

    teacher = old / "teacher_sft_train.jsonl"
    audit = json.loads((old / "zero_leakage_audit.json").read_text())
    teacher_rows = _read_jsonl_strict(teacher)
    if file_sha256(teacher) != audit["teacher_sft_train_sha256"] or teacher_rows != [
        {k: r[k] for k in ("prompt", "response")} for r in groups["sft_train"] + groups["replay"]
    ]:
        raise ValueError("Teacher data differs from Exp D SFT + replay")

    history = {}
    excluded = set()
    for folder in sorted(data.parents[1].glob("gsm8k*/**/rsi")):
        for split in ("dev", "blind"):
            path = folder / f"{split}.jsonl"
            if path.is_file() and not path.is_relative_to(out):
                excluded.update(keys(_read_jsonl_strict(path)))
                history[str(path)] = file_sha256(path)
    fresh = []
    counts = Counter()
    for r in remainder:
        bucket = r["family"].split("_")[-1]
        if _prompt_dedup_key(r["prompt"]) in excluded or counts[bucket] >= 125:
            continue
        fresh.append({**r, "id": f"gsm8k-final-{len(fresh):05d}", "family": f"final_{bucket}"})
        counts[bucket] += 1
    if counts != {"complex": 125, "simple": 125}:
        raise ValueError("Not enough unseen test questions")
    groups["final"] = fresh
    pairs = check_splits(groups)
    source = {_prompt_dedup_key(normalize_text_for_jsonl(r["question"])): (i, r["answer"])
              for i, r in enumerate(_read_jsonl_strict(raw["test"]))}
    files = {}
    for split in ("dev", "final"):
        enriched = []
        for r in groups[split]:
            idx, raw_answer = source[_prompt_dedup_key(r["prompt"])]
            response, answer, _ = clean_gsm8k_solution(raw_answer)
            if answer != r["answer"]:
                raise ValueError("Test label mismatch")
            enriched.append({**r, "source_index": idx, "response": response})
        path = out / f"{split}.jsonl"
        _write_jsonl(path, enriched)
        files[path.name] = file_sha256(path)
    train = keys(teacher_rows)
    report = {
        "source": manifest["source_files"], "exp_d": manifest["files_sha256"],
        "teacher_sha256": file_sha256(teacher), "teacher_count": len(train),
        "teacher_overlap": {k: len(train & keys(v)) for k, v in groups.items()},
        "sizes": {k: len(v) for k, v in groups.items()}, "overlap": pairs,
        "history": history, "history_unique": len(excluded),
        "final_history_overlap": len(keys(fresh) & excluded), "final_counts": counts,
        "test_order_seed": 43, "suffix_size": len(remainder), "files": files,
        "rule": "first 125 per difficulty after Exp D dev + blind and prior eval exclusions",
        "final_test_indices_zero_based": [source[_prompt_dedup_key(r["prompt"])][0] for r in fresh],
    }
    (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["sizes"], files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "data", "old", "models"):
        parser.add_argument("--" + key, type=Path, required=True)
    prepare(**vars(parser.parse_args()))
