"""Build and freeze the zero-leakage Exp E GSM8K data contract on CPU.

Reuses the 1,808 Exp D training/exploration questions verbatim (sft_train=384,
sft_valid=128, rollout=800, replay=400, monitor=96) and deterministically draws
fresh, strictly disjoint calibration and evaluation splits from unused official
GSM8K train/test questions:
  - calib_fit.jsonl  (256 = 128 simple + 128 complex, from unused train)
  - calib_val.jsonl  (128 = 64 simple + 64 complex, from unused train)
  - dev_v2.jsonl     (200 = 100 simple + 100 complex, from unused test)
  - confirm_v2.jsonl (300 = 150 simple + 150 complex, from unused test, locked 0444)
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
import json
import os
from pathlib import Path
import random
import shutil
import stat
from typing import Any, Callable, Mapping, Optional, Sequence

from src.contracts import file_sha256, manifest_sha256
from src.datasets.gsm8k import (
    _difficulty_bucket,
    _load_tokenizer_counter,
    _percentiles,
    _prompt_dedup_key,
    _read_jsonl_strict,
    _write_jsonl,
    clean_gsm8k_solution,
    load_raw_qa_records,
    normalize_text_for_jsonl,
)
from src.rsi.evaluate import GSM8KVerifier

EXP_D_REUSED_SPLITS: tuple[tuple[str, str], ...] = (
    ("sft_train", "sft_train.jsonl"),
    ("sft_valid", "sft_valid.jsonl"),
    ("rollout", "rsi/rollout.jsonl"),
    ("replay", "rsi/replay.jsonl"),
    ("monitor", "rsi/monitor.jsonl"),
)


def discover_historical_eval_files(roots: Sequence[Path]) -> list[Path]:
    """Find historical dev/blind/final question JSONL files under given directories."""
    found: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        resolved = Path(root).expanduser().resolve()
        if resolved.is_file():
            if resolved not in seen:
                seen.add(resolved)
                found.append(resolved)
            continue
        if not resolved.is_dir():
            continue
        for pattern in ("**/dev.jsonl", "**/blind.jsonl", "**/final.jsonl"):
            for candidate in sorted(resolved.glob(pattern)):
                rc = candidate.resolve()
                if rc in seen or not rc.is_file():
                    continue
                try:
                    head = _read_jsonl_strict(rc)[:1]
                except (OSError, ValueError):
                    continue
                if head and isinstance(head[0].get("prompt"), str):
                    seen.add(rc)
                    found.append(rc)
    return sorted(found)


def _filter_raw_pool(
    raw_rows: Sequence[Mapping[str, str]],
    *,
    source_tag: str,
    exclude_keys: set[str],
    seq_len: int,
    max_new_tokens: int,
    prompt_token_counter: Optional[Callable[[str], int]],
    text_token_counter: Optional[Callable[[str], int]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    verifier = GSM8KVerifier()
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()

    for idx, row in enumerate(raw_rows):
        prompt = normalize_text_for_jsonl(row["question"])
        if not prompt:
            stats[f"{source_tag}_empty_prompt"] += 1
            continue
        pkey = _prompt_dedup_key(prompt)
        if pkey in exclude_keys:
            stats[f"{source_tag}_excluded"] += 1
            continue
        if pkey in seen:
            stats[f"{source_tag}_duplicate_prompt"] += 1
            continue
        try:
            response, canonical_answer, steps = clean_gsm8k_solution(row["answer"])
        except ValueError:
            stats[f"{source_tag}_unparseable_answer"] += 1
            continue
        if verifier.verify(response, canonical_answer, ended=True) != "correct":
            stats[f"{source_tag}_verifier_mismatch"] += 1
            continue

        prompt_tokens = None
        response_tokens = None
        if prompt_token_counter is not None and text_token_counter is not None:
            prompt_tokens = int(prompt_token_counter(prompt))
            response_tokens = int(text_token_counter(response)) + 1
            answer_tokens = int(text_token_counter(canonical_answer)) + 1
            if prompt_tokens + max_new_tokens > seq_len:
                stats[f"{source_tag}_prompt_exceeds_decode_budget"] += 1
                continue
            if answer_tokens > max_new_tokens:
                stats[f"{source_tag}_answer_exceeds_max_new_tokens"] += 1
                continue
            if prompt_tokens + response_tokens > seq_len:
                stats[f"{source_tag}_cot_exceeds_seq_len"] += 1
                continue

        seen.add(pkey)
        kept.append({
            "source_index": idx,
            "prompt": prompt,
            "prompt_key": pkey,
            "response": response,
            "answer": canonical_answer,
            "steps": steps,
            "bucket": _difficulty_bucket(steps),
            "prompt_tokens": prompt_tokens,
            "response_tokens": response_tokens,
        })
    return kept, dict(sorted(stats.items()))


def _balanced_stratified_draw(
    pool: Sequence[dict[str, Any]],
    sizes: Sequence[tuple[str, int]],
    *,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministically draw exact 50/50 simple/complex disjoint splits from `pool`."""
    by_bucket: dict[str, list[dict[str, Any]]] = {"simple": [], "complex": []}
    for item in pool:
        bucket = item["bucket"]
        if bucket not in by_bucket:
            raise ValueError(f"unexpected difficulty bucket: {bucket!r}")
        by_bucket[bucket].append(item)

    rng = random.Random(seed)
    for bucket in ("simple", "complex"):
        by_bucket[bucket].sort(key=lambda r: r["source_index"])
        rng.shuffle(by_bucket[bucket])

    offsets = {"simple": 0, "complex": 0}
    drawn: dict[str, list[dict[str, Any]]] = {}
    for split_name, size in sizes:
        if size <= 0 or size % 2 != 0:
            raise ValueError(f"{split_name} size must be a positive even integer, got {size}")
        half = size // 2
        for bucket in ("simple", "complex"):
            avail = len(by_bucket[bucket]) - offsets[bucket]
            if half > avail:
                raise ValueError(
                    f"requested {half} {bucket} examples for {split_name}, but only {avail} remain"
                )
        s_slice = by_bucket["simple"][offsets["simple"] : offsets["simple"] + half]
        c_slice = by_bucket["complex"][offsets["complex"] : offsets["complex"] + half]
        offsets["simple"] += half
        offsets["complex"] += half

        interleaved: list[dict[str, Any]] = []
        for s_item, c_item in zip(s_slice, c_slice, strict=True):
            interleaved.append(s_item)
            interleaved.append(c_item)
        drawn[split_name] = interleaved
    return drawn


def _format_exp_e_rows(split_name: str, items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        rows.append({
            "id": f"gsm8k-{split_name}-{idx:05d}",
            "family": f"{split_name}_{item['bucket']}",
            "prompt": item["prompt"],
            "answer": item["answer"],
            "response": item["response"],
            "source_index": item["source_index"],
            "steps": item["steps"],
        })
    return rows


def audit_pairwise_zero_overlap(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    historical_eval_keys: Optional[set[str]] = None,
    fresh_splits: Sequence[str] = ("calib_fit", "calib_val", "dev_v2", "confirm_v2"),
) -> dict[str, Any]:
    """Verify strict intra-split uniqueness and pairwise zero overlap across all splits."""
    key_sets: dict[str, set[str]] = {}
    for name, rows in splits.items():
        keys = [_prompt_dedup_key(row["prompt"]) for row in rows]
        unique = set(keys)
        if len(unique) != len(rows):
            raise ValueError(f"duplicate normalized prompt inside split {name!r}")
        key_sets[name] = unique

    pairwise: dict[str, int] = {}
    for a, b in combinations(sorted(key_sets), 2):
        overlap = len(key_sets[a] & key_sets[b])
        pairwise[f"{a}__{b}"] = overlap
        if overlap != 0:
            raise ValueError(f"non-zero overlap ({overlap}) between splits {a!r} and {b!r}")

    hist_overlap: dict[str, int] = {}
    if historical_eval_keys is not None:
        for name in fresh_splits:
            if name in key_sets:
                ov = len(key_sets[name] & historical_eval_keys)
                hist_overlap[name] = ov
                if ov != 0:
                    raise ValueError(
                        f"fresh split {name!r} overlaps {ov} historical evaluation prompts"
                    )

    return {
        "pairwise_overlap": pairwise,
        "historical_eval_overlap": hist_overlap,
        "zero_overlap_verified": True,
    }


def _token_percentiles(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    p_lens = [int(it["prompt_tokens"]) for it in items if it.get("prompt_tokens") is not None]
    r_lens = [int(it["response_tokens"]) for it in items if it.get("response_tokens") is not None]
    if not p_lens:
        return {}
    t_lens = [p + r for p, r in zip(p_lens, r_lens, strict=True)]
    return {
        "prompt_tokens": _percentiles(p_lens),
        "response_tokens_with_eos": _percentiles(r_lens),
        "total_tokens": _percentiles(t_lens),
    }


def build_exp_e_dataset(
    *,
    raw_train_file: Path,
    raw_test_file: Path,
    exp_d_dir: Path,
    output_dir: Path,
    historical_eval_files: Sequence[Path] = (),
    tokenizer_path: Optional[Path | str] = None,
    prompt_token_counter: Optional[Callable[[str], int]] = None,
    text_token_counter: Optional[Callable[[str], int]] = None,
    seed: int = 20261230,
    seq_len: int = 384,
    max_new_tokens: int = 192,
    calib_fit_size: int = 256,
    calib_val_size: int = 128,
    dev_v2_size: int = 200,
    confirm_v2_size: int = 300,
    lock_confirm: bool = True,
) -> dict[str, Any]:
    """Construct the frozen zero-leakage Exp E dataset and write `manifest_exp_e.json`."""
    out_root = Path(output_dir).expanduser().resolve()
    raw_train_path = Path(raw_train_file).expanduser().resolve()
    raw_test_path = Path(raw_test_file).expanduser().resolve()
    exp_d_root = Path(exp_d_dir).expanduser().resolve()

    if out_root.exists() and (out_root / "manifest_exp_e.json").exists():
        raise FileExistsError(f"Exp E dataset already frozen at {out_root}")

    tokenizer_meta: Optional[dict[str, Any]] = None
    if prompt_token_counter is None or text_token_counter is None:
        if tokenizer_path is not None:
            prompt_token_counter, text_token_counter, tokenizer_meta = _load_tokenizer_counter(
                tokenizer_path
            )

    # 1. Verify and load reused Exp D training/exploration splits (1,808 rows).
    exp_d_manifest_path = exp_d_root / "manifest.json"
    exp_d_expected_shas: dict[str, str] = {}
    if exp_d_manifest_path.is_file():
        exp_d_manifest = json.loads(exp_d_manifest_path.read_text(encoding="utf-8"))
        exp_d_expected_shas = dict(exp_d_manifest.get("files_sha256", {}))

    reused_rows: dict[str, list[dict[str, Any]]] = {}
    reused_src_paths: dict[str, Path] = {}
    exp_d_keys: set[str] = set()
    for split_name, rel_path in EXP_D_REUSED_SPLITS:
        src = exp_d_root / rel_path
        if not src.is_file():
            raise FileNotFoundError(f"missing Exp D split file: {src}")
        if rel_path in exp_d_expected_shas and file_sha256(src) != exp_d_expected_shas[rel_path]:
            raise ValueError(f"Exp D file SHA-256 mismatch for {rel_path}")
        rows = _read_jsonl_strict(src)
        if not rows:
            raise ValueError(f"Exp D split {split_name} is empty")
        reused_rows[split_name] = rows
        reused_src_paths[split_name] = src
        exp_d_keys.update(_prompt_dedup_key(r["prompt"]) for r in rows)

    # 2. Load all historical test evaluation exclusions.
    historical_sources: dict[str, dict[str, Any]] = {}
    historical_eval_keys: set[str] = set()
    for hist_path in sorted({Path(p).expanduser().resolve() for p in historical_eval_files}):
        if hist_path.is_relative_to(out_root):
            continue
        rows = _read_jsonl_strict(hist_path)
        keys = {_prompt_dedup_key(r["prompt"]) for r in rows}
        historical_eval_keys.update(keys)
        historical_sources[str(hist_path)] = {
            "count": len(rows),
            "unique_prompts": len(keys),
            "sha256": file_sha256(hist_path),
        }

    # 3. Load raw GSM8K train & test and build strictly disjoint unused pools.
    raw_train = load_raw_qa_records(raw_train_path)
    raw_test = load_raw_qa_records(raw_test_path)
    all_raw_test_keys = {
        _prompt_dedup_key(normalize_text_for_jsonl(r["question"])) for r in raw_test
    }

    unused_train_pool, train_filter_stats = _filter_raw_pool(
        raw_train,
        source_tag="train",
        exclude_keys=exp_d_keys | all_raw_test_keys | historical_eval_keys,
        seq_len=seq_len,
        max_new_tokens=max_new_tokens,
        prompt_token_counter=prompt_token_counter,
        text_token_counter=text_token_counter,
    )
    unused_test_pool, test_filter_stats = _filter_raw_pool(
        raw_test,
        source_tag="test",
        exclude_keys=historical_eval_keys | exp_d_keys,
        seq_len=seq_len,
        max_new_tokens=max_new_tokens,
        prompt_token_counter=prompt_token_counter,
        text_token_counter=text_token_counter,
    )

    # 4. Deterministic balanced stratified draws (seed=20261230).
    drawn_train = _balanced_stratified_draw(
        unused_train_pool,
        [("calib_fit", calib_fit_size), ("calib_val", calib_val_size)],
        seed=seed,
    )
    drawn_test = _balanced_stratified_draw(
        unused_test_pool,
        [("dev_v2", dev_v2_size), ("confirm_v2", confirm_v2_size)],
        seed=seed,
    )

    fresh_items = {**drawn_train, **drawn_test}
    fresh_rows = {
        split_name: _format_exp_e_rows(split_name, items)
        for split_name, items in fresh_items.items()
    }

    all_splits: dict[str, list[dict[str, Any]]] = {**reused_rows, **fresh_rows}
    audit = audit_pairwise_zero_overlap(
        all_splits,
        historical_eval_keys=historical_eval_keys,
        fresh_splits=("calib_fit", "calib_val", "dev_v2", "confirm_v2"),
    )

    # 5. Materialize output directory, copy Exp D splits verbatim, write fresh splits, lock confirm_v2.
    out_root.mkdir(parents=True, exist_ok=True)
    output_files: dict[str, Path] = {}
    for split_name, _ in EXP_D_REUSED_SPLITS:
        dest = out_root / f"{split_name}.jsonl"
        shutil.copyfile(reused_src_paths[split_name], dest)
        output_files[dest.name] = dest

    for split_name in ("calib_fit", "calib_val", "dev_v2", "confirm_v2"):
        dest = out_root / f"{split_name}.jsonl"
        _write_jsonl(dest, fresh_rows[split_name])
        output_files[dest.name] = dest

    confirm_path = output_files["confirm_v2.jsonl"]
    if lock_confirm:
        os.chmod(confirm_path, 0o444)
    confirm_mode = oct(stat.S_IMODE(confirm_path.stat().st_mode))

    files_sha256 = {
        name: file_sha256(path) for name, path in sorted(output_files.items())
    }

    family_counts: dict[str, dict[str, int]] = {}
    for split_name, rows in all_splits.items():
        if rows and "family" in rows[0]:
            family_counts[split_name] = dict(sorted(Counter(r["family"] for r in rows).items()))
        else:
            family_counts[split_name] = {"total": len(rows)}

    token_stats = {
        split_name: _token_percentiles(items)
        for split_name, items in fresh_items.items()
        if _token_percentiles(items)
    }

    manifest: dict[str, Any] = {
        "dataset": "gsm8k_exp_e",
        "verifier": "gsm8k",
        "seed": seed,
        "seq_len": seq_len,
        "max_new_tokens": max_new_tokens,
        "source_files": {
            "train": {
                "path": str(raw_train_path),
                "sha256": file_sha256(raw_train_path),
                "raw_count": len(raw_train),
            },
            "test": {
                "path": str(raw_test_path),
                "sha256": file_sha256(raw_test_path),
                "raw_count": len(raw_test),
            },
        },
        "exp_d_source_dir": str(exp_d_root),
        "tokenizer": tokenizer_meta,
        "historical_excluded_sources": historical_sources,
        "historical_excluded_unique_count": len(historical_eval_keys),
        "filtered_counts": {**train_filter_stats, **test_filter_stats},
        "available_after_filter": {
            "unused_train_pool": len(unused_train_pool),
            "unused_train_buckets": dict(sorted(Counter(r["bucket"] for r in unused_train_pool).items())),
            "unused_test_pool": len(unused_test_pool),
            "unused_test_buckets": dict(sorted(Counter(r["bucket"] for r in unused_test_pool).items())),
        },
        "splits": {name: len(rows) for name, rows in all_splits.items()},
        "family_counts": family_counts,
        "token_stats": token_stats,
        "confirm_v2_locked": bool(lock_confirm),
        "confirm_v2_mode": confirm_mode,
        "confirm_v2_sha256": files_sha256["confirm_v2.jsonl"],
        **audit,
        "files_sha256": files_sha256,
        "dataset_sha256": manifest_sha256(files_sha256),
    }

    manifest_path = out_root / "manifest_exp_e.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-train", type=Path, required=True)
    parser.add_argument("--raw-test", type=Path, required=True)
    parser.add_argument("--exp-d-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--exclude-root",
        type=Path,
        action="append",
        default=[],
        help="directory or JSONL file whose dev/blind/final prompts must be excluded",
    )
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--seq-len", type=int, default=384)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--calib-fit-size", type=int, default=256)
    parser.add_argument("--calib-val-size", type=int, default=128)
    parser.add_argument("--dev-v2-size", type=int, default=200)
    parser.add_argument("--confirm-v2-size", type=int, default=300)
    parser.add_argument("--no-lock-confirm", action="store_true", default=False)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    hist_files = discover_historical_eval_files(args.exclude_root)
    manifest = build_exp_e_dataset(
        raw_train_file=args.raw_train,
        raw_test_file=args.raw_test,
        exp_d_dir=args.exp_d_dir,
        output_dir=args.output_dir,
        historical_eval_files=hist_files,
        tokenizer_path=args.tokenizer,
        seed=args.seed,
        seq_len=args.seq_len,
        max_new_tokens=args.max_new_tokens,
        calib_fit_size=args.calib_fit_size,
        calib_val_size=args.calib_val_size,
        dev_v2_size=args.dev_v2_size,
        confirm_v2_size=args.confirm_v2_size,
        lock_confirm=not args.no_lock_confirm,
    )
    print(json.dumps({
        "output_dir": str(args.output_dir.expanduser().resolve()),
        "dataset_sha256": manifest["dataset_sha256"],
        "confirm_v2_sha256": manifest["confirm_v2_sha256"],
        "confirm_v2_mode": manifest["confirm_v2_mode"],
        "splits": manifest["splits"],
        "family_counts": manifest["family_counts"],
        "historical_excluded_unique_count": manifest["historical_excluded_unique_count"],
        "zero_overlap_verified": manifest["zero_overlap_verified"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
