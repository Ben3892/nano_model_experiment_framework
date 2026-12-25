"""Build zero-leakage GSM8K (and general math CoT) SFT, RSI 5-split, and verl Parquet datasets.

Usage example:
    python -m src.datasets.gsm8k \
        --input-dir /root/datasets/gsm8k_raw \
        --output-dir /root/datasets/gsm8k_qwen35 \
        --tokenizer /root/models/Qwen3.5-0.8B-Base \
        --seq-len 512 --max-new-tokens 256 \
        --sft-train-size 800 --sft-valid-size 128 \
        --rollout-size 200 --replay-size 200 --monitor-size 64 \
        --dev-size 150 --blind-size 150 \
        --export-verl-parquet
"""

from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Callable, Mapping, Optional, Sequence
import unicodedata

from ..contracts import file_sha256, manifest_sha256
from ..models.hf_model import DEFAULT_PROMPT_PREFIX, DEFAULT_PROMPT_SUFFIX
from ..rsi.evaluate import GSM8KVerifier, parse_gsm8k_number

_CALC_TAG_RE = re.compile(r"<<[^>]*>>")
_LINE_SEP_RE = re.compile(r"(?:\r\n|\r|\u2028|\u2029|\x85|\x0b|\x0c)")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")


def normalize_text_for_jsonl(text: str) -> str:
    """Normalize Unicode line separators and control chars so JSONL line splitting never breaks."""
    normalized = unicodedata.normalize("NFC", str(text))
    normalized = _LINE_SEP_RE.sub("\n", normalized)
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in normalized.split("\n")]
    joined = "\n".join(lines).strip()
    return _MULTI_BLANK_RE.sub("\n\n", joined)


def _prompt_dedup_key(prompt: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())


def _canonical_decimal_str(value: Decimal) -> str:
    """Render an exact Decimal canonically without scientific notation or trailing '.0'."""
    normalized = value.normalize()
    if normalized == 0:
        return "0"
    text = format(normalized, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def extract_gsm8k_ground_truth(raw_answer: str) -> tuple[str, str]:
    """Split a raw GSM8K answer into `(cot_reasoning, canonical_numeric_answer)`."""
    text = normalize_text_for_jsonl(raw_answer)
    if "####" in text:
        cot_part, ans_part = text.rsplit("####", 1)
    else:
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        if not lines:
            raise ValueError("empty answer field")
        last = lines[-1]
        final_match = re.match(r"^(?:Final(?:\s+Answer)?)\s*:\s*(.+)$", last, re.IGNORECASE)
        if final_match:
            cot_part = "\n".join(lines[:-1])
            ans_part = final_match.group(1)
        else:
            raise ValueError(f"missing '####' or 'Final:' marker in answer: {text[-80:]!r}")

    parsed = parse_gsm8k_number(ans_part)
    if parsed is None:
        raise ValueError(f"unparseable numeric ground-truth answer: {ans_part!r}")
    return cot_part.strip(), _canonical_decimal_str(parsed)


def clean_gsm8k_solution(
    raw_answer: str,
    *,
    strip_calc_tags: bool = True,
    answer_format: str = "hash",
) -> tuple[str, str, int]:
    """Clean CoT solution and format with a unified final answer marker.

    Returns `(formatted_response, canonical_answer, reasoning_steps)`.
    """
    if answer_format not in ("hash", "final"):
        raise ValueError(f"answer_format must be 'hash' or 'final', got {answer_format!r}")
    cot_part, canonical_answer = extract_gsm8k_ground_truth(raw_answer)
    if strip_calc_tags:
        cot_part = _CALC_TAG_RE.sub("", cot_part)
    cot_part = normalize_text_for_jsonl(cot_part)
    steps = [line for line in cot_part.split("\n") if line.strip()]
    marker = f"#### {canonical_answer}" if answer_format == "hash" else f"Final: {canonical_answer}"
    response = f"{cot_part}\n{marker}" if cot_part else marker
    return response, canonical_answer, max(1, len(steps))


def _read_jsonl_strict(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="\n") as stream:
        for line_no, raw_line in enumerate(stream, 1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({error})") from error
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            rows.append(item)
    return rows


def _read_parquet_rows(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise ImportError("Reading Parquet files requires the 'pyarrow' package") from error
    table = pq.read_table(path)
    return table.to_pylist()


def load_raw_qa_records(
    source_path: Path,
    *,
    question_field: str = "question",
    answer_field: str = "answer",
) -> list[dict[str, str]]:
    """Load raw QA/math records from a JSONL or Parquet file."""
    path = Path(source_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"dataset file not found: {path}")
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".json"):
        raw_rows = _read_jsonl_strict(path)
    elif suffix == ".parquet":
        raw_rows = _read_parquet_rows(path)
    else:
        raise ValueError(f"unsupported dataset file extension {suffix!r} for {path}")

    records: list[dict[str, str]] = []
    for idx, row in enumerate(raw_rows):
        q = row.get(question_field)
        a = row.get(answer_field)
        if not isinstance(q, str) or not q.strip() or not isinstance(a, str) or not a.strip():
            raise ValueError(
                f"{path} row {idx}: expected non-empty string fields {question_field!r} and {answer_field!r}"
            )
        records.append({"question": q, "answer": a})
    return records


def _resolve_split_file(input_dir: Path, split: str) -> Path:
    for ext in (".jsonl", ".parquet"):
        candidate = input_dir / f"{split}{ext}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"missing {split}.jsonl or {split}.parquet under {input_dir}"
    )


def _difficulty_bucket(steps: int) -> str:
    return "simple" if steps <= 3 else "complex"


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _export_verl_parquet(path: Path, records: Sequence[Mapping[str, Any]], split_name: str) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as error:
        raise ImportError("Exporting verl Parquet files requires the 'pyarrow' package") from error
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for idx, rec in enumerate(records):
        rows.append({
            "data_source": "openai/gsm8k",
            "prompt": [{"role": "user", "content": rec["prompt"]}],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": rec["answer"]},
            "extra_info": {
                "split": split_name,
                "index": idx,
                "id": rec["id"],
                "question": rec["prompt"],
                "answer": rec["response"],
            },
        })
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path)


def _percentiles(values: Sequence[int]) -> dict[str, int]:
    if not values:
        return {"count": 0, "min": 0, "p50": 0, "p90": 0, "p95": 0, "max": 0}
    ordered = sorted(values)
    n = len(ordered)

    def _at(q: float) -> int:
        return ordered[min(n - 1, int(n * q))]

    return {
        "count": n,
        "min": ordered[0],
        "p50": _at(0.50),
        "p90": _at(0.90),
        "p95": _at(0.95),
        "max": ordered[-1],
    }


def _stratified_shuffle(
    items: Sequence[dict[str, Any]], seed: int
) -> list[dict[str, Any]]:
    """Deterministically shuffle while interleaving difficulty buckets evenly."""
    rng = random.Random(seed)
    by_bucket: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        by_bucket.setdefault(item["bucket"], []).append(item)
    bucket_names = sorted(by_bucket)
    for name in bucket_names:
        rng.shuffle(by_bucket[name])
    ordered: list[dict[str, Any]] = []
    cursors = {name: 0 for name in bucket_names}
    total = len(items)
    while len(ordered) < total:
        progressed = False
        for name in bucket_names:
            idx = cursors[name]
            if idx < len(by_bucket[name]):
                ordered.append(by_bucket[name][idx])
                cursors[name] = idx + 1
                progressed = True
        if not progressed:
            break
    return ordered


def _load_tokenizer_counter(
    tokenizer_path: Path | str,
    *,
    prompt_prefix: str = DEFAULT_PROMPT_PREFIX,
    prompt_suffix: str = DEFAULT_PROMPT_SUFFIX,
) -> tuple[Callable[[str], int], Callable[[str], int], dict[str, Any]]:
    from transformers import AutoTokenizer

    spec = str(tokenizer_path)
    candidate = Path(spec).expanduser()
    is_local = candidate.is_dir()
    resolved = str(candidate.resolve()) if is_local else spec
    tok = AutoTokenizer.from_pretrained(resolved, local_files_only=is_local)

    def count_prompt(prompt: str) -> int:
        formatted = f"{prompt_prefix}{unicodedata.normalize('NFC', prompt)}{prompt_suffix}"
        return len(tok.encode(formatted, add_special_tokens=False))

    def count_text(text: str) -> int:
        return len(tok.encode(unicodedata.normalize("NFC", text), add_special_tokens=False))

    meta = {
        "tokenizer": resolved,
        "eos_token_id": tok.eos_token_id,
        "pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        "vocab_size": getattr(tok, "vocab_size", len(tok)),
    }
    return count_prompt, count_text, meta


def _take_slice(
    pool: list[dict[str, Any]],
    offset: int,
    size: int,
    split_name: str,
) -> tuple[list[dict[str, Any]], int]:
    available = len(pool) - offset
    if size <= 0:
        raise ValueError(f"{split_name} size must be positive, got {size}")
    if size > available:
        raise ValueError(
            f"requested {size} examples for {split_name}, but only {available} remain in pool"
        )
    return pool[offset : offset + size], offset + size


def build_gsm8k_dataset(
    *,
    train_file: Path,
    test_file: Path,
    output_dir: Path,
    seed: int = 42,
    sft_train_size: Optional[int] = None,
    sft_valid_size: int = 128,
    rollout_size: int = 256,
    replay_size: int = 256,
    monitor_size: int = 64,
    dev_size: Optional[int] = None,
    blind_size: Optional[int] = None,
    seq_len: int = 512,
    max_new_tokens: int = 256,
    tokenizer_path: Optional[Path | str] = None,
    prompt_token_counter: Optional[Callable[[str], int]] = None,
    text_token_counter: Optional[Callable[[str], int]] = None,
    strip_calc_tags: bool = True,
    answer_format: str = "hash",
    question_field: str = "question",
    answer_field: str = "answer",
    export_verl_parquet: bool = False,
) -> dict[str, Any]:
    """Build zero-leakage GSM8K SFT + 5-Split RSI (+ optional verl Parquet) dataset."""
    out_root = Path(output_dir).expanduser().resolve()
    train_path = Path(train_file).expanduser().resolve()
    test_path = Path(test_file).expanduser().resolve()

    tokenizer_meta: Optional[dict[str, Any]] = None
    if prompt_token_counter is None or text_token_counter is None:
        if tokenizer_path is not None:
            prompt_token_counter, text_token_counter, tokenizer_meta = _load_tokenizer_counter(
                tokenizer_path
            )

    raw_train = load_raw_qa_records(
        train_path, question_field=question_field, answer_field=answer_field
    )
    raw_test = load_raw_qa_records(
        test_path, question_field=question_field, answer_field=answer_field
    )

    verifier = GSM8KVerifier()
    seen_prompt_keys: set[str] = set()
    filter_stats: Counter[str] = Counter()

    def _prepare_pool(raw_rows: Sequence[Mapping[str, str]], source_tag: str) -> list[dict[str, Any]]:
        prepared: list[dict[str, Any]] = []
        for idx, row in enumerate(raw_rows):
            prompt = normalize_text_for_jsonl(row["question"])
            if not prompt:
                filter_stats[f"{source_tag}_empty_prompt"] += 1
                continue
            pkey = _prompt_dedup_key(prompt)
            if pkey in seen_prompt_keys:
                filter_stats[f"{source_tag}_duplicate_prompt"] += 1
                continue
            try:
                response, canonical_answer, steps = clean_gsm8k_solution(
                    row["answer"],
                    strip_calc_tags=strip_calc_tags,
                    answer_format=answer_format,
                )
            except ValueError:
                filter_stats[f"{source_tag}_unparseable_answer"] += 1
                continue
            if verifier.verify(response, canonical_answer, ended=True) != "correct":
                filter_stats[f"{source_tag}_verifier_mismatch"] += 1
                continue

            prompt_tokens = None
            response_tokens = None
            answer_tokens = None
            if prompt_token_counter is not None and text_token_counter is not None:
                prompt_tokens = int(prompt_token_counter(prompt))
                response_tokens = int(text_token_counter(response)) + 1  # + EOS
                answer_tokens = int(text_token_counter(canonical_answer)) + 1  # + EOS
                if prompt_tokens + max_new_tokens > seq_len:
                    filter_stats[f"{source_tag}_prompt_exceeds_decode_budget"] += 1
                    continue
                if answer_tokens > max_new_tokens:
                    filter_stats[f"{source_tag}_answer_exceeds_max_new_tokens"] += 1
                    continue
                if prompt_tokens + response_tokens > seq_len:
                    filter_stats[f"{source_tag}_cot_exceeds_seq_len"] += 1
                    continue

            seen_prompt_keys.add(pkey)
            prepared.append({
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
        return prepared

    # Process official test FIRST so any prompt appearing in both official train and test
    # is preserved exclusively in test and dropped from train (zero train->test leakage).
    test_pool = _prepare_pool(raw_test, "test")
    train_pool = _prepare_pool(raw_train, "train")

    train_shuffled = _stratified_shuffle(train_pool, seed=seed)
    test_shuffled = _stratified_shuffle(test_pool, seed=seed + 1)

    reserved_train = sft_valid_size + rollout_size + replay_size + monitor_size
    if sft_train_size is None or sft_train_size <= 0:
        resolved_sft_train_size = len(train_shuffled) - reserved_train
        if resolved_sft_train_size < 1:
            raise ValueError(
                f"train pool ({len(train_shuffled)}) too small for requested non-SFT-train splits ({reserved_train})"
            )
    else:
        resolved_sft_train_size = sft_train_size
        if resolved_sft_train_size + reserved_train > len(train_shuffled):
            raise ValueError(
                f"requested {resolved_sft_train_size + reserved_train} train examples, "
                f"but only {len(train_shuffled)} valid examples are available"
            )

    if dev_size is None and blind_size is None:
        resolved_dev_size = len(test_shuffled) // 2
        resolved_blind_size = len(test_shuffled) - resolved_dev_size
    elif dev_size is not None and blind_size is None:
        resolved_dev_size = dev_size
        resolved_blind_size = len(test_shuffled) - dev_size
    elif dev_size is None and blind_size is not None:
        resolved_blind_size = blind_size
        resolved_dev_size = len(test_shuffled) - blind_size
    else:
        resolved_dev_size = dev_size
        resolved_blind_size = blind_size

    if resolved_dev_size < 1 or resolved_blind_size < 1:
        raise ValueError("dev_size and blind_size must both be positive")
    if resolved_dev_size + resolved_blind_size > len(test_shuffled):
        raise ValueError(
            f"requested dev ({resolved_dev_size}) + blind ({resolved_blind_size}) > available test pool ({len(test_shuffled)})"
        )

    offset = 0
    sft_train_items, offset = _take_slice(train_shuffled, offset, resolved_sft_train_size, "sft_train")
    sft_valid_items, offset = _take_slice(train_shuffled, offset, sft_valid_size, "sft_valid")
    rollout_items, offset = _take_slice(train_shuffled, offset, rollout_size, "rollout")
    replay_items, offset = _take_slice(train_shuffled, offset, replay_size, "replay")
    monitor_items, offset = _take_slice(train_shuffled, offset, monitor_size, "monitor")

    test_offset = 0
    dev_items, test_offset = _take_slice(test_shuffled, test_offset, resolved_dev_size, "dev")
    blind_items, test_offset = _take_slice(test_shuffled, test_offset, resolved_blind_size, "blind")

    all_named_splits = {
        "sft_train": sft_train_items,
        "sft_valid": sft_valid_items,
        "rollout": rollout_items,
        "replay": replay_items,
        "monitor": monitor_items,
        "dev": dev_items,
        "blind": blind_items,
    }

    # Format records and enforce explicit zero-leakage invariants before writing.
    global_prompts: set[str] = set()
    global_ids: set[str] = set()
    family_owner: dict[str, str] = {}

    def _assign_records(
        split_name: str,
        items: Sequence[dict[str, Any]],
        *,
        include_cot_response: bool,
    ) -> list[dict[str, Any]]:
        formatted: list[dict[str, Any]] = []
        for idx, item in enumerate(items):
            qid = f"gsm8k-{split_name}-{idx:05d}"
            family = f"{split_name}_{item['bucket']}"
            pkey = item["prompt_key"]
            if pkey in global_prompts:
                raise RuntimeError(f"leakage detected: duplicate prompt in {split_name}")
            if qid in global_ids:
                raise RuntimeError(f"leakage detected: duplicate id {qid}")
            if family_owner.setdefault(family, split_name) != split_name:
                raise RuntimeError(f"leakage detected: family {family} shared across splits")
            global_prompts.add(pkey)
            global_ids.add(qid)
            row: dict[str, Any] = {
                "id": qid,
                "family": family,
                "prompt": item["prompt"],
                "answer": item["answer"],
            }
            if include_cot_response:
                row["response"] = item["response"]
            formatted.append(row)
        return formatted

    sft_train_full = _assign_records("sft_train", sft_train_items, include_cot_response=True)
    sft_valid_full = _assign_records("sft_valid", sft_valid_items, include_cot_response=True)
    rollout_rows = _assign_records("rollout", rollout_items, include_cot_response=False)
    replay_rows = _assign_records("replay", replay_items, include_cot_response=True)
    monitor_rows = _assign_records("monitor", monitor_items, include_cot_response=True)
    dev_rows = _assign_records("dev", dev_items, include_cot_response=False)
    blind_rows = _assign_records("blind", blind_items, include_cot_response=False)

    sft_train_rows = [{"prompt": r["prompt"], "response": r["response"]} for r in sft_train_full]
    sft_valid_rows = [{"prompt": r["prompt"], "response": r["response"]} for r in sft_valid_full]

    out_root.mkdir(parents=True, exist_ok=True)
    rsi_dir = out_root / "rsi"
    rsi_dir.mkdir(parents=True, exist_ok=True)

    output_files: dict[str, Path] = {
        "sft_train.jsonl": out_root / "sft_train.jsonl",
        "sft_valid.jsonl": out_root / "sft_valid.jsonl",
        "rsi/rollout.jsonl": rsi_dir / "rollout.jsonl",
        "rsi/replay.jsonl": rsi_dir / "replay.jsonl",
        "rsi/monitor.jsonl": rsi_dir / "monitor.jsonl",
        "rsi/dev.jsonl": rsi_dir / "dev.jsonl",
        "rsi/blind.jsonl": rsi_dir / "blind.jsonl",
    }

    _write_jsonl(output_files["sft_train.jsonl"], sft_train_rows)
    _write_jsonl(output_files["sft_valid.jsonl"], sft_valid_rows)
    _write_jsonl(output_files["rsi/rollout.jsonl"], rollout_rows)
    _write_jsonl(output_files["rsi/replay.jsonl"], replay_rows)
    _write_jsonl(output_files["rsi/monitor.jsonl"], monitor_rows)
    _write_jsonl(output_files["rsi/dev.jsonl"], dev_rows)
    _write_jsonl(output_files["rsi/blind.jsonl"], blind_rows)

    if export_verl_parquet:
        verl_dir = out_root / "verl"
        verl_train_path = verl_dir / "train.parquet"
        verl_test_path = verl_dir / "test.parquet"
        dev_with_response = [
            {**row, "response": item["response"]}
            for row, item in zip(dev_rows, dev_items, strict=True)
        ]
        _export_verl_parquet(verl_train_path, sft_train_full, "train")
        _export_verl_parquet(verl_test_path, dev_with_response, "test")
        output_files["verl/train.parquet"] = verl_train_path
        output_files["verl/test.parquet"] = verl_test_path

    files_sha256 = {
        rel: file_sha256(path) for rel, path in sorted(output_files.items())
    }
    token_stats: dict[str, Any] = {}
    if prompt_token_counter is not None:
        for name, items in all_named_splits.items():
            p_lens = [int(it["prompt_tokens"]) for it in items if it["prompt_tokens"] is not None]
            r_lens = [int(it["response_tokens"]) for it in items if it["response_tokens"] is not None]
            t_lens = [p + r for p, r in zip(p_lens, r_lens)]
            token_stats[name] = {
                "prompt_tokens": _percentiles(p_lens),
                "response_tokens_with_eos": _percentiles(r_lens),
                "total_tokens": _percentiles(t_lens),
            }

    family_counts = {
        split_name: dict(sorted(Counter(f"{split_name}_{it['bucket']}" for it in items).items()))
        for split_name, items in all_named_splits.items()
    }

    manifest: dict[str, Any] = {
        "dataset": "gsm8k",
        "verifier": "gsm8k",
        "answer_format": answer_format,
        "strip_calc_tags": strip_calc_tags,
        "seed": seed,
        "seq_len": seq_len,
        "max_new_tokens": max_new_tokens,
        "source_files": {
            "train": {"path": str(train_path), "sha256": file_sha256(train_path), "raw_count": len(raw_train)},
            "test": {"path": str(test_path), "sha256": file_sha256(test_path), "raw_count": len(raw_test)},
        },
        "tokenizer": tokenizer_meta,
        "filtered_counts": dict(sorted(filter_stats.items())),
        "available_after_filter": {
            "train_pool": len(train_pool),
            "test_pool": len(test_pool),
        },
        "splits": {name: len(items) for name, items in all_named_splits.items()},
        "family_counts": family_counts,
        "token_stats": token_stats,
        "disjoint_verified": True,
        "files_sha256": files_sha256,
        "dataset_sha256": manifest_sha256(files_sha256),
    }
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=None, help="directory containing train/test JSONL or Parquet")
    parser.add_argument("--train-file", type=Path, default=None, help="explicit train JSONL or Parquet file")
    parser.add_argument("--test-file", type=Path, default=None, help="explicit test JSONL or Parquet file")
    parser.add_argument("--output-dir", type=Path, required=True, help="output directory for splits and manifest.json")
    parser.add_argument("--tokenizer", type=str, default=None, help="HF tokenizer or model dir for length filtering")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--sft-train-size", type=int, default=0, help="0 uses all remaining train pool")
    parser.add_argument("--sft-valid-size", type=int, default=128)
    parser.add_argument("--rollout-size", type=int, default=256)
    parser.add_argument("--replay-size", type=int, default=256)
    parser.add_argument("--monitor-size", type=int, default=64)
    parser.add_argument("--dev-size", type=int, default=None, help="defaults to half of test pool")
    parser.add_argument("--blind-size", type=int, default=None, help="defaults to remaining half of test pool")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--answer-format", choices=("hash", "final"), default="hash")
    parser.add_argument("--keep-calc-tags", action="store_true", help="preserve <<expr=val>> GSM8K annotations")
    parser.add_argument("--question-field", type=str, default="question")
    parser.add_argument("--answer-field", type=str, default="answer")
    parser.add_argument("--export-verl-parquet", action="store_true", help="also write verl/train.parquet & test.parquet")
    args = parser.parse_args(argv)

    if args.input_dir is None and (args.train_file is None or args.test_file is None):
        parser.error("provide --input-dir or both --train-file and --test-file")
    if args.seq_len < 1 or args.max_new_tokens < 1 or args.max_new_tokens >= args.seq_len:
        parser.error("--max-new-tokens must be positive and smaller than --seq-len")
    if args.sft_train_size < 0:
        parser.error("--sft-train-size must be >= 0")
    for key in ("sft_valid_size", "rollout_size", "replay_size", "monitor_size"):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    for key in ("dev_size", "blind_size"):
        val = getattr(args, key)
        if val is not None and val < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        train_file = args.train_file or _resolve_split_file(args.input_dir, "train")
        test_file = args.test_file or _resolve_split_file(args.input_dir, "test")
        manifest = build_gsm8k_dataset(
            train_file=train_file,
            test_file=test_file,
            output_dir=args.output_dir,
            seed=args.seed,
            sft_train_size=args.sft_train_size if args.sft_train_size > 0 else None,
            sft_valid_size=args.sft_valid_size,
            rollout_size=args.rollout_size,
            replay_size=args.replay_size,
            monitor_size=args.monitor_size,
            dev_size=args.dev_size,
            blind_size=args.blind_size,
            seq_len=args.seq_len,
            max_new_tokens=args.max_new_tokens,
            tokenizer_path=args.tokenizer,
            strip_calc_tags=not args.keep_calc_tags,
            answer_format=args.answer_format,
            question_field=args.question_field,
            answer_field=args.answer_field,
            export_verl_parquet=args.export_verl_parquet,
        )
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f"GSM8K dataset error: {error}", file=sys.stderr)
        return 1
    print(json.dumps({
        "output_dir": str(args.output_dir.expanduser().resolve()),
        "dataset_sha256": manifest["dataset_sha256"],
        "splits": manifest["splits"],
        "filtered_counts": manifest["filtered_counts"],
        "disjoint_verified": manifest["disjoint_verified"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
