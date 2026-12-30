"""PR #8 E3: 100-question same-prefix Teacher vs Student continuation error-recovery probe.

Zero-training pure inference study:
  1. Stratify-sample 100 questions from rollout.jsonl by Seed SFT (S) hit tier:
     0/6 (50), 1-2/6 (30), 3-4/6 (20), fixing one deterministic non-correct student trace.
  2. Strip final answer / EOS and construct prefix cutpoints at reasoning token ratios
     {0%, 10%, 25%, 50%, 75%, 90%}, plus automatic first arithmetic-equation error
     `pre_error` / `post_error` cutpoints (unverified/conceptual errors tracked separately).
  3. Run paired k=3 continuations from identical token prefixes on frozen 4B Teacher and
     0.8B Student (max_new_tokens=192, seq_len=576, T=0.6, top_k=40), verify with GSM8K,
     perform equal-generation-length matched checks, and emit a P2-1 (E4) routing verdict.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from decimal import Decimal, InvalidOperation
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any, Callable, Mapping, Optional, Sequence
import unicodedata

import numpy as np
import torch

from src.contracts import file_sha256
from src.datasets.gsm8k import _canonical_decimal_str, _read_jsonl_strict, _write_jsonl
from src.models.hf_model import HFCausalLM, hf_checkpoint_manifest
from src.rsi.evaluate import GSM8KVerifier, _extract_last_boxed_on_line
from src.train import _autocast_context

DEFAULT_RATIOS: tuple[float, ...] = (0.0, 0.10, 0.25, 0.50, 0.75, 0.90)
DEFAULT_TIER_TARGETS: dict[str, int] = {"0": 50, "1-2": 30, "3-4": 20}
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 42

_FINAL_LINE_PATTERNS = (
    re.compile(r"^####\s*.+$"),
    re.compile(r"^Final(?:\s+Answer)?\s*:\s*.+$", re.IGNORECASE),
)
# Matches numeric expressions with operators (no variable letters except 'x' between numbers).
_NUM_TOKEN = r"(?:[$£€¥]\s*)?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?%?"
_OP_TOKEN = r"(?:[+\-*/×÷]|\bx\b|\bof\b)"
_LHS_EXPR_RE = re.compile(
    rf"(?P<lhs>(?:[+\-(]|\s)*{_NUM_TOKEN}(?:\s*(?:[+\-*/×÷)]|\bx\b|\bof\b|\()\s*|\s+)*{_NUM_TOKEN}[)\s]*)"
)
_LEADING_NUM_RE = re.compile(
    r"^\s*(?P<sign>[+-])?\s*(?:[$£€¥]\s*)?(?P<num>(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?)(?P<pct>%?)"
)
_HAS_OPERATOR_RE = re.compile(r"(?:\d\s*[+\-*/×÷]\s*[(\d$£€¥]|\d\s+[xX]\s+\d|%\s+of\s+)")
_PURE_EXPR_CHARS_RE = re.compile(r"^[0-9\s.,+\-*/×÷()$£€¥%]+$")


def strip_final_answer(response: str) -> str:
    """Remove trailing explicit final-answer line (`####`, `Final:`, or trailing `\\boxed{}`)."""
    text = unicodedata.normalize("NFC", str(response)).rstrip()
    if not text:
        return ""
    lines = text.split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    while lines:
        last = lines[-1].strip()
        if any(pat.fullmatch(last) for pat in _FINAL_LINE_PATTERNS):
            lines.pop()
            while lines and not lines[-1].strip():
                lines.pop()
            continue
        if _extract_last_boxed_on_line(last) is not None and len(last) <= 64 and "=" not in last:
            lines.pop()
            while lines and not lines[-1].strip():
                lines.pop()
            continue
        break
    return "\n".join(lines).rstrip()


def _preprocess_arithmetic_expr(expr: str) -> Optional[str]:
    """Normalize currency, commas, ×/÷, `x` between digits, and `%` into pure Python AST expr."""
    s = unicodedata.normalize("NFKC", expr).strip()
    if not s:
        return None
    # Replace unicode multiplication/division and '50% of 80' -> '(50/100) * 80'.
    s = s.replace("×", "*").replace("÷", "/").replace("−", "-").replace("–", "-")
    s = re.sub(r"(\d)\s*[xX]\s*(\d)", r"\1 * \2", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%\s+of\s+", r"(\1 / 100) * ", s, flags=re.IGNORECASE)
    # Skip ambiguous colloquial shorthand like `100 - 20%` or `50 + 10%` to avoid false positives.
    if re.search(r"[+\-]\s*\d+(?:\.\d+)?\s*%", s):
        return None
    # Strip currency symbols and thousands commas inside numbers.
    s = re.sub(r"[$£€¥]", "", s)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    # Convert remaining standalone percentages `25%` -> `(25/100)`.
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1 / 100)", s)
    # Reject any lingering letters or non-arithmetic characters (e.g. algebraic variables `x`, `y`).
    if not _PURE_EXPR_CHARS_RE.fullmatch(s):
        return None
    # Reject ambiguous implicit multiplication or empty parens.
    if "()" in s or "**" in s or "//" in s:
        return None
    return s.strip()


def _eval_ast_decimal(node: ast.AST) -> Decimal:
    if isinstance(node, ast.Expression):
        return _eval_ast_decimal(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return Decimal(str(node.value))
    if isinstance(node, ast.UnaryOp):
        val = _eval_ast_decimal(node.operand)
        if isinstance(node.op, ast.UAdd):
            return +val
        if isinstance(node.op, ast.USub):
            return -val
        raise ValueError("unsupported unary op")
    if isinstance(node, ast.BinOp):
        left = _eval_ast_decimal(node.left)
        right = _eval_ast_decimal(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError("division by zero")
            return left / right
        raise ValueError("unsupported binary op")
    raise ValueError(f"unsupported AST node: {type(node).__name__}")


def safe_eval_arithmetic(expr: str) -> Optional[Decimal]:
    """Safely evaluate a pure numeric arithmetic expression to `Decimal`, or return `None`."""
    cleaned = _preprocess_arithmetic_expr(expr)
    if not cleaned:
        return None
    try:
        tree = ast.parse(cleaned, mode="eval")
        val = _eval_ast_decimal(tree)
    except (SyntaxError, ValueError, ZeroDivisionError, InvalidOperation, OverflowError):
        return None
    return val if val.is_finite() else None


def _extract_rhs_expression_or_number(rhs_raw: str) -> Optional[tuple[str, Decimal, int, bool]]:
    """Extract either a pure arithmetic expression or leading numeric value from RHS of `=`.

    Returns `(matched_text, decimal_value, end_offset_in_rhs_raw, has_percent_unit)`.
    """
    stripped = rhs_raw.strip()
    if not stripped:
        return None
    # First check if the entire segment (before punctuation/words) is itself a pure arithmetic expression
    # (for chained equalities like `2 * (3 + 4) = 2 * 7 = 14`).
    clean_seg = re.split(r"[.;,\n]|\s+(?:so|then|which|and|or|because|since|therefore|giving|equals)\b", rhs_raw, maxsplit=1, flags=re.IGNORECASE)[0]
    if _HAS_OPERATOR_RE.search(clean_seg):
        val = safe_eval_arithmetic(clean_seg)
        if val is not None:
            end_pos = len(clean_seg.rstrip())
            return clean_seg.strip(), val, end_pos, "%" in clean_seg

    m = _LEADING_NUM_RE.match(rhs_raw)
    if not m:
        return None
    # Guard against leading number immediately followed by an operator (partial parse of e.g. `2 * 7 apples`).
    tail = rhs_raw[m.end():]
    if re.match(r"^\s*[+\-*/×÷]", tail):
        # Try extracting the arithmetic expression prefix before trailing English unit words.
        m_expr = re.match(
            r"^\s*(?:[+\-(]|\s)*(?:[$£€¥]?\d[\d,]*(?:\.\d+)?%?)(?:\s*(?:[+\-*/×÷)]|\bx\b|\()\s*(?:[$£€¥]?\d[\d,]*(?:\.\d+)?%?)?[)\s]*)+",
            rhs_raw,
        )
        if m_expr:
            val = safe_eval_arithmetic(m_expr.group(0))
            if val is not None:
                return m_expr.group(0).strip(), val, m_expr.end(), "%" in m_expr.group(0)
        return None

    sign = m.group("sign") or ""
    num_str = m.group("num").replace(",", "")
    has_pct = bool(m.group("pct"))
    try:
        raw_val = Decimal(f"{sign}{num_str}")
    except InvalidOperation:
        return None
    val = raw_val / Decimal(100) if has_pct else raw_val
    return rhs_raw[: m.end()].strip(), val, m.end(), has_pct


def _extract_lhs_candidate(lhs_raw: str) -> Optional[tuple[str, int]]:
    """Extract the trailing pure arithmetic expression immediately before `=`."""
    if not lhs_raw.strip():
        return None
    # Find the rightmost contiguous arithmetic span ending at the end of `lhs_raw`.
    # Allow 'x' between digits and '% of' inside the span.
    s = lhs_raw.rstrip()
    if not s:
        return None
    # Scan backwards from the end of `s` across valid arithmetic characters and 'x'/'of' connectors.
    pos = len(s)
    while pos > 0:
        ch = s[pos - 1]
        if ch in "0123456789.,+-*/×÷−–()$£€¥% \t":
            pos -= 1
            continue
        # Allow 'of' (for '50% of 80') or 'x'/'X' when preceded/followed by spaces & digits.
        if pos >= 2 and s[pos - 2 : pos].lower() == "of" and (pos == 2 or s[pos - 3].isspace()):
            pos -= 2
            continue
        if ch in "xX" and (pos == 1 or s[pos - 2].isspace() or s[pos - 2].isdigit()):
            pos -= 1
            continue
        break
    cand = s[pos:].strip()
    # Trim leading stray punctuation/operators that aren't unary +/- or '('.
    while cand and cand[0] in ".,*/×÷)":
        cand = cand[1:].lstrip()
    # Reject algebraic identifiers directly attached to the expression without whitespace (e.g. `a3 + 5`),
    # while allowing normal English words separated by space (e.g. `pays 8 * 4 = 36`).
    if pos > 0 and s[pos - 1].isalpha() and (pos >= len(s) or not s[pos].isspace()):
        return None
    if not cand or not _HAS_OPERATOR_RE.search(cand):
        return None
    start_offset = len(s) - len(cand)
    # Double-check exact substring match.
    idx = lhs_raw.rfind(cand)
    if idx < 0:
        idx = start_offset
    return cand, idx


def _values_match(lhs_val: Decimal, rhs_val: Decimal, *, rhs_has_pct: bool) -> bool:
    """Return True if LHS and RHS match within benign rounding tolerance or % unit convention."""
    tol = max(Decimal("0.015"), abs(lhs_val) * Decimal("1e-4"))
    if abs(lhs_val - rhs_val) <= tol:
        return True
    # Benign percentage convention: e.g. `20/100 * 100 = 20%` (lhs=20, rhs=0.20 with `%` unit).
    if rhs_has_pct and abs(lhs_val - rhs_val * Decimal(100)) <= max(Decimal("0.015"), abs(lhs_val) * Decimal("1e-4")):
        return True
    return False


def detect_first_arithmetic_error(reasoning_text: str) -> Optional[dict[str, Any]]:
    """Detect the first verifiable arithmetic calculation discrepancy in CoT reasoning text.

    Returns `None` when all explicit numeric equations are locally valid (e.g. conceptual setup
    errors) or no explicit numeric equation is present. Zero false positives is prioritized.
    """
    text = unicodedata.normalize("NFC", str(reasoning_text))
    if not text or "=" not in text:
        return None

    offset = 0
    for line_idx, line in enumerate(text.split("\n")):
        if "=" in line:
            # Split by `=` while preserving character positions (supports chained equalities).
            eq_positions = [m.start() for m in re.finditer(r"=", line)]
            for idx_pos, eq_pos in enumerate(eq_positions):
                seg_start = (eq_positions[idx_pos - 1] + 1) if idx_pos > 0 else 0
                seg_end = eq_positions[idx_pos + 1] if idx_pos + 1 < len(eq_positions) else len(line)
                lhs_seg = line[seg_start:eq_pos]
                rhs_seg = line[eq_pos + 1 : seg_end]

                lhs_parsed = _extract_lhs_candidate(lhs_seg)
                if lhs_parsed is None:
                    continue
                lhs_str, lhs_rel_start = lhs_parsed
                lhs_val = safe_eval_arithmetic(lhs_str)
                if lhs_val is None:
                    continue

                rhs_parsed = _extract_rhs_expression_or_number(rhs_seg)
                if rhs_parsed is None:
                    continue
                rhs_str, rhs_val, rhs_rel_end, rhs_has_pct = rhs_parsed

                # In colloquial run-on equalities like `3 + 5 = 8 + 2 = 10`, check whether
                # `lhs_val` matches the leading intermediate number (`8`) before the next op.
                has_next_eq = idx_pos + 1 < len(eq_positions)
                lead_match = _LEADING_NUM_RE.match(rhs_seg) if has_next_eq else None
                lead_val: Optional[Decimal] = None
                lead_has_pct = False
                if lead_match is not None:
                    try:
                        raw_lv = Decimal(f"{lead_match.group('sign') or ''}{lead_match.group('num').replace(',', '')}")
                        lead_has_pct = bool(lead_match.group("pct"))
                        lead_val = raw_lv / Decimal(100) if lead_has_pct else raw_lv
                    except InvalidOperation:
                        lead_val = None

                if _values_match(lhs_val, rhs_val, rhs_has_pct=rhs_has_pct):
                    continue
                if lead_val is not None and _values_match(lhs_val, lead_val, rhs_has_pct=lead_has_pct):
                    continue

                if lead_match is not None and lead_val is not None and _HAS_OPERATOR_RE.search(rhs_seg):
                    rhs_str = rhs_seg[: lead_match.end()].strip()
                    rhs_val = lead_val
                    rhs_rel_end = lead_match.end()

                abs_eq_start = offset + seg_start + lhs_rel_start
                abs_eq_sign = offset + eq_pos
                abs_rhs_end = offset + eq_pos + 1 + rhs_rel_end
                return {
                    "line_index": line_idx,
                    "equation_text": text[abs_eq_start:abs_rhs_end],
                    "lhs_text": lhs_str,
                    "rhs_text": rhs_str,
                    "lhs_value": _canonical_decimal_str(lhs_val),
                    "rhs_value": _canonical_decimal_str(rhs_val),
                    "eq_start_char": abs_eq_start,
                    "eq_sign_char": abs_eq_sign,
                    "rhs_end_char": abs_rhs_end,
                }
        offset += len(line) + 1
    return None


def _hit_tier(hits: int) -> Optional[str]:
    if hits == 0:
        return "0"
    if hits in (1, 2):
        return "1-2"
    if hits in (3, 4):
        return "3-4"
    return None


def select_e3_questions(
    rollout_questions: Sequence[Mapping[str, Any]],
    student_rollouts: Sequence[Mapping[str, Any]],
    *,
    tier_targets: Mapping[str, int] = DEFAULT_TIER_TARGETS,
    seed: int = 20261230,
) -> list[dict[str, Any]]:
    """Stratify-sample questions by S hit tier and fix one deterministic wrong student trajectory."""
    by_qid: dict[str, list[dict[str, Any]]] = {q["id"]: [] for q in rollout_questions}
    for row in student_rollouts:
        qid = row["id"]
        if qid not in by_qid:
            raise ValueError(f"unknown rollout question id: {qid}")
        by_qid[qid].append(dict(row))

    for qid in by_qid:
        by_qid[qid].sort(key=lambda r: int(r["sample"]))

    buckets_by_tier: dict[str, dict[str, list[dict[str, Any]]]] = {
        tier: {"simple": [], "complex": []} for tier in tier_targets
    }
    for q in rollout_questions:
        qid = q["id"]
        attempts = by_qid[qid]
        hits = sum(1 for r in attempts if r["result"] == "correct")
        tier = _hit_tier(hits)
        if tier not in buckets_by_tier:
            continue
        # Fix one deterministic non-correct student trajectory: prefer 'wrong', then other failures.
        non_correct = [r for r in attempts if r["result"] != "correct"]
        if not non_correct:
            continue
        priority = {"wrong": 0, "unparseable": 1, "too_long": 2, "no_eos": 3}
        chosen = min(non_correct, key=lambda r: (priority.get(r["result"], 9), int(r["sample"])))
        diff_bucket = "simple" if str(q.get("family", "")).endswith("_simple") else "complex"
        buckets_by_tier[tier][diff_bucket].append({
            "id": qid,
            "family": q["family"],
            "prompt": q["prompt"],
            "answer": q["answer"],
            "tier": tier,
            "s_hits": hits,
            "s_samples": len(attempts),
            "selected_sample": int(chosen["sample"]),
            "selected_result": chosen["result"],
            "student_response": chosen["response"],
        })

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for tier, target in tier_targets.items():
        s_list = sorted(buckets_by_tier[tier]["simple"], key=lambda r: r["id"])
        c_list = sorted(buckets_by_tier[tier]["complex"], key=lambda r: r["id"])
        rng.shuffle(s_list)
        rng.shuffle(c_list)
        total_avail = len(s_list) + len(c_list)
        if total_avail < target:
            raise ValueError(
                f"tier {tier!r} needs {target} questions, but only {total_avail} available "
                f"(simple={len(s_list)}, complex={len(c_list)})"
            )
        half = target // 2
        take_s = min(half, len(s_list))
        take_c = min(target - take_s, len(c_list))
        if take_s + take_c < target:
            take_s = min(len(s_list), target - take_c)
        chosen_tier = s_list[:take_s] + c_list[:take_c]
        chosen_tier.sort(key=lambda r: r["id"])
        selected.extend(chosen_tier)

    return selected


def build_prefix_cutpoints(
    reasoning_text: str,
    encode_fn: Callable[[str], list[int]],
    *,
    ratios: Sequence[float] = DEFAULT_RATIOS,
) -> dict[str, Any]:
    """Compute deduplicated reasoning-token cutpoints for ratios and `pre_error`/`post_error`."""
    reasoning_ids = list(encode_fn(reasoning_text)) if reasoning_text else []
    total_len = len(reasoning_ids)

    label_to_cut: dict[str, int] = {}
    for ratio in ratios:
        key = f"ratio_{int(round(ratio * 100))}"
        if ratio <= 0.0 or total_len == 0:
            cut = 0
        else:
            cut = min(total_len, max(0, int(round(ratio * total_len))))
        label_to_cut[key] = cut

    err = detect_first_arithmetic_error(reasoning_text)
    if err is not None and total_len > 0:
        pre_text = reasoning_text[: err["eq_start_char"]].rstrip()
        post_text = reasoning_text[: err["rhs_end_char"]]
        pre_cut = len(encode_fn(pre_text)) if pre_text else 0
        post_cut = len(encode_fn(post_text)) if post_text else 0
        pre_cut = min(total_len, max(0, pre_cut))
        post_cut = min(total_len, max(0, post_cut))
        if post_cut <= pre_cut and pre_cut < total_len:
            post_cut = min(total_len, pre_cut + 1)
        label_to_cut["pre_error"] = pre_cut
        label_to_cut["post_error"] = post_cut

    unique_cuts = sorted(set(label_to_cut.values()))
    return {
        "reasoning_text": reasoning_text,
        "reasoning_token_len": total_len,
        "reasoning_ids": reasoning_ids,
        "label_to_cut": label_to_cut,
        "unique_cuts": unique_cuts,
        "error_detected": err is not None,
        "error_info": err,
    }


def _continuation_seed(base_seed: int, qid: str, cut: int, sample_idx: int) -> int:
    raw = hashlib.sha256(f"{base_seed}:{qid}:cut={cut}:s={sample_idx}".encode("utf-8")).digest()
    return int.from_bytes(raw[:8], "big")


@torch.no_grad()
def run_model_continuations(
    model: HFCausalLM,
    specs: Sequence[Mapping[str, Any]],
    *,
    repeats: int = 3,
    max_new_tokens: int = 192,
    seq_len: int = 576,
    temperature: float = 0.6,
    top_k: int = 40,
    batch_size: int = 64,
    seed: int = 20261230,
    amp: str = "bf16",
    model_role: str = "student",
) -> list[dict[str, Any]]:
    """Generate k continuations per unique `(question, cut)` prefix and verify full stitched responses."""
    model.eval()
    verifier = GSM8KVerifier()
    eos_id = int(model.eos_token_id)
    device = next(model.parameters()).device
    effective_amp = "none" if (device.type == "cpu" and amp == "fp16") else amp
    rng_devices = [device.index if device.index is not None else 0] if device.type == "cuda" else []

    expanded_meta: list[tuple[Mapping[str, Any], int, int, list[int], list[int]]] = []
    expanded_prefixes: list[list[int]] = []
    for item in specs:
        prompt_ids = model.encode_prompt(item["prompt"])
        r_ids = item["reasoning_ids"]
        for cut in item["unique_cuts"]:
            prefix_r = r_ids[:cut]
            full_prefix = prompt_ids + prefix_r
            if len(full_prefix) + max_new_tokens > seq_len:
                raise ValueError(
                    f"prefix length {len(full_prefix)} + max_new_tokens {max_new_tokens} > seq_len {seq_len} for {item['id']}"
                )
            for s_idx in range(repeats):
                expanded_meta.append((item, cut, s_idx, prompt_ids, prefix_r))
                expanded_prefixes.append(full_prefix)

    def _seed_chunk(chunk_indices: list[int]) -> None:
        key = ",".join(
            f"{expanded_meta[i][0]['id']}:{expanded_meta[i][1]}:{expanded_meta[i][2]}"
            for i in chunk_indices
        )
        raw = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
        s_val = int.from_bytes(raw[:8], "big")
        torch.manual_seed(s_val)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(s_val)

    with torch.random.fork_rng(devices=rng_devices):
        with _autocast_context(device, effective_amp):
            suffixes = model.generate_batch(
                expanded_prefixes,
                max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                eos_token_id=eos_id,
                batch_size=batch_size,
                allow_left_pad=True,
                use_cache=True,
                seed_fn=_seed_chunk,
            )

    records: list[dict[str, Any]] = []
    for (item, cut, s_idx, prompt_ids, prefix_r), cont_tokens in zip(
        expanded_meta, suffixes, strict=True
    ):
        ended = eos_id in cont_tokens
        gen_len = cont_tokens.index(eos_id) + 1 if ended else len(cont_tokens)
        trimmed_cont = cont_tokens[: cont_tokens.index(eos_id)] if ended else cont_tokens
        stitched_ids = prefix_r + trimmed_cont
        continuation_text = model.decode_tokens(trimmed_cont, skip_special_tokens=False)
        full_response = model.decode_tokens(stitched_ids, skip_special_tokens=False)

        if not ended:
            result = "no_eos"
        elif len(prompt_ids) + len(stitched_ids) + 1 > seq_len:
            result = "too_long"
        else:
            result = verifier.verify(full_response, item["answer"], ended=True)

        records.append({
            "role": model_role,
            "id": item["id"],
            "family": item["family"],
            "tier": item["tier"],
            "cut": int(cut),
            "sample": int(s_idx),
            "prefix_tokens": len(prefix_r),
            "generated_tokens": int(gen_len),
            "ended": bool(ended),
            "result": result,
            "continuation": continuation_text,
            "full_response": full_response,
        })
    return records


def _paired_mean_ci(
    values: Sequence[float],
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": None, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(n, size=(draws, n))
    boot = arr[idx].mean(axis=1)
    return {
        "n": int(n),
        "mean": float(arr.mean()),
        "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
    }


def _length_matched_advantage(
    q_records: Sequence[tuple[str, list[dict[str, Any]], list[dict[str, Any]]]],
    *,
    tol_tokens: int = 16,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute equal-generation-length matched Teacher - Student accuracy delta.

    Method 1 (within-question closest-length pair): for each question, match each Teacher
    and Student continuation pair within `|len_T - len_S| <= tol_tokens` (closest pair per
    question), then average per-question accuracy differences with paired bootstrap 95% CI.
    Method 2 (length-bin stratified): bin all continuations by 32-token buckets and take
    common-support weighted average of (T_acc(bin) - S_acc(bin)).
    """
    per_q_deltas: list[float] = []
    pair_t_lens: list[int] = []
    pair_s_lens: list[int] = []
    bin_t: dict[int, list[int]] = {}
    bin_s: dict[int, list[int]] = {}

    for _qid, t_rows, s_rows in q_records:
        for r in t_rows:
            bin_t.setdefault(int(r["generated_tokens"]) // 32, []).append(int(r["result"] == "correct"))
        for r in s_rows:
            bin_s.setdefault(int(r["generated_tokens"]) // 32, []).append(int(r["result"] == "correct"))

        # Find all pairs within tol_tokens; average over matched pairs for this question.
        matched_diffs = []
        matched_tl = []
        matched_sl = []
        for tr in t_rows:
            for sr in s_rows:
                if abs(int(tr["generated_tokens"]) - int(sr["generated_tokens"])) <= tol_tokens:
                    matched_diffs.append(int(tr["result"] == "correct") - int(sr["result"] == "correct"))
                    matched_tl.append(int(tr["generated_tokens"]))
                    matched_sl.append(int(sr["generated_tokens"]))
        if matched_diffs:
            per_q_deltas.append(float(sum(matched_diffs) / len(matched_diffs)))
            pair_t_lens.extend(matched_tl)
            pair_s_lens.extend(matched_sl)

    within_q = _paired_mean_ci(per_q_deltas, draws=draws, seed=seed)

    common_bins = sorted(set(bin_t) & set(bin_s))
    total_weight = 0.0
    weighted_sum = 0.0
    bin_details: dict[str, Any] = {}
    for b in common_bins:
        w = float(min(len(bin_t[b]), len(bin_s[b])))
        t_acc = float(sum(bin_t[b]) / len(bin_t[b]))
        s_acc = float(sum(bin_s[b]) / len(bin_s[b]))
        weighted_sum += w * (t_acc - s_acc)
        total_weight += w
        bin_details[f"{b * 32}-{(b + 1) * 32 - 1}"] = {
            "n_teacher": len(bin_t[b]),
            "n_student": len(bin_s[b]),
            "teacher_acc": t_acc,
            "student_acc": s_acc,
            "delta": t_acc - s_acc,
        }

    return {
        "tol_tokens": tol_tokens,
        "within_question_matched": {
            **within_q,
            "matched_questions": len(per_q_deltas),
            "total_questions": len(q_records),
            "mean_teacher_tokens": float(np.mean(pair_t_lens)) if pair_t_lens else None,
            "mean_student_tokens": float(np.mean(pair_s_lens)) if pair_s_lens else None,
        },
        "length_bin_stratified": {
            "weighted_delta": float(weighted_sum / total_weight) if total_weight > 0 else None,
            "total_common_weight": int(total_weight),
            "bins": bin_details,
        },
    }


def analyze_e3_results(
    specs: Sequence[Mapping[str, Any]],
    teacher_records: Sequence[Mapping[str, Any]],
    student_records: Sequence[Mapping[str, Any]],
    *,
    ratios: Sequence[float] = DEFAULT_RATIOS,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute E3 prefix recovery curves, pre/post error comparisons, length-matched checks, and E4 gate."""
    t_index: dict[tuple[str, int], list[dict[str, Any]]] = {}
    s_index: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in teacher_records:
        t_index.setdefault((row["id"], int(row["cut"])), []).append(dict(row))
    for row in student_records:
        s_index.setdefault((row["id"], int(row["cut"])), []).append(dict(row))

    def _summarize_label(subset_specs: Sequence[Mapping[str, Any]], label: str) -> dict[str, Any]:
        eligible = [sp for sp in subset_specs if label in sp["label_to_cut"]]
        t_accs, s_accs, diffs = [], [], []
        t_lens, s_lens = [], []
        t_no_eos, s_no_eos = 0, 0
        t_total, s_total = 0, 0
        t_zero_correct_then_fail = 0
        t_zero_correct_count = 0
        q_pairs = []

        for sp in eligible:
            qid = sp["id"]
            cut = int(sp["label_to_cut"][label])
            tr = t_index[(qid, cut)]
            sr = s_index[(qid, cut)]
            q_pairs.append((qid, tr, sr))

            ta = sum(r["result"] == "correct" for r in tr) / len(tr)
            sa = sum(r["result"] == "correct" for r in sr) / len(sr)
            t_accs.append(ta)
            s_accs.append(sa)
            diffs.append(ta - sa)
            t_lens.extend(int(r["generated_tokens"]) for r in tr)
            s_lens.extend(int(r["generated_tokens"]) for r in sr)
            t_no_eos += sum(r["result"] == "no_eos" for r in tr)
            s_no_eos += sum(r["result"] == "no_eos" for r in sr)
            t_total += len(tr)
            s_total += len(sr)

            # Check teacher 0% baseline vs this prefix.
            if "ratio_0" in sp["label_to_cut"]:
                tr0 = t_index[(qid, int(sp["label_to_cut"]["ratio_0"]))]
                t0_solved = any(r["result"] == "correct" for r in tr0)
                if t0_solved:
                    t_zero_correct_count += 1
                    if not any(r["result"] == "correct" for r in tr):
                        t_zero_correct_then_fail += 1

        ci_block = _paired_mean_ci(diffs, draws=draws, seed=seed)
        lm_16 = _length_matched_advantage(q_pairs, tol_tokens=16, draws=draws, seed=seed)
        lm_32 = _length_matched_advantage(q_pairs, tol_tokens=32, draws=draws, seed=seed)
        return {
            "n_questions": len(eligible),
            "teacher_acc": float(np.mean(t_accs)) if t_accs else None,
            "student_acc": float(np.mean(s_accs)) if s_accs else None,
            "teacher_minus_student": ci_block,
            "teacher_mean_tokens": float(np.mean(t_lens)) if t_lens else None,
            "student_mean_tokens": float(np.mean(s_lens)) if s_lens else None,
            "teacher_no_eos_rate": float(t_no_eos / max(1, t_total)),
            "student_no_eos_rate": float(s_no_eos / max(1, s_total)),
            "teacher_solved_at_0pct_count": t_zero_correct_count,
            "teacher_solved_at_0pct_but_failed_here_count": t_zero_correct_then_fail,
            "teacher_collapse_rate_given_0pct_solved": (
                float(t_zero_correct_then_fail / t_zero_correct_count)
                if t_zero_correct_count > 0 else None
            ),
            "length_matched_tol16": lm_16,
            "length_matched_tol32": lm_32,
        }

    ratio_labels = [f"ratio_{int(round(r * 100))}" for r in ratios]
    overall_ratios = {lbl: _summarize_label(specs, lbl) for lbl in ratio_labels}

    by_tier: dict[str, Any] = {}
    for tier in sorted({sp["tier"] for sp in specs}):
        sub = [sp for sp in specs if sp["tier"] == tier]
        by_tier[tier] = {
            "n_questions": len(sub),
            "arithmetic_error_detected_count": sum(1 for sp in sub if sp["error_detected"]),
            "ratios": {lbl: _summarize_label(sub, lbl) for lbl in ratio_labels},
            "pre_error": _summarize_label(sub, "pre_error"),
            "post_error": _summarize_label(sub, "post_error"),
        }

    err_specs = [sp for sp in specs if sp["error_detected"]]
    non_err_specs = [sp for sp in specs if not sp["error_detected"]]
    pre_err_summary = _summarize_label(err_specs, "pre_error")
    post_err_summary = _summarize_label(err_specs, "post_error")

    # Paired pre_error -> post_error drop for Teacher and Student on the exact same error subset.
    t_drops, s_drops = [], []
    post_err_examples: list[dict[str, Any]] = []
    for sp in err_specs:
        qid = sp["id"]
        pre_c = int(sp["label_to_cut"]["pre_error"])
        post_c = int(sp["label_to_cut"]["post_error"])
        t_pre = sum(r["result"] == "correct" for r in t_index[(qid, pre_c)]) / len(t_index[(qid, pre_c)])
        t_post = sum(r["result"] == "correct" for r in t_index[(qid, post_c)]) / len(t_index[(qid, post_c)])
        s_pre = sum(r["result"] == "correct" for r in s_index[(qid, pre_c)]) / len(s_index[(qid, pre_c)])
        s_post = sum(r["result"] == "correct" for r in s_index[(qid, post_c)]) / len(s_index[(qid, post_c)])
        t_drops.append(t_post - t_pre)
        s_drops.append(s_post - s_pre)
        if t_post > 0 and len(post_err_examples) < 12:
            corr_cont = next(r["continuation"] for r in t_index[(qid, post_c)] if r["result"] == "correct")
            post_err_examples.append({
                "id": qid,
                "tier": sp["tier"],
                "answer": sp["answer"],
                "error_equation": sp["error_info"]["equation_text"],
                "lhs_value": sp["error_info"]["lhs_value"],
                "rhs_value": sp["error_info"]["rhs_value"],
                "pre_cut": pre_c,
                "post_cut": post_c,
                "teacher_pre_acc": t_pre,
                "teacher_post_acc": t_post,
                "student_post_acc": s_post,
                "teacher_correct_continuation_snippet": corr_cont[:400],
            })

    # Explicit P2-1 (E4) Routing Gate Verdict on post_error:
    # Condition: post_error (T - S) paired 95% CI lower bound > 0 AND equal-length matched >= +5 pp.
    post_ci = post_err_summary["teacher_minus_student"]["ci95"]
    post_ci_lower = post_ci[0] if post_ci and post_ci[0] is not None else -1.0
    lm16_mean = post_err_summary["length_matched_tol16"]["within_question_matched"]["mean"]
    lm_bin = post_err_summary["length_matched_tol16"]["length_bin_stratified"]["weighted_delta"]
    lm_ref = lm16_mean if lm16_mean is not None else (lm_bin if lm_bin is not None else -1.0)

    # Also compute corroborating 0/6-tier late-prefix average (50%, 75%, 90%) per-question delta.
    tier0_specs = [sp for sp in specs if sp["tier"] == "0"]
    tier0_late_diffs = []
    for sp in tier0_specs:
        qid = sp["id"]
        per_r = []
        for lbl in ("ratio_50", "ratio_75", "ratio_90"):
            cut = int(sp["label_to_cut"][lbl])
            ta = sum(r["result"] == "correct" for r in t_index[(qid, cut)]) / len(t_index[(qid, cut)])
            sa = sum(r["result"] == "correct" for r in s_index[(qid, cut)]) / len(s_index[(qid, cut)])
            per_r.append(ta - sa)
        tier0_late_diffs.append(float(np.mean(per_r)))
    tier0_late_ci = _paired_mean_ci(tier0_late_diffs, draws=draws, seed=seed)

    post_gate_pass = bool(post_ci_lower > 0.0 and lm_ref >= 0.05)
    e4_route = "student_trajectory_opd" if post_gate_pass else "teacher_independent_demo_distill"

    return {
        "total_questions": len(specs),
        "tier_counts": dict(sorted(Counter(sp["tier"] for sp in specs).items())),
        "arithmetic_error_detected_count": len(err_specs),
        "unverified_or_conceptual_error_count": len(non_err_specs),
        "overall_ratios": overall_ratios,
        "by_tier": by_tier,
        "arithmetic_error_subset": {
            "n_questions": len(err_specs),
            "pre_error": pre_err_summary,
            "post_error": post_err_summary,
            "teacher_post_minus_pre": _paired_mean_ci(t_drops, draws=draws, seed=seed),
            "student_post_minus_pre": _paired_mean_ci(s_drops, draws=draws, seed=seed),
            "qualitative_post_error_recoveries": post_err_examples,
        },
        "conceptual_or_unverified_subset": {
            "n_questions": len(non_err_specs),
            "ratios": {lbl: _summarize_label(non_err_specs, lbl) for lbl in ratio_labels},
        },
        "tier0_late_prefix_avg_50_75_90": tier0_late_ci,
        "e4_routing_gate": {
            "post_error_n": len(err_specs),
            "post_error_delta": post_err_summary["teacher_minus_student"]["mean"],
            "post_error_ci95": post_ci,
            "post_error_ci_lower_gt_zero": bool(post_ci_lower > 0.0),
            "post_error_length_matched_tol16": lm16_mean,
            "post_error_length_matched_bin": lm_bin,
            "post_error_length_matched_ge_5pp": bool(lm_ref >= 0.05),
            "gate_passed": post_gate_pass,
            "recommended_e4_route_for_0_of_6": e4_route,
        },
    }


def run_e3_probe(
    *,
    rollout_jsonl: Path,
    student_rollouts_jsonl: Path,
    student_checkpoint: Path,
    teacher_checkpoint: Path,
    results_dir: Path,
    ratios: Sequence[float] = DEFAULT_RATIOS,
    repeats: int = 3,
    max_new_tokens: int = 192,
    seq_len: int = 576,
    temperature: float = 0.6,
    top_k: int = 40,
    student_batch_size: int = 128,
    teacher_batch_size: int = 64,
    seed: int = 20261230,
    device: str = "cuda:0",
    amp: str = "bf16",
) -> dict[str, Any]:
    results_dir.mkdir(parents=True, exist_ok=True)
    t_total = time.monotonic()

    rollout_questions = _read_jsonl_strict(rollout_jsonl)
    student_rollouts = _read_jsonl_strict(student_rollouts_jsonl)
    selected = select_e3_questions(
        rollout_questions, student_rollouts, tier_targets=DEFAULT_TIER_TARGETS, seed=seed
    )

    # Load 0.8B Student first, build exact token prefix specs, and run Student continuations.
    student_sha = hf_checkpoint_manifest(student_checkpoint)["sha256"]
    teacher_sha = hf_checkpoint_manifest(teacher_checkpoint)["sha256"]

    student = HFCausalLM.from_pretrained(
        student_checkpoint, device=device, amp=amp, frozen=True, use_kernels=False
    ).eval()
    student_tok_sha, _ = student.tokenizer_fingerprint()

    specs: list[dict[str, Any]] = []
    for item in selected:
        reasoning = strip_final_answer(item["student_response"])
        cut_info = build_prefix_cutpoints(reasoning, student.encode_text, ratios=ratios)
        specs.append({**item, **cut_info})

    # Save prefix specs (without raw token arrays to keep JSON concise & readable).
    specs_export = [
        {k: v for k, v in sp.items() if k != "reasoning_ids"} for sp in specs
    ]
    _write_jsonl(results_dir / "e3_prefix_specs.jsonl", specs_export)
    print(
        f"[E3] Selected {len(specs)} questions: tiers={dict(Counter(s['tier'] for s in specs))}, "
        f"arithmetic_errors={sum(1 for s in specs if s['error_detected'])}, "
        f"total_unique_prefixes={sum(len(s['unique_cuts']) for s in specs)}",
        flush=True,
    )

    t0 = time.monotonic()
    student_records = run_model_continuations(
        student,
        specs,
        repeats=repeats,
        max_new_tokens=max_new_tokens,
        seq_len=seq_len,
        temperature=temperature,
        top_k=top_k,
        batch_size=student_batch_size,
        seed=seed,
        amp=amp,
        model_role="student",
    )
    student_sec = time.monotonic() - t0
    _write_jsonl(results_dir / "e3_student_continuations.jsonl", student_records)
    print(f"[E3] Student continuations: {len(student_records)} rows in {student_sec:.1f}s", flush=True)

    del student
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    # Load frozen 4B Teacher, verify exact tokenizer alignment, and run paired continuations.
    teacher = HFCausalLM.from_pretrained(
        teacher_checkpoint, device=device, amp=amp, frozen=True, use_kernels=False
    ).eval()
    teacher_tok_sha, _ = teacher.tokenizer_fingerprint()
    if teacher_tok_sha != student_tok_sha:
        raise ValueError(
            f"tokenizer mismatch between teacher ({teacher_tok_sha}) and student ({student_tok_sha})"
        )

    t1 = time.monotonic()
    teacher_records = run_model_continuations(
        teacher,
        specs,
        repeats=repeats,
        max_new_tokens=max_new_tokens,
        seq_len=seq_len,
        temperature=temperature,
        top_k=top_k,
        batch_size=teacher_batch_size,
        seed=seed,
        amp=amp,
        model_role="teacher",
    )
    teacher_sec = time.monotonic() - t1
    _write_jsonl(results_dir / "e3_teacher_continuations.jsonl", teacher_records)
    print(f"[E3] Teacher continuations: {len(teacher_records)} rows in {teacher_sec:.1f}s", flush=True)

    del teacher
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    analysis = analyze_e3_results(specs, teacher_records, student_records, ratios=ratios)
    summary = {
        "student_checkpoint": str(student_checkpoint.resolve()),
        "student_sha256": student_sha,
        "teacher_checkpoint": str(teacher_checkpoint.resolve()),
        "teacher_sha256": teacher_sha,
        "tokenizer_sha256": student_tok_sha,
        "rollout_sha256": file_sha256(rollout_jsonl),
        "student_rollouts_sha256": file_sha256(student_rollouts_jsonl),
        "protocol": {
            "ratios": list(ratios),
            "repeats": repeats,
            "max_new_tokens": max_new_tokens,
            "seq_len": seq_len,
            "temperature": temperature,
            "top_k": top_k,
            "seed": seed,
            "verifier": "gsm8k",
        },
        "timing": {
            "student_seconds": round(student_sec, 3),
            "teacher_seconds": round(teacher_sec, 3),
            "total_seconds": round(time.monotonic() - t_total, 3),
        },
        "analysis": analysis,
    }
    (results_dir / "e3_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    gate = analysis["e4_routing_gate"]
    print(
        f"[E3] Gate verdict: route={gate['recommended_e4_route_for_0_of_6']} | "
        f"post_error (n={gate['post_error_n']}): delta={gate['post_error_delta']}, "
        f"CI95={gate['post_error_ci95']}, lm_tol16={gate['post_error_length_matched_tol16']}",
        flush=True,
    )
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout-jsonl", type=Path, required=True)
    parser.add_argument("--student-rollouts", type=Path, required=True)
    parser.add_argument("--student-checkpoint", type=Path, required=True)
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--seq-len", type=int, default=576)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--student-batch-size", type=int, default=128)
    parser.add_argument("--teacher-batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--amp", choices=("none", "bf16", "fp16"), default="bf16")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run_e3_probe(
        rollout_jsonl=args.rollout_jsonl,
        student_rollouts_jsonl=args.student_rollouts,
        student_checkpoint=args.student_checkpoint,
        teacher_checkpoint=args.teacher_checkpoint,
        results_dir=args.results_dir,
        repeats=args.repeats,
        max_new_tokens=args.max_new_tokens,
        seq_len=args.seq_len,
        temperature=args.temperature,
        top_k=args.top_k,
        student_batch_size=args.student_batch_size,
        teacher_batch_size=args.teacher_batch_size,
        seed=args.seed,
        device=args.device,
        amp=args.amp,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
