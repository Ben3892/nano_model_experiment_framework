"""Deterministic verification and paired evaluation of sampled responses."""

from collections import Counter
import hashlib
import math
from math import comb
import random
import re
import unicodedata

import torch

from ..experiment_data import EOS, SPECIAL_TOKENS, byte_tokens, sft_prompt_tokens
from ..models.hf_model import is_hf_model
from ..train import _autocast_context

INTEGER = re.compile(r"[+-]?[0-9]+")
FLOAT = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
FINAL = re.compile(r"Final:\s*([+-]?[0-9]+)", re.IGNORECASE)
FINAL_LINE = re.compile(r"Final:\s*(.+)", re.IGNORECASE)


def _normalize_text(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


class IntegerVerifier:
    name = "integer"

    def validate_answer(self, answer):
        return type(answer) is int

    def verify(self, response, answer, ended=True):
        if not ended:
            return "no_eos"
        text = response.strip()
        match = FINAL.fullmatch(text.splitlines()[-1].strip()) if text else None
        number = match[1] if match else text
        if not INTEGER.fullmatch(number) or len(number) > 128:
            return "unparseable"
        return "correct" if int(number) == answer else "wrong"


class ExactMatchVerifier:
    name = "exact_match"

    def validate_answer(self, answer):
        return isinstance(answer, str) and bool(answer.strip())

    def verify(self, response, answer, ended=True):
        if not ended:
            return "no_eos"
        text = response.strip()
        if not text:
            return "unparseable"
        last_line = text.splitlines()[-1].strip()
        match = FINAL_LINE.fullmatch(last_line)
        extracted = match[1].strip() if match else text
        if not extracted:
            return "unparseable"
        return "correct" if _normalize_text(extracted) == _normalize_text(str(answer)) else "wrong"


class NumericToleranceVerifier:
    name = "numeric_tol"

    def __init__(self, rel_tol=1e-6, abs_tol=1e-6):
        self.rel_tol = rel_tol
        self.abs_tol = abs_tol

    def validate_answer(self, answer):
        return type(answer) in (int, float) and math.isfinite(answer)

    def verify(self, response, answer, ended=True):
        if not ended:
            return "no_eos"
        text = response.strip()
        if not text:
            return "unparseable"
        last_line = text.splitlines()[-1].strip()
        match = FINAL_LINE.fullmatch(last_line)
        candidate = match[1].strip() if match else text
        if not FLOAT.fullmatch(candidate) or len(candidate) > 128:
            return "unparseable"
        value = float(candidate)
        if not math.isfinite(value):
            return "unparseable"
        return (
            "correct"
            if math.isclose(value, float(answer), rel_tol=self.rel_tol, abs_tol=self.abs_tol)
            else "wrong"
        )


VERIFIERS = {
    "integer": IntegerVerifier,
    "exact_match": ExactMatchVerifier,
    "numeric_tol": NumericToleranceVerifier,
}


def register_verifier(name, factory):
    VERIFIERS[name] = factory


def get_verifier(verifier="integer"):
    if hasattr(verifier, "verify") and callable(verifier.verify):
        return verifier
    if verifier not in VERIFIERS:
        raise ValueError(f"unknown verifier: {verifier!r}")
    return VERIFIERS[verifier]()


def verify(response, answer, ended=True, verifier="integer"):
    return get_verifier(verifier).verify(response, answer, ended=ended)


def count_results(records):
    counts = Counter(row["result"] for row in records)
    return dict(sorted(counts.items()))


def _model_device(model):
    device = getattr(model, "device", None)
    if isinstance(device, (torch.device, str)):
        return torch.device(device)
    for accessor in ("parameters", "buffers"):
        fn = getattr(model, accessor, None)
        if callable(fn):
            first = next(fn(), None)
            if first is not None:
                return first.device
    return torch.device("cpu")


def sample(model, questions, count, args, seed, verifier=None):
    records = []
    model.eval()
    active_verifier = get_verifier(verifier if verifier is not None else getattr(args, "verifier", "integer"))
    device = _model_device(model)
    amp = getattr(args, "amp", "none")
    effective_amp = "none" if (device.type == "cpu" and amp == "fp16") else amp
    if torch.cuda.is_available():
        cuda_idx = device.index if (device.type == "cuda" and device.index is not None) else torch.cuda.current_device()
        rng_devices = [cuda_idx]
    else:
        rng_devices = []

    use_hf = is_hf_model(model)
    with torch.random.fork_rng(devices=rng_devices), torch.no_grad():
        for question in questions:
            raw_seed = hashlib.sha256(f"{seed}:{question['id']}".encode()).digest()
            q_seed = int.from_bytes(raw_seed[:8], "big")
            torch.manual_seed(q_seed)
            if use_hf:
                eos_id = int(model.eos_token_id)
                prefix = model.encode_prompt(question["prompt"])
                inputs = torch.tensor([prefix], dtype=torch.long, device=device).expand(count, -1).contiguous()
                attention_mask = torch.ones_like(inputs, dtype=torch.long)
                with _autocast_context(device, effective_amp):
                    output = model.generate(
                        inputs,
                        args.max_new_tokens,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        eos_token_id=eos_id,
                        attention_mask=attention_mask,
                        use_cache=True,
                    )
                for index, tokens in enumerate(output[:, len(prefix):].tolist()):
                    ended = eos_id in tokens
                    if ended:
                        tokens = tokens[:tokens.index(eos_id)]
                    response = model.decode_tokens(tokens, skip_special_tokens=False)
                    if not ended:
                        result = "no_eos"
                    else:
                        normalized = unicodedata.normalize("NFC", response.strip())
                        if len(prefix) + len(model.encode_response(normalized, add_eos=True)) > args.seq_len:
                            result = "too_long"
                        else:
                            result = active_verifier.verify(response, question["answer"], ended=True)
                    records.append({
                        "id": question["id"], "sample": index, "response": response, "result": result,
                    })
            else:
                prefix = sft_prompt_tokens(question["prompt"])
                inputs = torch.tensor([prefix], dtype=torch.long, device=device).expand(count, -1).contiguous()
                with _autocast_context(device, effective_amp):
                    output = model.generate(
                        inputs,
                        args.max_new_tokens,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        max_token_id=EOS,
                    )
                for index, tokens in enumerate(output[:, len(prefix):].tolist()):
                    ended = EOS in tokens
                    if ended:
                        tokens = tokens[:tokens.index(EOS)]
                    try:
                        response = bytes(tokens).decode("utf-8")
                    except (UnicodeError, ValueError):
                        response, result = None, "invalid_bytes"
                    else:
                        if not ended:
                            result = "no_eos"
                        else:
                            normalized = unicodedata.normalize("NFC", response.strip())
                            if any(token in normalized for token in SPECIAL_TOKENS):
                                result = "reserved_token"
                            elif len(prefix) + len(byte_tokens(normalized)) + 1 > args.seq_len:
                                result = "too_long"
                            else:
                                result = active_verifier.verify(response, question["answer"], ended=True)
                    records.append({
                        "id": question["id"], "sample": index, "response": response, "result": result,
                    })
    return records


def question_scores(questions, records, n):
    correct = Counter(row["id"] for row in records if row["result"] == "correct")
    return [
        {"id": row["id"], "family": row["family"], "correct": correct[row["id"]], "samples": n}
        for row in questions
    ]


def metrics(scores):
    n = scores[0]["samples"]
    counts = [row["correct"] for row in scores]
    ks = sorted({1, min(n, 8), min(n, 32)})
    result = {
        f"pass@{k}": sum(1 - comb(n - c, k) / comb(n, k) for c in counts) / len(counts)
        for k in ks
    }
    result["all_correct_fraction"] = counts.count(n) / len(counts)
    result["no_correct_fraction"] = counts.count(0) / len(counts)
    return result


def promotion(prior, candidate, min_gain, max_regression, seed):
    changes, families = [], {}
    stable_losses = 0
    for before, after in zip(prior, candidate, strict=True):
        if (before["id"], before["samples"]) != (after["id"], after["samples"]):
            raise ValueError("paired evaluation requires identical question IDs and sample counts")
        n = before["samples"]
        change = (after["correct"] - before["correct"]) / n
        changes.append(change)
        families.setdefault(before["family"], []).append(change)
        stable_losses += before["correct"] == n and after["correct"] < n

    rng = random.Random(seed)
    # Resample whole questions within each fixed dev slice. Samples of the same
    # question are correlated and must stay together.
    boot = sorted(
        sum(sum(rng.choices(values, k=len(values))) for values in families.values()) / len(changes)
        for _ in range(1000)
    )
    gain = sum(changes) / len(changes)
    family_gains = {key: sum(values) / len(values) for key, values in families.items()}
    lower = boot[24]
    checks = {
        "minimum_gain": gain >= min_gain,
        "positive_ci": lower > 0,
        "family_regression": min(family_gains.values()) >= -max_regression,
    }
    return {
        "promoted": all(checks.values()),
        "checks": checks,
        "gain": gain,
        "paired_ci95": [lower, boot[974]],
        "family_gains": family_gains,
        "stable_questions_regressed": stable_losses,
        "lost_solvable_questions": sum(a["correct"] > 0 and b["correct"] == 0 for a, b in zip(prior, candidate)),
        "newly_solvable_questions": sum(a["correct"] == 0 and b["correct"] > 0 for a, b in zip(prior, candidate)),
        "prior": metrics(prior),
        "candidate": metrics(candidate),
    }
