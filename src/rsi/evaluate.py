"""Deterministic verification and paired evaluation of sampled responses."""

from collections import Counter
from decimal import Decimal, InvalidOperation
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
GSM8K_HASH_LINE = re.compile(r"^####\s*(.+?)\s*$")
GSM8K_FINAL_LINE = re.compile(r"^Final(?:\s+Answer)?\s*:\s*(.+?)\s*$", re.IGNORECASE)
GSM8K_NUMBER = re.compile(
    r"^(?P<sign1>[+-])?\s*(?:[$£€¥]\s*)?(?P<sign2>[+-])?\s*"
    r"(?P<mag>(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)"
    r"\s*(?:%)?\s*\.?$"
)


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


def _extract_last_boxed_on_line(line):
    """Extract content of the last balanced `\\boxed{...}` when it terminates `line`."""
    marker = "\\boxed{"
    idx = line.rfind(marker)
    if idx < 0:
        return None
    start = idx + len(marker)
    depth = 1
    pos = start
    while pos < len(line) and depth > 0:
        ch = line[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    trailing = line[pos:].strip()
    # Allow only minimal math-delimiter / sentence-ending punctuation after `\boxed{...}`.
    if trailing and not re.fullmatch(r"[\$\)\]\.,;!?\s]+", trailing):
        return None
    return line[start : pos - 1].strip()


def _unwrap_boxed_or_latex(payload):
    text = unicodedata.normalize("NFKC", str(payload)).strip()
    if text.startswith("$") and text.endswith("$") and len(text) >= 2:
        text = text.strip("$").strip()
    if text.startswith("\\boxed{") and text.endswith("}"):
        extracted = _extract_last_boxed_on_line(text)
        if extracted is not None:
            text = extracted
    text_match = re.fullmatch(r"\\text\s*\{(.*)\}", text)
    if text_match:
        text = text_match.group(1).strip()
    text = text.replace("\\$", "$").replace("\\%", "%").replace("\\,", "")
    return text.strip()


def parse_gsm8k_number(raw):
    """Parse a clean GSM8K numeric answer (supporting commas, currency, %, Decimal)."""
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        return Decimal(raw)
    if isinstance(raw, float):
        if not math.isfinite(raw):
            return None
        return Decimal(str(raw))
    if not isinstance(raw, str):
        return None
    cleaned = _unwrap_boxed_or_latex(raw)
    if not cleaned or len(cleaned) > 128:
        return None
    match = GSM8K_NUMBER.fullmatch(cleaned)
    if not match:
        return None
    sign1, sign2 = match.group("sign1"), match.group("sign2")
    if sign1 and sign2:
        return None
    sign = sign1 or sign2 or ""
    magnitude = match.group("mag").replace(",", "")
    try:
        value = Decimal(f"{sign}{magnitude}")
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


class GSM8KVerifier:
    """Strict CoT math answer verifier requiring EOS and an explicit final-answer marker.

    Accepts explicit final-line markers `#### <ans>`, `Final: <ans>`, `Final Answer: <ans>`,
    or trailing `\\boxed{<ans>}`, strips thousands commas / currency / percent / trailing dot,
    and checks exact `Decimal` equality. Rejects truncated responses (`no_eos`) and refuses to
    scrape arbitrary numbers from intermediate reasoning steps.
    """

    name = "gsm8k"

    def validate_answer(self, answer):
        return parse_gsm8k_number(answer) is not None

    def extract_candidate(self, response):
        text = unicodedata.normalize("NFKC", str(response)).strip()
        if not text:
            return None
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        if not lines:
            return None
        last_line = lines[-1]

        hash_match = GSM8K_HASH_LINE.fullmatch(last_line)
        if hash_match:
            return parse_gsm8k_number(hash_match.group(1))

        final_match = GSM8K_FINAL_LINE.fullmatch(last_line)
        if final_match:
            return parse_gsm8k_number(final_match.group(1))

        boxed = _extract_last_boxed_on_line(last_line)
        if boxed is not None:
            return parse_gsm8k_number(boxed)

        return None

    def verify(self, response, answer, ended=True):
        if not ended:
            return "no_eos"
        gold = parse_gsm8k_number(answer)
        if gold is None:
            raise ValueError(f"invalid GSM8K ground-truth answer: {answer!r}")
        pred = self.extract_candidate(response)
        if pred is None:
            return "unparseable"
        return "correct" if pred == gold else "wrong"


VERIFIERS = {
    "integer": IntegerVerifier,
    "exact_match": ExactMatchVerifier,
    "numeric_tol": NumericToleranceVerifier,
    "gsm8k": GSM8KVerifier,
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


def _verify_hf_tokens(model, prefix, tokens, question, args, active_verifier, eos_id):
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
    return response, result


def _chunk_seed(seed, keys):
    if len(keys) == 1:
        payload = f"{seed}:{keys[0][0]}"
    else:
        qids = {qid for qid, _ in keys}
        if len(qids) == 1 and [s for _, s in keys] == list(range(len(keys))):
            payload = f"{seed}:{keys[0][0]}"
        else:
            joined = ",".join(f"{qid}:{s}" for qid, s in keys)
            payload = f"{seed}:{joined}"
    raw_seed = hashlib.sha256(payload.encode()).digest()
    return int.from_bytes(raw_seed[:8], "big")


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
    rollout_batch_size = getattr(args, "rollout_batch_size", None)
    allow_left_pad = bool(getattr(args, "rollout_left_pad", True))

    with torch.random.fork_rng(devices=rng_devices), torch.no_grad():
        if use_hf and rollout_batch_size is not None and int(rollout_batch_size) >= 1 and callable(getattr(model, "generate_batch", None)):
            eos_id = int(model.eos_token_id)
            expanded_meta = []
            expanded_prefixes = []
            for question in questions:
                prefix = model.encode_prompt(question["prompt"])
                for sample_idx in range(count):
                    expanded_meta.append((question, sample_idx, prefix))
                    expanded_prefixes.append(prefix)

            def _seed_chunk(chunk_indices):
                keys = [(expanded_meta[i][0]["id"], expanded_meta[i][1]) for i in chunk_indices]
                torch.manual_seed(_chunk_seed(seed, keys))

            with _autocast_context(device, effective_amp):
                generated_suffixes = model.generate_batch(
                    expanded_prefixes,
                    args.max_new_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    eos_token_id=eos_id,
                    batch_size=int(rollout_batch_size),
                    allow_left_pad=allow_left_pad,
                    use_cache=True,
                    seed_fn=_seed_chunk,
                )

            for (question, sample_idx, prefix), tokens in zip(expanded_meta, generated_suffixes, strict=True):
                response, result = _verify_hf_tokens(
                    model, prefix, tokens, question, args, active_verifier, eos_id
                )
                records.append({
                    "id": question["id"], "sample": sample_idx, "response": response, "result": result,
                })
                if getattr(args, "record_generated_tokens", False):
                    # The batch right-pads after EOS. Tokenizing decoded text again
                    # can merge tokens and would not reproduce the true count.
                    records[-1]["generated_tokens"] = tokens.index(eos_id) + 1 if eos_id in tokens else len(tokens)
            return records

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
                    response, result = _verify_hf_tokens(
                        model, prefix, tokens, question, args, active_verifier, eos_id
                    )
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
