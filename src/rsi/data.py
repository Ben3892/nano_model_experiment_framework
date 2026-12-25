"""Versioned question records and verified SFT data selection."""

from collections import Counter
import hashlib
import json
import unicodedata

from ..experiment_data import byte_tokens, sft_example, sft_prompt_tokens
from .evaluate import get_verifier

SPLITS = ("rollout", "replay", "monitor", "dev", "blind")
MAX_REPLAY_CYCLES = 256


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_splits(directory, seq_len, max_new_tokens, verifier="integer", hf_adapter=None):
    active_verifier = get_verifier(verifier)
    seen_ids, seen_prompts, family_splits = set(), set(), {}
    splits, hashes = {}, {}
    for split in SPLITS:
        path = directory / f"{split}.jsonl"
        raw = path.read_bytes()
        hashes[split] = hashlib.sha256(raw).hexdigest()
        questions = []
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(f"{path}: invalid UTF-8") from error
        for number, line in enumerate(text.split("\n"), 1):
            if not line.strip():
                continue
            location = f"{path}:{number}"
            try:
                question = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{location}: invalid JSON") from error
            if (
                not isinstance(question, dict)
                or any(
                    not isinstance(question.get(key), str) or not question[key].strip()
                    for key in ("id", "family", "prompt")
                )
                or not active_verifier.validate_answer(question.get("answer"))
            ):
                raise ValueError(
                    f"{location}: expected id, family, prompt and valid answer for verifier {active_verifier.name!r}"
                )
            normalized_question = {key: question[key] for key in ("id", "family", "prompt", "answer")}
            if "response" in question and question["response"] is not None:
                if not isinstance(question["response"], str) or not question["response"].strip():
                    raise ValueError(f"{location}: optional response must be a non-empty string")
                normalized_question["response"] = question["response"]
            question = normalized_question
            prompt_key = " ".join(unicodedata.normalize("NFKC", question["prompt"]).casefold().split())
            if question["id"] in seen_ids or prompt_key in seen_prompts:
                raise ValueError(f"{location}: duplicate question ID or normalized prompt")
            family_key = " ".join(unicodedata.normalize("NFKC", question["family"]).casefold().split())
            if family_splits.setdefault(family_key, split) != split:
                raise ValueError(f"{location}: question family appears in multiple splits")
            seen_ids.add(question["id"])
            seen_prompts.add(prompt_key)
            if hf_adapter is not None:
                prompt_len = len(hf_adapter.encode_prompt(question["prompt"]))
                answer_len = len(hf_adapter.encode_response(str(question["answer"]), add_eos=False))
                if split in ("rollout", "dev", "blind") and (
                    prompt_len + max_new_tokens > seq_len
                    or answer_len + 1 > max_new_tokens
                ):
                    raise ValueError(f"{location}: prompt or answer does not fit decoding budget")
                hf_adapter.encode_sft_example(as_sft(question), seq_len)
            else:
                answer_bytes = len(byte_tokens(unicodedata.normalize("NFC", str(question["answer"]))))
                if split in ("rollout", "dev", "blind") and (
                    len(sft_prompt_tokens(question["prompt"])) + max_new_tokens > seq_len
                    or answer_bytes + 1 > max_new_tokens
                ):
                    raise ValueError(f"{location}: prompt or answer does not fit decoding budget")
                sft_example(as_sft(question), seq_len)
            questions.append(question)
        if not questions:
            raise ValueError(f"{path}: split is empty")
        splits[split] = questions
    return splits, hashes


def as_sft(question):
    response = question.get("response")
    if isinstance(response, str) and response.strip():
        return {"prompt": question["prompt"], "response": response}
    return {"prompt": question["prompt"], "response": str(question["answer"])}


def select_sft(
    questions,
    rollouts,
    replay,
    replay_fraction,
    seed,
    max_fresh_tokens,
    max_replay_cycles=MAX_REPLAY_CYCLES,
    token_counter=None,
    max_correct_per_prompt=2,
    deduplicate=True,
):
    """Retain up to ``max_correct_per_prompt`` unique verified responses per question.

    Prioritizes partially solved boundary prompts over always-correct prompts so
    easy questions cannot monopolize SFT gradient steps.
    """
    if max_replay_cycles < 1:
        raise ValueError("max_replay_cycles must be positive")
    if isinstance(max_correct_per_prompt, bool) or not isinstance(max_correct_per_prompt, int) or max_correct_per_prompt < 1:
        raise ValueError("max_correct_per_prompt must be positive")
    count_tokens = (
        (lambda text: len(text.encode("utf-8")) + 1)
        if token_counter is None
        else token_counter
    )
    correct = {question["id"]: [] for question in questions}
    seen_responses = {question["id"]: set() for question in questions}
    attempts, successes = Counter(), Counter()
    duplicate_correct_dropped = 0
    capped_correct_dropped = 0
    for row in rollouts:
        qid = row["id"]
        if qid not in correct:
            raise ValueError(f"unknown rollout question ID: {qid}")
        attempts[qid] += 1
        if row["result"] != "correct":
            continue
        successes[qid] += 1
        candidates = correct[qid]
        response = unicodedata.normalize("NFC", row["response"].strip())
        if deduplicate and response in seen_responses[qid]:
            duplicate_correct_dropped += 1
            continue
        if len(candidates) >= max_correct_per_prompt:
            capped_correct_dropped += 1
            continue
        candidates.append(response)
        seen_responses[qid].add(response)

    # Give each partially solved question one slot before adding variants.
    # Keep split order when it all fits to make sampling reproducible.
    ordered = sorted(
        enumerate(questions),
        key=lambda item: attempts[item[1]["id"]] > 0
        and successes[item[1]["id"]] == attempts[item[1]["id"]],
    )
    selected, fresh_tokens = [], 0
    for variant in range(max_correct_per_prompt):
        for index, question in ordered:
            responses = correct[question["id"]]
            if len(responses) <= variant:
                continue
            response = responses[variant]
            cost = count_tokens(response)
            if fresh_tokens + cost <= max_fresh_tokens:
                selected.append((index, variant, {"prompt": question["prompt"], "response": response}))
                fresh_tokens += cost
    fresh = [row for _, _, row in sorted(selected)]
    target_replay_tokens = round(fresh_tokens * replay_fraction / (1 - replay_fraction))
    replay_tokens, replay_rows = 0, []
    replay_cycles = 0
    replay_capped = False
    if target_replay_tokens > 0 and replay:
        replay_pool = []
        for question in replay:
            row = as_sft(question)
            replay_pool.append((row, count_tokens(row["response"])))
        min_cost = min(cost for _, cost in replay_pool)
        while replay_tokens + min_cost <= target_replay_tokens:
            if replay_cycles >= max_replay_cycles:
                replay_capped = True
                break
            offset = (seed + replay_cycles) % len(replay_pool)
            added = False
            for row, cost in replay_pool[offset:] + replay_pool[:offset]:
                if replay_tokens + cost <= target_replay_tokens:
                    replay_rows.append(row)
                    replay_tokens += cost
                    added = True
            if not added:
                break
            replay_cycles += 1
    elif target_replay_tokens > 0:
        replay_capped = True
    stats = {
        "positive_prompts": len({index for index, _, _ in selected}),
        "partially_correct_prompts": sum(
            0 < successes[row["id"]] < attempts[row["id"]] for row in questions
        ),
        "zero_correct_prompts": sum(successes[row["id"]] == 0 for row in questions),
        "always_correct_prompts": sum(
            attempts[row["id"]] > 0 and successes[row["id"]] == attempts[row["id"]]
            for row in questions
        ),
        "total_prompts": len(questions),
        "total_correct_rollouts": sum(successes.values()),
        "max_correct_per_prompt": max_correct_per_prompt,
        "deduplicate": bool(deduplicate),
        "duplicate_correct_dropped": duplicate_correct_dropped,
        "capped_correct_dropped": capped_correct_dropped,
        "fresh_examples": len(fresh),
        "fresh_supervised_tokens": fresh_tokens,
        "replay_examples": len(replay_rows),
        "replay_supervised_tokens": replay_tokens,
        "replay_cycles": replay_cycles,
        "replay_capped": replay_capped,
        "target_replay_fraction": replay_fraction,
        "actual_replay_fraction": replay_tokens / max(1, fresh_tokens + replay_tokens),
    }
    return fresh + replay_rows, stats


def make_demo(directory):
    directory.mkdir()
    tags = {
        "rollout": ("A", "B", "C"),
        "replay": ("D", "E", "F", "G"),
        "monitor": ("H",),
        "dev": ("I", "J"),
        "blind": ("K",),
    }
    for split, letters in tags.items():
        rows = [
            {"id": f"{tag}-{number}", "family": tag, "prompt": f"{tag} {number}+0=?", "answer": number}
            for tag in letters
            for number in range(10)
        ]
        write_jsonl(directory / f"{split}.jsonl", rows)
