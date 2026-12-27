"""Dev/locked holdout scoring under the Phase 2 decoding and verification protocol."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

import torch

from src.contracts import file_sha256
from src.datasets.gsm8k import _read_jsonl_strict, _write_jsonl
from src.models.hf_model import HFCausalLM, hf_checkpoint_manifest
from src.models.qwen35_surgery import CANDIDATES, structure
from src.rsi.evaluate import count_results, metrics, question_scores, sample
from .transform import gold_losses, nll


def read(path):
    return json.loads(path.read_text())


@torch.no_grad()
def benchmark(model, prompts):
    """Fixed work, synchronized end-to-end generation including prefill, no tokenization."""
    from transformers import GenerationConfig

    prefixes = [model.encode_prompt(p["prompt"]) for p in prompts]
    ids = torch.tensor([p[:48] for p in prefixes if len(p) >= 48][:32], device=model.model.device)
    if ids.shape != (32, 48):
        raise ValueError("Need 32 training prompts with at least 48 tokens")
    attention = torch.ones_like(ids)
    cfg = GenerationConfig(do_sample=False, use_cache=True, min_new_tokens=64, max_new_tokens=64,
                           pad_token_id=model.pad_token_id, eos_token_id=model.eos_token_id)
    durations = []
    for _ in range(4):
        torch.cuda.synchronize()
        start = time.monotonic()
        result = model.model.generate(input_ids=ids, attention_mask=attention, generation_config=cfg)
        torch.cuda.synchronize()
        durations.append(time.monotonic() - start)
        if result.shape != (32, 112):
            raise RuntimeError("Expected 32 x 64 generated tokens")
    return {"batch": 32, "prefix": 48, "generated": 64, "warmup_s": durations[0],
            "seconds": durations[1:], "tokens_per_second": 32 * 64 / statistics.median(durations[1:])}


def evaluate(out, data, name, phase, split):
    folder = out / name
    tag = f"{split}_{phase}"
    dest = folder / f"{tag}.json"
    if dest.exists():
        raise FileExistsError(dest)
    mapping = read(folder / "mapping.json")
    if phase == "pre":
        path = (out / "seed" if name == "original" else folder) / "checkpoint"
        expected_sha = mapping["checkpoint_sha256"]
    else:
        path = folder / "opd/checkpoint"
        expected_sha = read(folder / "opd/summary.json")["checkpoint"]["sha256"]
    lock_sha = None
    if split == "final":
        lock = read(out / "selection.json")
        if (phase != "post" or name not in ("original", lock["best_variant"])
                or lock["checkpoints"][name] != expected_sha):
            raise ValueError("Final evaluation limited to the two locked checkpoints")
        lock_sha = file_sha256(out / "selection.json")
    manifest = read(out / "splits/manifest.json")
    file = out / f"splits/{split}.jsonl"
    if (file_sha256(file) != manifest["files"][file.name]
            or hf_checkpoint_manifest(path)["sha256"] != expected_sha):
        raise ValueError("Data or checkpoint digest mismatch")
    rows = _read_jsonl_strict(file)
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    model = HFCausalLM.from_pretrained(path, device="cuda:0", amp="bf16", frozen=True,
                                       use_kernels=False).eval()
    desc = structure(model.model)
    if desc != mapping["structure"]:
        raise ValueError("Wrong architecture")
    start = time.monotonic()
    losses = gold_losses(model, rows)
    doc = {"checkpoint": str(path), "sha256": expected_sha, "structure": desc, "phase": phase,
           "split": split, "split_sha256": file_sha256(file), "selection_sha256": lock_sha,
           "gold_nll": nll(losses), "gold_tokens": sum(n for _, n in losses)}
    if split == "dev":
        doc["fixed_decode"] = benchmark(model, _read_jsonl_strict(data / "sft_train.jsonl"))
    seed = 10042 if split == "dev" else 10043
    for mode, repeats, temp in [("greedy", 1, 0.0), ("sampled", 6, 0.6)]:
        args = SimpleNamespace(seq_len=384, max_new_tokens=192, temperature=temp,
                               top_k=40 if temp else None, amp="bf16", verifier="gsm8k",
                               rollout_batch_size=200, rollout_left_pad=True, record_generated_tokens=True)
        t0 = time.monotonic()
        records = sample(model, rows, repeats, args, seed, verifier="gsm8k")
        elapsed = time.monotonic() - t0
        _write_jsonl(folder / f"{tag}_{mode}.jsonl", records)
        scores = question_scores(rows, records, repeats)
        for i, score in enumerate(scores):
            group = records[i * repeats:(i + 1) * repeats]
            if [r["id"] for r in group] != [score["id"]] * repeats:
                raise RuntimeError("Incomplete or reordered responses")
            score["no_eos"] = sum(r["result"] == "no_eos" for r in group)
            score["tokens"] = sum(r["generated_tokens"] for r in group)
            score["nll_sum"], score["gold_tokens"] = losses[i]
        doc[mode] = {"config": vars(args), "seed": seed, "repeats": repeats,
                     "metrics": metrics(scores), "counts": count_results(records),
                     "complex": metrics([r for r in scores if r["family"].endswith("_complex")]),
                     "tokens": sum(s["tokens"] for s in scores), "scores": scores, "seconds": elapsed}
        print(name, tag, mode, doc[mode]["metrics"], doc[mode]["counts"], flush=True)
    doc["seconds"] = time.monotonic() - start
    doc["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
    with dest.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--name", choices=CANDIDATES, required=True)
    p.add_argument("--phase", choices=("pre", "post"), required=True)
    p.add_argument("--split", choices=("dev", "final"), default="dev")
    evaluate(**vars(p.parse_args()))
