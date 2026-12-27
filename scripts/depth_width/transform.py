"""Calibrate exclusively on SFT train, then export and validate the three candidates."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from src.contracts import file_sha256
from src.datasets.gsm8k import _read_jsonl_strict
from src.experiment_data import IGNORE
from src.models.hf_model import HFCausalLM, hf_checkpoint_manifest, save_hf_checkpoint
from src.models.qwen35_surgery import CANDIDATES, structure, transplant


def batches(model, rows, size=4):
    device = next(model.parameters()).device
    for start in range(0, len(rows), size):
        batch = [model.encode_sft_example(r, 384) for r in rows[start:start + size]]
        yield tuple(torch.tensor(col, device=device) for col in zip(*batch))


@torch.no_grad()
def gold_losses(model, rows, observe=None):
    """Per-question gold CoT+EOS sums/counts, without projecting prompt and pad."""
    losses = []
    for x, y, attention in batches(model, rows):
        mask = y.ne(IGNORE)
        with ExitStack() as hooks, torch.autocast("cuda", torch.bfloat16, enabled=x.is_cuda):
            if observe is not None:
                for i, block in enumerate(model.model.model.layers):
                    def accumulate(module, args, index=i):
                        # Input of down_proj is the gated product, not pre-SiLU activations.
                        observe[index].add_(args[0][mask].float().square().sum(0))
                    hooks.enter_context(block.mlp.down_proj.register_forward_pre_hook(accumulate))
            logits = model.forward_masked_logits(x, mask, attention)
        targets = y[mask]
        ce = torch.cat([F.cross_entropy(l.float(), t, reduction="none")
                        for l, t in zip(logits.split(128), targets.split(128), strict=True)])
        counts = mask.sum(1).tolist()
        losses.extend((part.sum().item(), part.numel()) for part in ce.split(counts))
        del logits
    return losses


def nll(sums):
    return sum(s for s, _ in sums) / sum(n for _, n in sums)


def calibrate(model, rows):
    cfg = model.model.config
    body = model.model.model
    layers = body.layers
    features = torch.zeros(len(layers), cfg.intermediate_size, device=model.model.device)
    baseline = gold_losses(model, rows, features)
    scores = torch.stack([
        features[i] * block.mlp.down_proj.weight.detach().float().square().sum(0)
        for i, block in enumerate(layers)
    ])
    ablated = []
    try:
        for j in range(0, len(layers), 4):
            # No cache, no weight mutation. Deleting LLLF preserves mask order.
            body.layers = torch.nn.ModuleList([b for i, b in enumerate(layers) if not j <= i < j + 4])
            ablated.append(nll(gold_losses(model, rows)))
    finally:
        body.layers = layers
    return scores, {
        "baseline": nll(baseline), "drop_group_nll": ablated,
        "selected_group_zero_based": min(range(len(ablated)), key=ablated.__getitem__),
        "gold_tokens": sum(n for _, n in baseline), "row_count": len(rows),
    }


def check_model(model, prompt, reference=None):
    """Compare saved/reloaded weights through logits, cached generation and backward."""
    ids = model.encode_prompt(prompt)[:24]
    device = next(model.parameters()).device
    x = torch.tensor([ids], device=device)
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[0, [1, -2, -1]] = True
    model.eval()
    with torch.no_grad():
        full = model(x)[mask]
        masked = model.forward_masked_logits(x, mask)
        torch.testing.assert_close(masked, full, rtol=1e-4, atol=2e-4)
        if reference is not None:
            torch.testing.assert_close(full, reference, rtol=1e-5, atol=1e-5)
        cached = model.generate(x, 4, temperature=0, use_cache=True)
        direct = model.generate(x, 4, temperature=0, use_cache=False)
        if not torch.equal(cached, direct) or cached.size(1) <= x.size(1):
            raise ValueError("Cached decoding differs from recomputing the prefix")
    model.train()
    model.zero_grad(set_to_none=True)
    logits = model.forward_masked_logits(x, mask)
    F.cross_entropy(logits.float(), x.roll(-1, dims=1)[mask]).backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
    for block in model.model.model.layers:
        proj = block.linear_attn.out_proj if hasattr(block, "linear_attn") else block.self_attn.o_proj
        for w in (block.mlp.down_proj.weight, proj.weight):
            if w.grad is None or not w.grad.count_nonzero().item():
                raise ValueError("Residual projection failed gradient check")
    model.zero_grad(set_to_none=True)
    model.eval()
    return {
        "cached_greedy_suffix": cached[0, len(ids):].tolist(), "gradient_norm": grad_norm.item(),
        "max_masked_error": (masked - full).abs().max().item(),
        "max_reload_error": (full - reference).abs().max().item() if reference is not None else None,
    }


def transform(out, data):
    torch.manual_seed(42)
    seed = out / "seed/checkpoint"
    source = HFCausalLM.from_pretrained(seed, device="cuda:0", use_kernels=False).eval()
    config = structure(source.model)
    if (config["num_hidden_layers"], config["intermediate_size"]) != CANDIDATES["original"] or config["hidden_size"] != 1024:
        raise ValueError("Expected the 0.8B SFT seed")
    train = data / "sft_train.jsonl"
    train_sha = file_sha256(train)
    if train_sha != json.loads((out / "splits/manifest.json").read_text())["exp_d"][train.name]:
        raise ValueError("Calibration data changed")
    rows = _read_jsonl_strict(train)[:64]
    t0 = time.monotonic()
    importance, calibration = calibrate(source, rows)
    calibration.update(train_sha256=train_sha, selection="first 64, source order",
                       elapsed_seconds=time.monotonic() - t0)
    print("Calibration", calibration, flush=True)
    (out / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")
    torch.save(importance.cpu(), out / "importance.pt")
    group = calibration["selected_group_zero_based"]
    source_sha = hf_checkpoint_manifest(seed)["sha256"]
    for name, (depth, width) in CANDIDATES.items():
        t0 = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        folder = out / name
        folder.mkdir()
        model, record = transplant(source.model, depth, width, group, importance)
        adapter = HFCausalLM.from_model_and_tokenizer(model, source.tokenizer, source_dir=seed).eval()
        if abs(adapter.num_parameters() / source.num_parameters() - 1) > 0.01:
            raise ValueError("Outside the matched parameter budget")
        prompt = rows[0]["prompt"]
        ids = torch.tensor([adapter.encode_prompt(prompt)[:24]], device="cuda:0")
        with torch.no_grad():
            reference = adapter(ids)[:, [1, -2, -1]].squeeze(0)
            if name == "original":
                torch.testing.assert_close(source(ids)[:, [1, -2, -1]].squeeze(0), reference, rtol=0, atol=0)
        path = seed if name == "original" else folder / "checkpoint"
        if name != "original":
            save_hf_checkpoint(adapter, path, stage="sft", step=36,
                               extra={"source_sha256": source_sha, "mapping_sha256": record["mapping_sha256"]})
        del model, adapter
        reloaded = HFCausalLM.from_pretrained(path, device="cuda:0", use_kernels=False)
        if structure(reloaded.model) != record["structure"]:
            raise ValueError("Architecture changed on reload")
        check = check_model(reloaded, prompt, reference)
        record.update(seed_sha256=source_sha, checkpoint_sha256=hf_checkpoint_manifest(path)["sha256"],
                      checks=check, elapsed_seconds=time.monotonic() - t0,
                      peak_mib=torch.cuda.max_memory_allocated() / 2**20)
        (folder / "mapping.json").write_text(json.dumps(record) + "\n")
        print(name, record["structure"], check, flush=True)
        del reloaded


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    transform(**vars(parser.parse_args()))
