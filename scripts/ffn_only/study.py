"""Derive, verify and evaluate 24-layer FFN-only students without residual gates."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import time

import torch

from scripts.depth_width.evaluate import evaluate
from scripts.depth_width.transform import check_model, gold_losses, nll
from scripts.ffn_only.prepare import WIDTHS, nested_maps, read, write
from src.contracts import file_sha256, manifest_sha256
from src.datasets.gsm8k import _read_jsonl_strict
from src.models.hf_model import HFCausalLM, hf_checkpoint_manifest, save_hf_checkpoint
from src.models.qwen35_surgery import structure, transplant
from src.opd.run_opd import model_weights_sha256


@torch.no_grad()
def verify_slices(source, target, ids):
    """Compare all tensors, including the identity arm, to direct source slices."""
    src, dst = source.state_dict(), target.state_dict()
    if src.keys() != dst.keys() or len(ids) != len(source.model.layers):
        raise ValueError("Changed tensor names or depth")
    for name, weight in src.items():
        if ".mlp." in name:
            layer = int(name.split(".")[2])
            dim = 1 if name.endswith(".down_proj.weight") else 0
            weight = weight.index_select(dim, torch.tensor(ids[layer], device=weight.device))
        if not torch.equal(weight, dst[name]):
            raise ValueError(f"Slice or invariant failed: {name}")
    return len(src)


def counts(source, target):
    def ffn(model):
        return sum(p.numel() for block in model.model.layers for p in block.mlp.parameters())

    full = sum(p.numel() for p in target.parameters())
    base = sum(p.numel() for p in source.parameters())
    old, new = ffn(source), ffn(target)
    if full - new != base - old or new != 3 * len(target.model.layers) * (
            target.config.hidden_size * target.config.intermediate_size):
        raise ValueError("Parameter change outside the three FFN projections")
    return dict(parameters=full, ffn_parameters=new, non_ffn=full - new,
                model_reduction=1 - full / base, ffn_reduction=1 - new / old)


@torch.no_grad()
def recalibrate(source, rows, old, out, manifest):
    features = torch.zeros(24, 3584, device=source.model.device)
    losses = gold_losses(source, rows, features)
    scores = torch.stack([
        features[i] * block.mlp.down_proj.weight.float().square().sum(0)
        for i, block in enumerate(source.model.model.layers)
    ]).cpu()
    archive = old / "importance.pt"
    if file_sha256(archive) != manifest["importance_sha256"]:
        raise ValueError("Archived scores changed")
    original = torch.load(archive, map_location="cpu", weights_only=True)
    torch.testing.assert_close(scores, original)
    maps = nested_maps(scores, WIDTHS, read(old / "deep/mapping.json"))
    for w, channel_ids in maps.items():
        if manifest_sha256({"ids": channel_ids}) != manifest["channel_sha256"][str(w)]:
            raise ValueError(f"Channel mismatch at {w}")
    tokens = sum(n for _, n in losses)
    if tokens != 6397 or len(rows) != 64:
        raise ValueError("Calibration subset changed")
    torch.save(scores, out / "importance.pt")
    write(out / "calibration.json", dict(
        split="sft_train", first_rows=len(rows), gold_tokens=tokens, nll=nll(losses),
        max_score_error=(scores - original).abs().max().item(), nested=True,
        train_sha256=manifest["exp_d"]["sft_train.jsonl"],
        importance_sha256=file_sha256(out / "importance.pt")))
    return scores, maps


def transform(old, out, data):
    torch.manual_seed(42)
    manifest = read(out / "splits/manifest.json")
    seed = old / "seed/checkpoint"
    train = data / "sft_train.jsonl"
    if file_sha256(train) != manifest["exp_d"][train.name]:
        raise ValueError("Changed calibration file")
    rows = _read_jsonl_strict(train)[:64]
    source = HFCausalLM.from_pretrained(seed, device="cuda:0", use_kernels=False).eval()
    cfg = structure(source.model)
    if (cfg["num_hidden_layers"], cfg["hidden_size"], cfg["intermediate_size"]) != (24, 1024, 3584):
        raise ValueError("Unexpected seed")
    scores, maps = recalibrate(source, rows, old, out, manifest)
    seed_sha = manifest["checkpoints"]["seed"]["sha256"]
    for w in WIDTHS:
        start = time.monotonic()
        folder = out / str(w)
        folder.mkdir()
        model, record = transplant(source.model, 24, w, 0, scores.to("cuda:0"))
        if (record["layer_sources"] != list(range(24)) or record["zero_residual_layers"]
                or record["rescaled_parameters"] or record["channel_sources"] != maps[w]):
            raise ValueError("Unexpected depth, rescaling or channel map")
        budget = counts(source.model, model)
        adapter = HFCausalLM.from_model_and_tokenizer(model, source.tokenizer, source_dir=seed).eval()
        prompt = rows[0]["prompt"]
        x = torch.tensor([adapter.encode_prompt(prompt)[:24]], device="cuda:0")
        with torch.no_grad():
            reference = adapter(x)[:, [1, -2, -1]].squeeze(0)
            if w == WIDTHS[0]:
                torch.testing.assert_close(source(x)[:, [1, -2, -1]].squeeze(0), reference, rtol=0, atol=0)
        path = folder / "checkpoint"
        save_hf_checkpoint(adapter, path, stage="sft", step=36, extra={
            "source_sha256": seed_sha, "mapping_sha256": record["mapping_sha256"]})
        del adapter, model
        loaded = HFCausalLM.from_pretrained(path, device="cuda:0", use_kernels=False)
        if structure(loaded.model) != record["structure"]:
            raise ValueError("Unexpected reloaded layout")
        checked = verify_slices(source.model, loaded.model, maps[w])
        checks = check_model(loaded, prompt, reference)
        record.update(seed_sha256=seed_sha, checkpoint_sha256=hf_checkpoint_manifest(path)["sha256"],
                      budget=budget, verified_tensors=checked, checks=checks,
                      elapsed_seconds=time.monotonic() - start)
        write(folder / "mapping.json", record)
        print(w, budget, checks, flush=True)
        del loaded


def score(out, data, width, phase):
    folder = out / str(width)
    if phase == "post":
        summary = read(folder / "opd/summary.json")
        student = HFCausalLM.from_pretrained(folder / "opd/checkpoint", device="cuda:0", use_kernels=False)
        if model_weights_sha256(student) != summary["student"]["weights_sha256"]:
            raise ValueError("OPD weight reload mismatch")
        prompt = _read_jsonl_strict(data / "sft_train.jsonl")[0]["prompt"]
        write(folder / "export_checks.json", check_model(student, prompt))
        del student
        gc.collect()
    evaluate(out, data, str(width), phase, "dev")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("old", "data", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--width", type=int, choices=WIDTHS)
    parser.add_argument("--phase", choices=["pre", "post"])
    args = parser.parse_args()
    if args.width is None and args.phase is None:
        transform(args.old, args.out, args.data)
    elif args.width is not None and args.phase is not None:
        score(args.out, args.data, args.width, args.phase)
    else:
        parser.error("Supply both width and phase to evaluate")
