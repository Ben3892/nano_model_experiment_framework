"""Train-only sensitivity curves, physical export, lock and dev evaluation."""
import argparse
import gc
from pathlib import Path
import time

import torch

from scripts.depth_width.evaluate import evaluate
from scripts.depth_width.transform import check_model, gold_losses, nll
from scripts.ffn_only.study import verify_slices
from scripts.nonuniform.allocate import allocate
from scripts.nonuniform.prepare import BUDGET, PARAMETERS, WIDTHS, read, write
from src.contracts import file_sha256
from src.datasets.gsm8k import _read_jsonl_strict
from src.models.hf_model import HFCausalLM, hf_checkpoint_manifest, save_hf_checkpoint
from src.models.qwen35_surgery import channel_map, structure, transfer_mlp, transplant
from src.opd.run_opd import model_weights_sha256


@torch.no_grad()
def sweep(source, rows, scores, widths=WIDTHS):
    """The full-width point is common. Restore each original MLP even on failure."""
    baseline = gold_losses(source, rows)
    base = nll(baseline)
    curves = []
    for i, block in enumerate(source.model.model.layers):
        original = block.mlp
        weight = original.down_proj.weight
        curve = {widths[-1]: 0.0}
        if weight.shape[1] != widths[-1]:
            raise ValueError("Expected full-width seed")
        try:
            for width in widths[:-1]:
                with torch.device(weight.device):
                    mlp = type(original)(source.model.config, width).to(dtype=weight.dtype)
                ids = channel_map(scores[i], width).to(weight.device)
                if transfer_mlp(original, mlp, ids):
                    raise ValueError("Unexpected rescaling")
                block.mlp = mlp.eval()
                losses = gold_losses(source, rows)
                if [n for _, n in losses] != [n for _, n in baseline]:
                    raise ValueError("Changed gold masks")
                curve[width] = nll(losses) - base
        finally:
            block.mlp = original
        curves.append(curve)
        print("NLL delta", i, curve, flush=True)
    return base, sum(n for _, n in baseline), curves


@torch.no_grad()
def probe(model, prompt):
    x = torch.tensor([model.encode_prompt(prompt)[:24]], device=model.model.device)
    return model.eval()(x)[:, [1, -2, -1]].squeeze(0).clone()


def derive(old, prev, data, out):
    torch.manual_seed(42)
    manifest = read(out / "splits/manifest.json")
    protocol = read(out / "protocol.json")
    train = data / "sft_train.jsonl"
    if (file_sha256(train) != manifest["exp_d"][train.name]
            or file_sha256(prev / "importance.pt") != protocol["importance_sha256"]
            or file_sha256(out / "splits/manifest.json") != protocol["manifest_sha256"]):
        raise ValueError("Changed inputs")
    rows = _read_jsonl_strict(train)[:64]
    seed = old / "seed/checkpoint"
    source = HFCausalLM.from_pretrained(seed, device="cuda:0", use_kernels=False).eval()
    cfg = structure(source.model)
    if (cfg["num_hidden_layers"], cfg["hidden_size"], cfg["intermediate_size"]) != (24, 1024, 3584):
        raise ValueError("Wrong seed")
    scores = torch.load(prev / "importance.pt", map_location="cpu", weights_only=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    base, tokens, curves = sweep(source, rows, scores)
    if tokens != 6397 or abs(base - protocol["baseline_nll"]) > 1e-6:
        raise ValueError("Calibration baseline mismatch")
    solution = allocate(curves, 3072)
    torch.cuda.synchronize()
    write(out / "calibration.json", dict(baseline_nll=base, gold_tokens=tokens, delta_nll=curves,
          solution=solution, seconds=time.monotonic() - start, peak_mib=torch.cuda.max_memory_allocated() / 2**20))
    print("Allocation", solution, flush=True)

    # Read-only link to the authenticated, unpruned SFT reference for fresh dev scoring.
    (out / "seed").mkdir()
    (out / "seed/checkpoint").symlink_to(seed.resolve(), target_is_directory=True)
    (out / "original").mkdir()
    seed_sha = manifest["checkpoints"]["seed"]["sha256"]
    write(out / "original/mapping.json", dict(structure=cfg, checkpoint_sha256=seed_sha))
    for arm in ("A", "B"):
        folder = out / arm
        folder.mkdir()
        start = time.monotonic()
        widths = solution[arm]
        model, mapping = transplant(source.model, 24, 3072 if arm == "A" else widths, 0, scores.cuda())
        ids = [channel_map(row, w).tolist() for row, w in zip(scores, widths, strict=True)]
        if arm == "A" and ids != read(prev / "3072/mapping.json")["channel_sources"]:
            raise ValueError("Different uniform channels")
        ffn = sum(p.numel() for b in model.model.layers for p in b.mlp.parameters())
        if (mapping["layer_sources"] != list(range(24)) or mapping["zero_residual_layers"]
                or mapping["rescaled_parameters"] or mapping["channel_sources"] != ids
                or sum(widths) != BUDGET or ffn != BUDGET * 3 * 1024
                or mapping["structure"]["parameters"] != PARAMETERS):
            raise ValueError("Invalid physical transfer")
        adapter = HFCausalLM.from_model_and_tokenizer(model, source.tokenizer, source_dir=seed).eval()
        prompt = rows[0]["prompt"]
        reference = probe(adapter, prompt)
        path = folder / "checkpoint"
        save_hf_checkpoint(adapter, path, stage="sft", step=36, extra={
            "source_sha256": seed_sha, "mapping_sha256": mapping["mapping_sha256"]})
        del adapter, model
        loaded = HFCausalLM.from_pretrained(path, device="cuda:0", use_kernels=False).eval()
        if structure(loaded.model) != mapping["structure"]:
            raise ValueError("Reload geometry mismatch")
        checked = verify_slices(source.model, loaded.model, ids)
        # Diagnostic only, after allocation. It cannot change the selected widths.
        joint = nll(gold_losses(loaded, rows))
        checks = check_model(loaded, prompt, reference)
        mapping.update(widths=widths, seed_sha256=seed_sha, checkpoint_sha256=hf_checkpoint_manifest(path)["sha256"],
                       ffn_parameters=ffn, verified_tensors=checked, checks=checks, train64_nll=joint,
                       seconds=time.monotonic() - start)
        write(folder / "mapping.json", mapping)
        print(arm, ffn, joint, checks, flush=True)
        del loaded

    paths = ["protocol.json", "calibration.json", "splits/manifest.json",
             "original/mapping.json", "A/mapping.json", "B/mapping.json"]
    write(out / "lock.json", {key: file_sha256(out / key) for key in paths})
    print("Locked before dev", file_sha256(out / "lock.json"), flush=True)


def check_lock(out):
    lock = read(out / "lock.json")
    if any(file_sha256(out / name) != sha for name, sha in lock.items()) or len(lock) != 6:
        raise ValueError("Changed allocation or experiment inputs")


def score(data, out, arm, phase):
    check_lock(out)
    folder = out / arm
    if phase == "post":
        summary = read(folder / "opd/summary.json")
        path = folder / "opd/checkpoint"
        student = HFCausalLM.from_pretrained(path, device="cuda:0", use_kernels=False)
        if model_weights_sha256(student) != summary["student"]["weights_sha256"]:
            raise ValueError("OPD weight mismatch")
        prompt = _read_jsonl_strict(data / "sft_train.jsonl")[0]["prompt"]
        reference = probe(student, prompt)
        del student
        student = HFCausalLM.from_pretrained(path, device="cuda:0", use_kernels=False)
        write(folder / "export_checks.json", check_model(student, prompt, reference))
        del student
        gc.collect()
    evaluate(out, data, arm, phase, "dev")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("old", "prev", "data", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--arm", choices=("original", "A", "B"))
    parser.add_argument("--phase", choices=("pre", "post"))
    args = parser.parse_args()
    if args.arm is None and args.phase is None:
        derive(args.old, args.prev, args.data, args.out)
    elif args.arm and args.phase:
        score(args.data, args.out, args.arm, args.phase)
    else:
        parser.error("Supply both arm and phase for evaluation")
