"""Run a bounded verifier-guided recursive SFT experiment."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace

import torch

from ..contracts import SCHEMA_VERSION, CheckpointRef
from ..megatron_patch_backend import check_gpus, check_patch_root
from ..train import (
    load_torch_checkpoint,
    main as train_main,
    torch_config_from_args,
    write_json,
)
from ..utils import file_sha256
from .data import as_sft, load_splits, make_demo, select_sft, write_jsonl
from .evaluate import VERIFIERS, count_results, metrics, promotion, question_scores, sample
from .megatron_rollout import PatchCheckpoint, sample_patch
from .planner import MAX_REPLAY, MIN_REPLAY, PARAM_BOUNDS, dsh_plan, dsh_plan_params, resolve_dsh


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="use the toy math fixture and bootstrap a seed checkpoint")
    source.add_argument("--data-dir", type=Path, help="directory with rollout/replay/monitor/dev/blind JSONL splits")
    parser.add_argument("--init-from", type=Path, help="Torch checkpoint file or Patch checkpoint directory")
    parser.add_argument("--backend", choices=("torch", "megatron-patch"), default="torch")
    parser.add_argument("--patch-root", type=Path, help="Pai-Megatron-Patch checkout")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--generator-mode", choices=("recursive", "frozen"), default="recursive")
    parser.add_argument("--verifier", choices=tuple(sorted(VERIFIERS)), default="integer")
    parser.add_argument("--planner", choices=("fixed", "dsh"), default="fixed")
    parser.add_argument(
        "--planner-params",
        nargs="+",
        choices=tuple(sorted(PARAM_BOUNDS)),
        default=["replay_fraction"],
        help="bounded hyperparameter whitelist exposed to DSH planner",
    )
    parser.add_argument("--dsh-bin", default="dsh")
    parser.add_argument("--dsh-timeout", type=int, default=120)
    parser.add_argument("--skip-blind", action="store_true", help="dev-only research; do not sample the blind split")
    parser.add_argument("--reuse-rollout", type=Path, default=None, help="verified prefix cache dir for Torch round 1")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--demo-bootstrap-steps", type=int, default=35)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--intermediate-size", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--samples", type=int, default=8, help="rollouts per train question")
    parser.add_argument("--eval-samples", type=int, default=8, help="samples per evaluation question")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--min-positive-prompts", type=int, default=4)
    parser.add_argument("--min-fresh-supervised-tokens", type=int, default=8)
    parser.add_argument("--max-fresh-supervised-tokens", type=int, default=100_000)
    parser.add_argument("--replay-fraction", type=float, default=0.2)
    parser.add_argument("--min-gain", type=float, default=0.02)
    parser.add_argument("--max-regression", type=float, default=0.02, help="maximum pass@1 loss for any dev family")
    parser.add_argument("--max-generated-tokens", type=int, default=200_000)
    parser.add_argument("--max-train-tokens", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.demo == bool(args.init_from):
        parser.error("provide --init-from with --data-dir, or use --demo on its own")
    if args.backend == "megatron-patch":
        if args.demo or not args.patch_root:
            parser.error("Patch RSI requires --patch-root, --data-dir and --init-from")
        if args.reuse_rollout:
            parser.error("--reuse-rollout is only supported for --backend torch")
        args.patch_root = args.patch_root.resolve()
    elif args.patch_root:
        parser.error("--patch-root requires --backend megatron-patch")
    for key in (
        "dsh_timeout", "rounds", "patience", "steps", "demo_bootstrap_steps", "seq_len",
        "num_layers", "hidden_size", "intermediate_size", "num_heads", "batch_size",
        "samples", "eval_samples", "top_k", "max_new_tokens", "min_positive_prompts",
        "min_fresh_supervised_tokens", "max_fresh_supervised_tokens", "max_generated_tokens",
        "max_train_tokens", "seed",
    ):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.hidden_size % args.num_heads != 0:
        parser.error("--hidden-size must be divisible by --num-heads")
    if not 0 < args.lr < float("inf") or not 0 < args.temperature < float("inf"):
        parser.error("--lr and --temperature must be finite and positive")
    if not MIN_REPLAY <= args.replay_fraction <= MAX_REPLAY:
        parser.error(f"--replay-fraction must be in [{MIN_REPLAY}, {MAX_REPLAY}]")
    if not 0 <= args.min_gain <= 1 or not 0 <= args.max_regression <= 1:
        parser.error("--min-gain and --max-regression must be in [0, 1]")
    if args.min_fresh_supervised_tokens > args.max_fresh_supervised_tokens:
        parser.error("minimum fresh supervised tokens exceed the maximum")
    args.planner_params = list(dict.fromkeys(args.planner_params))
    return args


def prefix_fingerprint(args, hashes, expected_config, init_sha256=None):
    payload = {
        "seed": args.seed,
        "demo": args.demo,
        "question_split_sha256": hashes,
        "init_sha256": init_sha256,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "demo_bootstrap_steps": args.demo_bootstrap_steps if args.demo else 0,
        "samples": args.samples,
        "eval_samples": args.eval_samples,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "verifier": getattr(args, "verifier", "integer"),
        "model_config": vars(expected_config),
    }
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def write_prefix_cache(
    cache_dir,
    fingerprint_value,
    checkpoint_path,
    dev_initial_path,
    dev_samples_path,
    rollouts_path,
    bootstrap_supervised_tokens=0,
):
    cache_dir = Path(cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    mapping = [
        ("initial_checkpoint.pt", Path(checkpoint_path)),
        ("dev_initial.jsonl", Path(dev_initial_path)),
        ("rollouts.jsonl", Path(rollouts_path)),
    ]
    if dev_samples_path is not None and Path(dev_samples_path).is_file():
        mapping.append(("dev_initial.samples.jsonl", Path(dev_samples_path)))
    for name, src_path in mapping:
        dest = cache_dir / name
        tmp = cache_dir / f".{name}.tmp"
        shutil.copyfile(src_path, tmp)
        tmp.replace(dest)
        files[name] = file_sha256(dest)
    manifest = {
        "prefix_fingerprint": fingerprint_value,
        "files": files,
        "bootstrap_supervised_tokens": bootstrap_supervised_tokens,
    }
    tmp_manifest = cache_dir / ".prefix_manifest.json.tmp"
    write_json(tmp_manifest, manifest)
    tmp_manifest.replace(cache_dir / "prefix_manifest.json")
    return manifest


def _validate_prefix_cache(cache_dir, expected_fingerprint):
    cache_dir = Path(cache_dir).resolve()
    manifest_path = cache_dir / "prefix_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"missing reuse-rollout manifest: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid reuse-rollout manifest {manifest_path}: {error}") from error
    if not isinstance(manifest, dict) or manifest.get("prefix_fingerprint") != expected_fingerprint:
        raise ValueError("reuse-rollout cache fingerprint mismatch")
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("reuse-rollout manifest missing file hashes")
    for required in ("initial_checkpoint.pt", "dev_initial.jsonl", "rollouts.jsonl"):
        expected_hash = files.get(required)
        target = cache_dir / required
        if not isinstance(expected_hash, str) or not target.is_file() or file_sha256(target) != expected_hash:
            raise ValueError(f"reuse-rollout cache file verification failed for {required}")
    if "dev_initial.samples.jsonl" in files:
        samples_path = cache_dir / "dev_initial.samples.jsonl"
        if not samples_path.is_file() or file_sha256(samples_path) != files["dev_initial.samples.jsonl"]:
            raise ValueError("reuse-rollout cache file verification failed for dev_initial.samples.jsonl")
    return cache_dir, manifest


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _invoke_train_main(command, log_stream):
    try:
        params = inspect.signature(train_main).parameters
    except (TypeError, ValueError):
        params = {}
    if "stdout" in params and "stderr" in params:
        return train_main(command, stdout=log_stream, stderr=log_stream)
    return train_main(command)


def fit(args, directory, rows, monitor, steps, seed, parent=None, lr=None):
    train_file, valid_file = directory / "sft_train.jsonl", directory / "sft_monitor.jsonl"
    write_jsonl(train_file, rows)
    write_jsonl(valid_file, map(as_sft, monitor))
    output = directory / "training"
    effective_lr = args.lr if lr is None else lr
    command = [
        "--stage", "sft", "--output", str(output), "--steps", str(steps),
        "--seq-len", str(args.seq_len), "--batch-size", str(args.batch_size), "--seed", str(seed),
        "--lr", str(effective_lr), "--train-data", str(train_file), "--valid-data", str(valid_file),
        "--num-layers", str(getattr(args, "num_layers", 2)),
        "--hidden-size", str(getattr(args, "hidden_size", 128)),
        "--intermediate-size", str(getattr(args, "intermediate_size", 256)),
        "--num-heads", str(getattr(args, "num_heads", 4)),
    ]
    if args.backend == "megatron-patch":
        parent.check_tracker()
        command += [
            "--backend", "megatron-patch", "--patch-root", str(args.patch_root),
            "--init-iteration", str(parent.iteration),
        ]
    if parent:
        command += ["--init-from", str(checkpoint_path(parent))]
    with (directory / "training.log").open("w", encoding="utf-8") as log:
        status = _invoke_train_main(command, log)
    if status:
        raise RuntimeError(f"SFT failed in {directory.name}; see {directory / 'training.log'}")
    result = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    checkpoint = Path(result["checkpoint"])
    if args.backend == "megatron-patch":
        return PatchCheckpoint.read(checkpoint, args.seq_len), result.get("supervised_tokens")
    if not checkpoint.is_file():
        raise RuntimeError(f"missing Torch checkpoint: {checkpoint}")
    return checkpoint, result["supervised_tokens"]


def checkpoint_path(checkpoint):
    return checkpoint.root if isinstance(checkpoint, PatchCheckpoint) else checkpoint


def _load_torch_cached(checkpoint, model_cache=None):
    resolved = Path(checkpoint).resolve()
    if model_cache is None:
        return load_torch_checkpoint(resolved)
    stat = resolved.stat()
    key = (str(resolved), stat.st_mtime_ns, stat.st_size)
    model = model_cache.get(key)
    if model is None:
        model = load_torch_checkpoint(resolved)
        model_cache[key] = model
    return model


def sample_checkpoint(checkpoint, questions, count, args, seed, path, model_cache=None):
    if isinstance(checkpoint, PatchCheckpoint):
        return sample_patch(checkpoint, questions, count, args, seed, path)
    model = _load_torch_cached(checkpoint, model_cache=model_cache)
    return sample(model, questions, count, args, seed, verifier=getattr(args, "verifier", "integer"))


def _score_with_counts(checkpoint, questions, args, seed, path, model_cache=None):
    rows = sample_checkpoint(checkpoint, questions, args.eval_samples, args, seed, path, model_cache=model_cache)
    write_jsonl(path.with_suffix(".samples.jsonl"), rows)
    scores = question_scores(questions, rows, args.eval_samples)
    write_jsonl(path, scores)
    return scores, count_results(rows)


def score(checkpoint, questions, args, seed, path, model_cache=None):
    scores, _ = _score_with_counts(checkpoint, questions, args, seed, path, model_cache=model_cache)
    return scores


def save_best(root, checkpoint, round_number, scores):
    result = {"checkpoint": str(checkpoint_path(checkpoint)), "round": round_number, "dev": metrics(scores)}
    if isinstance(checkpoint, PatchCheckpoint):
        result["checkpoint_metadata"] = checkpoint.metadata()
    temp = root / ".best.tmp"
    write_json(temp, result)
    temp.replace(root / "best.json")


def run(args):
    started = time.monotonic()
    torch.set_num_threads(1)
    if args.backend == "megatron-patch":
        check_patch_root(args.patch_root)
        check_gpus(1)
    root = args.output.resolve()
    if root.exists():
        raise FileExistsError(f"output directory already exists: {root}")
    executable = resolve_dsh(args.dsh_bin) if args.planner == "dsh" else None
    verifier = getattr(args, "verifier", "integer")

    demo_staging = None
    try:
        if args.demo:
            demo_staging = tempfile.TemporaryDirectory(prefix="nano-rsi-demo-")
            staging_data = Path(demo_staging.name) / "demo_data"
            make_demo(staging_data)
            splits, hashes = load_splits(staging_data, args.seq_len, args.max_new_tokens, verifier=verifier)
        else:
            splits, hashes = load_splits(args.data_dir, args.seq_len, args.max_new_tokens, verifier=verifier)
        if len(splits["monitor"]) < args.batch_size or (args.demo and len(splits["replay"]) < args.batch_size):
            raise ValueError("monitor and demo replay must provide at least one full training batch")

        dev_cost = len(splits["dev"]) * args.eval_samples * args.max_new_tokens
        blind_cost = 0 if args.skip_blind else len(splits["blind"]) * args.eval_samples * args.max_new_tokens
        rollout_cost = len(splits["rollout"]) * args.samples * args.max_new_tokens
        step_cost = args.seq_len * args.batch_size
        train_used = args.demo_bootstrap_steps * step_cost if args.demo else 0
        if train_used > args.max_train_tokens or dev_cost + 2 * blind_cost > args.max_generated_tokens:
            raise ValueError("budget does not cover baseline evaluation, reserved blind evaluation or demo bootstrap")

        expected_config = torch_config_from_args(args)
        origin = None
        init_sha256 = None
        if not args.demo:
            if args.backend == "megatron-patch":
                origin = PatchCheckpoint.read(args.init_from, args.seq_len)
            else:
                if not args.init_from.is_file():
                    raise ValueError(f"missing Torch checkpoint: {args.init_from}")
                model = load_torch_checkpoint(args.init_from)
                if model.config != expected_config:
                    raise ValueError(
                        "initial Torch checkpoint config does not match expected model config and --seq-len"
                    )
                init_sha256 = file_sha256(args.init_from)

        reused_cache = None
        reused_manifest = None
        if getattr(args, "reuse_rollout", None) is not None:
            expected_fp = prefix_fingerprint(args, hashes, expected_config, init_sha256=init_sha256)
            reused_cache, reused_manifest = _validate_prefix_cache(args.reuse_rollout, expected_fp)

        root.mkdir(parents=True, exist_ok=False)
        if args.demo:
            shutil.copytree(Path(demo_staging.name) / "demo_data", root / "demo_data")
    finally:
        if demo_staging is not None:
            demo_staging.cleanup()

    manifest = {key: str(value.resolve()) if isinstance(value, Path) else value for key, value in vars(args).items()}
    write_json(root / "run.json", {"config": manifest, "question_split_sha256": hashes})

    model_cache = {}
    supervised_used = 0
    cached_train_tokens = 0
    cached_generated_tokens = 0
    if reused_cache is not None:
        origin = root / "initial_checkpoint.pt"
        shutil.copyfile(reused_cache / "initial_checkpoint.pt", origin)
        supervised_used = reused_manifest.get("bootstrap_supervised_tokens", 0)
        cached_train_tokens = train_used
    elif args.demo:
        directory = root / "seed"
        directory.mkdir()
        origin, supervised_used = fit(
            args, directory, list(map(as_sft, splits["replay"])),
            splits["monitor"], args.demo_bootstrap_steps, args.seed,
        )
    elif args.backend != "megatron-patch":
        origin = root / "initial_checkpoint.pt"
        shutil.copyfile(args.init_from, origin)

    if isinstance(origin, PatchCheckpoint):
        initial_metadata = origin.metadata()
    else:
        model = _load_torch_cached(origin, model_cache=model_cache)
        if model.config != expected_config:
            raise ValueError(
                "initial Torch checkpoint config does not match expected model config and --seq-len"
            )
        initial_metadata = {"path": str(origin), "sha256": file_sha256(origin)}
    write_json(root / "initial_checkpoint.json", initial_metadata)

    # All candidates use the same per-question random seeds on dev.
    eval_seed = args.seed + 10_000
    if reused_cache is not None:
        shutil.copyfile(reused_cache / "dev_initial.jsonl", root / "dev_initial.jsonl")
        best_scores = _read_jsonl(root / "dev_initial.jsonl")
        cached_samples = reused_cache / "dev_initial.samples.jsonl"
        if cached_samples.is_file():
            shutil.copyfile(cached_samples, root / "dev_initial.samples.jsonl")
            initial_result_counts = count_results(_read_jsonl(root / "dev_initial.samples.jsonl"))
        else:
            initial_result_counts = {}
        cached_generated_tokens += dev_cost
    else:
        best_scores, initial_result_counts = _score_with_counts(
            origin, splits["dev"], args, eval_seed, root / "dev_initial.jsonl", model_cache=model_cache,
        )
    initial = metrics(best_scores)
    best = origin
    save_best(root, best, 0, best_scores)
    generated_used = dev_cost
    replay, current_lr, current_temp = args.replay_fraction, args.lr, args.temperature
    misses = 0
    outcomes = []
    reason = "round_limit"

    for number in range(1, args.rounds + 1):
        if generated_used + rollout_cost + dev_cost + 2 * blind_cost > args.max_generated_tokens:
            reason = "generation_budget"
            break
        if train_used + args.steps * step_cost > args.max_train_tokens:
            reason = "train_budget"
            break
        directory = root / f"round_{number:03d}"
        directory.mkdir()
        generator = best if args.generator_mode == "recursive" else origin
        rollout_path = directory / "rollouts.jsonl"
        round_args = SimpleNamespace(**{**vars(args), "lr": current_lr, "temperature": current_temp})
        if reused_cache is not None and number == 1:
            shutil.copyfile(reused_cache / "rollouts.jsonl", rollout_path)
            rollouts = _read_jsonl(rollout_path)
            cached_generated_tokens += rollout_cost
        else:
            rollouts = sample_checkpoint(
                generator, splits["rollout"], args.samples, round_args,
                args.seed + number, rollout_path, model_cache=model_cache,
            )
            write_jsonl(rollout_path, rollouts)
        generated_used += rollout_cost
        rows, data_report = select_sft(
            splits["rollout"], rollouts, splits["replay"], replay, args.seed + number,
            args.max_fresh_supervised_tokens,
        )
        outcome = {
            "round": number, "parent": str(checkpoint_path(best)),
            "generator": str(checkpoint_path(generator)),
            "rollout_seed": args.seed + number, "data": data_report,
            "rollout_result_counts": count_results(rollouts),
            "lr": current_lr, "temperature": current_temp,
        }
        if isinstance(best, PatchCheckpoint):
            outcome.update(parent_iteration=best.iteration, generator_iteration=generator.iteration)
        if (
            data_report["positive_prompts"] < args.min_positive_prompts
            or data_report["fresh_supervised_tokens"] < args.min_fresh_supervised_tokens
            or len(rows) < args.batch_size
        ):
            reason = "insufficient_positive_coverage"
            outcome.update(promoted=False, status=reason)
            write_json(directory / "decision.json", outcome)
            outcomes.append(outcome)
            break

        candidate, supervised = fit(
            args, directory, rows, splits["monitor"], args.steps, args.seed + number,
            parent=best, lr=current_lr,
        )
        train_used += args.steps * step_cost
        supervised_used = (
            supervised_used + supervised if supervised_used is not None and supervised is not None else None
        )
        candidate_scores, dev_result_counts = _score_with_counts(
            candidate, splits["dev"], args, eval_seed, directory / "dev.jsonl", model_cache=model_cache,
        )
        generated_used += dev_cost
        result = promotion(best_scores, candidate_scores, args.min_gain, args.max_regression, eval_seed)
        outcome.update(
            result,
            checkpoint=str(checkpoint_path(candidate)),
            status="evaluated",
            supervised_tokens=supervised,
            result_counts=dev_result_counts,
        )
        if isinstance(candidate, PatchCheckpoint):
            outcome["checkpoint_metadata"] = candidate.metadata()
        write_json(directory / "decision.json", outcome)
        outcomes.append(outcome)
        print(f"round {number}: pass@1 change {result['gain']:+.4f}, promoted={result['promoted']}", flush=True)
        if result["promoted"]:
            save_best(root, candidate, number, candidate_scores)
            best, best_scores, misses = candidate, candidate_scores, 0
        else:
            misses += 1
            if misses >= args.patience:
                reason = "patience_exhausted"
                break

        if (
            executable and number < args.rounds
            and generated_used + rollout_cost + dev_cost + 2 * blind_cost <= args.max_generated_tokens
            and train_used + args.steps * step_cost <= args.max_train_tokens
        ):
            report = {
                "round": number, "gain": result["gain"], "paired_ci95": result["paired_ci95"],
                "promoted": result["promoted"], "prior": result["prior"], "candidate": result["candidate"],
                "data": data_report, "result_counts": dev_result_counts,
                "current_params": {"replay_fraction": replay, "lr": current_lr, "temperature": current_temp},
            }
            planner_params = getattr(args, "planner_params", ["replay_fraction"])
            if planner_params == ["replay_fraction"]:
                replay = dsh_plan(executable, args.dsh_timeout, report, directory, replay)
            else:
                updated = dsh_plan_params(
                    executable,
                    args.dsh_timeout,
                    report,
                    directory,
                    {"replay_fraction": replay, "lr": current_lr, "temperature": current_temp},
                    allowed_params=planner_params,
                )
                replay = updated.get("replay_fraction", replay)
                current_lr = updated.get("lr", current_lr)
                current_temp = updated.get("temperature", current_temp)

    blind = {}
    if not args.skip_blind:
        blind_initial, _ = _score_with_counts(
            origin, splits["blind"], args, eval_seed + 1, root / "blind_initial.jsonl", model_cache=model_cache,
        )
        generated_used += blind_cost
        blind_best = blind_initial
        if best != origin:
            blind_best, _ = _score_with_counts(
                best, splits["blind"], args, eval_seed + 1, root / "blind_best.jsonl", model_cache=model_cache,
            )
            generated_used += blind_cost
        blind = {"blind_initial": metrics(blind_initial), "blind_best": metrics(blind_best)}
    best_dev_metrics = metrics(best_scores)
    best_path = checkpoint_path(best)
    elapsed = round(time.monotonic() - started, 4)
    if isinstance(best, PatchCheckpoint):
        ckpt_ref = CheckpointRef(
            backend="megatron-patch",
            format="torch_dist",
            path=str(best_path),
            step=best.iteration,
            manifest={"iteration": best.iteration},
        ).to_dict()
    else:
        ckpt_ref = CheckpointRef(
            backend="torch",
            format="pt",
            path=str(best_path),
            step=sum(1 for r in outcomes if r.get("status") == "evaluated") * args.steps,
            sha256=file_sha256(best_path) if Path(best_path).is_file() else None,
        ).to_dict()
    result = {
        "schema_version": SCHEMA_VERSION,
        "backend": args.backend,
        "stage": "rsi",
        "status": "completed",
        "steps": sum(1 for r in outcomes if r.get("status") == "evaluated") * args.steps,
        "elapsed_seconds": elapsed,
        "metrics": {
            "initial_dev_pass@1": initial.get("pass@1"),
            "best_dev_pass@1": best_dev_metrics.get("pass@1"),
        },
        "tokens": {
            "generation_token_slots": generated_used,
            "train_token_slots": train_used,
            "supervised_tokens": supervised_used,
        },
        "checkpoint": ckpt_ref,
        "checkpoint_ref": ckpt_ref,
        "stop_reason": reason, "best_checkpoint": str(best_path),
        "initial_dev": initial, "best_dev": best_dev_metrics,
        "initial_dev_result_counts": initial_result_counts,
        **blind,
        "generation_token_slots": generated_used, "train_token_slots": train_used,
        "cached_generation_token_slots": cached_generated_tokens,
        "cached_train_token_slots": cached_train_tokens,
        "reused_prefix": reused_cache is not None,
        "supervised_tokens": supervised_used, "rounds": outcomes,
    }
    if isinstance(best, PatchCheckpoint):
        result["best_checkpoint_metadata"] = best.metadata()
    write_json(root / "summary.json", result)
    return result


def main(argv=None):
    args = parse_args(argv)
    try:
        result = run(args)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"RSI error: {error}", file=sys.stderr)
        return 1
    print(f"RSI stopped: {result['stop_reason']}; best checkpoint: {result['best_checkpoint']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
