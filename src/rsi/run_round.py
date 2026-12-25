"""Run a bounded verifier-guided recursive SFT experiment."""

import argparse
import gc
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace
import unicodedata

import torch

from ..contracts import SCHEMA_VERSION, CheckpointRef
from ..megatron_patch_backend import check_gpus, check_patch_root
from ..models.hf_model import HFCausalLM, hf_checkpoint_manifest, is_hf_checkpoint_dir
from ..models.registry import list_architectures
from ..train import (
    _autocast_context,
    load_torch_checkpoint,
    main as train_main,
    resolve_device,
    torch_config_from_args,
    validate_device_spec,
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
    parser.add_argument("--init-from", type=Path, help="Torch checkpoint file, HF model dir, or Patch checkpoint directory")
    parser.add_argument("--backend", choices=("torch", "megatron-patch"), default="torch")
    parser.add_argument("--arch", choices=list_architectures(), default="dense")
    parser.add_argument("--hf-model", type=str, default=None, help="base HF CausalLM dir for --demo --arch hf")
    parser.add_argument("--hf-dtype", choices=("auto", "float32", "bfloat16", "float16"), default="auto")
    parser.add_argument("--hf-use-kernels", action="store_true", default=False)
    parser.add_argument("--device", type=validate_device_spec, default="cpu", help="target device: auto, cpu, cuda, cuda:N, or mps")
    parser.add_argument("--amp", choices=("none", "bf16", "fp16"), default="none")
    parser.add_argument("--grad-accum-steps", type=int, default=1)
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
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--samples", type=int, default=8, help="rollouts per train question")
    parser.add_argument("--eval-samples", type=int, default=8, help="samples per evaluation question")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--eval-temperature",
        type=float,
        default=None,
        help="decoding temperature for dev/blind evaluation (0=greedy; defaults to --temperature)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument(
        "--rollout-batch-size",
        type=int,
        default=None,
        help="batch size for parallel HF KV-cache rollout and evaluation sampling",
    )
    parser.add_argument(
        "--no-rollout-left-pad",
        action="store_true",
        default=False,
        help="group HF rollout prompts strictly by exact prompt length (zero left-padding)",
    )
    parser.add_argument("--min-positive-prompts", type=int, default=4)
    parser.add_argument(
        "--max-correct-per-prompt",
        type=int,
        default=2,
        help="maximum unique verified rollout responses retained per prompt per round",
    )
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
        if args.arch != "dense":
            parser.error(f"--arch {args.arch} is only supported for --backend torch")
        if args.reuse_rollout:
            parser.error("--reuse-rollout is only supported for --backend torch")
        args.patch_root = args.patch_root.resolve()
    elif args.patch_root:
        parser.error("--patch-root requires --backend megatron-patch")
    if args.arch == "hf":
        if args.demo and not args.hf_model:
            parser.error("--demo with --arch hf requires --hf-model")
        if args.demo and args.reuse_rollout:
            parser.error("--reuse-rollout is not supported for --demo --arch hf")
        if args.hf_model and Path(args.hf_model).expanduser().exists():
            args.hf_model = str(Path(args.hf_model).expanduser().resolve())
    elif args.hf_model or args.hf_dtype != "auto" or args.hf_use_kernels:
        parser.error("--hf-model, --hf-dtype, and --hf-use-kernels require --arch hf")
    if args.rollout_batch_size is not None and args.rollout_batch_size < 1:
        parser.error("--rollout-batch-size must be positive")
    args.rollout_left_pad = not args.no_rollout_left_pad
    for key in (
        "dsh_timeout", "rounds", "patience", "steps", "demo_bootstrap_steps", "seq_len",
        "num_layers", "hidden_size", "intermediate_size", "num_heads", "batch_size",
        "grad_accum_steps",
        "samples", "eval_samples", "top_k", "max_new_tokens", "min_positive_prompts",
        "max_correct_per_prompt",
        "min_fresh_supervised_tokens", "max_fresh_supervised_tokens", "max_generated_tokens",
        "max_train_tokens", "seed",
    ):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.warmup_steps < 0:
        parser.error("--warmup-steps must be non-negative")
    if args.hidden_size % args.num_heads != 0:
        parser.error("--hidden-size must be divisible by --num-heads")
    if not 0 < args.lr < float("inf") or not 0 < args.temperature < float("inf"):
        parser.error("--lr and --temperature must be finite and positive")
    if args.eval_temperature is not None and not (0 <= args.eval_temperature < float("inf")):
        parser.error("--eval-temperature must be finite and non-negative")
    if not MIN_REPLAY <= args.replay_fraction <= MAX_REPLAY:
        parser.error(f"--replay-fraction must be in [{MIN_REPLAY}, {MAX_REPLAY}]")
    if not 0 <= args.min_gain <= 1 or not 0 <= args.max_regression <= 1:
        parser.error("--min-gain and --max-regression must be in [0, 1]")
    if args.min_fresh_supervised_tokens > args.max_fresh_supervised_tokens:
        parser.error("minimum fresh supervised tokens exceed the maximum")
    args.planner_params = list(dict.fromkeys(args.planner_params))
    return args


def prefix_fingerprint(args, hashes, expected_config=None, init_sha256=None):
    arch = getattr(args, "arch", "dense")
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
        "model_config": vars(expected_config) if expected_config is not None else {"arch": arch},
    }
    eval_temp = getattr(args, "eval_temperature", None)
    if eval_temp is not None:
        payload["eval_temperature"] = eval_temp
    lr_schedule = getattr(args, "lr_schedule", "constant")
    warmup_steps = getattr(args, "warmup_steps", 0)
    if args.demo and (lr_schedule != "constant" or warmup_steps != 0):
        payload["lr_schedule"] = lr_schedule
        payload["warmup_steps"] = warmup_steps
    if arch == "hf":
        payload.update({
            "arch": "hf",
            "device": str(getattr(args, "device", "cpu")),
            "amp": str(getattr(args, "amp", "none")),
            "hf_dtype": str(getattr(args, "hf_dtype", "auto")),
            "hf_use_kernels": bool(getattr(args, "hf_use_kernels", False)),
            "rollout_batch_size": getattr(args, "rollout_batch_size", None),
            "rollout_left_pad": bool(getattr(args, "rollout_left_pad", True)),
        })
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
    hf_init_sha256=None,
):
    cache_dir = Path(cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    is_hf_cache = hf_init_sha256 is not None or (
        checkpoint_path is not None and is_hf_checkpoint_dir(checkpoint_path)
    )
    mapping = [
        ("dev_initial.jsonl", Path(dev_initial_path)),
        ("rollouts.jsonl", Path(rollouts_path)),
    ]
    if not is_hf_cache:
        mapping.insert(0, ("initial_checkpoint.pt", Path(checkpoint_path)))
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
    if is_hf_cache:
        manifest["format"] = "hf"
        manifest["hf_init_sha256"] = (
            hf_init_sha256
            if hf_init_sha256 is not None
            else hf_checkpoint_manifest(checkpoint_path)["sha256"]
        )
    tmp_manifest = cache_dir / ".prefix_manifest.json.tmp"
    write_json(tmp_manifest, manifest)
    tmp_manifest.replace(cache_dir / "prefix_manifest.json")
    return manifest


def _validate_prefix_cache(cache_dir, expected_fingerprint, *, expected_hf_init_sha256=None):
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
    if expected_hf_init_sha256 is not None:
        if manifest.get("format") != "hf" or manifest.get("hf_init_sha256") != expected_hf_init_sha256:
            raise ValueError("reuse-rollout cache HF checkpoint hash mismatch")
        required_files = ("dev_initial.jsonl", "rollouts.jsonl")
    else:
        required_files = ("initial_checkpoint.pt", "dev_initial.jsonl", "rollouts.jsonl")
    for required in required_files:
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
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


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
    lr_schedule = getattr(args, "lr_schedule", "constant")
    warmup_steps = getattr(args, "warmup_steps", 0)
    arch = getattr(args, "arch", "dense")
    command = [
        "--stage", "sft", "--output", str(output), "--steps", str(steps),
        "--seq-len", str(args.seq_len), "--batch-size", str(args.batch_size), "--seed", str(seed),
        "--lr", str(effective_lr),
        "--lr-schedule", str(lr_schedule), "--warmup-steps", str(warmup_steps),
        "--train-data", str(train_file), "--valid-data", str(valid_file),
        "--arch", str(arch),
        "--device", str(getattr(args, "device", "cpu")),
        "--amp", str(getattr(args, "amp", "none")),
        "--grad-accum-steps", str(getattr(args, "grad_accum_steps", 1)),
        "--num-layers", str(getattr(args, "num_layers", 2)),
        "--hidden-size", str(getattr(args, "hidden_size", 128)),
        "--intermediate-size", str(getattr(args, "intermediate_size", 256)),
        "--num-heads", str(getattr(args, "num_heads", 4)),
    ]
    if arch == "hf":
        command += ["--hf-dtype", str(getattr(args, "hf_dtype", "auto"))]
        if getattr(args, "hf_use_kernels", False):
            command += ["--hf-use-kernels"]
        if parent is None and getattr(args, "hf_model", None):
            command += ["--hf-model", str(args.hf_model)]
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
    if arch == "hf":
        if not is_hf_checkpoint_dir(checkpoint):
            raise RuntimeError(f"missing HF checkpoint directory: {checkpoint}")
        return checkpoint, result["supervised_tokens"]
    if not checkpoint.is_file():
        raise RuntimeError(f"missing Torch checkpoint: {checkpoint}")
    return checkpoint, result["supervised_tokens"]


def checkpoint_path(checkpoint):
    return checkpoint.root if isinstance(checkpoint, PatchCheckpoint) else checkpoint


def _clear_model_cache(model_cache, device):
    if model_cache:
        model_cache.clear()
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()


def _load_torch_cached(checkpoint, model_cache=None, *, args=None):
    resolved = Path(checkpoint).resolve()
    device = resolve_device(getattr(args, "device", "cpu")) if args is not None else torch.device("cpu")
    amp = getattr(args, "amp", "none") if args is not None else "none"
    hf_dtype = getattr(args, "hf_dtype", "auto") if args is not None else "auto"
    hf_use_kernels = getattr(args, "hf_use_kernels", False) if args is not None else False

    if is_hf_checkpoint_dir(resolved):
        cfg_stat = (resolved / "config.json").stat()
        key = ("hf", str(resolved), str(device), cfg_stat.st_mtime_ns, cfg_stat.st_size)
        if model_cache is not None and key in model_cache:
            return model_cache[key]
        if model_cache is not None and device.type == "cuda":
            _clear_model_cache(model_cache, device)
        model = HFCausalLM.from_pretrained(
            resolved,
            dtype=hf_dtype,
            device=device,
            amp=amp,
            frozen=True,
            use_kernels=hf_use_kernels,
        )
        if model_cache is not None:
            model_cache[key] = model
        return model

    if model_cache is None:
        model = load_torch_checkpoint(resolved)
        return model.to(device) if device.type != "cpu" else model
    stat = resolved.stat()
    key = (str(resolved), str(device), stat.st_mtime_ns, stat.st_size)
    model = model_cache.get(key)
    if model is None:
        model = load_torch_checkpoint(resolved)
        if device.type != "cpu":
            model = model.to(device)
        model_cache[key] = model
    return model


def sample_checkpoint(checkpoint, questions, count, args, seed, path, model_cache=None):
    if isinstance(checkpoint, PatchCheckpoint):
        return sample_patch(checkpoint, questions, count, args, seed, path)
    model = _load_torch_cached(checkpoint, model_cache=model_cache, args=args)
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
    arch = getattr(args, "arch", "dense")
    device = resolve_device(getattr(args, "device", "cpu"))
    amp = getattr(args, "amp", "none")
    _autocast_context(device, amp)
    if args.backend == "megatron-patch":
        check_patch_root(args.patch_root)
        check_gpus(1)
    root = args.output.resolve()
    if root.exists():
        raise FileExistsError(f"output directory already exists: {root}")
    executable = resolve_dsh(args.dsh_bin) if args.planner == "dsh" else None
    verifier = getattr(args, "verifier", "integer")

    model_cache = {}
    hf_codec = None
    hf_tokenizer = None
    origin = None
    init_sha256 = None
    expected_config = None
    demo_staging = None
    try:
        if arch == "hf":
            init_source = Path(args.hf_model).expanduser().resolve() if args.demo else args.init_from.resolve()
            if not is_hf_checkpoint_dir(init_source):
                raise ValueError(f"missing or incomplete HF checkpoint directory: {init_source}")
            if not args.demo:
                init_sha256 = hf_checkpoint_manifest(init_source)["sha256"]
            hf_codec = _load_torch_cached(init_source, model_cache=model_cache, args=args)
            if args.seq_len > hf_codec.config.max_seq_len:
                raise ValueError(
                    f"--seq-len ({args.seq_len}) exceeds HF model max_seq_len ({hf_codec.config.max_seq_len})"
                )

        if args.demo:
            demo_staging = tempfile.TemporaryDirectory(prefix="nano-rsi-demo-")
            staging_data = Path(demo_staging.name) / "demo_data"
            make_demo(staging_data)
            splits, hashes = load_splits(
                staging_data, args.seq_len, args.max_new_tokens, verifier=verifier, hf_adapter=hf_codec
            )
        else:
            splits, hashes = load_splits(
                args.data_dir, args.seq_len, args.max_new_tokens, verifier=verifier, hf_adapter=hf_codec
            )
        if hf_codec is not None:
            hf_tokenizer = hf_codec.tokenizer
            hf_codec = None
        if len(splits["monitor"]) < args.batch_size or (args.demo and len(splits["replay"]) < args.batch_size):
            raise ValueError("monitor and demo replay must provide at least one full training batch")

        dev_cost = len(splits["dev"]) * args.eval_samples * args.max_new_tokens
        blind_cost = 0 if args.skip_blind else len(splits["blind"]) * args.eval_samples * args.max_new_tokens
        rollout_cost = len(splits["rollout"]) * args.samples * args.max_new_tokens
        grad_accum = getattr(args, "grad_accum_steps", 1)
        step_cost = args.seq_len * args.batch_size * grad_accum
        train_used = args.demo_bootstrap_steps * step_cost if args.demo else 0
        if train_used > args.max_train_tokens or dev_cost + 2 * blind_cost > args.max_generated_tokens:
            raise ValueError("budget does not cover baseline evaluation, reserved blind evaluation or demo bootstrap")

        if arch != "hf":
            expected_config = torch_config_from_args(args)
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
            reused_cache, reused_manifest = _validate_prefix_cache(
                args.reuse_rollout,
                expected_fp,
                expected_hf_init_sha256=init_sha256 if arch == "hf" else None,
            )

        root.mkdir(parents=True, exist_ok=False)
        if args.demo:
            shutil.copytree(Path(demo_staging.name) / "demo_data", root / "demo_data")
    finally:
        if demo_staging is not None:
            demo_staging.cleanup()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    manifest = {key: str(value.resolve()) if isinstance(value, Path) else value for key, value in vars(args).items()}
    write_json(root / "run.json", {"config": manifest, "question_split_sha256": hashes})

    supervised_used = 0
    cached_train_tokens = 0
    cached_generated_tokens = 0
    if reused_cache is not None:
        if arch == "hf":
            origin = args.init_from.resolve()
        else:
            origin = root / "initial_checkpoint.pt"
            shutil.copyfile(reused_cache / "initial_checkpoint.pt", origin)
        supervised_used = reused_manifest.get("bootstrap_supervised_tokens", 0)
        cached_train_tokens = train_used
    elif args.demo:
        directory = root / "seed"
        directory.mkdir()
        if arch == "hf" and device.type == "cuda":
            _clear_model_cache(model_cache, device)
        origin, supervised_used = fit(
            args, directory, list(map(as_sft, splits["replay"])),
            splits["monitor"], args.demo_bootstrap_steps, args.seed,
        )
    elif arch == "hf":
        origin = args.init_from.resolve()
    elif args.backend != "megatron-patch":
        origin = root / "initial_checkpoint.pt"
        shutil.copyfile(args.init_from, origin)

    if isinstance(origin, PatchCheckpoint):
        initial_metadata = origin.metadata()
    elif arch == "hf":
        origin_manifest = hf_checkpoint_manifest(origin)
        initial_metadata = {
            "path": str(origin),
            "format": "hf",
            "sha256": origin_manifest["sha256"],
            "files_sha256": origin_manifest["files_sha256"],
        }
    else:
        model = _load_torch_cached(origin, model_cache=model_cache, args=args)
        if model.config != expected_config:
            raise ValueError(
                "initial Torch checkpoint config does not match expected model config and --seq-len"
            )
        initial_metadata = {"path": str(origin), "sha256": file_sha256(origin)}
    write_json(root / "initial_checkpoint.json", initial_metadata)

    # All candidates use the same per-question random seeds on dev.
    eval_seed = args.seed + 10_000
    eval_temp = getattr(args, "eval_temperature", None)
    eval_args = (
        args
        if eval_temp is None
        else SimpleNamespace(**{**vars(args), "temperature": eval_temp})
    )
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
            origin, splits["dev"], eval_args, eval_seed, root / "dev_initial.jsonl", model_cache=model_cache,
        )
    initial = metrics(best_scores)
    best = origin
    save_best(root, best, 0, best_scores)
    generated_used = dev_cost
    replay, current_lr, current_temp = args.replay_fraction, args.lr, args.temperature
    misses = 0
    outcomes = []
    reason = "round_limit"
    token_counter = (
        (lambda text, tok=hf_tokenizer: len(tok.encode(unicodedata.normalize("NFC", text), add_special_tokens=False)) + 1)
        if hf_tokenizer is not None
        else None
    )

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
            token_counter=token_counter,
            max_correct_per_prompt=getattr(args, "max_correct_per_prompt", 2),
        )
        outcome = {
            "round": number, "parent": str(checkpoint_path(best)),
            "generator": str(checkpoint_path(generator)),
            "rollout_seed": args.seed + number, "data": data_report,
            "rollout_result_counts": count_results(rollouts),
            "lr": current_lr,
            "lr_schedule": getattr(args, "lr_schedule", "constant"),
            "warmup_steps": getattr(args, "warmup_steps", 0),
            "temperature": current_temp,
            "eval_temperature": eval_temp if eval_temp is not None else args.temperature,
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

        # Release cached GPU inference copy before in-process SFT allocates trainable weights + AdamW.
        if arch == "hf" and device.type == "cuda":
            _clear_model_cache(model_cache, device)
        candidate, supervised = fit(
            args, directory, rows, splits["monitor"], args.steps, args.seed + number,
            parent=best, lr=current_lr,
        )
        train_used += args.steps * step_cost
        supervised_used = (
            supervised_used + supervised if supervised_used is not None and supervised is not None else None
        )
        candidate_scores, dev_result_counts = _score_with_counts(
            candidate, splits["dev"], eval_args, eval_seed, directory / "dev.jsonl", model_cache=model_cache,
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
            origin, splits["blind"], eval_args, eval_seed + 1, root / "blind_initial.jsonl", model_cache=model_cache,
        )
        generated_used += blind_cost
        blind_best = blind_initial
        if best != origin:
            blind_best, _ = _score_with_counts(
                best, splits["blind"], eval_args, eval_seed + 1, root / "blind_best.jsonl", model_cache=model_cache,
            )
            generated_used += blind_cost
        blind = {"blind_initial": metrics(blind_initial), "blind_best": metrics(blind_best)}

    peak_memory_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
        if device.type == "cuda"
        else None
    )
    if device.type == "cuda":
        _clear_model_cache(model_cache, device)

    best_dev_metrics = metrics(best_scores)
    best_path = checkpoint_path(best)
    elapsed = round(time.monotonic() - started, 4)
    evaluated_steps = sum(1 for r in outcomes if r.get("status") == "evaluated") * args.steps
    if isinstance(best, PatchCheckpoint):
        ckpt_ref = CheckpointRef(
            backend="megatron-patch",
            format="torch_dist",
            path=str(best_path),
            step=best.iteration,
            manifest={"iteration": best.iteration},
        ).to_dict()
    elif arch == "hf":
        best_manifest = hf_checkpoint_manifest(best_path)
        ckpt_ref = CheckpointRef(
            backend="torch",
            format="hf",
            path=str(best_path),
            step=evaluated_steps,
            sha256=best_manifest["sha256"],
            manifest={"files_sha256": best_manifest["files_sha256"]},
            metadata={"arch": "hf", "stage": "rsi"},
        ).to_dict()
    else:
        ckpt_ref = CheckpointRef(
            backend="torch",
            format="pt",
            path=str(best_path),
            step=evaluated_steps,
            sha256=file_sha256(best_path) if Path(best_path).is_file() else None,
        ).to_dict()
    result = {
        "schema_version": SCHEMA_VERSION,
        "backend": args.backend,
        "arch": arch,
        "device": str(device),
        "amp": amp,
        "stage": "rsi",
        "status": "completed",
        "steps": evaluated_steps,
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
    if peak_memory_mb is not None:
        result["peak_memory_mb"] = peak_memory_mb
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
