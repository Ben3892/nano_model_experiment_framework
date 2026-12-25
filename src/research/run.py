"""Plan or run a bounded, matched replay-ratio study and remember the evidence."""

import argparse
from importlib.metadata import version
import inspect
import json
import math
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import threading
import uuid

from ..models.hf_model import hf_checkpoint_manifest, is_hf_checkpoint_dir
from ..models.registry import list_architectures
from ..rsi.evaluate import VERIFIERS
from ..rsi.run_round import (
    parse_args as parse_rsi_args,
    prefix_fingerprint,
    write_prefix_cache,
)
from ..train import torch_config_from_args, validate_device_spec
from ..utils import file_sha256, run_managed_process
from .memory import (
    DEFAULT_MAX_REGRESSION,
    DEFAULT_MIN_GAIN,
    SOURCE_WEIGHT,
    Memory,
    blocked_seeds,
    build_leaderboard,
    comparisons,
    fingerprint,
    next_trial,
    scope_findings,
)

SPLITS = ("rollout", "replay", "monitor", "dev", "blind")
PROTOCOL_SCHEMA = 2
STUDY_SOURCE_FILES = (
    "experiment_data.py",
    "models/dense_model.py",
    "models/hf_model.py",
    "rsi/data.py",
    "rsi/evaluate.py",
    "rsi/run_round.py",
    "train.py",
    "utils.py",
)


class _TerminatedBySigterm(BaseException):
    """Internal control-flow exception raised on SIGTERM for graceful SQLite cleanup."""


def sha256(path):
    return file_sha256(path)


def study_source_hashes(src_root):
    return {
        Path(rel).as_posix(): sha256(src_root / rel)
        for rel in sorted(STUDY_SOURCE_FILES)
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--demo", action="store_true")
    source.add_argument("--data-dir", type=Path)
    source.add_argument("--list-scopes", action="store_true", help="list saved experiment protocols")
    source.add_argument("--inspect-scope", help="show a saved protocol and its raw experiment records")
    parser.add_argument(
        "--recall-scope",
        nargs="+",
        action="extend",
        default=None,
        help="one or more previous scope IDs used to prioritize fresh target trials",
    )
    parser.add_argument("--init-from", type=Path)
    parser.add_argument("--backend", choices=("torch", "megatron-patch"), default="torch")
    parser.add_argument("--arch", choices=list_architectures(), default="dense")
    parser.add_argument("--hf-model", type=str, default=None, help="base HF CausalLM dir for --demo --arch hf")
    parser.add_argument("--hf-dtype", choices=("auto", "float32", "bfloat16", "float16"), default="auto")
    parser.add_argument("--hf-use-kernels", action="store_true", default=False)
    parser.add_argument("--device", type=validate_device_spec, default="cpu", help="target device: auto, cpu, cuda, cuda:N, or mps")
    parser.add_argument("--amp", choices=("none", "bf16", "fp16"), default="none")
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument(
        "--temperatures",
        type=float,
        nargs="+",
        default=None,
        help="jointly search multiple rollout sampling temperatures with --ratios",
    )
    parser.add_argument(
        "--baseline-temperature",
        type=float,
        default=None,
        help="baseline rollout sampling temperature when using --temperatures (defaults to first value)",
    )
    parser.add_argument(
        "--eval-temperature",
        type=float,
        default=None,
        help="fixed decoding temperature for dev evaluation across arms (0=greedy)",
    )
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--min-positive-prompts", type=int, default=None)
    parser.add_argument("--max-correct-per-prompt", type=int, default=None)
    parser.add_argument("--min-fresh-supervised-tokens", type=int, default=None)
    parser.add_argument("--rollout-batch-size", type=int, default=None)
    parser.add_argument("--no-rollout-left-pad", action="store_true", default=False)
    parser.add_argument("--patch-root", type=Path, default=None)
    parser.add_argument("--verifier", choices=tuple(sorted(VERIFIERS)), default="integer")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--status", action="store_true", help="show current scope status without running trials")
    parser.add_argument("--baseline", type=float, default=0.2)
    parser.add_argument("--ratios", type=float, nargs="+", default=[0.1, 0.35, 0.5])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--eval-samples", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--max-trials", type=int, default=0, help="zero plans without writing or training")
    parser.add_argument("--train-token-cap-per-trial", type=int, default=20_000)
    parser.add_argument("--generation-token-cap-per-trial", type=int, default=8_000)
    parser.add_argument("--timeout-per-trial", type=int, default=180)
    parser.add_argument("--min-gain", type=float, default=None)
    parser.add_argument("--max-regression", type=float, default=None)
    parser.add_argument("--require-positive-ci", action="store_true")
    parser.add_argument("--reclaim-stale", type=float, default=None, help="reclaim dead running trials older than N seconds")
    parser.add_argument("--retry-failed", action="store_true", help="allow retrying previously failed (scope, seed, ratio)")
    parser.add_argument("--no-prefix-cache", action="store_true", help="disable same-seed bootstrap/rollout prefix reuse")
    args = parser.parse_args(argv)
    args._min_gain_arg = args.min_gain
    args._max_regression_arg = args.max_regression
    if args.min_gain is None:
        args.min_gain = DEFAULT_MIN_GAIN
    if args.max_regression is None:
        args.max_regression = DEFAULT_MAX_REGRESSION
    if not 0 <= args.min_gain <= 1 or not 0 <= args.max_regression <= 1:
        parser.error("comparison thresholds must be in [0, 1]")
    if args.reclaim_stale is not None and (not math.isfinite(args.reclaim_stale) or args.reclaim_stale < 0):
        parser.error("--reclaim-stale must be a finite non-negative number")
    if args.recall_scope is not None:
        args.recall_scope = list(dict.fromkeys(args.recall_scope))
    if args.list_scopes or args.inspect_scope:
        if args.init_from or args.max_trials or args.recall_scope:
            parser.error("memory inspection does not take trial or recall options")
        return args
    if args.status:
        args.max_trials = 0
    if not args.demo and not args.data_dir:
        parser.error("provide --demo or --data-dir, or inspect existing memory")
    if bool(args.data_dir) != bool(args.init_from):
        parser.error("--data-dir and --init-from must be provided together")
    if args.backend == "megatron-patch":
        if args.demo or not args.patch_root:
            parser.error("--backend megatron-patch requires --data-dir, --init-from and --patch-root")
        if args.arch != "dense":
            parser.error(f"--arch {args.arch} is only supported for --backend torch")
    elif args.patch_root:
        parser.error("--patch-root requires --backend megatron-patch")
    if args.arch == "hf":
        if args.demo and not args.hf_model:
            parser.error("--demo with --arch hf requires --hf-model")
        if args.hf_model and Path(args.hf_model).expanduser().exists():
            args.hf_model = str(Path(args.hf_model).expanduser().resolve())
    elif args.hf_model or args.hf_dtype != "auto" or args.hf_use_kernels:
        parser.error("--hf-model, --hf-dtype, and --hf-use-kernels require --arch hf")
    if not all(0.1 <= x <= 0.5 for x in [args.baseline, *args.ratios]):
        parser.error("replay ratios must be between 0.1 and 0.5")
    if args.temperature is not None and args.temperatures is not None:
        parser.error("use either --temperature (single) or --temperatures (multi-temperature grid), not both")
    if args.baseline_temperature is not None and args.temperatures is None:
        parser.error("--baseline-temperature requires --temperatures")
    if args.temperatures is not None:
        if any(not math.isfinite(t) or t <= 0 for t in args.temperatures):
            parser.error("--temperatures values must be finite and positive")
        if args.baseline_temperature is not None and (
            not math.isfinite(args.baseline_temperature) or args.baseline_temperature <= 0
        ):
            parser.error("--baseline-temperature must be finite and positive")
        base_temp = args.baseline_temperature if args.baseline_temperature is not None else args.temperatures[0]
        unique_temps = [base_temp] + sorted(set(args.temperatures) - {base_temp})
        if len(unique_temps) == 1:
            args.temperature = unique_temps[0]
            args.temperatures = None
            args.baseline_temperature = None
        else:
            args.temperatures = unique_temps
            args.baseline_temperature = base_temp
            if args.eval_temperature is None:
                args.eval_temperature = base_temp
    args.ratios = sorted(set(args.ratios) - {args.baseline})
    args.seeds = list(dict.fromkeys(args.seeds))
    if (args.temperatures is None and not args.ratios) or min(args.seeds) < 1 or max(args.seeds) >= 2**32 - 10002:
        parser.error("provide at least one non-baseline arm and valid positive seeds")
    if args.max_trials < 0 or any(getattr(args, key) < 1 for key in (
        "rounds", "steps", "seq_len", "samples", "eval_samples", "max_new_tokens",
        "train_token_cap_per_trial", "generation_token_cap_per_trial", "timeout_per_trial",
        "grad_accum_steps",
    )):
        parser.error("budgets and dimensions must be positive; max-trials may be zero")
    for key in (
        "batch_size", "top_k", "min_positive_prompts", "max_correct_per_prompt",
        "min_fresh_supervised_tokens", "rollout_batch_size",
    ):
        val = getattr(args, key)
        if val is not None and val < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.warmup_steps is not None and args.warmup_steps < 0:
        parser.error("--warmup-steps must be non-negative")
    for key in ("lr", "temperature"):
        val = getattr(args, key)
        if val is not None and (not math.isfinite(val) or val <= 0):
            parser.error(f"--{key.replace('_', '-')} must be finite and positive")
    if args.eval_temperature is not None and (not math.isfinite(args.eval_temperature) or args.eval_temperature < 0):
        parser.error("--eval-temperature must be finite and non-negative")
    return args


def _init_fingerprint(args):
    if not args.init_from:
        return None
    if getattr(args, "arch", "dense") == "hf" or is_hf_checkpoint_dir(args.init_from):
        return hf_checkpoint_manifest(args.init_from)["sha256"]
    if args.init_from.is_file():
        return sha256(args.init_from)
    return str(args.init_from.resolve())


def protocol_for(args):
    src = Path(__file__).resolve().parents[1]
    backend = getattr(args, "backend", "torch")
    arch = getattr(args, "arch", "dense")
    rounds = getattr(args, "rounds", 1)
    verifier = getattr(args, "verifier", "integer")
    multi_temp = getattr(args, "temperatures", None) is not None
    if multi_temp:
        if arch == "dense":
            study = f"rsi_{backend}_replay_temperature_{rounds}r_{verifier}_dev_only"
        else:
            study = f"rsi_{backend}_{arch}_replay_temperature_{rounds}r_{verifier}_dev_only"
    elif backend == "torch" and arch == "dense" and rounds == 1 and verifier == "integer":
        study = "rsi_torch_replay_fraction_one_round_dev_only"
    elif arch == "dense":
        study = f"rsi_{backend}_replay_fraction_{rounds}r_{verifier}_dev_only"
    else:
        study = f"rsi_{backend}_{arch}_replay_fraction_{rounds}r_{verifier}_dev_only"
    config = {
        key: getattr(args, key) for key in (
            "steps", "seq_len", "samples", "eval_samples", "max_new_tokens",
            "train_token_cap_per_trial", "generation_token_cap_per_trial",
        )
    }
    if rounds != 1:
        config["rounds"] = rounds
    if verifier != "integer":
        config["verifier"] = verifier
    if backend != "torch":
        config["backend"] = backend
    if arch != "dense":
        config["arch"] = arch
    if arch == "hf":
        if args.demo and getattr(args, "hf_model", None):
            config["hf_model"] = hf_checkpoint_manifest(args.hf_model)["sha256"] if is_hf_checkpoint_dir(args.hf_model) else args.hf_model
        if getattr(args, "hf_dtype", "auto") != "auto":
            config["hf_dtype"] = args.hf_dtype
        if getattr(args, "hf_use_kernels", False):
            config["hf_use_kernels"] = True
    if getattr(args, "device", "cpu") != "cpu":
        config["device"] = args.device
    if getattr(args, "amp", "none") != "none":
        config["amp"] = args.amp
    if getattr(args, "grad_accum_steps", 1) != 1:
        config["grad_accum_steps"] = args.grad_accum_steps
    for opt_key in (
        "batch_size", "lr", "lr_schedule", "warmup_steps",
        "eval_temperature", "top_k",
        "min_positive_prompts", "max_correct_per_prompt",
        "min_fresh_supervised_tokens", "rollout_batch_size",
    ):
        opt_val = getattr(args, opt_key, None)
        if opt_val is not None:
            config[opt_key] = opt_val
    if not multi_temp and getattr(args, "temperature", None) is not None:
        config["temperature"] = args.temperature
    if getattr(args, "no_rollout_left_pad", False):
        config["rollout_left_pad"] = False
    proto = {
        "schema": PROTOCOL_SCHEMA,
        "study": study,
        "source_sha256": fingerprint(study_source_hashes(src)),
        "runtime": {"python": sys.version.split()[0], "torch": version("torch")},
        "demo": args.demo,
        "data": {split: sha256(args.data_dir / f"{split}.jsonl") for split in SPLITS}
        if args.data_dir else None,
        "init": _init_fingerprint(args),
        "baseline": args.baseline,
        "config": config,
    }
    if multi_temp:
        proto["baseline_temperature"] = args.baseline_temperature
    return proto


def _prefix_cache_dir(workspace, scope, seed, temperature=None):
    if temperature is None:
        return Path(workspace) / "prefix_cache" / f"{scope}_{seed}"
    temp_val = float(temperature)
    temp_tag = f"t{temp_val:g}_{fingerprint([temp_val])[:8]}"
    return Path(workspace) / "prefix_cache" / f"{scope}_{seed}_{temp_tag}"


def _can_use_prefix_cache(args):
    arch = getattr(args, "arch", "dense")
    if arch == "hf" and getattr(args, "demo", False):
        return False
    return (
        getattr(args, "backend", "torch") == "torch"
        and getattr(args, "rounds", 1) == 1
        and not getattr(args, "no_prefix_cache", False)
    )


def _populate_prefix_cache(cache_dir, rsi_root, rsi_argv, args, protocol):
    if (cache_dir / "prefix_manifest.json").is_file():
        return
    run_manifest_path = rsi_root / "run.json"
    init_meta_path = rsi_root / "initial_checkpoint.json"
    dev_initial_path = rsi_root / "dev_initial.jsonl"
    rollouts_path = rsi_root / "round_001" / "rollouts.jsonl"
    if not all(p.is_file() for p in (run_manifest_path, init_meta_path, dev_initial_path, rollouts_path)):
        return
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    init_meta = json.loads(init_meta_path.read_text(encoding="utf-8"))
    ckpt_path = Path(init_meta["path"])
    arch = getattr(args, "arch", "dense")
    if arch == "hf":
        if not is_hf_checkpoint_dir(ckpt_path):
            return
    elif not ckpt_path.is_file():
        return
    parsed = parse_rsi_args(rsi_argv)
    init_sha = None if args.demo else protocol.get("init")
    expected_cfg = None if arch == "hf" else torch_config_from_args(parsed)
    fp = prefix_fingerprint(
        parsed,
        run_manifest["question_split_sha256"],
        expected_cfg,
        init_sha256=init_sha,
    )
    bootstrap_tokens = 0
    seed_summary_path = rsi_root / "seed" / "training" / "summary.json"
    if seed_summary_path.is_file():
        bootstrap_tokens = json.loads(seed_summary_path.read_text(encoding="utf-8")).get("supervised_tokens", 0)
    write_prefix_cache(
        cache_dir,
        fp,
        ckpt_path,
        dev_initial_path,
        rsi_root / "dev_initial.samples.jsonl",
        rollouts_path,
        bootstrap_supervised_tokens=bootstrap_tokens,
        hf_init_sha256=init_sha if arch == "hf" else None,
    )


def run_trial(args, protocol, plan, directory, prefix_cache_dir=None):
    backend = getattr(args, "backend", "torch")
    arch = getattr(args, "arch", "dense")
    rounds = getattr(args, "rounds", 1)
    verifier = getattr(args, "verifier", "integer")
    rsi_args = [
        "--backend", backend, "--planner", "fixed",
        "--output", str(directory / "rsi"), "--rounds", str(rounds), "--skip-blind",
        "--seed", str(plan["seed"]), "--replay-fraction", str(plan["ratio"]),
        "--steps", str(args.steps), "--seq-len", str(args.seq_len), "--samples", str(args.samples),
        "--eval-samples", str(args.eval_samples), "--max-new-tokens", str(args.max_new_tokens),
        "--max-train-tokens", str(args.train_token_cap_per_trial),
        "--max-generated-tokens", str(args.generation_token_cap_per_trial),
        "--min-gain", str(args.min_gain), "--max-regression", str(args.max_regression),
    ]
    if arch != "dense":
        rsi_args += ["--arch", arch]
    if arch == "hf":
        if args.demo and getattr(args, "hf_model", None):
            rsi_args += ["--hf-model", str(args.hf_model)]
        if getattr(args, "hf_dtype", "auto") != "auto":
            rsi_args += ["--hf-dtype", str(args.hf_dtype)]
        if getattr(args, "hf_use_kernels", False):
            rsi_args += ["--hf-use-kernels"]
    if getattr(args, "device", "cpu") != "cpu":
        rsi_args += ["--device", str(args.device)]
    if getattr(args, "amp", "none") != "none":
        rsi_args += ["--amp", str(args.amp)]
    if getattr(args, "grad_accum_steps", 1) != 1:
        rsi_args += ["--grad-accum-steps", str(args.grad_accum_steps)]
    for opt_attr, flag in (
        ("batch_size", "--batch-size"),
        ("lr", "--lr"),
        ("lr_schedule", "--lr-schedule"),
        ("warmup_steps", "--warmup-steps"),
        ("eval_temperature", "--eval-temperature"),
        ("top_k", "--top-k"),
        ("min_positive_prompts", "--min-positive-prompts"),
        ("max_correct_per_prompt", "--max-correct-per-prompt"),
        ("min_fresh_supervised_tokens", "--min-fresh-supervised-tokens"),
        ("rollout_batch_size", "--rollout-batch-size"),
    ):
        opt_val = getattr(args, opt_attr, None)
        if opt_val is not None:
            rsi_args += [flag, str(opt_val)]
    trial_temp = plan.get("temperature")
    if trial_temp is None:
        trial_temp = getattr(args, "temperature", None)
    if trial_temp is not None:
        rsi_args += ["--temperature", str(trial_temp)]
    if getattr(args, "no_rollout_left_pad", False):
        rsi_args += ["--no-rollout-left-pad"]
    if verifier != "integer":
        rsi_args += ["--verifier", verifier]
    if backend == "megatron-patch":
        rsi_args += ["--patch-root", str(args.patch_root.resolve())]
    if args.demo:
        rsi_args += ["--demo"]
    else:
        rsi_args += ["--data-dir", str(args.data_dir.resolve()), "--init-from", str(args.init_from.resolve())]

    use_cache = (
        prefix_cache_dir is not None
        and _can_use_prefix_cache(args)
        and (Path(prefix_cache_dir) / "prefix_manifest.json").is_file()
    )
    rsi_args_for_cache = list(rsi_args)
    if use_cache:
        rsi_args += ["--reuse-rollout", str(Path(prefix_cache_dir).resolve())]

    command = [sys.executable, "-m", "src.rsi.run_round", *rsi_args]
    write_json(directory / "plan.json", {
        "protocol": protocol,
        "plan": plan,
        "argv": command,
        "timeout_per_trial": args.timeout_per_trial,
        "thresholds": {"min_gain": args.min_gain, "max_regression": args.max_regression},
        "prefix_cache_used": use_cache,
    })
    returncode = run_managed_process(
        command,
        log_path=directory / "runner.log",
        timeout=args.timeout_per_trial,
        popen_factory=subprocess.Popen,
    )
    if returncode:
        raise RuntimeError(f"RSI exited with code {returncode}; see runner.log")
    root = directory / "rsi"
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "run.json").read_text(encoding="utf-8"))
    initial = json.loads((root / "initial_checkpoint.json").read_text(encoding="utf-8"))
    if not args.demo and (manifest["question_split_sha256"] != protocol["data"]
                          or (backend == "torch" and initial["sha256"] != protocol["init"])):
        raise ValueError("inputs changed since the experiment was planned")
    logical_cost = [summary["train_token_slots"], summary["generation_token_slots"]]
    cached_cost = [
        summary.get("cached_train_token_slots", 0),
        summary.get("cached_generation_token_slots", 0),
    ]
    proof = {
        "cost": logical_cost,
        "logical_cost": logical_cost,
        "cached_cost": cached_cost,
        "reused_prefix": bool(summary.get("reused_prefix", False)),
        "elapsed_seconds": summary.get("elapsed_seconds"),
        "stop_reason": summary["stop_reason"],
        "initial": summary["initial_dev"],
        "initial_model_sha256": initial.get("sha256") or fingerprint(initial.get("file_sha256", {})),
        "data_sha256": manifest["question_split_sha256"],
        "summary_sha256": sha256(root / "summary.json"),
    }
    if trial_temp is not None:
        proof["temperature"] = trial_temp
    if getattr(args, "eval_temperature", None) is not None:
        proof["eval_temperature"] = args.eval_temperature
    if not summary["rounds"]:
        return "infeasible", proof
    decision = summary["rounds"][-1]
    round_dir = root / f"round_{decision['round']:03d}"
    proof.update(
        actual_replay=decision["data"]["actual_replay_fraction"],
        data=decision["data"],
        decision_sha256=sha256(round_dir / "decision.json"),
        rollout_sha256=sha256(round_dir / "rollouts.jsonl"),
    )
    if prefix_cache_dir is not None and _can_use_prefix_cache(args) and not use_cache:
        _populate_prefix_cache(Path(prefix_cache_dir), root, rsi_args_for_cache, args, protocol)
    if decision["status"] != "evaluated":
        return "infeasible", proof
    dev_path = round_dir / "dev.jsonl"
    dev_scores = _read_jsonl(dev_path) if dev_path.is_file() else None
    proof.update(
        metrics=decision["candidate"],
        family_gains=decision["family_gains"],
        dev_sha256=sha256(dev_path),
        dev_scores=dev_scores,
        promoted=decision["promoted"],
        gain_vs_initial=decision["gain"],
        paired_ci95_vs_initial=decision["paired_ci95"],
        newly_solvable_vs_initial=decision.get("newly_solvable_questions"),
        lost_solvable_vs_initial=decision.get("lost_solvable_questions"),
        supervised_tokens=decision["supervised_tokens"],
    )
    if not all(math.isfinite(n) for n in [*proof["metrics"].values(), *proof["family_gains"].values()]):
        raise ValueError("nonfinite evaluation metrics")
    return "evaluated", proof


def recall(memory, source_ids, target, min_gain=None, max_regression=None, require_positive_ci=False):
    if not source_ids:
        return {}
    if isinstance(source_ids, str):
        ids = [source_ids]
    else:
        ids = list(dict.fromkeys(source_ids))
    scopes = memory.scopes() if memory.path.is_file() else []
    target_id = fingerprint(target)
    per_ratio = {}
    for source_id in ids:
        source = next((s["protocol"] for s in scopes if s["id"] == source_id), None)
        if source is None:
            raise ValueError("unknown recall scope; see --list-scopes")
        if source_id == target_id:
            raise ValueError("source equals target; omit --recall-scope to resume")
        if source.get("schema") != target["schema"]:
            raise ValueError(
                f"recall requires matching protocol schema (source={source.get('schema')}, "
                f"target={target['schema']}); use --inspect-scope to review older scopes"
            )
        if any(source.get(k) != target.get(k) for k in ("study", "baseline", "baseline_temperature")):
            raise ValueError("recall requires the same study, protocol schema and baseline ratio")
        changed = [k for k in target if k != "config" and source.get(k) != target[k]]
        changed.extend("config." + k for k, v in target["config"].items() if source.get("config", {}).get(k) != v)
        proximity = 1.0 / (1.0 + len(changed))
        for item in scope_findings(
            source,
            memory.records(source_id),
            min_gain=min_gain,
            max_regression=max_regression,
            require_positive_ci=require_positive_ci,
        ):
            entry = {"scope": source_id, "changed_fields": changed, **item}
            score = SOURCE_WEIGHT.get(item["finding"], 0.0) * proximity
            arm_key = (item["ratio"], item["temperature"]) if "temperature" in item else item["ratio"]
            per_ratio.setdefault(arm_key, []).append((score, proximity, entry))

    merged = {}
    for ratio, entries in per_ratio.items():
        if len(entries) == 1:
            merged[ratio] = entries[0][2]
            continue
        entries.sort(key=lambda pair: (pair[0], pair[1]), reverse=True)
        total_score = sum(item[0] for item in entries)
        best_entry = dict(entries[0][2])
        best_entry["recall_score"] = total_score
        best_entry["all_sources"] = [item[2] for item in entries]
        merged[ratio] = best_entry
    return merged


def run(args):
    root = args.workspace.resolve()
    memory = Memory(root / "memory.sqlite3")
    reclaimed_trials = []
    if args.reclaim_stale is not None and memory.path.is_file():
        memory.initialize()
        reclaimed_trials = memory.reclaim_stale(args.reclaim_stale)

    if args.list_scopes or args.inspect_scope:
        scopes = memory.scopes() if memory.path.is_file() else []
        if args.list_scopes:
            return {"scopes": scopes, "reclaimed_trials": reclaimed_trials, "this_invocation": []}
        for scope in scopes:
            if scope["id"] == args.inspect_scope:
                records = memory.records(scope["id"])
                findings = scope_findings(
                    scope["protocol"],
                    records,
                    min_gain=getattr(args, "_min_gain_arg", None),
                    max_regression=getattr(args, "_max_regression_arg", None),
                    require_positive_ci=getattr(args, "require_positive_ci", False),
                )
                leaderboard = build_leaderboard(
                    records,
                    findings,
                    scope["protocol"]["baseline"],
                    sorted({r["seed"] for r in records}),
                    baseline_temperature=scope["protocol"].get("baseline_temperature"),
                    fixed_temperature=scope["protocol"].get("config", {}).get("temperature"),
                )
                return {
                    **scope,
                    "trials": records,
                    "findings": findings,
                    "leaderboard": leaderboard,
                    "best_arm": leaderboard[0] if leaderboard else None,
                    "reclaimed_trials": reclaimed_trials,
                    "this_invocation": [],
                }
        raise ValueError("unknown experiment scope")

    protocol = protocol_for(args)
    scope_id = fingerprint(protocol)
    recalled = recall(
        memory,
        args.recall_scope,
        protocol,
        min_gain=args.min_gain,
        max_regression=args.max_regression,
        require_positive_ci=getattr(args, "require_positive_ci", False),
    )
    if args.max_trials:
        root.mkdir(parents=True, exist_ok=True)
        memory.initialize()

    def state():
        records = memory.records(scope_id) if memory.path.is_file() else []
        temps = getattr(args, "temperatures", None)
        base_temp = getattr(args, "baseline_temperature", None)
        findings = comparisons(
            records,
            args.baseline,
            args.ratios,
            args.seeds,
            args.min_gain,
            args.max_regression,
            require_positive_ci=getattr(args, "require_positive_ci", False),
            temperatures=temps,
            baseline_temperature=base_temp,
        )
        plan = next_trial(
            records,
            args.baseline,
            args.ratios,
            args.seeds,
            findings,
            recalled,
            retry_failed=getattr(args, "retry_failed", False),
            temperatures=temps,
            baseline_temperature=base_temp,
        )
        blocked = blocked_seeds(
            records, args.baseline, args.seeds, baseline_temperature=base_temp,
        )
        leaderboard = build_leaderboard(
            records,
            findings,
            args.baseline,
            args.seeds,
            baseline_temperature=base_temp,
            fixed_temperature=getattr(args, "temperature", None),
        )
        return records, findings, plan, blocked, leaderboard

    completed = []
    previous_sigterm = None

    def _handle_sigterm(signum, frame):
        raise _TerminatedBySigterm()

    if args.max_trials and hasattr(signal, "SIGTERM") and threading.current_thread() is threading.main_thread():
        previous_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        while len(completed) < args.max_trials:
            _, _, plan, _, _ = state()
            if plan is None:
                break
            directory = root / "trials" / uuid.uuid4().hex
            plan_temp = plan.get("temperature")
            trial = memory.claim(
                protocol,
                plan["seed"],
                plan["ratio"],
                directory,
                plan=plan,
                retry_failed=getattr(args, "retry_failed", False),
                temperature=plan_temp,
            )
            if trial is None:  # Another worker claimed this key; reload its state.
                continue
            cache_dir = (
                _prefix_cache_dir(root, scope_id, plan["seed"], temperature=plan_temp)
                if _can_use_prefix_cache(args)
                else None
            )
            try:
                directory.mkdir(parents=True)
                target_fn = getattr(run_trial, "side_effect", None)
                sig_target = target_fn if callable(target_fn) else run_trial
                try:
                    accepts_cache = "prefix_cache_dir" in inspect.signature(sig_target).parameters
                except (TypeError, ValueError):
                    accepts_cache = False
                if accepts_cache:
                    status, evidence = run_trial(args, protocol, plan, directory, prefix_cache_dir=cache_dir)
                else:
                    status, evidence = run_trial(args, protocol, plan, directory)
            except (OSError, ValueError, RuntimeError, KeyError, subprocess.TimeoutExpired) as error:
                status, evidence = "failed", {"error": str(error)}
            except KeyboardInterrupt:
                memory.finish(trial, "failed", {"error": "interrupted"})
                raise
            except _TerminatedBySigterm:
                memory.finish(trial, "failed", {"error": "terminated_by_sigterm"})
                raise
            memory.finish(trial, status, evidence)
            completed.append({"id": trial, "status": status, "artifact": str(directory)})
    finally:
        if previous_sigterm is not None:
            signal.signal(signal.SIGTERM, previous_sigterm)

    records, findings, plan, blocked, leaderboard = state()
    recall_value = (
        args.recall_scope[0]
        if isinstance(args.recall_scope, list) and len(args.recall_scope) == 1
        else args.recall_scope
    )
    return {
        "scope": scope_id,
        "protocol": protocol,
        "recall_scope": recall_value,
        "reclaimed_trials": reclaimed_trials,
        "blocked_seeds": blocked,
        "this_invocation": completed,
        "next_trial": plan,
        "findings": findings,
        "leaderboard": leaderboard,
        "best_arm": leaderboard[0] if leaderboard else None,
        "trials": records,
    }


def main(argv=None):
    args = parse_args(argv)
    try:
        report = run(args)
    except _TerminatedBySigterm:
        print("Research error: terminated by SIGTERM", file=sys.stderr)
        return 128 + int(signal.SIGTERM)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        print(f"Research error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return int(any(trial["status"] == "failed" for trial in report["this_invocation"]))


if __name__ == "__main__":
    raise SystemExit(main())
