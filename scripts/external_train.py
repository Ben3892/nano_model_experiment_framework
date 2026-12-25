"""Single-node Megatron Bridge pretraining, HF export, verl GRPO, and verl OPD launchers."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


QWEN = "Qwen/Qwen3-0.6B"
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
WINDOWS_DRIVE = re.compile(r"^[A-Za-z]:[/\\]")
VERL_METRIC_LINE = re.compile(
    r"(?P<name>critic/(?:rewards|score)/[A-Za-z0-9_.-]+|"
    r"val(?:-core|-aux)?/[^\s:=]+|"
    r"(?:distill|opd|actor)/kl_loss(?:/[A-Za-z0-9_.-]+)?|"
    r"\bkl_loss(?:/[A-Za-z0-9_.-]+)?|"
    r"\breward(?:s)?/(?:mean|min|max)[A-Za-z0-9_@.-]*)"
    r"\s*[:=]\s*(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)(?=$|[\s,|;}\]])"
)
BRIDGE_TRAIN_LOSS = re.compile(
    r"(?:lm loss|train[_ ]loss)\s*[:=]\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)(?=$|[\s,|;}\]])",
    re.IGNORECASE,
)
BRIDGE_VALID_LOSS = re.compile(
    r"(?:validation loss[^\n]*?(?:lm loss value|loss)|val[_ ]loss)\s*[:=]\s*"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)(?=$|[\s,|;}\]])",
    re.IGNORECASE,
)


def strip_ansi(text):
    return ANSI_ESCAPE.sub("", text)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def non_negative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a non-negative integer")
    return number


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return number


def non_negative_float(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a finite non-negative number")
    return number


def unit_float(value):
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise argparse.ArgumentTypeError("expected a finite number in [0, 1]")
    return number


def is_local_model_spec(spec):
    text = str(spec)
    if not text.strip():
        return True
    if text in (".", "..", "~"):
        return True
    if (
        text.startswith(("/", "./", "../", "~/", "~\\"))
        or WINDOWS_DRIVE.match(text)
        or text.count("/") > 1
        or "\\" in text
    ):
        return True
    return Path(text).expanduser().exists()


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True, dest="stage")

    bridge = modes.add_parser("bridge-pretrain", help="pretrain a Megatron-Bridge model from scratch")
    source = bridge.add_mutually_exclusive_group(required=True)
    source.add_argument("--mock", action="store_true")
    source.add_argument("--data-prefix", type=Path, help="Megatron .bin/.idx prefix, tokenized with target tokenizer")
    bridge.add_argument("--model-recipe", default="qwen3_600m", help="Megatron-Bridge model recipe name")
    bridge.add_argument("--seq-len", type=positive, default=512)
    bridge.add_argument("--micro-batch-size", type=positive, default=1)
    bridge.add_argument("--warmup-iters", type=non_negative_int, default=0)
    bridge.add_argument("--split", default="98,1,1", help="Megatron dataset split ratios")

    export = modes.add_parser("bridge-export", help="export a specific Bridge iteration to HF")
    export.add_argument("--checkpoint", type=Path, required=True, help="iter_NNNNNNN directory")
    export.add_argument(
        "--hf-model", default=QWEN,
        help="HF reference model repo ID or local cached HF model directory",
    )
    for command in (bridge, export):
        command.add_argument("--bridge-root", type=Path, required=True, help="Megatron-Bridge v0.7.0 checkout")

    verl = modes.add_parser("verl-grpo", help="GRPO with FSDP, vLLM and the verl rule reward")
    verl.add_argument("--model", type=Path, required=True, help="local Hugging Face causal LM and tokenizer")
    verl.add_argument("--train-data", type=Path, required=True, help="verl training parquet")
    verl.add_argument("--valid-data", type=Path, required=True, help="verl validation parquet")
    verl.add_argument("--rollouts", type=positive, default=4)
    verl.add_argument("--prompt-len", type=positive, default=512)
    verl.add_argument("--response-len", type=positive, default=512)
    verl.add_argument("--lr", type=positive_float, default=1e-6)
    verl.add_argument("--kl-coef", type=non_negative_float, default=0.001)
    verl.add_argument("--micro-batch-size", type=positive, default=1)
    verl.add_argument("--rollout-tp", type=positive, default=1)
    verl.add_argument("--val-before-train", action="store_true")

    opd = modes.add_parser("verl-opd", help="On-policy distillation with local HF teacher/student models via verl")
    opd.add_argument("--teacher-model", type=Path, required=True, help="local Hugging Face teacher model directory")
    opd.add_argument("--student-model", type=Path, required=True, help="local Hugging Face student model directory")
    opd.add_argument("--train-data", type=Path, required=True, help="verl training parquet")
    opd.add_argument("--valid-data", type=Path, required=True, help="verl validation parquet")
    opd.add_argument("--objective", choices=("reverse_kl", "forward_kl", "jsd"), default="reverse_kl")
    opd.add_argument("--temperature", type=positive_float, default=1.0)
    opd.add_argument("--sft-alpha", type=unit_float, default=0.0)
    opd.add_argument(
        "--trajectory-source",
        choices=("student_on_policy", "teacher_off_policy", "mixed"),
        default="student_on_policy",
    )
    opd.add_argument("--rollouts", type=positive, default=2)
    opd.add_argument("--prompt-len", type=positive, default=512)
    opd.add_argument("--response-len", type=positive, default=512)
    opd.add_argument("--lr", type=positive_float, default=1e-6)
    opd.add_argument("--micro-batch-size", type=positive, default=1)
    opd.add_argument("--rollout-tp", type=positive, default=1)
    opd.add_argument("--val-before-train", action="store_true")

    for command in (bridge, verl, opd):
        command.add_argument("--steps", type=positive, default=4)
        command.add_argument("--gpus", type=positive, default=1)
        command.add_argument("--batch-size", type=positive, default=8, help="global examples (prompts for GRPO/OPD)")
    for command in (bridge, export, verl, opd):
        command.add_argument("--seed", type=positive, default=42)
        command.add_argument("--timeout", type=positive, default=None, help="optional timeout in seconds")
        command.add_argument("--output", type=Path, required=True, help="new run directory")
        command.add_argument("--dry-run", action="store_true", help="print argv only; inputs may be on another node")

    args = parser.parse_args(argv)
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.expanduser().resolve())
    if args.stage != "bridge-export" and args.batch_size % args.gpus:
        parser.error("--batch-size must be divisible by the single-node DP size")
    if args.stage == "bridge-pretrain" and args.batch_size % (args.gpus * args.micro_batch_size):
        parser.error("--batch-size must be divisible by --gpus * --micro-batch-size")
    if args.stage in ("verl-grpo", "verl-opd"):
        if args.rollout_tp > args.gpus:
            parser.error("--rollout-tp cannot exceed --gpus")
        if args.train_data == args.valid_data:
            parser.error("training and validation data must be distinct files")
    if args.stage == "verl-grpo" and args.rollouts < 2:
        parser.error("GRPO requires at least two rollouts and distinct training/validation files")
    return args


def quoted(path):
    # Hydra receives this as one quoted string even for paths containing commas or spaces.
    return json.dumps(str(path), ensure_ascii=False)


def _format_float(value):
    return f"{value:g}"


def _resolved_hf_model_arg(spec):
    if is_local_model_spec(spec):
        return str(Path(spec).expanduser().resolve())
    return str(spec)


def launch_plan(args):
    root = args.output
    if args.stage == "bridge-pretrain":
        save = root / "checkpoints"
        runner = args.bridge_root / "scripts/training/run_recipe.py"
        command = [
            sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={args.gpus}",
            str(runner), "--model", args.model_recipe, "--mode", "pretrain",
            "--dataset", "mock" if args.mock else "megatron-indexed",
            "--max_steps", str(args.steps), "--global_batch_size", str(args.batch_size),
            "--micro_batch_size", str(args.micro_batch_size), "--seq_length", str(args.seq_len),
            "--warmup_iters", str(args.warmup_iters),
            "--save_interval", str(args.steps),
            f"rng.seed={args.seed}",
            f"checkpoint.save={quoted(save)}", "checkpoint.load=null",
            f"logger.tensorboard_dir={quoted(root / 'tensorboard')}", "logger.log_interval=1",
            f"validation.eval_interval={args.steps}", "validation.eval_iters=1",
        ]
        if args.data_prefix:
            command.extend([
                f"dataset.data_path=[{quoted(args.data_prefix)}]",
                f"dataset.split={quoted(args.split)}",
                f"dataset.path_to_cache={quoted(root / 'index-cache')}",
            ])
        product = save / f"iter_{args.steps:07d}"
    elif args.stage == "bridge-export":
        product = root / "hf"
        runner = args.bridge_root / "scripts/conversion/run_conversion.py"
        hf_ref = _resolved_hf_model_arg(args.hf_model)
        command = [
            sys.executable, str(runner), "export", "--device", "cpu", "--hf-model", hf_ref,
            "--megatron-path", str(args.checkpoint), "--hf-path", str(product),
        ]
    elif args.stage == "verl-grpo":
        product = root / "checkpoints" / f"global_step_{args.steps}" / "actor"
        command = [
            sys.executable, "-m", "verl.trainer.main_ppo", "algorithm.adv_estimator=grpo",
            f"data.train_files=[{quoted(args.train_data)}]", f"data.val_files=[{quoted(args.valid_data)}]",
            f"data.train_batch_size={args.batch_size}", f"data.max_prompt_length={args.prompt_len}",
            f"data.max_response_length={args.response_len}", "data.filter_overlong_prompts=True",
            f"data.seed={args.seed}",
            f"actor_rollout_ref.model.path={quoted(args.model)}", "actor_rollout_ref.actor.strategy=fsdp",
            f"actor_rollout_ref.actor.optim.lr={_format_float(args.lr)}",
            f"actor_rollout_ref.actor.ppo_mini_batch_size={args.batch_size}",
            f"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu={args.micro_batch_size}",
            "actor_rollout_ref.actor.use_kl_loss=True",
            f"actor_rollout_ref.actor.kl_loss_coef={_format_float(args.kl_coef)}",
            "actor_rollout_ref.actor.kl_loss_type=low_var_kl",
            "actor_rollout_ref.rollout.name=vllm",
            f"actor_rollout_ref.rollout.tensor_model_parallel_size={args.rollout_tp}",
            f"actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu={args.micro_batch_size}",
            f"actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu={args.micro_batch_size}",
            f"actor_rollout_ref.rollout.n={args.rollouts}", "algorithm.use_kl_in_reward=False",
            f"trainer.n_gpus_per_node={args.gpus}", "trainer.nnodes=1", 'trainer.logger=["console"]',
            "trainer.resume_mode=disable", f"trainer.total_epochs={args.steps}",
            f"trainer.total_training_steps={args.steps}", f"trainer.save_freq={args.steps}",
            f"trainer.test_freq={args.steps}",
            f"trainer.val_before_train={'True' if args.val_before_train else 'False'}",
            f"trainer.default_local_dir={quoted(root / 'checkpoints')}",
            f"trainer.rollout_data_dir={quoted(root / 'rollouts')}",
            f"trainer.validation_data_dir={quoted(root / 'validation')}",
        ]
    else:
        product = root / "checkpoints" / f"global_step_{args.steps}" / "actor"
        command = [
            sys.executable, "-m", "verl.trainer.main_ppo", "algorithm.adv_estimator=opd",
            f"data.train_files=[{quoted(args.train_data)}]", f"data.val_files=[{quoted(args.valid_data)}]",
            f"data.train_batch_size={args.batch_size}", f"data.max_prompt_length={args.prompt_len}",
            f"data.max_response_length={args.response_len}", "data.filter_overlong_prompts=True",
            f"data.seed={args.seed}",
            f"actor_rollout_ref.model.path={quoted(args.student_model)}",
            f"actor_rollout_ref.ref.model.path={quoted(args.teacher_model)}",
            "actor_rollout_ref.actor.strategy=fsdp",
            f"actor_rollout_ref.actor.optim.lr={_format_float(args.lr)}",
            f"actor_rollout_ref.actor.ppo_mini_batch_size={args.batch_size}",
            f"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu={args.micro_batch_size}",
            f"actor_rollout_ref.rollout.name=vllm",
            f"actor_rollout_ref.rollout.tensor_model_parallel_size={args.rollout_tp}",
            f"actor_rollout_ref.rollout.n={args.rollouts}",
            f"actor_rollout_ref.rollout.temperature={_format_float(args.temperature)}",
            f"+opd.objective={args.objective}",
            f"+opd.temperature={_format_float(args.temperature)}",
            f"+opd.sft_alpha={_format_float(args.sft_alpha)}",
            f"+opd.trajectory_source={args.trajectory_source}",
            f"trainer.n_gpus_per_node={args.gpus}", "trainer.nnodes=1", 'trainer.logger=["console"]',
            "trainer.resume_mode=disable", f"trainer.total_epochs={args.steps}",
            f"trainer.total_training_steps={args.steps}", f"trainer.save_freq={args.steps}",
            f"trainer.test_freq={args.steps}",
            f"trainer.val_before_train={'True' if args.val_before_train else 'False'}",
            f"trainer.default_local_dir={quoted(root / 'checkpoints')}",
            f"trainer.rollout_data_dir={quoted(root / 'rollouts')}",
            f"trainer.validation_data_dir={quoted(root / 'validation')}",
        ]
    return {"stage": args.stage, "argv": command, "artifact": str(product), "seed": args.seed}


def require_file(path):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"missing or empty file: {path}")


def require_nonempty_dir(path):
    if not path.is_dir() or not any(p.is_file() and p.stat().st_size > 0 for p in path.rglob("*")):
        raise ValueError(f"missing or empty artifact directory: {path}")


def check_hf_model(path):
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"missing HF model directory: {root}")
    require_file(root / "config.json")
    require_file(root / "tokenizer_config.json")
    present_tokenizers = [
        root / name
        for name in ("tokenizer.json", "tokenizer.model", "spiece.model")
        if (root / name).exists() or (root / name).is_symlink()
    ]
    if present_tokenizers:
        for tokenizer_file in present_tokenizers:
            require_file(tokenizer_file)
    else:
        require_file(root / "vocab.json")
        require_file(root / "merges.txt")
    # Standard HF layouts, including sharded exports. Check every referenced shard.
    for name in ("model.safetensors", "pytorch_model.bin"):
        weight_file = root / name
        if weight_file.exists() or weight_file.is_symlink():
            require_file(weight_file)
            return
        index = root / (name + ".index.json")
        if index.exists() or index.is_symlink():
            require_file(index)
            try:
                payload = json.loads(index.read_text(encoding="utf-8"))
            except (UnicodeError, json.JSONDecodeError) as error:
                raise ValueError(f"invalid HF weight index {index}: {error}") from error
            if not isinstance(payload, dict):
                raise ValueError(f"invalid HF weight index {index}: expected JSON object")
            weight_map = payload.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"empty or invalid weight_map: {index}")
            shards = set()
            for shard in weight_map.values():
                if not isinstance(shard, str) or not shard.strip():
                    raise ValueError(f"invalid shard entry {shard!r} in {index}")
                shard_path = (root / shard).resolve()
                if not shard_path.is_relative_to(root):
                    raise ValueError(f"shard path escapes model directory in {index}: {shard}")
                shards.add(shard_path)
            for shard_path in sorted(shards):
                require_file(shard_path)
            return
    raise ValueError(f"missing HF model weights or index under {root}")


def _tokenizer_fingerprint(model_dir):
    root = Path(model_dir).resolve()
    files = {}
    for name in ("tokenizer_config.json", "tokenizer.json", "tokenizer.model", "spiece.model", "vocab.json", "merges.txt"):
        candidate = root / name
        if candidate.is_file():
            files[name] = _file_sha256(candidate)
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), files


def _canonical_tokenizer_json_fingerprint(model_dir):
    root = Path(model_dir).resolve()
    tok_json = root / "tokenizer.json"
    if not tok_json.is_file():
        return None
    try:
        tok_payload = json.loads(tok_json.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(tok_payload, dict):
        return None
    specials = {}
    cfg_path = root / "tokenizer_config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return None
        if isinstance(cfg, dict):
            for key in (
                "eos_token",
                "pad_token",
                "bos_token",
                "unk_token",
                "additional_special_tokens",
                "added_tokens_decoder",
            ):
                if key in cfg and cfg[key] is not None:
                    specials[key] = cfg[key]
    canonical = {"tokenizer_json": tok_payload, "special_tokens": specials}
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def check_hf_tokenizer_alignment(teacher_dir, student_dir):
    t_hash, t_files = _tokenizer_fingerprint(teacher_dir)
    s_hash, s_files = _tokenizer_fingerprint(student_dir)
    if t_hash == s_hash:
        return {"alignment_mode": "exact_hf_tokenizer_files", "tokenizer_sha256": t_hash, "files": t_files}

    # Fallback when one HF export omits redundant vocab.json/merges.txt or reformats JSON
    # while preserving an identical canonical tokenizer.json + special token definitions.
    t_canon = _canonical_tokenizer_json_fingerprint(teacher_dir)
    s_canon = _canonical_tokenizer_json_fingerprint(student_dir)
    if t_canon is not None and t_canon == s_canon:
        return {
            "alignment_mode": "canonical_hf_tokenizer_json",
            "tokenizer_sha256": t_canon,
            "teacher_files": t_files,
            "student_files": s_files,
        }
    raise ValueError(
        f"teacher and student tokenizers are misaligned: teacher={sorted(t_files)} vs student={sorted(s_files)}"
    )


def check_bridge_iteration(path):
    require_file(path / "run_config.yaml")
    require_file(path / ".metadata")
    if not any(p.stat().st_size for p in path.glob("*.distcp") if p.is_file()):
        raise ValueError(f"missing torch_dist weights in {path}")


def parse_bridge_metrics(log_text):
    clean = strip_ansi(log_text)
    train_losses = []
    valid_losses = []
    for line in clean.splitlines():
        v_match = BRIDGE_VALID_LOSS.search(line)
        if v_match:
            valid_losses.append(float(v_match.group(1)))
            continue
        t_match = BRIDGE_TRAIN_LOSS.search(line)
        if t_match:
            train_losses.append(float(t_match.group(1)))
    metrics = {}
    if train_losses:
        metrics["initial_train_loss"] = train_losses[0]
        metrics["final_train_loss"] = train_losses[-1]
        metrics["train_loss_count"] = len(train_losses)
    if valid_losses:
        metrics["initial_valid_loss"] = valid_losses[0]
        metrics["final_valid_loss"] = valid_losses[-1]
        metrics["valid_loss_count"] = len(valid_losses)
    return metrics


def parse_verl_metrics(log_text):
    clean = strip_ansi(log_text)
    parsed = {}
    for match in VERL_METRIC_LINE.finditer(clean):
        value = float(match.group("value"))
        if math.isfinite(value):
            parsed[match.group("name")] = value
    return parsed


def check_verl_outputs(root, product, gpus, log_path):
    for rank in range(gpus):
        require_file(product / f"model_world_size_{gpus}_rank_{rank}.pt")
    require_nonempty_dir(root / "rollouts")
    require_nonempty_dir(root / "validation")
    require_file(log_path)
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    parsed = parse_verl_metrics(log_text)
    if not parsed:
        raise ValueError(f"missing reward or validation metrics in {log_path}")
    return parsed


def _process_group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _terminate_group(process, pgid, grace_seconds=10.0):
    if pgid is not None and hasattr(os, "killpg"):
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + max(0.0, grace_seconds)
        while time.monotonic() < deadline:
            if process.poll() is not None and not _process_group_alive(pgid):
                break
            time.sleep(0.05)
        if process.poll() is None or _process_group_alive(pgid):
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    else:
        try:
            process.terminate()
        except OSError:
            pass
    try:
        process.wait(timeout=5.0)
    except (subprocess.TimeoutExpired, OSError):
        pass


def run_external_process(argv, *, cwd, log_path, timeout=None, grace_seconds=10.0):
    with Path(log_path).open("w", encoding="utf-8") as stream:
        with subprocess.Popen(
            argv,
            cwd=cwd,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as process:
            pgid = process.pid if isinstance(process.pid, int) and process.pid > 0 else None
            try:
                returncode = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                _terminate_group(process, pgid, grace_seconds=grace_seconds)
                raise
            except BaseException:
                _terminate_group(process, pgid, grace_seconds=grace_seconds)
                raise
    if returncode:
        raise subprocess.CalledProcessError(returncode, argv)


def main(argv=None):
    args = parse_args(argv)
    plan = launch_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0
    started = time.monotonic()
    output_created = False
    try:
        if args.stage.startswith("bridge-"):
            script = "training/run_recipe.py" if args.stage == "bridge-pretrain" else "conversion/run_conversion.py"
            require_file(args.bridge_root / "scripts" / script)
        if args.stage == "bridge-pretrain" and args.data_prefix:
            for suffix in (".bin", ".idx"):
                require_file(Path(str(args.data_prefix) + suffix))
        if args.stage == "bridge-export":
            check_bridge_iteration(args.checkpoint)
            if is_local_model_spec(args.hf_model):
                local_hf = Path(args.hf_model).expanduser().resolve()
                if not local_hf.exists():
                    raise ValueError(f"missing local --hf-model directory: {local_hf}")
                check_hf_model(local_hf)
        tokenizer_alignment = None
        if args.stage == "verl-grpo":
            check_hf_model(args.model)
            require_file(args.train_data)
            require_file(args.valid_data)
        if args.stage == "verl-opd":
            check_hf_model(args.teacher_model)
            check_hf_model(args.student_model)
            tokenizer_alignment = check_hf_tokenizer_alignment(args.teacher_model, args.student_model)
            require_file(args.train_data)
            require_file(args.valid_data)

        args.output.mkdir(parents=True, exist_ok=False)
        output_created = True
        (args.output / "launch.json").write_text(
            json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
        )
        log = args.output / "training.log"
        print(f"{args.stage}: follow {log}", flush=True)
        run_external_process(plan["argv"], cwd=args.output, log_path=log, timeout=args.timeout)

        product = Path(plan["artifact"])
        parsed_metrics = {}
        if args.stage == "bridge-pretrain":
            check_bridge_iteration(product)
            parsed_metrics = parse_bridge_metrics(log.read_text(encoding="utf-8", errors="replace"))
        elif args.stage == "bridge-export":
            check_hf_model(product)
        else:
            parsed_metrics = check_verl_outputs(args.output, product, args.gpus, log)

        elapsed = round(time.monotonic() - started, 4)
        backend_name = "megatron-bridge" if args.stage.startswith("bridge-") else "verl"
        ckpt_format = (
            "torch_dist"
            if args.stage == "bridge-pretrain"
            else ("hf" if args.stage == "bridge-export" else "fsdp_actor")
        )
        steps_count = getattr(args, "steps", 0)
        ckpt_ref = {
            "backend": backend_name,
            "format": ckpt_format,
            "path": str(product),
            "step": steps_count,
            "sha256": None,
            "manifest": None,
            "metadata": {"stage": args.stage},
        }
        summary = {
            "schema_version": 1,
            "backend": backend_name,
            "stage": args.stage,
            "status": "completed",
            "steps": steps_count,
            "artifact": str(product),
            "seed": args.seed,
            "elapsed_seconds": elapsed,
            "metrics": parsed_metrics,
            "tokens": {},
            "checkpoint": ckpt_ref,
            "checkpoint_ref": ckpt_ref,
        }
        if args.stage == "verl-opd":
            summary.update({
                "teacher": {"path": str(args.teacher_model), "format": "hf"},
                "student": {"path": str(args.student_model), "format": "hf"},
                "trajectory_source": {"mode": args.trajectory_source, "rollouts": args.rollouts, "seed": args.seed},
                "tokenizer_alignment": tokenizer_alignment,
                "distillation_loss": {
                    "objective": args.objective,
                    "temperature": args.temperature,
                    "sft_alpha": args.sft_alpha,
                },
            })
        (args.output / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        elapsed = round(time.monotonic() - started, 4)
        if output_created and args.output.is_dir():
            error_payload = {
                "status": "failed",
                "stage": args.stage,
                "error": str(error),
                "returncode": getattr(error, "returncode", None),
                "elapsed_seconds": elapsed,
            }
            (args.output / "error.json").write_text(
                json.dumps(error_payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        print(f"{args.stage}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
