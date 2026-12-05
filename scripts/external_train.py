"""Single-node Megatron Bridge pretraining, HF export and verl GRPO launchers."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


QWEN = "Qwen/Qwen3-0.6B"


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True, dest="stage")
    bridge = modes.add_parser("bridge-pretrain", help="pretrain a Qwen3-0.6B model from scratch")
    source = bridge.add_mutually_exclusive_group(required=True)
    source.add_argument("--mock", action="store_true")
    source.add_argument("--data-prefix", type=Path, help="Megatron .bin/.idx prefix, tokenized with Qwen3-0.6B")
    bridge.add_argument("--seq-len", type=positive, default=512)
    export = modes.add_parser("bridge-export", help="export a specific Bridge iteration to HF")
    export.add_argument("--checkpoint", type=Path, required=True, help="iter_NNNNNNN directory")
    for command in (bridge, export):
        command.add_argument("--bridge-root", type=Path, required=True, help="Megatron-Bridge v0.7.0 checkout")

    verl = modes.add_parser("verl-grpo", help="GRPO with FSDP, vLLM and the verl rule reward")
    verl.add_argument("--model", type=Path, required=True, help="local Hugging Face causal LM and tokenizer")
    verl.add_argument("--train-data", type=Path, required=True, help="verl training parquet")
    verl.add_argument("--valid-data", type=Path, required=True, help="verl validation parquet")
    verl.add_argument("--rollouts", type=positive, default=4)
    verl.add_argument("--prompt-len", type=positive, default=512)
    verl.add_argument("--response-len", type=positive, default=512)
    for command in (bridge, verl):
        command.add_argument("--steps", type=positive, default=4)
        command.add_argument("--gpus", type=positive, default=1)
        command.add_argument("--batch-size", type=positive, default=8, help="global examples (prompts for GRPO)")
    for command in (bridge, export, verl):
        command.add_argument("--output", type=Path, required=True, help="new run directory")
        command.add_argument("--dry-run", action="store_true", help="print argv only; inputs may be on another node")
    args = parser.parse_args(argv)
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.expanduser().resolve())
    if args.stage != "bridge-export" and args.batch_size % args.gpus:
        parser.error("--batch-size must be divisible by the single-node DP size")
    if args.stage == "verl-grpo" and (args.rollouts < 2 or args.train_data == args.valid_data):
        parser.error("GRPO requires at least two rollouts and distinct training/validation files")
    return args


def quoted(path):
    # Hydra receives this as one quoted string even for paths containing commas or spaces.
    return json.dumps(str(path), ensure_ascii=False)


def launch_plan(args):
    root = args.output
    if args.stage == "bridge-pretrain":
        save = root / "checkpoints"
        runner = args.bridge_root / "scripts/training/run_recipe.py"
        command = [
            sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={args.gpus}",
            str(runner), "--model", "qwen3_600m", "--mode", "pretrain",
            "--dataset", "mock" if args.mock else "megatron-indexed",
            "--max_steps", str(args.steps), "--global_batch_size", str(args.batch_size),
            "--micro_batch_size", "1", "--seq_length", str(args.seq_len), "--warmup_iters", "0",
            "--save_interval", str(args.steps),
            f"checkpoint.save={quoted(save)}", "checkpoint.load=null",
            f"logger.tensorboard_dir={quoted(root / 'tensorboard')}", "logger.log_interval=1",
            f"validation.eval_interval={args.steps}", "validation.eval_iters=1",
        ]
        if args.data_prefix:
            command.extend([f"dataset.data_path=[{quoted(args.data_prefix)}]", "dataset.split=\"98,1,1\"",
                            f"dataset.path_to_cache={quoted(root / 'index-cache')}"])
        product = save / f"iter_{args.steps:07d}"
    elif args.stage == "bridge-export":
        product = root / "hf"
        runner = args.bridge_root / "scripts/conversion/run_conversion.py"
        command = [sys.executable, str(runner), "export", "--device", "cpu", "--hf-model", QWEN,
                   "--megatron-path", str(args.checkpoint), "--hf-path", str(product)]
    else:
        product = root / "checkpoints" / f"global_step_{args.steps}" / "actor"
        command = [
            sys.executable, "-m", "verl.trainer.main_ppo", "algorithm.adv_estimator=grpo",
            f"data.train_files=[{quoted(args.train_data)}]", f"data.val_files=[{quoted(args.valid_data)}]",
            f"data.train_batch_size={args.batch_size}", f"data.max_prompt_length={args.prompt_len}",
            f"data.max_response_length={args.response_len}", "data.filter_overlong_prompts=True",
            f"actor_rollout_ref.model.path={quoted(args.model)}", "actor_rollout_ref.actor.strategy=fsdp",
            "actor_rollout_ref.actor.optim.lr=1e-6", f"actor_rollout_ref.actor.ppo_mini_batch_size={args.batch_size}",
            "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1", "actor_rollout_ref.actor.use_kl_loss=True",
            "actor_rollout_ref.actor.kl_loss_coef=0.001", "actor_rollout_ref.actor.kl_loss_type=low_var_kl",
            "actor_rollout_ref.rollout.name=vllm", "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
            "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1",
            "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1",
            f"actor_rollout_ref.rollout.n={args.rollouts}", "algorithm.use_kl_in_reward=False",
            f"trainer.n_gpus_per_node={args.gpus}", "trainer.nnodes=1", 'trainer.logger=["console"]',
            "trainer.resume_mode=disable", f"trainer.total_epochs={args.steps}",
            f"trainer.total_training_steps={args.steps}", f"trainer.save_freq={args.steps}",
            f"trainer.test_freq={args.steps}", "trainer.val_before_train=False",
            f"trainer.default_local_dir={quoted(root / 'checkpoints')}",
            f"trainer.rollout_data_dir={quoted(root / 'rollouts')}",
            f"trainer.validation_data_dir={quoted(root / 'validation')}",
        ]
    return {"stage": args.stage, "argv": command, "artifact": str(product)}


def require_file(path):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"missing or empty file: {path}")


def check_hf_model(path):
    require_file(path / "config.json")
    require_file(path / "tokenizer_config.json")
    if not any((path / name).is_file() for name in ("tokenizer.json", "tokenizer.model", "spiece.model")):
        require_file(path / "vocab.json")
        require_file(path / "merges.txt")
    # Standard HF layouts, including sharded exports. Check every referenced shard.
    for name in ("model.safetensors", "pytorch_model.bin"):
        if (path / name).is_file():
            require_file(path / name)
            return
        index = path / (name + ".index.json")
        if index.is_file():
            shards = set(json.loads(index.read_text())["weight_map"].values())
            if not shards:
                raise ValueError(f"empty weight map: {index}")
            for shard in shards:
                require_file(path / shard)
            return
    raise ValueError(f"missing HF model weights or index under {path}")


def check_bridge_iteration(path):
    require_file(path / "run_config.yaml")
    require_file(path / ".metadata")
    if not any(p.stat().st_size for p in path.glob("*.distcp") if p.is_file()):
        raise ValueError(f"missing torch_dist weights in {path}")


def main(argv=None):
    args = parse_args(argv)
    plan = launch_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0
    try:
        if args.stage.startswith("bridge-"):
            script = "training/run_recipe.py" if args.stage == "bridge-pretrain" else "conversion/run_conversion.py"
            require_file(args.bridge_root / "scripts" / script)
        if args.stage == "bridge-pretrain" and args.data_prefix:
            for suffix in (".bin", ".idx"):
                require_file(Path(str(args.data_prefix) + suffix))
        if args.stage == "bridge-export":
            check_bridge_iteration(args.checkpoint)
        if args.stage == "verl-grpo":
            check_hf_model(args.model)
            require_file(args.train_data)
            require_file(args.valid_data)

        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "launch.json").write_text(json.dumps(plan, indent=2) + "\n")
        log = args.output / "training.log"
        print(f"{args.stage}: follow {log}", flush=True)
        with log.open("w") as stream:
            subprocess.run(plan["argv"], cwd=args.output, stdout=stream, stderr=subprocess.STDOUT, check=True)
        product = Path(plan["artifact"])
        if args.stage == "bridge-pretrain":
            check_bridge_iteration(product)
        elif args.stage == "bridge-export":
            check_hf_model(product)
        else:
            for rank in range(args.gpus):
                require_file(product / f"model_world_size_{args.gpus}_rank_{rank}.pt")
        (args.output / "summary.json").write_text(json.dumps({"status": "completed", "artifact": str(product)}) + "\n")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f"{args.stage}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
