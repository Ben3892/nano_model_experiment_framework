"""Adapter for the upstream Pai-Megatron-Patch Qwen3 entry point."""

import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import unicodedata

import torch

from .contracts import SCHEMA_VERSION, CheckpointRef
from .experiment_data import CHAT_TEMPLATE, EOS, SPECIAL_TOKENS, VOCAB_SIZE, byte_tokens
from .utils import run_managed_process, strip_ansi

CORE = Path("backends/megatron/Megatron-LM-250624")
ENTRYPOINT = Path("examples/qwen3/pretrain_qwen.py")
TRACKER = "latest_checkpointed_iteration.txt"
PADDED_VOCAB_SIZE = 384
TRAIN_LINE = re.compile(
    r"\biteration\s+(\d+)\s*/\s*\d+.*?"
    r"number of skipped iterations:\s*(\d+).*?number of nan iterations:\s*(\d+)"
)
TRAIN_LOSS = re.compile(r"\blm loss:\s*(\S+)")
VALID_LINE = re.compile(r"validation loss at iteration (\d+) on validation set.*?lm loss value:\s*(\S+)")
PARAM_COUNT_RE = re.compile(
    r"(?:number of parameters on \(tensor, pipeline\) model parallel rank \(0, 0\)|number of parameters):\s*([0-9,]+)",
    re.IGNORECASE,
)
PARAM_BILLIONS_RE = re.compile(
    r"total number of parameters in billions:\s*([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)


def checkpoint_files(root, expected_iteration=None):
    tracker = root / TRACKER
    if not tracker.is_file():
        raise ValueError(f"missing Megatron checkpoint tracker: {tracker}")
    value = tracker.read_text(encoding="utf-8").strip()
    if not value.isdecimal() or int(value) < 1:
        raise ValueError(f"expected a positive Megatron iteration in {tracker}, got {value!r}")
    iteration = int(value)
    if expected_iteration is not None and iteration != expected_iteration:
        raise ValueError(f"checkpoint tracker at {root} changed from {expected_iteration} to {iteration}")
    step_dir = root / f"iter_{iteration:07d}"
    shards = sorted(step_dir.glob("*.distcp"))
    files = [step_dir / "common.pt", step_dir / ".metadata", *shards]
    if not shards or any(not path.is_file() or not path.stat().st_size for path in files):
        raise ValueError(f"incomplete torch_dist checkpoint: {step_dir}")
    # Megatron uses metadata.json to distinguish torch_dist from torch_dcp.
    manifest = step_dir / "metadata.json"
    if not manifest.is_file():
        raise ValueError(f"missing torch_dist format manifest: {manifest}")
    try:
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid torch_dist format manifest: {manifest}: {error}") from error
    # Match CheckpointingConfig defaults and the strategies in Megatron-LM-250624.
    supported = {
        "sharded_backend": "torch_dist", "sharded_backend_version": 1,
        "common_backend": "torch", "common_backend_version": 1,
    }
    if not isinstance(metadata, dict) or "sharded_backend" not in metadata:
        raise ValueError(f"missing sharded_backend in {manifest}")
    for name, value in metadata.items():
        if name not in supported or type(value) is not type(supported[name]) or value != supported[name]:
            raise ValueError(f"unsupported {name}={value!r} in {manifest}")
    return iteration, [*files, manifest]


def check_patch_root(root):
    if not (root / ENTRYPOINT).is_file() or not (root / CORE / "megatron/training/training.py").is_file():
        raise ValueError(f"expected {ENTRYPOINT} and initialized {CORE} under {root}")


def check_gpus(nproc):
    if not torch.cuda.is_available() or torch.cuda.device_count() < nproc:
        raise RuntimeError(f"Megatron-Patch requires {nproc} visible NVIDIA GPU(s)")
    for device in range(nproc):
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError(f"GPU {device} does not support native BF16")


def check_environment(args):
    check_patch_root(args.patch_root)
    if args.init_from:
        args.init_iteration, _ = checkpoint_files(args.init_from, args.init_iteration)
    if not args.prepare_only:
        check_gpus(args.nproc_per_node)


def tokenizer_files():
    # Qwen2 slow BPE uses the GPT-2 byte alphabet. With zero merges every UTF-8
    # byte retains its original ID, so both backends use the same corpus tokens.
    alphabet = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    extra = [byte for byte in range(256) if byte not in alphabet]
    vocab = {chr(byte): byte for byte in alphabet}
    vocab.update({chr(256 + index): byte for index, byte in enumerate(extra)})
    vocab.update(SPECIAL_TOKENS)
    config = {
        "tokenizer_class": "Qwen2Tokenizer",
        "eos_token": "</s>",
        "pad_token": "<pad>",
        "unk_token": "<unk>",
        "chat_template": CHAT_TEMPLATE,
    }
    return {
        "vocab.json": json.dumps(vocab),
        "merges.txt": "#version: 0.2\n",
        "tokenizer_config.json": json.dumps(config),
    }


def write_tokenizer(directory):
    directory.mkdir()
    for name, contents in tokenizer_files().items():
        (directory / name).write_text(contents, encoding="utf-8")


def write_indexed_data(args, rows):
    # Use the index writer from the same submodule as the training entry point.
    core_path = str(args.patch_root / CORE)
    inserted = core_path not in sys.path
    if inserted:
        sys.path.insert(0, core_path)
    try:
        from megatron.core.datasets.indexed_dataset import IndexedDatasetBuilder
        import numpy as np

        for split, documents in rows.items():
            prefix = args.output / split
            builder = IndexedDatasetBuilder(str(prefix.with_suffix(".bin")), dtype=np.uint16)
            for text in documents:
                tokens = torch.tensor(byte_tokens(text) + [EOS])
                builder.add_item(tokens)
                builder.end_document()
            builder.finalize(str(prefix.with_suffix(".idx")))
    finally:
        if inserted and core_path in sys.path:
            sys.path.remove(core_path)


def write_sft_data(directory, rows):
    directory.mkdir()
    for split, examples in rows.items():
        with (directory / f"{split}.jsonl").open("w", encoding="utf-8") as file:
            for row in examples:
                example = {
                    "query": unicodedata.normalize("NFC", row["prompt"]),
                    "response": unicodedata.normalize("NFC", row["response"]),
                }
                file.write(json.dumps(example, ensure_ascii=False) + "\n")


def model_arguments(
    seq_len,
    tokenizer,
    *,
    num_layers=2,
    hidden_size=128,
    intermediate_size=256,
    num_heads=4,
    attention_backend="unfused",
    enable_fusion=False,
):
    if hidden_size % num_heads != 0:
        raise ValueError("hidden_size must be divisible by num_heads")
    kv_channels = hidden_size // num_heads
    args = [
        "--num-layers", str(num_layers), "--hidden-size", str(hidden_size),
        "--num-attention-heads", str(num_heads),
        "--ffn-hidden-size", str(intermediate_size), "--kv-channels", str(kv_channels),
        "--seq-length", str(seq_len), "--max-position-embeddings", str(seq_len),
        "--attention-dropout", "0.0", "--hidden-dropout", "0.0",
        "--tokenizer-type", "NullTokenizer", "--vocab-size", str(VOCAB_SIZE),
        "--patch-tokenizer-type", "Qwen3Tokenizer", "--padded-vocab-size", str(PADDED_VOCAB_SIZE),
        "--transformer-impl", "transformer_engine", "--attention-backend", attention_backend, "--bf16",
        "--swiglu", "--normalization", "RMSNorm", "--norm-epsilon", "1e-6", "--qk-layernorm",
        "--position-embedding-type", "rope", "--rotary-base", "1000000", "--disable-bias-linear",
    ]
    if not enable_fusion:
        args.extend([
            "--no-rope-fusion", "--no-masked-softmax-fusion", "--no-gradient-accumulation-fusion",
        ])
    args.extend(["--load", str(tokenizer), "--ckpt-format", "torch_dist"])
    return args


def warmstart_arguments(root, iteration):
    return ["--pretrained-checkpoint", str(root), "--ckpt-step", str(iteration), "--finetune"]


def launch_prefix(nproc):
    return [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={nproc}"]


def build_command(args, tokenizer, checkpoint):
    command = [
        *launch_prefix(args.nproc_per_node), str(args.patch_root / ENTRYPOINT),
        *model_arguments(
            args.seq_len,
            tokenizer,
            num_layers=getattr(args, "num_layers", 2),
            hidden_size=getattr(args, "hidden_size", 128),
            intermediate_size=getattr(args, "intermediate_size", 256),
            num_heads=getattr(args, "num_heads", 4),
            attention_backend=getattr(args, "attention_backend", "unfused"),
            enable_fusion=getattr(args, "enable_fusion", False),
        ),
        "--micro-batch-size", str(args.batch_size // args.nproc_per_node),
        "--global-batch-size", str(args.batch_size),
        "--train-iters", str(args.steps), "--eval-iters", str(args.eval_batches),
        "--eval-interval", str(args.steps + 1), "--log-interval", "1", "--num-workers", "0",
        "--lr", str(args.lr), "--lr-decay-style", getattr(args, "lr_schedule", "constant"),
        "--seed", str(args.seed),
        "--weight-decay", "0.01", "--clip-grad", "1.0",
        "--save", str(checkpoint), "--save-interval", str(args.steps),
    ]
    warmup = getattr(args, "warmup_steps", 0)
    if warmup > 0:
        command += ["--lr-warmup-iters", str(warmup)]
    if args.stage == "pretrain":
        command += [
            "--train-mode", "pretrain", "--dataset", "MMAP",
            "--train-data-path", str(args.output / "train"), "--valid-data-path", str(args.output / "valid"),
            "--data-cache-path", str(args.output / "dataset-cache"),
        ]
    else:
        command += [
            "--train-mode", "finetune", "--dataset", "JSON-SFT",
            "--train-data-path", str(args.output / "patch-data" / "train.jsonl"),
            "--valid-data-path", str(args.output / "patch-data" / "valid.jsonl"),
            "--max-padding-length", str(args.seq_len), "--dataloader-type", "cyclic",
            "--eod-mask-loss", "--calculate-per-token-loss",
        ]
    if args.init_from:
        command += warmstart_arguments(args.init_from, args.init_iteration)
    return command


def launch_environment(patch_root, *, attention_backend="unfused"):
    paths = [str(patch_root), str(patch_root / CORE)]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    return {
        "PYTHONPATH": os.pathsep.join(paths),
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
        "NVTE_FLASH_ATTN": "1" if attention_backend == "flash" else "0",
        "NVTE_FUSED_ATTN": "1" if attention_backend == "fused" else "0",
        "NVTE_UNFUSED_ATTN": "1" if attention_backend == "unfused" else "0",
    }


def check_warmstart(log, root, iteration):
    root_pattern = re.escape(str(root))
    loading_re = re.compile(
        rf"(?:^|[\s:\]])loading distributed checkpoint from {root_pattern} at iteration {iteration}(?:\s|$)"
    )
    loaded_re = re.compile(
        rf"(?:^|[\s:\]])successfully loaded checkpoint from {root_pattern}\s+\[[^\]]*\]\s+at iteration 0(?:\s|$)"
    )
    with Path(log).open(encoding="utf-8", errors="replace") as file:
        saw_loading = saw_loaded = False
        for raw_line in file:
            line = strip_ansi(raw_line)
            saw_loading |= bool(loading_re.search(line))
            saw_loaded |= bool(loaded_re.search(line))
    if not (saw_loading and saw_loaded):
        raise RuntimeError(f"could not confirm warm start from {root} iteration {iteration}; see {log}")


def _parse_parameter_count(line):
    match = PARAM_COUNT_RE.search(line)
    if match:
        return int(match.group(1).replace(",", ""))
    billions = PARAM_BILLIONS_RE.search(line)
    if billions:
        return int(round(float(billions.group(1)) * 1_000_000_000))
    return None


def estimate_patch_supervised_tokens(stage, rows, steps, batch_size, seq_len):
    train_token_slots = steps * batch_size * seq_len
    if stage == "pretrain":
        return train_token_slots, "estimated_token_slots"
    train_rows = rows.get("train", [])
    if not train_rows:
        return 0, "estimated_cyclic_sft"
    lengths = [
        len(byte_tokens(unicodedata.normalize("NFC", row["response"]))) + 1
        for row in train_rows
    ]
    total_examples = steps * batch_size
    full_cycles, remainder = divmod(total_examples, len(lengths))
    total = full_cycles * sum(lengths) + sum(lengths[:remainder])
    return total, "estimated_cyclic_sft"


def run_patch(args, rows, record, stdout=None):
    out_stream = sys.stdout if stdout is None else stdout
    tokenizer = args.output / "tokenizer"
    checkpoint = args.output / "checkpoint"
    write_tokenizer(tokenizer)
    if args.stage == "pretrain":
        write_indexed_data(args, rows)
    else:
        write_sft_data(args.output / "patch-data", rows)
    command = build_command(args, tokenizer, checkpoint)
    attention_backend = getattr(args, "attention_backend", "unfused")
    environment = launch_environment(args.patch_root, attention_backend=attention_backend)
    (args.output / "launch.json").write_text(
        json.dumps({"argv": command, "env": environment}, indent=2) + "\n", encoding="utf-8"
    )
    if args.prepare_only:
        print(shlex.join(command), file=out_stream)
        return {"status": "prepared"}

    logfile = args.output / "megatron.log"
    started = time.monotonic()
    train_steps = []
    initial_valid_loss = None
    valid_loss = None
    parameters = None
    expected_topology = False

    def handle_line(raw_line):
        nonlocal expected_topology, initial_valid_loss, valid_loss, parameters
        print(raw_line, end="", file=out_stream, flush=True)
        line = strip_ansi(raw_line)
        if parameters is None:
            parsed_params = _parse_parameter_count(line)
            if parsed_params is not None:
                parameters = parsed_params
        if f"using world size: {args.nproc_per_node}, data-parallel size: {args.nproc_per_node}," in line:
            fields = {field.strip() for field in line.split(",")}
            expected_topology = {
                "context-parallel size: 1",
                "tensor-model-parallel size: 1",
                "pipeline-model-parallel size: 1",
            }.issubset(fields)
        match = TRAIN_LINE.search(line)
        if match:
            step, skipped, nan = match.groups()
            if int(skipped) or int(nan):
                raise RuntimeError(f"Megatron reported a skipped or non-finite step {step}")
            loss = TRAIN_LOSS.search(line)
            if not loss:
                raise RuntimeError(f"Megatron did not log a loss at step {step}")
            train_steps.append(int(step))
            record(int(step), "train", float(loss[1]))
        match = VALID_LINE.search(line)
        if match:
            iter_num = int(match[1])
            val = float(match[2])
            if iter_num == 0:
                initial_valid_loss = val
                record(0, "valid", val)
            elif iter_num == args.steps:
                valid_loss = val
                record(args.steps, "valid", valid_loss)

    timeout = getattr(args, "timeout", None)
    try:
        returncode = run_managed_process(
            command,
            env={**os.environ, **environment},
            log_path=logfile,
            timeout=timeout,
            on_line=handle_line,
            popen_factory=subprocess.Popen,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"Megatron timed out after {timeout}s; see {logfile}") from error

    if returncode:
        raise RuntimeError(f"Megatron exited with code {returncode}; see {logfile}")

    if not expected_topology:
        raise RuntimeError(f"Megatron did not log the expected DP topology; see {logfile}")
    if train_steps != list(range(1, args.steps + 1)) or valid_loss is None:
        raise RuntimeError(f"missing training steps or final validation loss; see {logfile}")
    try:
        checkpoint_files(checkpoint, args.steps)
    except ValueError as error:
        raise RuntimeError(f"Megatron did not record a final checkpoint: {error}; see {logfile}") from error
    if args.init_from:
        check_warmstart(logfile, args.init_from, args.init_iteration)
        checkpoint_files(args.init_from, args.init_iteration)
    train_token_slots = args.steps * args.batch_size * args.seq_len
    supervised_tokens, supervised_source = estimate_patch_supervised_tokens(
        args.stage, rows, args.steps, args.batch_size, args.seq_len,
    )
    elapsed = round(time.monotonic() - started, 4)
    ckpt_ref = CheckpointRef(
        backend="megatron-patch",
        format="torch_dist",
        path=str(checkpoint),
        step=args.steps,
        manifest={"tracker": TRACKER, "iteration": args.steps},
    ).to_dict()
    return {
        "schema_version": SCHEMA_VERSION,
        "backend": "megatron-patch",
        "stage": args.stage,
        "status": "completed",
        "steps": args.steps,
        "parameters": parameters,
        "train_token_slots": train_token_slots,
        "supervised_tokens": supervised_tokens,
        "supervised_tokens_source": supervised_source,
        "initial_valid_loss": initial_valid_loss,
        "valid_loss": valid_loss,
        "metrics": {
            "initial_valid_loss": initial_valid_loss,
            "valid_loss": valid_loss,
        },
        "tokens": {
            "train_token_slots": train_token_slots,
            "supervised_tokens": supervised_tokens,
        },
        "checkpoint": str(checkpoint),
        "checkpoint_ref": ckpt_ref,
        "elapsed_seconds": elapsed,
    }
