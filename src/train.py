"""Run a small pretraining or supervised fine-tuning experiment."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import math
from pathlib import Path
import re
import sys
import time

import torch
from torch.nn import functional as F

from .contracts import SCHEMA_VERSION, CheckpointRef, file_sha256
from .experiment_data import EOS, IGNORE, VOCAB_SIZE, byte_tokens, load_rows, sft_example, validate_rows
from .models.dense_model import DenseGPT, DenseGPTConfig
from .models.hf_model import (
    HFCausalLM,
    is_hf_checkpoint_dir,
    is_hf_model,
    load_hf_trainer_state,
    save_hf_checkpoint,
)
from .models.moe_model import MoEGPTConfig
from .models.registry import build_model, list_architectures, load_model_from_checkpoint

DEFAULT_LOSS_CHUNK_SIZE = 256


class _ChunkedCrossEntropyFunction(torch.autograd.Function):
    """Exact chunked FP32 cross-entropy forward & analytic backward on `(N, V)` logits."""

    @staticmethod
    def forward(ctx, logits, targets, chunk_size):
        n_tokens = int(logits.size(0))
        device = logits.device
        compute_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
        loss_sum = torch.zeros((), device=device, dtype=compute_dtype)

        with torch.no_grad():
            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                l_chunk = logits[start:end].to(dtype=compute_dtype)
                y_chunk = targets[start:end]
                loss_sum = loss_sum + F.cross_entropy(l_chunk, y_chunk, reduction="sum")

        ctx.save_for_backward(logits, targets)
        ctx.chunk_size = int(chunk_size)
        return loss_sum / float(n_tokens)

    @staticmethod
    def backward(ctx, grad_output):
        logits, targets = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None

        n_tokens = int(logits.size(0))
        device = logits.device
        compute_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
        chunk_size = int(ctx.chunk_size)
        scale = grad_output.to(device=device, dtype=compute_dtype) / float(n_tokens)
        grad_logits = torch.empty_like(logits)

        with torch.no_grad():
            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                l_chunk = logits[start:end].to(dtype=compute_dtype)
                y_chunk = targets[start:end]
                probs = F.softmax(l_chunk, dim=-1)
                row_idx = torch.arange(end - start, device=device)
                probs[row_idx, y_chunk] -= 1.0
                grad_logits[start:end] = (probs * scale).to(dtype=logits.dtype)

        return grad_logits, None, None


def chunked_cross_entropy(masked_logits, target_tokens, *, chunk_size=DEFAULT_LOSS_CHUNK_SIZE):
    """Compute exact chunked mean cross-entropy on 2D `(N, V)` masked logits."""
    if masked_logits.ndim != 2:
        raise ValueError(
            f"masked_logits must be 2D (N, V), got {tuple(masked_logits.shape)}"
        )
    if target_tokens.ndim != 1 or target_tokens.size(0) != masked_logits.size(0):
        raise ValueError(
            f"target_tokens shape {tuple(target_tokens.shape)} must match ({masked_logits.size(0)},)"
        )
    if target_tokens.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"target_tokens must have integer dtype, got {target_tokens.dtype}")
    n_tokens = int(masked_logits.size(0))
    if chunk_size is None:
        effective_chunk = max(1, n_tokens)
    elif isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive integer or None, got {chunk_size!r}")
    else:
        effective_chunk = int(chunk_size)
    if n_tokens == 0:
        return masked_logits.sum() * 0.0
    targets = target_tokens.to(device=masked_logits.device, dtype=torch.long)
    if bool((targets < 0).any()) or bool((targets >= masked_logits.size(-1)).any()):
        raise ValueError("masked labels contain out-of-range or ignored token ids")
    return _ChunkedCrossEntropyFunction.apply(masked_logits, targets, effective_chunk)

_CUDA_INDEX_RE = re.compile(r"^cuda:([0-9]+)$")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def default_torch_config(
    seq_len,
    *,
    num_layers=2,
    hidden_size=128,
    intermediate_size=256,
    num_heads=4,
):
    return DenseGPTConfig(
        vocab_size=VOCAB_SIZE,
        max_seq_len=seq_len,
        num_layers=num_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_heads=num_heads,
    )


def torch_config_from_args(args):
    arch = getattr(args, "arch", "dense")
    if arch == "moe":
        return MoEGPTConfig(
            vocab_size=VOCAB_SIZE,
            max_seq_len=args.seq_len,
            num_layers=getattr(args, "num_layers", 2),
            hidden_size=getattr(args, "hidden_size", 128),
            intermediate_size=getattr(args, "intermediate_size", 256),
            num_heads=getattr(args, "num_heads", 4),
            num_experts=getattr(args, "num_experts", 4),
            top_k_experts=getattr(args, "top_k_experts", 2),
            aux_loss_coef=getattr(args, "aux_loss_coef", 0.01),
        )
    return default_torch_config(
        args.seq_len,
        num_layers=getattr(args, "num_layers", 2),
        hidden_size=getattr(args, "hidden_size", 128),
        intermediate_size=getattr(args, "intermediate_size", 256),
        num_heads=getattr(args, "num_heads", 4),
    )


def load_torch_checkpoint_state(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("stage") not in ("pretrain", "sft"):
        raise ValueError("expected a Torch pretrain or SFT checkpoint")
    return state


def load_torch_checkpoint(path, *, device=None, hf_dtype="auto", hf_amp="none", hf_use_kernels=False):
    if is_hf_checkpoint_dir(path):
        return HFCausalLM.from_pretrained(
            path,
            dtype=hf_dtype,
            device=device,
            amp=hf_amp,
            use_kernels=hf_use_kernels,
        )
    state = load_torch_checkpoint_state(path)
    model = load_model_from_checkpoint(state)
    return model.to(device) if device is not None else model


def _looks_like_local_path(spec):
    text = str(spec).strip()
    if not text:
        return True
    if text in (".", "..", "~") or text.startswith(("/", "./", "../", "~/", "~\\")) or "\\" in text:
        return True
    return Path(text).expanduser().exists()


def _preflight_torch_checkpoint(args):
    arch = getattr(args, "arch", "dense")
    if arch == "hf":
        if args.resume_from:
            if not is_hf_checkpoint_dir(args.resume_from):
                raise ValueError(f"missing or incomplete HF resume checkpoint: {args.resume_from}")
            state = load_hf_trainer_state(args.resume_from)
            if state.get("stage") != args.stage:
                raise ValueError(
                    f"--resume-from checkpoint stage {state.get('stage')!r} does not match --stage {args.stage!r}"
                )
        elif args.init_from:
            if not is_hf_checkpoint_dir(args.init_from):
                raise ValueError(f"missing or incomplete HF checkpoint: {args.init_from}")
        else:
            hf_model = getattr(args, "hf_model", None)
            if not hf_model:
                raise ValueError("--arch hf requires --hf-model, --init-from, or --resume-from")
            if _looks_like_local_path(hf_model) and not is_hf_checkpoint_dir(hf_model):
                raise ValueError(f"missing or incomplete local HF model directory: {hf_model}")
        return

    expected_config = torch_config_from_args(args)
    if args.init_from:
        if not args.init_from.is_file():
            raise ValueError(f"missing Torch checkpoint: {args.init_from}")
        state = load_torch_checkpoint_state(args.init_from)
        ckpt_arch = state.get("arch", "dense")
        if ckpt_arch != arch:
            raise ValueError(
                f"--init-from checkpoint arch {ckpt_arch!r} does not match --arch {arch!r}"
            )
        model = load_model_from_checkpoint(state)
        if model.config != expected_config:
            raise ValueError("--init-from needs a Torch checkpoint with matching model config and seq_len")
    if args.resume_from:
        if not args.resume_from.is_file():
            raise ValueError(f"missing Torch resume checkpoint: {args.resume_from}")
        state = load_torch_checkpoint_state(args.resume_from)
        if state["stage"] != args.stage:
            raise ValueError(
                f"--resume-from checkpoint stage {state['stage']!r} does not match --stage {args.stage!r}"
            )
        ckpt_arch = state.get("arch", "dense")
        if ckpt_arch != arch:
            raise ValueError(
                f"--resume-from checkpoint arch {ckpt_arch!r} does not match --arch {arch!r}"
            )
        model = load_model_from_checkpoint(state)
        if model.config != expected_config:
            raise ValueError("resume checkpoint model config does not match requested config and seq_len")


def validate_device_spec(choice):
    text = str(choice).strip()
    if text in ("auto", "cpu", "cuda", "mps") or _CUDA_INDEX_RE.fullmatch(text):
        return text
    raise argparse.ArgumentTypeError(
        f"unsupported device {choice!r}; expected auto, cpu, cuda, cuda:N, or mps"
    )


def resolve_device(choice):
    text = str(choice).strip()
    if text == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if text == "cpu":
        return torch.device("cpu")
    if text == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("requested --device cuda, but CUDA is not available")
        return torch.device("cuda")
    cuda_match = _CUDA_INDEX_RE.fullmatch(text)
    if cuda_match:
        index = int(cuda_match.group(1))
        if not torch.cuda.is_available():
            raise ValueError(f"requested device {text!r}, but CUDA is not available")
        count = torch.cuda.device_count()
        if index >= count:
            raise ValueError(
                f"requested device {text!r}, but only {count} CUDA device(s) are visible"
            )
        return torch.device(f"cuda:{index}")
    if text == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise ValueError("requested --device mps, but MPS is not available")
        return torch.device("mps")
    raise ValueError(f"unsupported device: {choice}")


def _move_optimizer_state(optimizer, device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def _state_to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _state_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_state_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_state_to_cpu(v) for v in obj)
    return obj


def _build_adamw(params, *, lr, weight_decay, device):
    param_list = list(params)
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(param_list, lr=lr, weight_decay=weight_decay, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(param_list, lr=lr, weight_decay=weight_decay)


def _autocast_context(device, amp):
    if amp == "none":
        return nullcontext()
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    if device.type == "cpu" and amp == "fp16":
        raise ValueError("CPU AMP only supports bf16; use --amp bf16 or --amp none")
    if device.type == "mps" and amp == "bf16":
        raise ValueError("MPS AMP does not support bf16; use --amp fp16 or --amp none")
    return torch.amp.autocast(device_type=device.type, dtype=dtype)


def build_lr_lambda(schedule, warmup_steps, total_steps):
    def lr_lambda(step_index):
        if warmup_steps > 0 and step_index < warmup_steps:
            return float(step_index + 1) / float(warmup_steps)
        if schedule == "constant":
            return 1.0
        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, (step_index - warmup_steps) / decay_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def compute_batch_loss(logits, labels, reduction="token"):
    valid_mask = labels.ne(IGNORE)
    if reduction == "token":
        count = int(valid_mask.sum().item())
        if count == 0:
            return logits.sum() * 0.0, 0.0, 0
        # Index valid positions and use chunked FP32 CE to keep large-vocab (e.g. 248K) SFT VRAM small.
        mean_loss = chunked_cross_entropy(logits[valid_mask], labels[valid_mask])
        return mean_loss, float(mean_loss.detach().item()) * count, count
    if reduction == "sample":
        per_token = F.cross_entropy(logits.float().transpose(1, 2), labels, reduction="none")
        per_sample = per_token.sum(dim=1) / valid_mask.sum(dim=1).clamp_min(1)
        return per_sample.mean(), per_sample.sum().item(), int(labels.size(0))
    raise ValueError(f"unsupported loss reduction: {reduction}")


def _forward_and_compute_loss(model, inputs, labels, attention_mask=None, reduction="token"):
    if is_hf_model(model) and reduction == "token" and callable(getattr(model, "forward_masked_logits", None)):
        valid_mask = labels.ne(IGNORE)
        count = int(valid_mask.sum().item())
        masked_logits = model.forward_masked_logits(inputs, valid_mask, attention_mask=attention_mask)
        if count == 0:
            return masked_logits.sum() * 0.0, 0.0, 0
        mean_loss = chunked_cross_entropy(masked_logits, labels[valid_mask])
        return mean_loss, float(mean_loss.detach().item()) * count, count
    logits = _forward_logits(model, inputs, attention_mask)
    return compute_batch_loss(logits, labels, reduction)


def validate_hf_rows(stage, rows, seq_len, batch_size, split, adapter):
    if seq_len > adapter.config.max_seq_len:
        raise ValueError(
            f"seq_len ({seq_len}) exceeds HF model max_seq_len ({adapter.config.max_seq_len})"
        )
    if stage == "pretrain":
        total_tokens = sum(len(adapter.encode_text(row)) + 1 for row in rows)
        if total_tokens <= seq_len:
            raise ValueError(f"{split} needs at least {seq_len + 1} HF tokens including EOS")
        return

    if len(rows) < batch_size:
        raise ValueError(f"{split} needs at least {batch_size} SFT rows")
    for number, row in enumerate(rows, 1):
        try:
            adapter.encode_sft_example(row, seq_len)
        except ValueError as error:
            raise ValueError(f"{split} row {number}: {error}") from error


def hf_sampler(stage, rows, seq_len, batch_size, seed, adapter):
    generator = torch.Generator().manual_seed(seed)
    if stage == "sft":
        encoded = [adapter.encode_sft_example(row, seq_len) for row in rows]
        inputs, labels, masks = zip(*encoded)
        inputs_t = torch.tensor(inputs, dtype=torch.long)
        labels_t = torch.tensor(labels, dtype=torch.long)
        masks_t = torch.tensor(masks, dtype=torch.long)

        def sample():
            indices = torch.randint(len(inputs_t), (batch_size,), generator=generator)
            return inputs_t[indices], labels_t[indices], masks_t[indices]
    else:
        stream = torch.tensor(
            [tok for row in rows for tok in adapter.encode_text(row) + [adapter.eos_token_id]],
            dtype=torch.long,
        )
        offsets = torch.arange(seq_len + 1)

        def sample():
            starts = torch.randint(len(stream) - seq_len, (batch_size, 1), generator=generator)
            batch = stream[starts + offsets]
            inputs_b = batch[:, :-1]
            labels_b = batch[:, 1:]
            return inputs_b, labels_b, torch.ones_like(inputs_b)

    sample.generator = generator
    return sample


def hf_eval_batches(stage, rows, seq_len, batch_size, eval_batches, adapter):
    """Build deterministic without-replacement validation batches for HF CausalLM."""
    if stage == "sft":
        encoded = [adapter.encode_sft_example(row, seq_len) for row in rows]
        batches = []
        for start in range(0, len(encoded), batch_size):
            chunk = encoded[start : start + batch_size]
            inputs, labels, masks = zip(*chunk)
            batches.append((
                torch.tensor(inputs, dtype=torch.long),
                torch.tensor(labels, dtype=torch.long),
                torch.tensor(masks, dtype=torch.long),
            ))
        return batches[:eval_batches] if eval_batches > 0 else batches

    stream = torch.tensor(
        [tok for row in rows for tok in adapter.encode_text(row) + [adapter.eos_token_id]],
        dtype=torch.long,
    )
    offsets = torch.arange(seq_len + 1)
    max_start = len(stream) - seq_len - 1
    starts = list(range(0, max_start + 1, seq_len))
    if eval_batches > 0:
        starts = starts[: eval_batches * batch_size]
    batches = []
    for idx in range(0, len(starts), batch_size):
        chunk_starts = torch.tensor(starts[idx : idx + batch_size], dtype=torch.long).unsqueeze(1)
        batch = stream[chunk_starts + offsets]
        inputs_b = batch[:, :-1]
        batches.append((inputs_b, batch[:, 1:], torch.ones_like(inputs_b)))
    return batches


def _load_hf_model_for_train(args, device):
    source = args.resume_from or args.init_from or args.hf_model
    return HFCausalLM.from_pretrained(
        source,
        dtype=getattr(args, "hf_dtype", "auto"),
        device=device,
        amp=args.amp,
        frozen=False,
        use_kernels=getattr(args, "hf_use_kernels", False),
    )


def torch_sampler(stage, rows, seq_len, batch_size, seed):
    generator = torch.Generator().manual_seed(seed)
    if stage == "sft":
        inputs, labels = zip(*(sft_example(row, seq_len) for row in rows))
        inputs, labels = torch.tensor(inputs), torch.tensor(labels)

        def sample():
            indices = torch.randint(len(inputs), (batch_size,), generator=generator)
            return inputs[indices], labels[indices]
    else:
        stream = torch.tensor([token for row in rows for token in byte_tokens(row) + [EOS]])
        offsets = torch.arange(seq_len + 1)

        def sample():
            starts = torch.randint(len(stream) - seq_len, (batch_size, 1), generator=generator)
            batch = stream[starts + offsets]
            return batch[:, :-1], batch[:, 1:]
    sample.generator = generator
    return sample


def torch_eval_batches(stage, rows, seq_len, batch_size, eval_batches):
    """Build deterministic without-replacement validation batches."""
    if stage == "sft":
        encoded = [sft_example(row, seq_len) for row in rows]
        batches = []
        for start in range(0, len(encoded), batch_size):
            chunk = encoded[start : start + batch_size]
            inputs, labels = zip(*chunk)
            batches.append((torch.tensor(inputs), torch.tensor(labels)))
        return batches[:eval_batches] if eval_batches > 0 else batches

    stream = torch.tensor([token for row in rows for token in byte_tokens(row) + [EOS]])
    offsets = torch.arange(seq_len + 1)
    max_start = len(stream) - seq_len - 1
    starts = list(range(0, max_start + 1, seq_len))
    if eval_batches > 0:
        starts = starts[: eval_batches * batch_size]
    batches = []
    for idx in range(0, len(starts), batch_size):
        chunk_starts = torch.tensor(starts[idx : idx + batch_size], dtype=torch.long).unsqueeze(1)
        batch = stream[chunk_starts + offsets]
        batches.append((batch[:, :-1], batch[:, 1:]))
    return batches


def _forward_logits(model, inputs, attention_mask=None):
    if is_hf_model(model):
        return model(inputs, attention_mask=attention_mask, use_cache=False)
    return model(inputs)


def run_torch(args, rows, record, *, preloaded_model=None):
    started = time.monotonic()
    device = resolve_device(args.device)
    _autocast_context(device, args.amp)
    torch.set_num_threads(args.num_threads)
    torch.manual_seed(args.seed)
    arch = getattr(args, "arch", "dense")

    resume_state = None
    start_step = 0
    if arch == "hf":
        if args.resume_from:
            resume_state = load_hf_trainer_state(args.resume_from)
            if resume_state.get("stage") != args.stage:
                raise ValueError(
                    f"--resume-from checkpoint stage {resume_state.get('stage')!r} does not match --stage {args.stage!r}"
                )
            start_step = int(resume_state.get("step", 0))
        model = (
            preloaded_model
            if preloaded_model is not None
            else _load_hf_model_for_train(args, device)
        )
        config = model.config
    else:
        config = torch_config_from_args(args)
        if args.resume_from:
            resume_state = load_torch_checkpoint_state(args.resume_from)
            if resume_state["stage"] != args.stage:
                raise ValueError(
                    f"--resume-from checkpoint stage {resume_state['stage']!r} does not match --stage {args.stage!r}"
                )
            ckpt_arch = resume_state.get("arch", "dense")
            if ckpt_arch != arch:
                raise ValueError(
                    f"--resume-from checkpoint arch {ckpt_arch!r} does not match --arch {arch!r}"
                )
            model = load_model_from_checkpoint(resume_state)
            if model.config != config:
                raise ValueError("resume checkpoint model config does not match requested config and seq_len")
            start_step = int(resume_state.get("step", 0))
        elif args.init_from:
            init_state = load_torch_checkpoint_state(args.init_from)
            ckpt_arch = init_state.get("arch", "dense")
            if ckpt_arch != arch:
                raise ValueError(
                    f"--init-from checkpoint arch {ckpt_arch!r} does not match --arch {arch!r}"
                )
            model = load_model_from_checkpoint(init_state)
            if model.config != config:
                raise ValueError("--init-from needs a Torch checkpoint with matching model config and seq_len")
        else:
            model = build_model(arch, config)

    model = model.to(device)
    gradient_checkpointing = bool(getattr(args, "gradient_checkpointing", False))
    if gradient_checkpointing:
        if not is_hf_model(model):
            raise ValueError("--gradient-checkpointing is only supported for --arch hf")
        model.enable_gradient_checkpointing(use_reentrant=False)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    # Keep the training RNG tied to the run seed for fresh / warmstart runs.
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    optimizer = _build_adamw(model.parameters(), lr=args.lr, weight_decay=0.01, device=device)
    end_step = start_step + args.steps
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=build_lr_lambda(args.lr_schedule, args.warmup_steps, end_step),
    )
    if arch == "hf":
        train = hf_sampler(args.stage, rows["train"], args.seq_len, args.batch_size, args.seed, model)
        validation = hf_eval_batches(
            args.stage, rows["valid"], args.seq_len, args.batch_size, args.eval_batches, model,
        )
    else:
        train = torch_sampler(args.stage, rows["train"], args.seq_len, args.batch_size, args.seed)
        validation = torch_eval_batches(
            args.stage, rows["valid"], args.seq_len, args.batch_size, args.eval_batches,
        )

    if resume_state is not None:
        if "optimizer" in resume_state:
            optimizer.load_state_dict(resume_state["optimizer"])
            _move_optimizer_state(optimizer, device)
        if "scheduler" in resume_state:
            scheduler.load_state_dict(resume_state["scheduler"])
        if "train_generator_state" in resume_state:
            train.generator.set_state(resume_state["train_generator_state"])
        if "rng_state" in resume_state:
            torch.set_rng_state(resume_state["rng_state"])
        if device.type == "cuda" and "cuda_rng_state" in resume_state:
            torch.cuda.set_rng_state(resume_state["cuda_rng_state"], device)

    use_scaler = args.amp == "fp16" and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_scaler else None

    @torch.no_grad()
    def evaluate(step):
        model.eval()
        total_loss = 0.0
        total_denom = 0
        for batch in validation:
            inputs, labels = batch[0].to(device), batch[1].to(device)
            attn_mask = batch[2].to(device) if len(batch) > 2 else None
            with _autocast_context(device, args.amp):
                _, batch_sum, batch_denom = _forward_and_compute_loss(
                    model, inputs, labels, attn_mask, args.loss_reduction,
                )
            total_loss += batch_sum
            total_denom += batch_denom
        value = total_loss / max(1, total_denom)
        record(step, "valid", value)
        model.train()
        return value

    initial = evaluate(start_step)
    supervised_tokens = 0
    last_aux_loss_val = None
    aux_coef = getattr(config, "aux_loss_coef", 0.0)
    for step in range(start_step + 1, end_step + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss_sum = 0.0
        step_aux_sum = 0.0
        saw_aux = False
        for _ in range(args.grad_accum_steps):
            batch = train()
            inputs, labels = batch[0].to(device), batch[1].to(device)
            attn_mask = batch[2].to(device) if len(batch) > 2 else None
            supervised_tokens += labels.ne(IGNORE).sum().item()
            with _autocast_context(device, args.amp):
                micro_loss, _, _ = _forward_and_compute_loss(
                    model, inputs, labels, attn_mask, args.loss_reduction
                )
                total_micro_loss = micro_loss
                aux_loss = getattr(model, "last_aux_loss", None)
                if aux_loss is not None:
                    if not torch.isfinite(aux_loss):
                        raise RuntimeError(f"non-finite auxiliary loss at step {step}")
                    step_aux_sum += aux_loss.item()
                    saw_aux = True
                    if aux_coef > 0.0:
                        total_micro_loss = total_micro_loss + aux_coef * aux_loss
            if not torch.isfinite(total_micro_loss):
                raise RuntimeError(f"non-finite training loss at step {step}")
            step_loss_sum += total_micro_loss.item()
            scaled_loss = total_micro_loss / args.grad_accum_steps
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
        if scaler is not None:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()
        if saw_aux:
            last_aux_loss_val = step_aux_sum / args.grad_accum_steps
        record(step, "train", step_loss_sum / args.grad_accum_steps)

    rng_state = torch.get_rng_state()
    train_gen_state = train.generator.get_state()
    cuda_rng_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None

    final = evaluate(end_step)
    peak_memory_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
        if device.type == "cuda"
        else None
    )
    if arch == "hf":
        checkpoint = args.output / "checkpoint"
        trainer_state = {
            "arch": "hf",
            "stage": args.stage,
            "step": end_step,
            "optimizer": _state_to_cpu(optimizer.state_dict()),
            "scheduler": scheduler.state_dict(),
            "rng_state": rng_state,
            "train_generator_state": train_gen_state,
        }
        if cuda_rng_state is not None:
            trainer_state["cuda_rng_state"] = cuda_rng_state
        ckpt_ref_obj, _ = save_hf_checkpoint(
            model,
            checkpoint,
            stage=args.stage,
            step=end_step,
            trainer_state=trainer_state,
        )
        ckpt_ref = ckpt_ref_obj.to_dict()
    else:
        checkpoint = args.output / "checkpoint.pt"
        payload = {
            "arch": arch,
            "stage": args.stage,
            "step": end_step,
            "model_config": asdict(config),
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer": _state_to_cpu(optimizer.state_dict()),
            "scheduler": scheduler.state_dict(),
            "rng_state": rng_state,
            "train_generator_state": train_gen_state,
        }
        if cuda_rng_state is not None:
            payload["cuda_rng_state"] = cuda_rng_state
        torch.save(payload, checkpoint)
        ckpt_ref = CheckpointRef(
            backend="torch",
            format="pt",
            path=str(checkpoint),
            step=end_step,
            sha256=file_sha256(checkpoint),
            metadata={"arch": arch, "stage": args.stage, "parameters": model.num_parameters()},
        ).to_dict()

    elapsed = round(time.monotonic() - started, 4)
    train_token_slots = args.steps * args.batch_size * args.grad_accum_steps * args.seq_len
    metrics_dict = {
        "initial_valid_loss": initial,
        "valid_loss": final,
    }
    if last_aux_loss_val is not None:
        metrics_dict["aux_loss"] = last_aux_loss_val
    result = {
        "schema_version": SCHEMA_VERSION,
        "backend": "torch",
        "arch": arch,
        "stage": args.stage,
        "status": "completed",
        "steps": args.steps,
        "total_steps": end_step,
        "resumed_from_step": start_step,
        "device": str(device),
        "loss_reduction": args.loss_reduction,
        "amp": args.amp,
        "grad_accum_steps": args.grad_accum_steps,
        "lr_schedule": args.lr_schedule,
        "warmup_steps": args.warmup_steps,
        "parameters": model.num_parameters(),
        "train_token_slots": train_token_slots,
        "supervised_tokens": supervised_tokens,
        "initial_valid_loss": initial,
        "valid_loss": final,
        "metrics": metrics_dict,
        "tokens": {
            "train_token_slots": train_token_slots,
            "supervised_tokens": supervised_tokens,
        },
        "checkpoint": str(checkpoint),
        "checkpoint_ref": ckpt_ref,
        "elapsed_seconds": elapsed,
    }
    if arch == "hf":
        result["hf_model"] = model.config.model_name_or_path
        result["hf_dtype"] = getattr(args, "hf_dtype", "auto")
        result["gradient_checkpointing"] = gradient_checkpointing
    if peak_memory_mb is not None:
        result["peak_memory_mb"] = peak_memory_mb
    if last_aux_loss_val is not None:
        result["aux_loss"] = last_aux_loss_val
    return result


def _eval_batches_arg(value):
    if str(value).lower() == "all":
        return 0
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected a non-negative integer or 'all'") from error
    if parsed < 0:
        raise argparse.ArgumentTypeError("expected a non-negative integer or 'all'")
    return parsed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pretrain", "sft"), default="pretrain")
    parser.add_argument("--backend", choices=("torch", "megatron-patch"), default="torch")
    parser.add_argument("--arch", choices=list_architectures(), default="dense")
    parser.add_argument(
        "--hf-model",
        type=str,
        default=None,
        help="local HuggingFace CausalLM directory or repo ID (used with --arch hf)",
    )
    parser.add_argument(
        "--hf-dtype",
        choices=("auto", "float32", "bfloat16", "float16"),
        default="auto",
        help="weight loading dtype for --arch hf",
    )
    parser.add_argument(
        "--hf-use-kernels",
        action="store_true",
        default=False,
        help="enable HF Hub kernels for --arch hf (disabled by default for Qwen3.5 stability)",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        default=False,
        help="enable activation/gradient checkpointing for --arch hf to reduce GPU VRAM",
    )
    parser.add_argument("--num-experts", type=int, default=4)
    parser.add_argument("--top-k-experts", type=int, default=2)
    parser.add_argument("--aux-loss-coef", type=float, default=0.01)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4, help="global batch size")
    parser.add_argument(
        "--eval-batches", type=_eval_batches_arg, default=2,
        help="deterministic validation batches (0 or 'all' covers full validation split for Torch)",
    )
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--loss-reduction", choices=("token", "sample"), default="token")
    parser.add_argument(
        "--device",
        type=validate_device_spec,
        default="cpu",
        help="target device: auto, cpu, cuda, cuda:N, or mps",
    )
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--amp", choices=("none", "bf16", "fp16"), default="none")
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--intermediate-size", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-data", type=Path)
    parser.add_argument("--valid-data", type=Path)
    parser.add_argument("--init-from", type=Path, help="pretrain or SFT checkpoint from the same backend")
    parser.add_argument("--resume-from", type=Path, help="Torch checkpoint to resume model/optimizer/RNG state")
    parser.add_argument("--patch-root", type=Path, help="Pai-Megatron-Patch checkout")
    parser.add_argument("--nproc-per-node", type=int, help="single-node Patch data-parallel processes")
    parser.add_argument("--init-iteration", type=int, help="expected Patch checkpoint tracker iteration")
    parser.add_argument("--prepare-only", action="store_true", help="prepare Patch inputs without a GPU")
    parser.add_argument("--attention-backend", choices=("unfused", "fused", "flash"), default="unfused")
    parser.add_argument("--enable-fusion", action="store_true", help="enable Megatron rope/softmax/grad-accum fusions")
    parser.add_argument("--timeout", type=int, default=None, help="optional subprocess timeout in seconds for Patch backend")
    args = parser.parse_args(argv)

    for key in (
        "steps", "seq_len", "batch_size", "seed", "num_threads", "grad_accum_steps",
        "num_layers", "hidden_size", "intermediate_size", "num_heads",
        "num_experts", "top_k_experts",
    ):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.top_k_experts > args.num_experts:
        parser.error("--top-k-experts cannot exceed --num-experts")
    if not math.isfinite(args.aux_loss_coef) or args.aux_loss_coef < 0:
        parser.error("--aux-loss-coef must be finite and non-negative")
    if args.warmup_steps < 0:
        parser.error("--warmup-steps must be non-negative")
    if args.timeout is not None and args.timeout < 1:
        parser.error("--timeout must be positive")
    if args.hidden_size % args.num_heads != 0:
        parser.error("--hidden-size must be divisible by --num-heads")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    if bool(args.train_data) != bool(args.valid_data):
        parser.error("provide --train-data and --valid-data together")
    if args.init_from and args.resume_from:
        parser.error("--init-from and --resume-from are mutually exclusive")
    if args.backend == "megatron-patch" and not args.patch_root:
        parser.error("--backend megatron-patch requires --patch-root")
    if args.backend == "torch" and (
        args.patch_root
        or args.prepare_only
        or args.nproc_per_node is not None
        or args.init_iteration is not None
        or args.attention_backend != "unfused"
        or args.enable_fusion
    ):
        parser.error("Patch-specific options require --backend megatron-patch")
    if args.backend == "megatron-patch":
        if args.arch != "dense":
            parser.error(f"--arch {args.arch} is only supported for --backend torch")
        if args.resume_from:
            parser.error("--resume-from is only supported for --backend torch")
        if args.eval_batches < 1:
            parser.error("--eval-batches must be positive for --backend megatron-patch")
        if args.nproc_per_node is None:
            args.nproc_per_node = 1
        if args.nproc_per_node < 1 or args.batch_size % args.nproc_per_node:
            parser.error("--nproc-per-node must be positive and divide --batch-size")
        if args.init_iteration is not None and (args.init_iteration < 1 or not args.init_from):
            parser.error("--init-iteration must be positive and requires --init-from")
    if args.arch == "hf":
        if not (args.hf_model or args.init_from or args.resume_from):
            parser.error("--arch hf requires --hf-model, --init-from, or --resume-from")
        if args.hf_model and Path(args.hf_model).expanduser().exists():
            args.hf_model = str(Path(args.hf_model).expanduser().resolve())
    elif args.hf_model or args.hf_dtype != "auto" or args.hf_use_kernels or args.gradient_checkpointing:
        parser.error("--hf-model, --hf-dtype, --hf-use-kernels, and --gradient-checkpointing require --arch hf")

    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    if args.train_data and args.train_data == args.valid_data:
        parser.error("train and validation must use different input files")
    return args


def main(argv=None, stdout=None, stderr=None):
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr
    args = parse_args(argv)
    try:
        preloaded_model = None
        if args.backend == "megatron-patch":
            from .megatron_patch_backend import check_environment, run_patch
            check_environment(args)
        else:
            device = resolve_device(args.device)
            _autocast_context(device, args.amp)
            _preflight_torch_checkpoint(args)
        if args.output.exists():
            raise FileExistsError(f"File exists: {args.output}")
        rows = {
            split: load_rows(args.stage, split, path)
            for split, path in (("train", args.train_data), ("valid", args.valid_data))
        }
        if args.backend == "torch" and args.arch == "hf":
            preloaded_model = _load_hf_model_for_train(args, device)
            for split, data in rows.items():
                validate_hf_rows(args.stage, data, args.seq_len, args.batch_size, split, preloaded_model)
        else:
            for split, data in rows.items():
                validate_rows(args.stage, data, args.seq_len, args.batch_size, split)

        args.output.mkdir(parents=True, exist_ok=False)
        config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
        write_json(args.output / "config.json", config)
        for split, data in rows.items():
            suffix = ".txt" if args.stage == "pretrain" else ".jsonl"
            lines = data if args.stage == "pretrain" else [json.dumps(row, ensure_ascii=False) for row in data]
            (args.output / (split + suffix)).write_text("\n".join(lines) + "\n", encoding="utf-8")

        with (args.output / "metrics.jsonl").open("w", encoding="utf-8") as metrics:
            def record(step, split, loss):
                if not math.isfinite(loss):
                    raise RuntimeError(f"non-finite {split} loss at step {step}")
                row = dict(step=step, split=split, loss=loss)
                metrics.write(json.dumps(row) + "\n")
                metrics.flush()
                if args.backend == "torch":
                    print(f"{split:5s} step {step:3d} loss {loss:.6f}", file=out_stream, flush=True)

            if args.backend == "torch":
                summary = run_torch(args, rows, record, preloaded_model=preloaded_model)
            else:
                summary = run_patch(args, rows, record, stdout=out_stream)
        write_json(args.output / "summary.json", summary)
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
        print(f"Training error: {error}", file=err_stream)
        return 1
    print(f"Run output: {args.output}", file=out_stream)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
