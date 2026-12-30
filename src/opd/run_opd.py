"""CLI and CPU/GPU runner for On-Policy Distillation (OPD).

Supports:
- Byte-token `DenseGPT` / `MoEGPT` checkpoints (`.pt`) and HuggingFace CausalLM
  directories (`Qwen3.5-0.8B-Base`, SFT/OPD exports, or any local HF CausalLM).
- First-class Teacher/Student device placement via `--device`, `--student-device`,
  and `--teacher-device`:
  - Explicit split placement (`--student-device cuda:0 --teacher-device cuda:1`
    or `--student-device cuda:0 --teacher-device cpu`).
  - Automatic placement (`--device auto` or `--device cuda`): automatically splits
    Student onto `cuda:0` and frozen Teacher onto `cuda:1` when `>= 2` GPUs are
    visible, or colocates both on `cuda:0` on single-GPU machines.
- Memory-efficient cross-device routing: rollouts run with KV Cache on the
  generating model's device, teacher logits are sliced to masked response+EOS
  positions before routing to `student_device`, and full teacher/student logits
  never coexist simultaneously on GPU.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import hashlib
import inspect
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Optional, Protocol, Sequence, Tuple
import unicodedata

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.contracts import (
    SCHEMA_VERSION,
    CheckpointRef,
    RunSummary,
    file_sha256,
    manifest_sha256,
    validate_run_summary,
)
from src.experiment_data import (
    EOS,
    IGNORE,
    PAD,
    SPECIAL_TOKENS,
    VOCAB_SIZE,
    builtin_rows,
    load_rows,
    sft_example,
    sft_prompt_tokens,
    validate_rows,
)
from src.models.dense_model import DenseGPTConfig
from src.models.hf_model import (
    HFCausalLM,
    hf_checkpoint_manifest,
    is_hf_checkpoint_dir,
    is_hf_model,
    save_hf_checkpoint,
)
from src.models.moe_model import MoEGPT, MoEGPTConfig
from src.models.registry import (
    build_model,
    infer_arch_from_model,
    list_architectures,
    load_model_from_checkpoint,
    serialize_model_checkpoint,
)
from src.train import (
    _autocast_context,
    _build_adamw,
    build_lr_lambda,
    resolve_device,
    validate_device_spec,
    validate_hf_rows,
)

from .align import verify_tokenizer_alignment
from .config import (
    VALID_AMP_MODES,
    VALID_LR_SCHEDULES,
    VALID_OBJECTIVES,
    VALID_TRAJECTORY_MODES,
    DistillationLossConfig,
    ModelEndpointConfig,
    OPDConfig,
    TrajectorySourceConfig,
)
from .losses import DEFAULT_LOSS_CHUNK_SIZE, chunked_cross_entropy, masked_distillation_loss


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _normalize_device(device: torch.device) -> torch.device:
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda:0")
    return device


def _resolve_single_device(
    spec: str,
    *,
    cuda_available: bool,
    cuda_device_count: int,
    mps_available: bool,
) -> torch.device:
    text = str(spec).strip()
    if text == "cpu":
        return torch.device("cpu")
    if text == "mps":
        if not mps_available:
            raise ValueError("requested device 'mps', but MPS is not available")
        return torch.device("mps")
    if text == "cuda":
        if not cuda_available or cuda_device_count < 1:
            raise ValueError("requested device 'cuda', but CUDA is not available")
        return torch.device("cuda:0")
    if text.startswith("cuda:"):
        idx = int(text.split(":", 1)[1])
        if not cuda_available:
            raise ValueError(f"requested device {text!r}, but CUDA is not available")
        if idx < 0 or idx >= cuda_device_count:
            raise ValueError(
                f"requested device {text!r}, but only {cuda_device_count} CUDA device(s) are visible"
            )
        return torch.device(f"cuda:{idx}")
    if text == "auto":
        if cuda_available and cuda_device_count >= 1:
            return torch.device("cuda:0")
        if mps_available:
            return torch.device("mps")
        return torch.device("cpu")
    return _normalize_device(resolve_device(text))


def resolve_opd_devices(
    device: str = "cpu",
    student_device: Optional[str] = None,
    teacher_device: Optional[str] = None,
    *,
    cuda_available: Optional[bool] = None,
    cuda_device_count: Optional[int] = None,
    mps_available: Optional[bool] = None,
) -> Tuple[torch.device, torch.device, str]:
    """Resolve `(student_device, teacher_device, placement_mode)` for OPD.

    - Explicit `--student-device` / `--teacher-device` are strictly honored.
    - When `--device` is `"auto"` or `"cuda"` without explicit per-role overrides:
      - `>= 2` visible CUDA GPUs -> Student on `cuda:0`, Teacher on `cuda:1` (`split_devices`).
      - `1` visible CUDA GPU -> both colocated on `cuda:0` (`colocated_single_device`).
    """
    has_cuda = torch.cuda.is_available() if cuda_available is None else bool(cuda_available)
    gpu_count = (
        (torch.cuda.device_count() if has_cuda else 0)
        if cuda_device_count is None
        else int(cuda_device_count)
    )
    has_mps = (
        (hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        if mps_available is None
        else bool(mps_available)
    )

    base = str(device).strip()
    if base == "auto":
        if has_cuda and gpu_count >= 2:
            base_student, base_teacher = torch.device("cuda:0"), torch.device("cuda:1")
        elif has_cuda and gpu_count == 1:
            base_student, base_teacher = torch.device("cuda:0"), torch.device("cuda:0")
        elif has_mps:
            base_student = base_teacher = torch.device("mps")
        else:
            base_student = base_teacher = torch.device("cpu")
    elif base == "cuda":
        if not has_cuda or gpu_count < 1:
            raise ValueError("requested --device cuda, but CUDA is not available")
        if gpu_count >= 2:
            base_student, base_teacher = torch.device("cuda:0"), torch.device("cuda:1")
        else:
            base_student, base_teacher = torch.device("cuda:0"), torch.device("cuda:0")
    else:
        resolved_base = _resolve_single_device(
            base,
            cuda_available=has_cuda,
            cuda_device_count=gpu_count,
            mps_available=has_mps,
        )
        base_student = base_teacher = resolved_base

    s_dev = (
        _resolve_single_device(
            student_device,
            cuda_available=has_cuda,
            cuda_device_count=gpu_count,
            mps_available=has_mps,
        )
        if student_device is not None
        else base_student
    )
    t_dev = (
        _resolve_single_device(
            teacher_device,
            cuda_available=has_cuda,
            cuda_device_count=gpu_count,
            mps_available=has_mps,
        )
        if teacher_device is not None
        else base_teacher
    )
    s_dev = _normalize_device(s_dev)
    t_dev = _normalize_device(t_dev)
    placement_mode = "colocated_single_device" if s_dev == t_dev else "split_devices"
    return s_dev, t_dev, placement_mode


def _effective_amp_for_device(
    device: torch.device, requested_amp: str, *, allow_cpu_downgrade: bool = False
) -> str:
    if requested_amp == "none":
        return "none"
    if device.type == "cpu":
        if allow_cpu_downgrade:
            return "none"
        if requested_amp == "fp16":
            raise ValueError("CPU AMP only supports bf16; use --amp bf16 or --amp none")
        return requested_amp
    if device.type == "mps" and requested_amp == "bf16":
        if allow_cpu_downgrade:
            return "none"
        raise ValueError("MPS AMP does not support bf16; use --amp fp16 or --amp none")
    return requested_amp


def _model_device(model: nn.Module) -> torch.device:
    for param in model.parameters():
        return _normalize_device(param.device)
    for buf in model.buffers():
        return _normalize_device(buf.device)
    return torch.device("cpu")


def model_weights_sha256(model: nn.Module) -> str:
    """Compute a deterministic byte-level SHA-256 across all state_dict tensors."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        cpu_copy = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(str(cpu_copy.dtype).encode("utf-8"))
        digest.update(str(tuple(cpu_copy.shape)).encode("utf-8"))
        if cpu_copy.numel() > 0:
            # Zero-copy C-buffer view via uint8 works for all dtypes (including bf16)
            # and avoids Python-loop iteration over UntypedStorage on 1B+ parameter models.
            digest.update(memoryview(cpu_copy.reshape(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


def _supports_kv_cache(model: nn.Module) -> bool:
    params = inspect.signature(model.forward).parameters
    return "past_key_values" in params and "use_cache" in params


def _opd_forward(
    model: nn.Module,
    input_ids: Tensor,
    attention_mask: Optional[Tensor] = None,
    *,
    return_aux_loss: bool = False,
) -> Any:
    if is_hf_model(model):
        return model(input_ids, attention_mask=attention_mask, use_cache=False)
    if return_aux_loss and isinstance(model, MoEGPT):
        return model(input_ids, return_aux_loss=True)
    return model(input_ids)


def _opd_forward_masked(
    model: nn.Module,
    input_ids: Tensor,
    mask: Tensor,
    attention_mask: Optional[Tensor] = None,
) -> Tensor:
    """Compute `(num_masked_tokens, vocab)` logits directly without full-seq lm_head for HF."""
    if is_hf_model(model) and callable(getattr(model, "forward_masked_logits", None)):
        return model.forward_masked_logits(input_ids, mask, attention_mask=attention_mask)
    full_logits = _opd_forward(model, input_ids, attention_mask)
    return full_logits[mask]


def _load_opd_train_rows(
    path: Optional[Path], *, require_response: bool
) -> list[dict[str, str]]:
    """Load OPD training rows; accepts prompt-only JSONL when `require_response=False`."""
    if path is None:
        return builtin_rows("sft", "train")
    if require_response:
        return load_rows("sft", "train", path)

    rows: list[dict[str, str]] = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{number}: invalid JSON") from error
        if not isinstance(row, dict) or not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
            raise ValueError(f"{path}:{number}: expected a non-empty prompt string")
        entry: dict[str, str] = {"prompt": row["prompt"]}
        if isinstance(row.get("response"), str) and row["response"].strip():
            entry["response"] = row["response"]
        rows.append(entry)
    return rows


def _validate_opd_prompt_rows(
    rows: Sequence[Mapping[str, str]],
    seq_len: int,
    batch_size: int,
    split: str,
    *,
    hf_adapter: Optional[HFCausalLM] = None,
) -> None:
    if len(rows) < batch_size:
        raise ValueError(f"{split} needs at least {batch_size} prompt rows")
    if hf_adapter is not None:
        if seq_len > hf_adapter.config.max_seq_len:
            raise ValueError(
                f"seq_len ({seq_len}) exceeds HF model max_seq_len ({hf_adapter.config.max_seq_len})"
            )
        for number, row in enumerate(rows, 1):
            prefix = hf_adapter.encode_prompt(row["prompt"])
            if not prefix:
                raise ValueError(f"{split} row {number}: prompt encoded to zero tokens")
            if len(prefix) > seq_len:
                raise ValueError(
                    f"{split} row {number}: prompt length {len(prefix)} leaves no room "
                    f"for response within seq_len={seq_len}"
                )
        return

    for number, row in enumerate(rows, 1):
        prompt = unicodedata.normalize("NFC", row["prompt"])
        if any(token in prompt for token in SPECIAL_TOKENS):
            raise ValueError(
                f"{split} row {number}: prompt cannot contain reserved tokenizer tokens"
            )
        prefix = sft_prompt_tokens(prompt)
        if not prefix or len(prefix) > seq_len:
            raise ValueError(
                f"{split} row {number}: prompt length {len(prefix)} leaves no room "
                f"for response within seq_len={seq_len}"
            )


@torch.no_grad()
def _sample_responses_for_rows(
    model: nn.Module,
    rows: Sequence[Mapping[str, str]],
    *,
    seq_len: int,
    max_new_tokens: int,
    temperature: float,
    top_k: Optional[int],
    generator: torch.Generator,
    amp: str = "none",
    rollout_batch_size: Optional[int] = None,
    allow_left_pad: bool = True,
) -> list[tuple[list[int], list[int]]]:
    """Generate response token sequences (ending at EOS or max_new_tokens) per row.

    Supports both HuggingFace `HFCausalLM` (via batched KV-cached `generate_batch`) and
    byte-token `DenseGPT`/`MoEGPT` models on CPU or CUDA.
    """
    was_training = model.training
    model.eval()
    gen_device = _model_device(model)
    effective_amp = _effective_amp_for_device(gen_device, amp, allow_cpu_downgrade=True)
    try:
        if is_hf_model(model):
            prefixes = [model.encode_prompt(row["prompt"]) for row in rows]
            eos_id = int(model.eos_token_id)
            for prefix in prefixes:
                if seq_len + 1 - len(prefix) < 1:
                    raise ValueError(
                        f"prompt length {len(prefix)} leaves no room for response within seq_len={seq_len}"
                    )

            rng_devices = (
                [gen_device.index if gen_device.index is not None else 0]
                if gen_device.type == "cuda"
                else []
            )
            min_prefix = min(len(p) for p in prefixes)
            batch_allowed_new = min(max_new_tokens, seq_len + 1 - min_prefix)

            def _seed_chunk(_chunk_indices: list[int]) -> None:
                step_seed = int(torch.randint(0, 2**31 - 1, (1,), generator=generator).item())
                torch.manual_seed(step_seed)
                if gen_device.type == "cuda":
                    torch.cuda.manual_seed_all(step_seed)

            with torch.random.fork_rng(devices=rng_devices):
                with _autocast_context(gen_device, effective_amp):
                    suffixes = model.generate_batch(
                        prefixes,
                        batch_allowed_new,
                        temperature=temperature,
                        top_k=top_k,
                        eos_token_id=eos_id,
                        batch_size=rollout_batch_size,
                        allow_left_pad=allow_left_pad,
                        use_cache=True,
                        seed_fn=_seed_chunk,
                    )

            results: list[tuple[list[int], list[int]]] = []
            for prefix, raw_seq in zip(prefixes, suffixes, strict=True):
                row_limit = min(max_new_tokens, seq_len + 1 - len(prefix))
                seq = raw_seq[:row_limit]
                if eos_id in seq:
                    seq = seq[: seq.index(eos_id) + 1]
                if not seq:
                    seq = [eos_id]
                results.append((prefix, [int(tok) for tok in seq]))
            return results

        # Byte-token DenseGPT / MoEGPT rollout path.
        prefixes = [sft_prompt_tokens(row["prompt"]) for row in rows]
        results = [None] * len(rows)

        groups = {}
        for idx, prefix in enumerate(prefixes):
            groups.setdefault(len(prefix), []).append(idx)

        use_cache = _supports_kv_cache(model)
        max_model_seq = model.config.max_seq_len
        vocab_limit = EOS + 1

        for prefix_len, indices in groups.items():
            allowed_new = min(max_new_tokens, seq_len + 1 - prefix_len)
            if allowed_new < 1:
                raise ValueError(
                    f"prompt length {prefix_len} leaves no room for response within seq_len={seq_len}"
                )

            prompt_tensor = torch.tensor(
                [prefixes[i] for i in indices], dtype=torch.long, device=gen_device
            )
            group_size = len(indices)
            collected: list[list[int]] = [[] for _ in range(group_size)]
            finished = [False] * group_size

            # Keep CPU generator untouched on CPU for exact reproducibility; fork a
            # device-matched generator when sampling on CUDA.
            if gen_device.type == "cpu":
                sample_gen = generator
            else:
                step_seed = int(torch.randint(0, 2**31 - 1, (1,), generator=generator).item())
                sample_gen = torch.Generator(device=gen_device).manual_seed(step_seed)

            generated = prompt_tensor
            past_key_values = None
            with _autocast_context(gen_device, effective_amp):
                if use_cache:
                    logits, past_key_values = model(
                        generated[:, -max_model_seq:], use_cache=True
                    )
                else:
                    logits = model(generated[:, -max_model_seq:])

            for step_idx in range(allowed_new):
                next_logits = logits[:, -1, :vocab_limit].float()
                if temperature == 0.0:
                    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    scaled = next_logits / float(temperature)
                    if top_k is not None:
                        k = min(top_k, vocab_limit)
                        threshold = torch.topk(scaled, k, dim=-1).values[:, [-1]]
                        scaled = scaled.masked_fill(scaled < threshold, float("-inf"))
                    probs = F.softmax(scaled, dim=-1)
                    next_token = torch.multinomial(
                        probs, num_samples=1, generator=sample_gen
                    )

                for local_idx in range(group_size):
                    if not finished[local_idx]:
                        token_id = int(next_token[local_idx, 0].item())
                        collected[local_idx].append(token_id)
                        if token_id == EOS:
                            finished[local_idx] = True

                if all(finished):
                    break

                generated = torch.cat((generated, next_token), dim=1)
                if step_idx + 1 < allowed_new:
                    with _autocast_context(gen_device, effective_amp):
                        if use_cache and past_key_values is not None:
                            cache_len = past_key_values[0][0].size(2)
                            if cache_len + 1 <= max_model_seq:
                                logits, past_key_values = model(
                                    next_token,
                                    past_key_values=past_key_values,
                                    use_cache=True,
                                )
                            else:
                                logits, past_key_values = model(
                                    generated[:, -max_model_seq:], use_cache=True
                                )
                        else:
                            logits = model(generated[:, -max_model_seq:])

            for local_idx, row_idx in enumerate(indices):
                results[row_idx] = (prefixes[row_idx], collected[local_idx])

        return [item for item in results if item is not None]
    finally:
        if was_training:
            model.train()


def _pack_trajectories_with_attention_mask(
    trajectories: Sequence[tuple[list[int], list[int]]],
    seq_len: int,
    *,
    pad_id: int = PAD,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Pack `(prefix, response)` trajectories into `(inputs, labels, response_mask, attn_mask)`."""
    batch_size = len(trajectories)
    inputs = torch.full((batch_size, seq_len), pad_id, dtype=torch.long)
    labels = torch.full((batch_size, seq_len), IGNORE, dtype=torch.long)
    mask = torch.zeros((batch_size, seq_len), dtype=torch.bool)
    attention_mask = torch.zeros((batch_size, seq_len), dtype=torch.long)

    for idx, (prefix, response) in enumerate(trajectories):
        if not response:
            raise ValueError("trajectory response must contain at least one token")
        full = prefix + response
        if len(full) > seq_len + 1:
            raise ValueError(
                f"trajectory length {len(full)} exceeds seq_len + 1 ({seq_len + 1})"
            )
        padded = full + [pad_id] * (seq_len + 1 - len(full))
        inputs[idx] = torch.tensor(padded[:-1], dtype=torch.long)
        valid_len = min(len(full), seq_len)
        attention_mask[idx, :valid_len] = 1

        start = len(prefix) - 1
        end = start + len(response)
        labels[idx, start:end] = torch.tensor(response, dtype=torch.long)
        mask[idx, start:end] = True

    return inputs, labels, mask, attention_mask


def _pack_trajectories(
    trajectories: Sequence[tuple[list[int], list[int]]],
    seq_len: int,
    *,
    pad_id: int = PAD,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Pack `(prefix, response)` trajectories into `(inputs, labels, response_mask)`."""
    inputs, labels, mask, _ = _pack_trajectories_with_attention_mask(
        trajectories, seq_len, pad_id=pad_id
    )
    return inputs, labels, mask


def _pack_sft_batch(
    rows: Sequence[Mapping[str, str]],
    seq_len: int,
    *,
    hf_adapter: Optional[HFCausalLM] = None,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    if hf_adapter is not None:
        encoded = [hf_adapter.encode_sft_example(row, seq_len) for row in rows]
        inputs_list, labels_list, attn_list = zip(*encoded)
        inputs = torch.tensor(inputs_list, dtype=torch.long)
        labels = torch.tensor(labels_list, dtype=torch.long)
        mask = labels.ne(IGNORE)
        attn = torch.tensor(attn_list, dtype=torch.long)
        return inputs, labels, mask, attn
    inputs_list, labels_list = zip(*(sft_example(row, seq_len) for row in rows))
    inputs = torch.tensor(inputs_list, dtype=torch.long)
    labels = torch.tensor(labels_list, dtype=torch.long)
    mask = labels.ne(IGNORE)
    attn = torch.ones_like(inputs, dtype=torch.long)
    return inputs, labels, mask, attn


def _deterministic_eval_batches(
    rows: Sequence[Mapping[str, str]],
    seq_len: int,
    batch_size: int,
    eval_batches: int,
    *,
    hf_adapter: Optional[HFCausalLM] = None,
) -> list[Tuple[Tensor, Tensor, Tensor, Tensor]]:
    batches: list[Tuple[Tensor, Tensor, Tensor, Tensor]] = []
    max_rows = min(len(rows), eval_batches * batch_size)
    for start in range(0, max_rows, batch_size):
        chunk = rows[start : start + batch_size]
        if chunk:
            batches.append(_pack_sft_batch(chunk, seq_len, hf_adapter=hf_adapter))
    return batches


def _build_student_from_args(args: argparse.Namespace) -> nn.Module:
    if args.student_arch == "hf":
        raise ValueError(
            "--student-arch hf requires --student-checkpoint pointing to a local HF CausalLM directory"
        )
    if args.student_arch == "dense":
        config = DenseGPTConfig(
            vocab_size=VOCAB_SIZE,
            max_seq_len=args.seq_len,
            num_layers=args.student_num_layers,
            num_heads=args.student_num_heads,
            hidden_size=args.student_hidden_size,
            intermediate_size=args.student_intermediate_size,
        )
        return build_model("dense", config)
    config = MoEGPTConfig(
        vocab_size=VOCAB_SIZE,
        max_seq_len=args.seq_len,
        num_layers=args.student_num_layers,
        num_heads=args.student_num_heads,
        hidden_size=args.student_hidden_size,
        intermediate_size=args.student_intermediate_size,
        num_experts=args.student_num_experts,
        top_k_experts=args.student_top_k_experts,
        aux_loss_coef=args.student_aux_loss_coef,
    )
    return build_model("moe", config)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--teacher-checkpoint",
        type=Path,
        required=True,
        help="Frozen teacher checkpoint: Torch .pt file or local HF CausalLM directory",
    )
    parser.add_argument(
        "--student-checkpoint",
        type=Path,
        help="Optional student checkpoint (.pt file or local HF CausalLM directory); "
        "if omitted for byte-token models, initializes a fresh student",
    )
    parser.add_argument("--output", type=Path, required=True, help="New output run directory")

    # Device placement and precision options.
    parser.add_argument(
        "--device",
        type=validate_device_spec,
        default="cpu",
        help="base device (auto, cpu, cuda, cuda:N, mps); auto/cuda auto-splits across "
        "cuda:0 (student) & cuda:1 (teacher) when >=2 GPUs are visible",
    )
    parser.add_argument(
        "--student-device",
        type=validate_device_spec,
        default=None,
        help="explicit device for trainable student (e.g. cuda:0)",
    )
    parser.add_argument(
        "--teacher-device",
        type=validate_device_spec,
        default=None,
        help="explicit device for frozen teacher (e.g. cuda:1 or cpu)",
    )
    parser.add_argument(
        "--amp",
        choices=sorted(VALID_AMP_MODES),
        default="none",
        help="mixed precision mode (none, bf16, fp16)",
    )
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument(
        "--hf-dtype",
        choices=("auto", "float32", "bfloat16", "float16"),
        default="auto",
        help="default weight dtype when loading HF checkpoints",
    )
    parser.add_argument(
        "--teacher-dtype",
        choices=("auto", "float32", "bfloat16", "float16"),
        default=None,
        help="optional override weight dtype for HF teacher",
    )
    parser.add_argument(
        "--student-dtype",
        choices=("auto", "float32", "bfloat16", "float16"),
        default=None,
        help="optional override weight dtype for HF student",
    )
    parser.add_argument(
        "--hf-use-kernels",
        action="store_true",
        default=False,
        help="enable HF Hub kernels for HF models (disabled by default for Qwen3.5 stability)",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        default=False,
        help="enable activation/gradient checkpointing on trainable HF student to reduce GPU VRAM",
    )
    parser.add_argument(
        "--loss-chunk-size",
        type=int,
        default=DEFAULT_LOSS_CHUNK_SIZE,
        help="masked token chunk size for low-VRAM FP32 KL/JSD distillation loss",
    )

    # Student architecture options (used when --student-checkpoint is omitted).
    parser.add_argument(
        "--student-arch", choices=list_architectures(), default="dense"
    )
    parser.add_argument("--student-num-layers", type=int, default=1)
    parser.add_argument("--student-num-heads", type=int, default=4)
    parser.add_argument("--student-hidden-size", type=int, default=64)
    parser.add_argument("--student-intermediate-size", type=int, default=128)
    parser.add_argument("--student-num-experts", type=int, default=4)
    parser.add_argument("--student-top-k-experts", type=int, default=2)
    parser.add_argument("--student-aux-loss-coef", type=float, default=0.01)

    # Trajectory source contract.
    parser.add_argument(
        "--trajectory-mode",
        choices=sorted(VALID_TRAJECTORY_MODES),
        default="student_on_policy",
    )
    parser.add_argument("--student-ratio", type=float, default=None)
    parser.add_argument("--rollout-temperature", type=float, default=1.0)
    parser.add_argument("--rollout-top-k", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--rollout-seed", type=int, default=None)
    parser.add_argument(
        "--rollout-batch-size",
        type=int,
        default=None,
        help="optional batch size for HF rollout generation (defaults to full micro-batch)",
    )
    parser.add_argument(
        "--no-rollout-left-pad",
        action="store_true",
        default=False,
        help="group HF rollout prompts strictly by exact token length instead of length-sorted left-padding",
    )

    # Distillation loss contract.
    parser.add_argument(
        "--objective", choices=sorted(VALID_OBJECTIVES), default="reverse_kl"
    )
    parser.add_argument("--distill-temperature", type=float, default=1.0)
    parser.add_argument("--sft-alpha", type=float, default=0.0)

    # Training hyperparameters.
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batches", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument(
        "--lr-schedule",
        choices=sorted(VALID_LR_SCHEDULES),
        default="constant",
        help="learning rate schedule (constant or cosine)",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=0,
        help="linear LR warmup steps before constant/cosine schedule",
    )
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-data", type=Path)
    parser.add_argument("--valid-data", type=Path)
    parser.add_argument(
        "--replay-data",
        type=Path,
        default=None,
        help="optional gold-labeled SFT JSONL pool for anti-drift replay mixing during OPD",
    )
    parser.add_argument(
        "--replay-fraction",
        type=float,
        default=0.0,
        help="fraction of trajectory prompts drawn from --replay-data in [0, 1]",
    )

    args = parser.parse_args(argv)

    for key in (
        "steps",
        "seq_len",
        "batch_size",
        "eval_batches",
        "seed",
        "max_new_tokens",
        "grad_accum_steps",
        "num_threads",
        "loss_chunk_size",
    ):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.warmup_steps < 0:
        parser.error("--warmup-steps must be non-negative")
    if not math.isfinite(args.replay_fraction) or not (0.0 <= args.replay_fraction <= 1.0):
        parser.error("--replay-fraction must be finite and in [0, 1]")
    if args.replay_fraction > 0.0 and args.replay_data is None:
        parser.error("--replay-fraction > 0 requires --replay-data")
    if args.replay_data is not None and args.sft_alpha == 0.0 and args.replay_fraction == 0.0:
        parser.error("--replay-data requires --sft-alpha > 0 or --replay-fraction > 0")
    if args.rollout_seed is None:
        args.rollout_seed = args.seed
    elif args.rollout_seed < 1:
        parser.error("--rollout-seed must be positive")
    if args.rollout_batch_size is not None and args.rollout_batch_size < 1:
        parser.error("--rollout-batch-size must be positive")
    if bool(args.train_data) != bool(args.valid_data):
        parser.error("provide --train-data and --valid-data together")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be finite and non-negative")
    if not math.isfinite(args.grad_clip) or args.grad_clip <= 0:
        parser.error("--grad-clip must be finite and positive")

    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.expanduser().resolve())
    if args.train_data and args.train_data == args.valid_data:
        parser.error("train and validation must use different input files")
    if args.replay_data and args.valid_data and args.replay_data == args.valid_data:
        parser.error("replay and validation must use different input files")
    return args


def _choose_mixed_split(
    batch_size: int, student_ratio: float, generator: torch.Generator
) -> Tuple[int, int]:
    if batch_size == 1:
        use_student = float(torch.rand((), generator=generator).item()) < student_ratio
        return (1, 0) if use_student else (0, 1)
    n_student = int(round(batch_size * student_ratio))
    n_student = max(1, min(batch_size - 1, n_student))
    return n_student, batch_size - n_student


def _serialize_model_config(model: nn.Module) -> dict[str, Any]:
    raw = asdict(model.config)
    if "architectures" in raw and isinstance(raw["architectures"], tuple):
        raw["architectures"] = list(raw["architectures"])
    return raw


def _load_endpoint_model(
    path: Path,
    *,
    role: str,
    device: torch.device,
    amp: str,
    frozen: bool,
    hf_dtype: str,
    hf_use_kernels: bool,
) -> Tuple[nn.Module, str, CheckpointRef]:
    if is_hf_checkpoint_dir(path):
        manifest = hf_checkpoint_manifest(path)
        nano = manifest.get("nano_checkpoint") or {}
        model = HFCausalLM.from_pretrained(
            path,
            dtype=hf_dtype,
            device=device,
            amp=amp,
            frozen=frozen,
            use_kernels=hf_use_kernels,
        )
        ckpt_ref = CheckpointRef(
            backend="torch",
            format="hf",
            path=str(path),
            step=int(nano.get("step", 0)),
            sha256=manifest["sha256"],
            manifest={"files_sha256": manifest["files_sha256"]},
            metadata={
                "arch": "hf",
                "stage": str(nano.get("stage", "base")),
                "model_type": model.config.model_type,
                "vocab_size": model.config.vocab_size,
                "parameters": model.num_parameters(),
            },
        )
        return model, "hf", ckpt_ref

    if not path.is_file():
        raise ValueError(f"missing {role} checkpoint: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = load_model_from_checkpoint(state)
    model = model.to(device)
    arch = infer_arch_from_model(model)
    ckpt_ref = CheckpointRef(
        backend="torch",
        format="pt",
        path=str(path),
        step=int(state.get("step", 0)),
        sha256=file_sha256(path),
        metadata={
            "arch": arch,
            "stage": str(state.get("stage", "unknown")),
            "parameters": model.num_parameters(),
        },
    )
    return model, arch, ckpt_ref


class StudentSchedule(Protocol):
    """Optional temporary student structure. Validation runs between complete steps."""

    validation_steps: Sequence[int]

    def prepare(self, student: nn.Module) -> None: ...
    def begin_step(self, step: int) -> None: ...
    def end_step(self, step: int) -> dict[str, Any]: ...
    def compact(self, student: nn.Module) -> None: ...


def run_opd(
    args: argparse.Namespace, *, schedule: Optional[StudentSchedule] = None
) -> dict[str, Any]:
    """Execute a complete On-Policy Distillation run and write verified artifacts.

    All device, checkpoint, data, and tokenizer alignment validations execute
    BEFORE creating `args.output` so invalid launches never leave partial artifacts.
    """
    start_time = time.monotonic()
    torch.set_num_threads(getattr(args, "num_threads", 1))

    # Validate trajectory, loss, and device placement contracts up front.
    trajectory_cfg = TrajectorySourceConfig(
        mode=args.trajectory_mode,
        student_ratio=args.student_ratio,
        temperature=args.rollout_temperature,
        top_k=args.rollout_top_k,
        max_new_tokens=args.max_new_tokens,
        seed=args.rollout_seed,
    )
    loss_cfg = DistillationLossConfig(
        objective=args.objective,
        temperature=args.distill_temperature,
        sft_alpha=args.sft_alpha,
        token_mask="response_and_eos",
    )

    student_device, teacher_device, placement_mode = resolve_opd_devices(
        getattr(args, "device", "cpu"),
        getattr(args, "student_device", None),
        getattr(args, "teacher_device", None),
    )
    requested_amp = getattr(args, "amp", "none")
    grad_accum_steps = getattr(args, "grad_accum_steps", 1)
    lr_schedule = getattr(args, "lr_schedule", "constant")
    warmup_steps = int(getattr(args, "warmup_steps", 0))
    gradient_checkpointing = bool(getattr(args, "gradient_checkpointing", False))
    loss_chunk_size = int(getattr(args, "loss_chunk_size", DEFAULT_LOSS_CHUNK_SIZE))
    replay_data_path: Optional[Path] = getattr(args, "replay_data", None)
    replay_fraction = float(getattr(args, "replay_fraction", 0.0))

    if lr_schedule not in VALID_LR_SCHEDULES:
        raise ValueError(
            f"lr_schedule must be one of {sorted(VALID_LR_SCHEDULES)}, got {lr_schedule!r}"
        )
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps!r}")
    if loss_chunk_size < 1:
        raise ValueError(f"loss_chunk_size must be positive, got {loss_chunk_size!r}")
    if not math.isfinite(replay_fraction) or not (0.0 <= replay_fraction <= 1.0):
        raise ValueError(f"replay_fraction must be finite and in [0, 1], got {replay_fraction!r}")
    if replay_fraction > 0.0 and replay_data_path is None:
        raise ValueError("replay_fraction > 0 requires --replay-data")
    if replay_data_path is not None and loss_cfg.sft_alpha == 0.0 and replay_fraction == 0.0:
        raise ValueError("--replay-data requires --sft-alpha > 0 or --replay-fraction > 0")

    student_amp = _effective_amp_for_device(student_device, requested_amp, allow_cpu_downgrade=False)
    teacher_amp = _effective_amp_for_device(
        teacher_device,
        requested_amp,
        allow_cpu_downgrade=(placement_mode == "split_devices" and teacher_device.type == "cpu"),
    )
    # Eagerly validate autocast compatibility before loading weights.
    _autocast_context(student_device, student_amp)
    _autocast_context(teacher_device, teacher_amp)

    if args.output.exists():
        raise FileExistsError(f"output directory already exists: {args.output}")
    if not (args.teacher_checkpoint.is_file() or is_hf_checkpoint_dir(args.teacher_checkpoint)):
        raise ValueError(f"missing teacher checkpoint: {args.teacher_checkpoint}")
    if args.student_checkpoint is not None and not (
        args.student_checkpoint.is_file() or is_hf_checkpoint_dir(args.student_checkpoint)
    ):
        raise ValueError(f"missing student checkpoint: {args.student_checkpoint}")

    require_train_response = loss_cfg.sft_alpha > 0.0 and replay_data_path is None
    rows = {
        "train": _load_opd_train_rows(args.train_data, require_response=require_train_response),
        "valid": load_rows("sft", "valid", args.valid_data),
    }
    prompt_only_train_data = any("response" not in row for row in rows["train"])
    replay_rows: Optional[list[dict[str, str]]] = (
        load_rows("sft", "replay", replay_data_path)
        if replay_data_path is not None
        else None
    )

    hf_dtype = getattr(args, "hf_dtype", "auto")
    teacher_dtype = getattr(args, "teacher_dtype", None) or hf_dtype
    student_dtype = getattr(args, "student_dtype", None) or hf_dtype
    hf_use_kernels = getattr(args, "hf_use_kernels", False)

    # Reset CUDA peak stats on all devices we will touch before allocating models.
    cuda_devices = sorted(
        {d for d in (student_device, teacher_device) if d.type == "cuda"},
        key=lambda d: d.index or 0,
    )
    for cdev in cuda_devices:
        torch.cuda.set_device(cdev)
        torch.cuda.reset_peak_memory_stats(cdev)

    # Load and strictly freeze teacher on teacher_device.
    teacher, teacher_arch, teacher_ckpt_ref = _load_endpoint_model(
        args.teacher_checkpoint,
        role="teacher",
        device=teacher_device,
        amp=teacher_amp,
        frozen=True,
        hf_dtype=teacher_dtype,
        hf_use_kernels=hf_use_kernels,
    )
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad_(False)
    teacher_weights_before = model_weights_sha256(teacher)

    # Load or initialize student on student_device.
    torch.manual_seed(args.seed)
    if student_device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    student_init_ref: Optional[CheckpointRef] = None
    if args.student_checkpoint is not None:
        student, student_arch, student_init_ref = _load_endpoint_model(
            args.student_checkpoint,
            role="student",
            device=student_device,
            amp=student_amp,
            frozen=False,
            hf_dtype=student_dtype,
            hf_use_kernels=hf_use_kernels,
        )
    else:
        if is_hf_model(teacher):
            raise ValueError(
                "HuggingFace OPD requires --student-checkpoint pointing to a local HF CausalLM directory"
            )
        student = _build_student_from_args(args).to(student_device)
        student_arch = infer_arch_from_model(student)

    use_hf = is_hf_model(teacher) or is_hf_model(student)
    expected_vocab = int(teacher.config.vocab_size) if use_hf else VOCAB_SIZE

    # Enforce strict tokenizer/vocab/seq_len alignment BEFORE creating output directory.
    alignment_cfg = verify_tokenizer_alignment(
        teacher, student, expected_vocab, args.seq_len
    )

    if schedule is not None:
        schedule.prepare(student)

    if gradient_checkpointing:
        if not is_hf_model(student):
            raise ValueError(
                "--gradient-checkpointing is only supported for HuggingFace CausalLM students"
            )
        assert isinstance(student, HFCausalLM)
        student.enable_gradient_checkpointing(use_reentrant=False)

    # Validate data splits against the active tokenizer (HF or byte-token).
    if use_hf:
        assert isinstance(student, HFCausalLM)
        validate_hf_rows("sft", rows["valid"], args.seq_len, args.batch_size, "valid", student)
        if require_train_response:
            validate_hf_rows("sft", rows["train"], args.seq_len, args.batch_size, "train", student)
        else:
            _validate_opd_prompt_rows(
                rows["train"], args.seq_len, args.batch_size, "train", hf_adapter=student
            )
        if replay_rows is not None:
            validate_hf_rows(
                "sft", replay_rows, args.seq_len, args.batch_size, "replay", student
            )
        hf_adapter: Optional[HFCausalLM] = student
        pad_id = student.pad_token_id
    else:
        validate_rows("sft", rows["valid"], args.seq_len, args.batch_size, "valid")
        if require_train_response:
            validate_rows("sft", rows["train"], args.seq_len, args.batch_size, "train")
        else:
            _validate_opd_prompt_rows(
                rows["train"], args.seq_len, args.batch_size, "train", hf_adapter=None
            )
        if replay_rows is not None:
            validate_rows("sft", replay_rows, args.seq_len, args.batch_size, "replay")
        hf_adapter = None
        pad_id = PAD

    teacher_endpoint = ModelEndpointConfig(
        path=str(args.teacher_checkpoint),
        checkpoint_ref=teacher_ckpt_ref,
        arch=teacher_arch,
        model_config=_serialize_model_config(teacher),
        parameters=teacher.num_parameters(),
        frozen=True,
        weights_sha256=teacher_weights_before,
        device=str(teacher_device),
    )
    student_endpoint = ModelEndpointConfig(
        path=str(args.student_checkpoint) if args.student_checkpoint is not None else None,
        checkpoint_ref=student_init_ref,
        init_checkpoint_ref=student_init_ref,
        arch=student_arch,
        model_config=_serialize_model_config(student),
        parameters=student.num_parameters(),
        frozen=False,
        device=str(student_device),
    )
    opd_config = OPDConfig(
        teacher=teacher_endpoint,
        student=student_endpoint,
        trajectory_source=trajectory_cfg,
        tokenizer_alignment=alignment_cfg,
        distillation_loss=loss_cfg,
        steps=args.steps,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        eval_batches=args.eval_batches,
        lr=args.lr,
        lr_schedule=lr_schedule,
        warmup_steps=warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        seed=args.seed,
        student_device=str(student_device),
        teacher_device=str(teacher_device),
        placement_mode=placement_mode,
        amp=requested_amp,
        grad_accum_steps=grad_accum_steps,
        gradient_checkpointing=gradient_checkpointing,
        loss_chunk_size=loss_chunk_size,
        replay_data=str(replay_data_path) if replay_data_path is not None else None,
        replay_fraction=replay_fraction,
    )

    # All pre-flight checks succeeded; now create the output directory and persist config.
    args.output.mkdir(parents=True, exist_ok=False)
    _write_json(args.output / "opd_config.json", opd_config.to_dict())

    torch.manual_seed(args.seed)
    if student_device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    optimizer = _build_adamw(
        student.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=student_device,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=build_lr_lambda(lr_schedule, warmup_steps, args.steps),
    )
    use_scaler = student_amp == "fp16" and student_device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_scaler else None

    data_gen = torch.Generator().manual_seed(args.seed)
    rollout_gen = torch.Generator().manual_seed(trajectory_cfg.seed)

    valid_batches = _deterministic_eval_batches(
        rows["valid"], args.seq_len, args.batch_size, args.eval_batches, hf_adapter=hf_adapter
    )
    if not valid_batches:
        raise ValueError("validation split produced zero evaluation batches")

    @torch.no_grad()
    def evaluate_validation() -> dict[str, float]:
        student.eval()
        total_ce = 0.0
        total_teacher_ce = 0.0
        total_kl = 0.0
        total_tokens = 0
        for inputs, labels, mask, attn in valid_batches:
            # 1) Frozen teacher forward on teacher_device, slice masked positions, route to student_device.
            inputs_t = inputs.to(teacher_device)
            attn_t = attn.to(teacher_device)
            mask_t = mask.to(teacher_device)
            with _autocast_context(teacher_device, teacher_amp):
                t_masked = _opd_forward_masked(teacher, inputs_t, mask_t, attn_t)
            t_masked = t_masked.detach().to(student_device)
            del inputs_t, attn_t, mask_t

            # 2) Student forward on student_device, compute chunked masked distillation loss.
            inputs_s = inputs.to(student_device)
            attn_s = attn.to(student_device)
            mask_s = mask.to(student_device)
            labels_s = labels.to(student_device)
            with _autocast_context(student_device, student_amp):
                s_masked = _opd_forward_masked(student, inputs_s, mask_s, attn_s)

            _, stats = masked_distillation_loss(
                s_masked,
                t_masked,
                objective=loss_cfg.objective,
                temperature=loss_cfg.temperature,
                target_tokens=labels_s[mask_s],
                sft_alpha=0.0,
                chunk_size=loss_chunk_size,
            )
            del s_masked, t_masked
            n_tok = stats["supervised_tokens"]
            total_ce += stats["student_nll"] * n_tok
            total_teacher_ce += stats["teacher_nll"] * n_tok
            total_kl += stats["kl_loss"] * n_tok
            total_tokens += n_tok
        student.train()
        return {
            "valid_loss": total_ce / total_tokens,
            "valid_kl_loss": total_kl / total_tokens,
            "teacher_valid_loss": total_teacher_ce / total_tokens,
        }

    total_supervised_tokens = 0
    total_student_trajectories = 0
    total_teacher_trajectories = 0
    train_kl_history: list[float] = []
    last_train_stats: dict[str, Any] = {}

    with (args.output / "metrics.jsonl").open("w", encoding="utf-8") as metrics_file:
        def write_metric(row: dict[str, Any]) -> None:
            metrics_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            metrics_file.flush()

        initial_eval = evaluate_validation()
        write_metric({"step": 0, "split": "valid", **initial_eval})

        train_rows = rows["train"]
        student.train()
        total_replay_trajectories = 0
        for step in range(1, args.steps + 1):
            step_start = time.monotonic()
            # Keep the same gate until all microbatches and checkpoint replays finish.
            if schedule is not None:
                schedule.begin_step(step)
            optimizer.zero_grad(set_to_none=True)
            step_lr = float(optimizer.param_groups[0]["lr"])
            step_total_loss = 0.0
            step_kl_loss = 0.0
            step_sft_loss = 0.0
            step_aux_loss = 0.0
            step_teacher_nll = 0.0
            step_student_nll = 0.0
            step_supervised_tokens = 0
            step_student_traj = 0
            step_teacher_traj = 0
            step_replay_traj = 0
            anchor_prompts = []
            anchor_tokens = 0

            # Sample all prompts for this optimizer step upfront so KV-cached rollouts
            # can run across the full effective batch while forward/backward stays chunked
            # by micro-batch (`args.batch_size`) for minimal activation VRAM.
            step_rows: list[dict[str, str]] = []
            for _ in range(grad_accum_steps):
                if replay_rows is not None and replay_fraction > 0.0:
                    draws = torch.rand((args.batch_size,), generator=data_gen).tolist()
                    for draw in draws:
                        if draw < replay_fraction:
                            ridx = int(torch.randint(len(replay_rows), (1,), generator=data_gen).item())
                            step_rows.append(replay_rows[ridx])
                            step_replay_traj += 1
                        else:
                            tidx = int(torch.randint(len(train_rows), (1,), generator=data_gen).item())
                            step_rows.append(train_rows[tidx])
                else:
                    batch_indices = torch.randint(
                        len(train_rows), (args.batch_size,), generator=data_gen
                    ).tolist()
                    step_rows.extend(train_rows[i] for i in batch_indices)

            # 1) Collect on-policy/off-policy/mixed trajectories on the generating model's device.
            rollout_bs = getattr(args, "rollout_batch_size", None)
            rollout_left_pad = not getattr(args, "no_rollout_left_pad", False)
            if trajectory_cfg.mode == "student_on_policy":
                step_trajectories = _sample_responses_for_rows(
                    student,
                    step_rows,
                    seq_len=args.seq_len,
                    max_new_tokens=trajectory_cfg.max_new_tokens,
                    temperature=trajectory_cfg.temperature,
                    top_k=trajectory_cfg.top_k,
                    generator=rollout_gen,
                    amp=student_amp,
                    rollout_batch_size=rollout_bs,
                    allow_left_pad=rollout_left_pad,
                )
                step_student_traj = len(step_rows)
                step_teacher_traj = 0
            elif trajectory_cfg.mode == "teacher_off_policy":
                step_trajectories = _sample_responses_for_rows(
                    teacher,
                    step_rows,
                    seq_len=args.seq_len,
                    max_new_tokens=trajectory_cfg.max_new_tokens,
                    temperature=trajectory_cfg.temperature,
                    top_k=trajectory_cfg.top_k,
                    generator=rollout_gen,
                    amp=teacher_amp,
                    rollout_batch_size=rollout_bs,
                    allow_left_pad=rollout_left_pad,
                )
                step_student_traj = 0
                step_teacher_traj = len(step_rows)
            else:
                step_student_traj, step_teacher_traj = _choose_mixed_split(
                    len(step_rows), float(trajectory_cfg.student_ratio), rollout_gen
                )
                step_trajectories = []
                if step_student_traj > 0:
                    step_trajectories.extend(
                        _sample_responses_for_rows(
                            student,
                            step_rows[:step_student_traj],
                            seq_len=args.seq_len,
                            max_new_tokens=trajectory_cfg.max_new_tokens,
                            temperature=trajectory_cfg.temperature,
                            top_k=trajectory_cfg.top_k,
                            generator=rollout_gen,
                            amp=student_amp,
                            rollout_batch_size=rollout_bs,
                            allow_left_pad=rollout_left_pad,
                        )
                    )
                if step_teacher_traj > 0:
                    step_trajectories.extend(
                        _sample_responses_for_rows(
                            teacher,
                            step_rows[step_student_traj:],
                            seq_len=args.seq_len,
                            max_new_tokens=trajectory_cfg.max_new_tokens,
                            temperature=trajectory_cfg.temperature,
                            top_k=trajectory_cfg.top_k,
                            generator=rollout_gen,
                            amp=teacher_amp,
                            rollout_batch_size=rollout_bs,
                            allow_left_pad=rollout_left_pad,
                        )
                    )

            # Always regenerate in this optimizer step. Keep separate digests so
            # matched prompt order does not imply sharing student responses.
            rollout_seconds = time.monotonic() - step_start
            student_traces = step_trajectories[:step_student_traj]
            teacher_traces = step_trajectories[step_student_traj:]
            for mb_idx in range(grad_accum_steps):
                mb_start = mb_idx * args.batch_size
                mb_end = mb_start + args.batch_size
                batch_rows = step_rows[mb_start:mb_end]
                trajectories = step_trajectories[mb_start:mb_end]

                traj_inputs, traj_labels, traj_mask, traj_attn = (
                    _pack_trajectories_with_attention_mask(
                        trajectories, args.seq_len, pad_id=pad_id
                    )
                )

                # 2) Route token IDs to teacher_device, compute masked frozen teacher logits
                #    without instantiating full (B, T, V), and route to student_device.
                with torch.no_grad():
                    t_inputs = traj_inputs.to(teacher_device)
                    t_attn = traj_attn.to(teacher_device)
                    t_mask = traj_mask.to(teacher_device)
                    with _autocast_context(teacher_device, teacher_amp):
                        t_masked = _opd_forward_masked(teacher, t_inputs, t_mask, t_attn)
                    t_masked = t_masked.detach().to(student_device)
                    del t_inputs, t_attn, t_mask

                # 3) Student forward + chunked masked KL/JSD distillation loss on student_device.
                s_inputs = traj_inputs.to(student_device)
                s_attn = traj_attn.to(student_device)
                s_mask = traj_mask.to(student_device)
                s_labels = traj_labels.to(student_device)
                aux_loss_val = 0.0
                with _autocast_context(student_device, student_amp):
                    if isinstance(student, MoEGPT):
                        s_logits_full, aux_loss = _opd_forward(
                            student, s_inputs, s_attn, return_aux_loss=True
                        )
                        s_masked = s_logits_full[s_mask]
                        del s_logits_full
                    else:
                        s_masked = _opd_forward_masked(student, s_inputs, s_mask, s_attn)
                        aux_loss = None

                    kl_loss_tensor, stats = masked_distillation_loss(
                        s_masked,
                        t_masked,
                        objective=loss_cfg.objective,
                        temperature=loss_cfg.temperature,
                        target_tokens=s_labels[s_mask],
                        sft_alpha=0.0,
                        chunk_size=loss_chunk_size,
                    )
                    del s_masked, t_masked

                    kl_branch_loss = kl_loss_tensor
                    if aux_loss is not None and student.config.aux_loss_coef > 0.0:
                        aux_loss_val = float(aux_loss.detach().item())
                        kl_branch_loss = kl_branch_loss + student.config.aux_loss_coef * aux_loss
                        stats["total_loss"] = float(kl_branch_loss.detach().item())

                if not torch.isfinite(kl_branch_loss):
                    raise RuntimeError(f"non-finite OPD loss at step {step}")

                scaled_kl = kl_branch_loss / float(grad_accum_steps)
                if scaler is not None:
                    scaler.scale(scaled_kl).backward()
                else:
                    scaled_kl.backward()
                del kl_branch_loss, kl_loss_tensor, scaled_kl, s_inputs, s_attn, s_mask, s_labels

                # 4) Optional gold SFT anchor (from --replay-data if provided, else batch_rows).
                #    Backward separately so KL & SFT activation graphs never coexist in VRAM.
                if loss_cfg.sft_alpha > 0.0:
                    if replay_rows is not None:
                        sft_indices = torch.randint(
                            len(replay_rows), (args.batch_size,), generator=data_gen
                        ).tolist()
                        sft_batch_rows = [replay_rows[i] for i in sft_indices]
                    else:
                        sft_batch_rows = batch_rows
                    sft_inputs, sft_labels, sft_mask, sft_attn = _pack_sft_batch(
                        sft_batch_rows, args.seq_len, hf_adapter=hf_adapter
                    )
                    anchor_tokens += int(sft_mask.sum())
                    anchor_prompts.extend(row["prompt"] for row in sft_batch_rows)
                    sft_inputs_s = sft_inputs.to(student_device)
                    sft_attn_s = sft_attn.to(student_device)
                    sft_mask_s = sft_mask.to(student_device)
                    sft_labels_s = sft_labels.to(student_device)
                    with _autocast_context(student_device, student_amp):
                        sft_masked_logits = _opd_forward_masked(
                            student, sft_inputs_s, sft_mask_s, sft_attn_s
                        )
                        sft_ce = chunked_cross_entropy(
                            sft_masked_logits,
                            sft_labels_s[sft_mask_s],
                            chunk_size=loss_chunk_size,
                        )
                        del sft_masked_logits
                        sft_branch = loss_cfg.sft_alpha * sft_ce

                    if not torch.isfinite(sft_branch):
                        raise RuntimeError(f"non-finite OPD SFT anchor loss at step {step}")

                    scaled_sft = sft_branch / float(grad_accum_steps)
                    if scaler is not None:
                        scaler.scale(scaled_sft).backward()
                    else:
                        scaled_sft.backward()
                    sft_ce_val = float(sft_ce.detach().item())
                    stats["sft_loss"] = sft_ce_val
                    stats["total_loss"] = float(stats["total_loss"]) + loss_cfg.sft_alpha * sft_ce_val
                    del sft_branch, sft_ce, scaled_sft, sft_inputs_s, sft_attn_s, sft_mask_s, sft_labels_s

                step_total_loss += float(stats["total_loss"])
                step_kl_loss += float(stats["kl_loss"])
                step_sft_loss += float(stats["sft_loss"])
                step_aux_loss += aux_loss_val
                step_teacher_nll += float(stats["teacher_nll"])
                step_student_nll += float(stats["student_nll"])
                step_supervised_tokens += int(stats["supervised_tokens"])

            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                student.parameters(), args.grad_clip, error_if_nonfinite=True
            )
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()

            inv_acc = 1.0 / float(grad_accum_steps)
            avg_stats = {
                "total_loss": step_total_loss * inv_acc,
                "kl_loss": step_kl_loss * inv_acc,
                "sft_loss": step_sft_loss * inv_acc,
                "aux_loss": step_aux_loss * inv_acc,
                "teacher_nll": step_teacher_nll * inv_acc,
                "student_nll": step_student_nll * inv_acc,
                "supervised_tokens": step_supervised_tokens,
            }
            total_supervised_tokens += step_supervised_tokens
            total_student_trajectories += step_student_traj
            total_teacher_trajectories += step_teacher_traj
            total_replay_trajectories += step_replay_traj
            train_kl_history.append(avg_stats["kl_loss"])
            last_train_stats = dict(avg_stats)
            write_metric(
                {
                    "step": step,
                    "split": "train",
                    "lr": step_lr,
                    "loss": avg_stats["total_loss"],
                    "kl_loss": avg_stats["kl_loss"],
                    "sft_loss": avg_stats["sft_loss"],
                    "aux_loss": avg_stats["aux_loss"],
                    "teacher_nll": avg_stats["teacher_nll"],
                    "student_nll": avg_stats["student_nll"],
                    "supervised_tokens": avg_stats["supervised_tokens"],
                    "student_trajectories": step_student_traj,
                    "teacher_trajectories": step_teacher_traj,
                    "replay_trajectories": step_replay_traj,
                    "anchor_tokens": anchor_tokens,
                    "prompt_tokens": sum(len(prefix) for prefix, _ in step_trajectories),
                    "student_generated_tokens": sum(len(r) for _, r in student_traces),
                    "teacher_generated_tokens": sum(len(r) for _, r in teacher_traces),
                    "data_order_sha256": manifest_sha256({
                        "prompts": [r["prompt"] for r in step_rows], "anchor": anchor_prompts,
                    }),
                    "student_responses_sha256": manifest_sha256({"ids": [r for _, r in student_traces]}),
                    "teacher_responses_sha256": manifest_sha256({"ids": [r for _, r in teacher_traces]}),
                    "student_init_sha256": student_init_ref.sha256 if student_init_ref else None,
                    "rollout_seconds": rollout_seconds,
                    "step_seconds": time.monotonic() - step_start,
                    **({"schedule": schedule.end_step(step)} if schedule is not None else {}),
                }
            )
            if schedule is not None and step < args.steps and step in schedule.validation_steps:
                write_metric({"step": step, "split": "valid", **evaluate_validation()})

        final_eval = evaluate_validation()
        write_metric({"step": args.steps, "split": "valid", **final_eval})

    if schedule is not None:
        schedule.compact(student)

    # Defensive verification that frozen teacher weights never changed.
    teacher_weights_after = model_weights_sha256(teacher)
    if teacher_weights_after != teacher_weights_before:
        raise RuntimeError(
            "frozen teacher weights changed during OPD training: "
            f"before={teacher_weights_before}, after={teacher_weights_after}"
        )

    peak_memory_by_device_mb = {
        str(cdev): round(torch.cuda.max_memory_allocated(cdev) / (1024.0 * 1024.0), 2)
        for cdev in cuda_devices
    }
    peak_memory_mb = (
        max(peak_memory_by_device_mb.values()) if peak_memory_by_device_mb else None
    )

    if use_hf:
        assert isinstance(student, HFCausalLM)
        checkpoint_path = args.output / "checkpoint"
        student_ckpt_ref, _ = save_hf_checkpoint(
            student,
            checkpoint_path,
            stage="opd",
            step=args.steps,
            extra={
                "teacher_checkpoint": str(args.teacher_checkpoint),
                "teacher_weights_sha256": teacher_weights_before,
                "vocab_sha256": alignment_cfg.vocab_sha256,
                "student_device": str(student_device),
                "teacher_device": str(teacher_device),
                "placement_mode": placement_mode,
            },
        )
    else:
        checkpoint_path = args.output / "checkpoint.pt"
        torch.save(
            serialize_model_checkpoint(
                student,
                stage="opd",
                step=args.steps,
                extra={
                    "teacher_checkpoint": str(args.teacher_checkpoint),
                    "teacher_weights_sha256": teacher_weights_before,
                    "vocab_sha256": alignment_cfg.vocab_sha256,
                    "student_device": str(student_device),
                    "teacher_device": str(teacher_device),
                    "placement_mode": placement_mode,
                },
            ),
            checkpoint_path,
        )
        student_ckpt_ref = CheckpointRef(
            backend="torch",
            format="pt",
            path=str(checkpoint_path),
            step=args.steps,
            sha256=file_sha256(checkpoint_path),
            metadata={
                "arch": student_arch,
                "stage": "opd",
                "parameters": student.num_parameters(),
            },
        )

    # Update final student contract with saved checkpoint & final weights fingerprint.
    final_student_endpoint = ModelEndpointConfig(
        path=str(checkpoint_path),
        checkpoint_ref=student_ckpt_ref,
        init_checkpoint_ref=student_init_ref,
        arch=student_arch,
        model_config=_serialize_model_config(student),
        parameters=student.num_parameters(),
        frozen=False,
        weights_sha256=model_weights_sha256(student),
        device=str(student_device),
    )

    elapsed_seconds = time.monotonic() - start_time
    contracts_payload = {
        "teacher": teacher_endpoint.to_dict(),
        "student": final_student_endpoint.to_dict(),
        "trajectory_source": trajectory_cfg.to_dict(),
        "tokenizer_alignment": alignment_cfg.to_dict(),
        "distillation_loss": loss_cfg.to_dict(),
    }

    extra_fields: dict[str, Any] = {
        "teacher_weights_unchanged": True,
        "student_trajectories": total_student_trajectories,
        "teacher_trajectories": total_teacher_trajectories,
        "replay_trajectories": total_replay_trajectories,
        "prompt_only_train_data": prompt_only_train_data,
        "replay_data": str(replay_data_path) if replay_data_path is not None else None,
        "replay_fraction": replay_fraction,
        "student_device": str(student_device),
        "teacher_device": str(teacher_device),
        "placement_mode": placement_mode,
        "amp": requested_amp,
        "grad_accum_steps": grad_accum_steps,
        "lr_schedule": lr_schedule,
        "warmup_steps": warmup_steps,
        "gradient_checkpointing": gradient_checkpointing,
        "loss_chunk_size": loss_chunk_size,
    }
    if peak_memory_mb is not None:
        extra_fields["peak_memory_mb"] = peak_memory_mb
        extra_fields["peak_memory_by_device_mb"] = peak_memory_by_device_mb

    run_summary = RunSummary(
        schema_version=SCHEMA_VERSION,
        backend="torch",
        stage="opd",
        status="completed",
        steps=args.steps,
        metrics={
            "initial_valid_loss": initial_eval["valid_loss"],
            "valid_loss": final_eval["valid_loss"],
            "initial_valid_kl_loss": initial_eval["valid_kl_loss"],
            "valid_kl_loss": final_eval["valid_kl_loss"],
            "teacher_valid_loss": final_eval["teacher_valid_loss"],
            "initial_train_kl_loss": train_kl_history[0],
            "final_train_kl_loss": train_kl_history[-1],
            "final_teacher_nll": float(last_train_stats["teacher_nll"]),
            "final_student_nll": float(last_train_stats["student_nll"]),
        },
        tokens={
            "train_token_slots": args.steps * args.batch_size * grad_accum_steps * args.seq_len,
            "supervised_tokens": total_supervised_tokens,
        },
        checkpoint=student_ckpt_ref,
        elapsed_seconds=elapsed_seconds,
        extra=extra_fields,
    )

    summary_payload: dict[str, Any] = {
        **run_summary.to_dict(),
        **contracts_payload,
        "student_device": str(student_device),
        "teacher_device": str(teacher_device),
        "placement_mode": placement_mode,
        "amp": requested_amp,
        "grad_accum_steps": grad_accum_steps,
        "lr_schedule": lr_schedule,
        "warmup_steps": warmup_steps,
        "gradient_checkpointing": gradient_checkpointing,
        "loss_chunk_size": loss_chunk_size,
    }
    if peak_memory_mb is not None:
        summary_payload["peak_memory_mb"] = peak_memory_mb
        summary_payload["peak_memory_by_device_mb"] = peak_memory_by_device_mb
    # Verify summary strictly conforms to unified RunSummary contract.
    validate_run_summary(summary_payload)
    _write_json(args.output / "summary.json", summary_payload)
    return summary_payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        run_opd(args)
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
        print(f"OPD error: {error}", file=sys.stderr)
        return 1
    print(f"OPD output: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
