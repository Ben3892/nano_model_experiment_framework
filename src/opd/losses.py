"""Masked token-level distillation losses for On-Policy Distillation (OPD).

Provides memory-efficient chunked FP32 KL/JSD and cross-entropy losses over
pre-masked 2D `(num_tokens, vocab_size)` logits so large vocabularies (e.g.
Qwen3.5's 248,320 tokens) never materialize multiple full-sequence FP32 tensors
during forward or backward passes.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import torch
from torch import Tensor
from torch.nn import functional as F

from src.train import (
    DEFAULT_LOSS_CHUNK_SIZE,
    _ChunkedCrossEntropyFunction,
    chunked_cross_entropy,
)

from .config import VALID_OBJECTIVES


def _validate_chunk_size(chunk_size: Optional[int], num_tokens: int) -> int:
    if chunk_size is None:
        return max(1, num_tokens)
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive integer or None, got {chunk_size!r}")
    return int(chunk_size)


class _ChunkedKLDivFunction(torch.autograd.Function):
    """Exact chunked FP32 KL/JSD forward & analytic backward over `(N, V)` logits.

    Saves only the original-dtype `(N, V)` student/teacher logits (e.g. BF16) and
    recomputes chunked FP32 `log_softmax` on `chunk_size` rows at a time during
    backward, reducing distillation-loss VRAM by >10x on 248K-vocab models while
    matching PyTorch autograd to floating-point precision.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        student_logits: Tensor,
        teacher_logits: Tensor,
        objective: str,
        temperature: float,
        chunk_size: int,
    ) -> Tensor:
        n_tokens = int(student_logits.size(0))
        student_device = student_logits.device
        compute_dtype = (
            torch.float64 if student_logits.dtype == torch.float64 else torch.float32
        )
        inv_t = 1.0 / float(temperature)
        div_sum = torch.zeros((), device=student_device, dtype=compute_dtype)

        with torch.no_grad():
            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                s_chunk = student_logits[start:end].to(dtype=compute_dtype)
                t_chunk = teacher_logits[start:end].to(
                    device=student_device, dtype=compute_dtype
                )
                log_p_s = F.log_softmax(s_chunk * inv_t, dim=-1)
                log_p_t = F.log_softmax(t_chunk * inv_t, dim=-1)

                if objective == "reverse_kl":
                    p_s = log_p_s.exp()
                    div_chunk = (p_s * (log_p_s - log_p_t)).sum(dim=-1)
                elif objective == "forward_kl":
                    p_t = log_p_t.exp()
                    div_chunk = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
                else:
                    p_s = log_p_s.exp()
                    p_t = log_p_t.exp()
                    log_m = torch.logaddexp(log_p_s, log_p_t) - math.log(2.0)
                    kl_s_m = (p_s * (log_p_s - log_m)).sum(dim=-1)
                    kl_t_m = (p_t * (log_p_t - log_m)).sum(dim=-1)
                    div_chunk = 0.5 * (kl_s_m + kl_t_m)
                div_sum = div_sum + div_chunk.sum()

        kl_loss = (div_sum / float(n_tokens)) * (float(temperature) ** 2)
        ctx.save_for_backward(student_logits, teacher_logits)
        ctx.objective = objective
        ctx.temperature = float(temperature)
        ctx.chunk_size = int(chunk_size)
        return kl_loss

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> Tuple[Optional[Tensor], None, None, None, None]:  # type: ignore[override]
        student_logits, teacher_logits = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None

        n_tokens = int(student_logits.size(0))
        student_device = student_logits.device
        compute_dtype = (
            torch.float64 if student_logits.dtype == torch.float64 else torch.float32
        )
        temp = float(ctx.temperature)
        inv_t = 1.0 / temp
        objective = str(ctx.objective)
        chunk_size = int(ctx.chunk_size)

        # Chain rule: d/ds [ (T^2 / N) * D(s/T, t/T) ] = (T / N) * dD/dz_s.
        scale = grad_output.to(device=student_device, dtype=compute_dtype) * (
            temp / float(n_tokens)
        )
        grad_student = torch.empty_like(student_logits)

        with torch.no_grad():
            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                s_chunk = student_logits[start:end].to(dtype=compute_dtype)
                t_chunk = teacher_logits[start:end].to(
                    device=student_device, dtype=compute_dtype
                )
                log_p_s = F.log_softmax(s_chunk * inv_t, dim=-1)
                log_p_t = F.log_softmax(t_chunk * inv_t, dim=-1)
                p_s = log_p_s.exp()

                if objective == "reverse_kl":
                    # d/dz_s KL(p_S || p_T) = p_S * (log p_S - log p_T - KL(p_S || p_T))
                    diff = log_p_s - log_p_t
                    kl_tok = (p_s * diff).sum(dim=-1, keepdim=True)
                    g_chunk = scale * (p_s * (diff - kl_tok))
                elif objective == "forward_kl":
                    # d/dz_s KL(p_T || p_S) = p_S - p_T
                    p_t = log_p_t.exp()
                    g_chunk = scale * (p_s - p_t)
                else:
                    # d/dz_s JSD(p_S || p_T) = 0.5 * p_S * (log p_S - log M - KL(p_S || M))
                    log_m = torch.logaddexp(log_p_s, log_p_t) - math.log(2.0)
                    diff = log_p_s - log_m
                    kl_sm = (p_s * diff).sum(dim=-1, keepdim=True)
                    g_chunk = (0.5 * scale) * (p_s * (diff - kl_sm))

                grad_student[start:end] = g_chunk.to(dtype=student_logits.dtype)

        return grad_student, None, None, None, None


def masked_distillation_loss(
    student_masked_logits: Tensor,
    teacher_masked_logits: Tensor,
    *,
    objective: str = "reverse_kl",
    temperature: float = 1.0,
    target_tokens: Optional[Tensor] = None,
    sft_alpha: float = 0.0,
    chunk_size: Optional[int] = DEFAULT_LOSS_CHUNK_SIZE,
) -> Tuple[Tensor, dict[str, Any]]:
    """Compute chunked KL/JSD distillation loss on pre-masked 2D `(num_tokens, vocab)` logits.

    Automatically routes `teacher_masked_logits` and `target_tokens` onto
    `student_masked_logits.device` in chunks of `chunk_size` tokens so
    large-vocabulary / cross-device distillation never materializes full-batch
    FP32 `(N, V)` probability tensors.
    """
    if student_masked_logits.ndim != 2 or teacher_masked_logits.ndim != 2:
        raise ValueError(
            f"masked logits must be 2D (N, V), got {tuple(student_masked_logits.shape)} "
            f"and {tuple(teacher_masked_logits.shape)}"
        )
    if student_masked_logits.shape != teacher_masked_logits.shape:
        raise ValueError(
            f"masked logits shape mismatch: student={tuple(student_masked_logits.shape)} "
            f"!= teacher={tuple(teacher_masked_logits.shape)}"
        )
    if objective not in VALID_OBJECTIVES:
        raise ValueError(
            f"objective must be one of {sorted(VALID_OBJECTIVES)}, got {objective!r}"
        )
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0.0
    ):
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
    if (
        isinstance(sft_alpha, bool)
        or not isinstance(sft_alpha, (int, float))
        or not math.isfinite(sft_alpha)
        or sft_alpha < 0.0
    ):
        raise ValueError(f"sft_alpha must be finite and >= 0, got {sft_alpha!r}")
    if sft_alpha > 0.0 and target_tokens is None:
        raise ValueError("labels must be provided when sft_alpha > 0")
    if target_tokens is not None:
        if target_tokens.ndim != 1 or target_tokens.size(0) != student_masked_logits.size(0):
            raise ValueError(
                f"target_tokens shape {tuple(target_tokens.shape)} must match "
                f"({student_masked_logits.size(0)},)"
            )
        if target_tokens.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"target_tokens must have integer dtype, got {target_tokens.dtype}")

    supervised_tokens = int(student_masked_logits.size(0))
    effective_chunk = _validate_chunk_size(chunk_size, supervised_tokens)
    if supervised_tokens == 0:
        zero_loss = student_masked_logits.sum() * 0.0
        return zero_loss, {
            "total_loss": 0.0,
            "kl_loss": 0.0,
            "sft_loss": 0.0,
            "teacher_nll": 0.0,
            "student_nll": 0.0,
            "supervised_tokens": 0,
        }

    student_device = student_masked_logits.device
    teacher_detached = teacher_masked_logits.detach()
    kl_loss: Tensor = _ChunkedKLDivFunction.apply(
        student_masked_logits,
        teacher_detached,
        objective,
        float(temperature),
        effective_chunk,
    )

    compute_dtype = (
        torch.float64 if student_masked_logits.dtype == torch.float64 else torch.float32
    )
    sft_loss_tensor: Optional[Tensor] = None
    if target_tokens is not None:
        targets = target_tokens.to(device=student_device, dtype=torch.long)
        if bool((targets < 0).any()) or bool((targets >= student_masked_logits.size(-1)).any()):
            raise ValueError("masked labels contain out-of-range or ignored token ids")

        if sft_alpha > 0.0:
            sft_loss_tensor = _ChunkedCrossEntropyFunction.apply(
                student_masked_logits, targets, effective_chunk
            )
            student_nll = float(sft_loss_tensor.detach().item())
        else:
            s_ce_sum = 0.0
            with torch.no_grad():
                for start in range(0, supervised_tokens, effective_chunk):
                    end = min(start + effective_chunk, supervised_tokens)
                    s_chunk = student_masked_logits[start:end].detach().to(dtype=compute_dtype)
                    s_ce_sum += float(
                        F.cross_entropy(s_chunk, targets[start:end], reduction="sum").item()
                    )
            student_nll = s_ce_sum / float(supervised_tokens)

        t_ce_sum = 0.0
        with torch.no_grad():
            for start in range(0, supervised_tokens, effective_chunk):
                end = min(start + effective_chunk, supervised_tokens)
                t_chunk = teacher_detached[start:end].to(
                    device=student_device, dtype=compute_dtype
                )
                t_ce_sum += float(
                    F.cross_entropy(t_chunk, targets[start:end], reduction="sum").item()
                )
        teacher_nll = t_ce_sum / float(supervised_tokens)
    else:
        # Expected NLL under the unscaled student policy when explicit token targets are absent.
        s_nll_sum = 0.0
        t_nll_sum = 0.0
        with torch.no_grad():
            for start in range(0, supervised_tokens, effective_chunk):
                end = min(start + effective_chunk, supervised_tokens)
                s_chunk = student_masked_logits[start:end].detach().to(dtype=compute_dtype)
                t_chunk = teacher_detached[start:end].to(
                    device=student_device, dtype=compute_dtype
                )
                log_p_s_raw = F.log_softmax(s_chunk, dim=-1)
                log_p_t_raw = F.log_softmax(t_chunk, dim=-1)
                p_s_raw = log_p_s_raw.exp()
                s_nll_sum += float(-(p_s_raw * log_p_s_raw).sum().item())
                t_nll_sum += float(-(p_s_raw * log_p_t_raw).sum().item())
        student_nll = s_nll_sum / float(supervised_tokens)
        teacher_nll = t_nll_sum / float(supervised_tokens)

    total_loss = (
        kl_loss + float(sft_alpha) * sft_loss_tensor
        if sft_loss_tensor is not None
        else kl_loss
    )
    stats = {
        "total_loss": float(total_loss.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
        "sft_loss": (
            float(sft_loss_tensor.detach().item()) if sft_loss_tensor is not None else 0.0
        ),
        "teacher_nll": teacher_nll,
        "student_nll": student_nll,
        "supervised_tokens": supervised_tokens,
    }
    return total_loss, stats


def distillation_loss(
    student_logits: Tensor,
    teacher_logits: Tensor,
    mask: Tensor,
    *,
    objective: str = "reverse_kl",
    temperature: float = 1.0,
    labels: Optional[Tensor] = None,
    sft_alpha: float = 0.0,
    chunk_size: Optional[int] = DEFAULT_LOSS_CHUNK_SIZE,
) -> Tuple[Tensor, dict[str, Any]]:
    """Compute masked per-token KL/JSD distillation loss on response+EOS tokens.

    Parameters
    ----------
    student_logits:
        `(batch_size, seq_len, vocab_size)` student logits (differentiable).
    teacher_logits:
        `(batch_size, seq_len, vocab_size)` teacher logits (detached internally;
        may reside on a different device than `student_logits`).
    mask:
        `(batch_size, seq_len)` boolean mask selecting response + EOS positions.
    objective:
        `"reverse_kl"` (`KL(p_S || p_T)`), `"forward_kl"` (`KL(p_T || p_S)`), or
        `"jsd"` (Jensen-Shannon divergence).
    temperature:
        Positive temperature `T` applied to logits; KL is scaled by `T**2`.
    labels:
        Optional `(batch_size, seq_len)` integer token targets for NLL reporting
        and optional `sft_alpha * CE` supervision.
    sft_alpha:
        Non-negative weight for additive cross-entropy `sft_alpha * CE` on `mask`.
    chunk_size:
        Number of masked tokens processed per FP32 chunk (`None` disables chunking).

    Returns
    -------
    `(total_loss, stats)` where `stats` includes `kl_loss`, `teacher_nll`,
    `student_nll`, `supervised_tokens`, `sft_loss`, and `total_loss`.
    """
    if student_logits.ndim != 3 or teacher_logits.ndim != 3:
        raise ValueError(
            f"student_logits and teacher_logits must be 3D (B, T, V), got "
            f"{tuple(student_logits.shape)} and {tuple(teacher_logits.shape)}"
        )
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"logits shape mismatch: student={tuple(student_logits.shape)} "
            f"!= teacher={tuple(teacher_logits.shape)}"
        )
    if mask.ndim != 2 or mask.shape != student_logits.shape[:2]:
        raise ValueError(
            f"mask shape {tuple(mask.shape)} must match logits batch/seq {student_logits.shape[:2]}"
        )
    if mask.dtype != torch.bool:
        raise TypeError(f"mask must have dtype torch.bool, got {mask.dtype}")
    if labels is not None:
        if labels.shape != student_logits.shape[:2]:
            raise ValueError(
                f"labels shape {tuple(labels.shape)} must match {student_logits.shape[:2]}"
            )
        if labels.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"labels must have integer dtype, got {labels.dtype}")

    mask_s = mask.to(device=student_logits.device)
    supervised_tokens = int(mask_s.sum().item())
    if supervised_tokens == 0:
        # Validate scalar arguments even when mask is empty.
        _, empty_stats = masked_distillation_loss(
            student_logits.new_empty((0, student_logits.size(-1))),
            teacher_logits.new_empty((0, teacher_logits.size(-1))),
            objective=objective,
            temperature=temperature,
            target_tokens=labels.new_empty((0,)) if labels is not None else None,
            sft_alpha=sft_alpha,
            chunk_size=chunk_size,
        )
        # Return a finite zero loss tied to student_logits so backward() yields
        # all-zero finite gradients and never divides by zero to produce NaN.
        return student_logits.sum() * 0.0, empty_stats

    mask_t = mask.to(device=teacher_logits.device)
    s_masked = student_logits[mask_s]
    t_masked = teacher_logits[mask_t].detach()
    target_tokens = labels.to(device=student_logits.device)[mask_s] if labels is not None else None
    return masked_distillation_loss(
        s_masked,
        t_masked,
        objective=objective,
        temperature=temperature,
        target_tokens=target_tokens,
        sft_alpha=sft_alpha,
        chunk_size=chunk_size,
    )


__all__ = [
    "DEFAULT_LOSS_CHUNK_SIZE",
    "chunked_cross_entropy",
    "masked_distillation_loss",
    "distillation_loss",
]
