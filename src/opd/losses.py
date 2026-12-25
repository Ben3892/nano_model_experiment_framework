"""Masked token-level distillation losses for On-Policy Distillation (OPD)."""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import torch
from torch import Tensor
from torch.nn import functional as F

from .config import VALID_OBJECTIVES


def masked_distillation_loss(
    student_masked_logits: Tensor,
    teacher_masked_logits: Tensor,
    *,
    objective: str = "reverse_kl",
    temperature: float = 1.0,
    target_tokens: Optional[Tensor] = None,
    sft_alpha: float = 0.0,
) -> Tuple[Tensor, dict[str, Any]]:
    """Compute KL/JSD distillation loss on pre-masked 2D `(num_tokens, vocab)` logits.

    Automatically routes `teacher_masked_logits` and `target_tokens` onto
    `student_masked_logits.device` so cross-device Teacher/Student distillation
    transfers only masked response positions and never triggers device mismatches.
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
    s_logits = student_masked_logits.float()
    t_logits = teacher_masked_logits.detach().to(device=student_device, dtype=torch.float32)

    inv_t = 1.0 / float(temperature)
    log_p_s = F.log_softmax(s_logits * inv_t, dim=-1)
    log_p_t = F.log_softmax(t_logits * inv_t, dim=-1)
    p_s = log_p_s.exp()
    p_t = log_p_t.exp()

    if objective == "reverse_kl":
        # KL(p_S || p_T) = sum_v p_S(v) * (log p_S(v) - log p_T(v))
        per_token_div = (p_s * (log_p_s - log_p_t)).sum(dim=-1)
    elif objective == "forward_kl":
        # KL(p_T || p_S) = sum_v p_T(v) * (log p_T(v) - log p_S(v))
        per_token_div = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
    else:
        # JSD(p_S || p_T) = 0.5 * KL(p_S || M) + 0.5 * KL(p_T || M), M = 0.5 * (p_S + p_T)
        log_m = torch.logaddexp(log_p_s, log_p_t) - math.log(2.0)
        kl_s_m = (p_s * (log_p_s - log_m)).sum(dim=-1)
        kl_t_m = (p_t * (log_p_t - log_m)).sum(dim=-1)
        per_token_div = 0.5 * (kl_s_m + kl_t_m)

    kl_loss = per_token_div.mean() * (float(temperature) ** 2)

    sft_loss_tensor: Optional[Tensor] = None
    if target_tokens is not None:
        targets = target_tokens.to(device=student_device, dtype=torch.long)
        if bool((targets < 0).any()) or bool((targets >= s_logits.size(-1)).any()):
            raise ValueError("masked labels contain out-of-range or ignored token ids")
        student_ce = F.cross_entropy(s_logits, targets, reduction="mean")
        with torch.no_grad():
            teacher_ce = F.cross_entropy(t_logits, targets, reduction="mean")
        student_nll = float(student_ce.detach().item())
        teacher_nll = float(teacher_ce.item())
        if sft_alpha > 0.0:
            sft_loss_tensor = student_ce
    else:
        # Expected NLL under the unscaled student policy when explicit token targets are absent.
        with torch.no_grad():
            log_p_s_raw = F.log_softmax(s_logits.detach(), dim=-1)
            log_p_t_raw = F.log_softmax(t_logits, dim=-1)
            p_s_raw = log_p_s_raw.exp()
            student_nll = float(-(p_s_raw * log_p_s_raw).sum(dim=-1).mean().item())
            teacher_nll = float(-(p_s_raw * log_p_t_raw).sum(dim=-1).mean().item())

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
    )


__all__ = ["masked_distillation_loss", "distillation_loss"]
