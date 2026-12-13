"""Masked token-level distillation losses for On-Policy Distillation (OPD)."""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import torch
from torch import Tensor
from torch.nn import functional as F

from .config import VALID_OBJECTIVES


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
        `(batch_size, seq_len, vocab_size)` teacher logits (detached internally).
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
    if sft_alpha > 0.0 and labels is None:
        raise ValueError("labels must be provided when sft_alpha > 0")
    if labels is not None:
        if labels.shape != student_logits.shape[:2]:
            raise ValueError(
                f"labels shape {tuple(labels.shape)} must match {student_logits.shape[:2]}"
            )
        if labels.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"labels must have integer dtype, got {labels.dtype}")

    supervised_tokens = int(mask.sum().item())
    if supervised_tokens == 0:
        # Return a finite zero loss tied to student_logits so backward() yields
        # all-zero finite gradients and never divides by zero to produce NaN.
        zero_loss = student_logits.sum() * 0.0
        return zero_loss, {
            "total_loss": 0.0,
            "kl_loss": 0.0,
            "sft_loss": 0.0,
            "teacher_nll": 0.0,
            "student_nll": 0.0,
            "supervised_tokens": 0,
        }

    # Select only masked positions so unmasked tokens cannot influence loss or grads.
    s_logits = student_logits[mask].float()
    t_logits = teacher_logits[mask].detach().float()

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
    if labels is not None:
        target_tokens = labels[mask].long()
        if bool((target_tokens < 0).any()) or bool((target_tokens >= s_logits.size(-1)).any()):
            raise ValueError("masked labels contain out-of-range or ignored token ids")
        student_ce = F.cross_entropy(s_logits, target_tokens, reduction="mean")
        with torch.no_grad():
            teacher_ce = F.cross_entropy(t_logits, target_tokens, reduction="mean")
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


__all__ = ["distillation_loss"]
