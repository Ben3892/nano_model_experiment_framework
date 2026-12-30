"""Closed-form FP64 Ridge `down_proj` output compensation for uniform FFN pruning.

Supports:
  - B1 (`b1_shrink`): shrinkage toward truncated weights
      W_new^T = (G + lambda * I)^{-1} (C + lambda * W_sub^T)
  - B2 (`b2_zero`): zero-centered Ridge
      W_new^T = (G + lambda * I)^{-1} C
with spectral-adaptive damping `lambda = alpha * tr(G) / d_keep`, in both:
  - `independent`: single streaming FP64 pass over `calib_fit` on unpruned model
  - `sequential`: layer-by-layer covariate-shift-corrected fitting where upstream
    pruned + compensated MLP outputs feed into downstream layers.

Zero top-level optional dependencies (pure PyTorch) for pure-CPU CI compatibility.
"""
from __future__ import annotations

from contextlib import ExitStack
import math
from typing import Any, Mapping, Optional, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.experiment_data import IGNORE
from src.models.qwen35_surgery import channel_map, structure, transfer_mlp, transplant

VALID_RIDGE_MODES = frozenset({"b1_shrink", "b2_zero"})
VALID_FIT_STRATEGIES = frozenset({"independent", "sequential"})
DEFAULT_ALPHAS: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1)


class _StopAfterLayer(Exception):
    """Internal control-flow signal to short-circuit forward pass after target layer."""


def ridge_lambda(gram: Tensor, alpha: float) -> float:
    """Compute spectral-adaptive Ridge damping `alpha * tr(G) / d_keep` in FP64."""
    if gram.ndim != 2 or gram.shape[0] != gram.shape[1] or gram.shape[0] == 0:
        raise ValueError(f"gram must be a non-empty square 2D tensor, got {tuple(gram.shape)}")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or alpha < 0:
        raise ValueError(f"alpha must be finite and non-negative, got {alpha!r}")
    d_keep = gram.shape[0]
    trace_val = float(torch.diagonal(gram).to(torch.float64).sum().item())
    if trace_val < 0.0:
        trace_val = max(0.0, trace_val)
    return float(alpha) * trace_val / float(d_keep)


@torch.no_grad()
def solve_down_proj_ridge(
    gram: Tensor,
    cross: Tensor,
    w_sub: Tensor,
    *,
    alpha: float,
    mode: str = "b1_shrink",
    min_jitter: float = 1e-12,
) -> tuple[Tensor, dict[str, Any]]:
    """Solve closed-form FP64 Ridge for compensated `down_proj.weight` `(d_hidden, d_keep)`.

    Args:
        gram: `(K, K)` accumulated `H_sub^T H_sub` (cast to FP64).
        cross: `(K, H)` accumulated `H_sub^T Y_orig` (cast to FP64).
        w_sub: `(H, K)` truncated `down_proj.weight[:, kept_ids]`.
        alpha: spectral-adaptive regularization strength.
        mode: `'b1_shrink'` (shrink toward `w_sub`) or `'b2_zero'` (zero-centered).
    """
    if mode not in VALID_RIDGE_MODES:
        raise ValueError(f"mode must be one of {sorted(VALID_RIDGE_MODES)}, got {mode!r}")
    if gram.ndim != 2 or gram.shape[0] != gram.shape[1]:
        raise ValueError(f"gram must be square (K, K), got {tuple(gram.shape)}")
    k_dim = gram.shape[0]
    if cross.ndim != 2 or cross.shape[0] != k_dim:
        raise ValueError(f"cross must have shape ({k_dim}, H), got {tuple(cross.shape)}")
    h_dim = cross.shape[1]
    if tuple(w_sub.shape) != (h_dim, k_dim):
        raise ValueError(f"w_sub must have shape ({h_dim}, {k_dim}), got {tuple(w_sub.shape)}")

    device = gram.device
    g64 = gram.to(device=device, dtype=torch.float64)
    g64 = 0.5 * (g64 + g64.T)
    c64 = cross.to(device=device, dtype=torch.float64)
    w_sub_t = w_sub.to(device=device, dtype=torch.float64).T  # (K, H)

    trace_g = float(torch.diagonal(g64).sum().item())
    if trace_g <= 0.0:
        w_out = w_sub_t.T.clone() if mode == "b1_shrink" else torch.zeros_like(w_sub_t.T)
        return w_out, {
            "mode": mode,
            "alpha": float(alpha),
            "lambda_val": 0.0,
            "trace_gram": trace_g,
            "cholesky_ok": True,
            "degenerate_zero_gram": True,
            "rel_weight_delta": 0.0 if mode == "b1_shrink" else 1.0,
            "quad_obj_delta": 0.0,
        }

    lam = ridge_lambda(g64, alpha)
    diag_floor = max(min_jitter * (trace_g / float(k_dim)), min_jitter)
    effective_lam = lam if lam > 0.0 else diag_floor

    idx = torch.arange(k_dim, device=device)
    lhs = g64.clone()
    lhs[idx, idx] += effective_lam

    if mode == "b1_shrink":
        # Solve (G + lam I) delta_X = C - G W_sub^T for optimal numerical precision,
        # which is algebraically identical to (G + lam I) X = C + lam W_sub^T.
        rhs = c64 - g64 @ w_sub_t
    else:
        rhs = c64

    cholesky_ok = True
    jitter_used = 0.0
    sol: Optional[Tensor] = None
    for attempt in range(4):
        try:
            chol = torch.linalg.cholesky(lhs)
            sol = torch.cholesky_solve(rhs, chol)
            break
        except RuntimeError:
            cholesky_ok = False
            bump = diag_floor * (10.0 ** attempt)
            lhs[idx, idx] += bump
            jitter_used += bump

    if sol is None:
        sol = torch.linalg.solve(lhs, rhs)

    x_new = (w_sub_t + sol) if mode == "b1_shrink" else sol
    if not torch.isfinite(x_new).all():
        raise RuntimeError(f"non-finite Ridge solution for mode={mode}, alpha={alpha}")

    # Quadratic loss delta relative to truncated baseline W_sub:
    # (||H X_new - Y||^2 - ||H X_sub - Y||^2) = tr(X_new^T G X_new - 2 X_new^T C) - tr(X_sub^T G X_sub - 2 X_sub^T C)
    quad_new = float((x_new * (g64 @ x_new) - 2.0 * x_new * c64).sum().item())
    quad_sub = float((w_sub_t * (g64 @ w_sub_t) - 2.0 * w_sub_t * c64).sum().item())
    w_sub_norm = float(w_sub_t.norm().item())
    rel_delta = float((x_new - w_sub_t).norm().item()) / max(w_sub_norm, 1e-12)

    return x_new.T, {
        "mode": mode,
        "alpha": float(alpha),
        "lambda_val": float(lam),
        "effective_lambda": float(effective_lam + jitter_used),
        "trace_gram": trace_g,
        "cholesky_ok": cholesky_ok,
        "degenerate_zero_gram": False,
        "rel_weight_delta": rel_delta,
        "quad_obj_delta": quad_new - quad_sub,
    }


def _iter_encoded_batches(
    adapter: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    seq_len: int = 384,
    batch_size: int = 8,
):
    device = next(adapter.parameters()).device
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        encoded = [adapter.encode_sft_example(row, seq_len) for row in chunk]
        x, y, attention = (torch.tensor(col, dtype=torch.long, device=device) for col in zip(*encoded))
        yield x, y, attention


@torch.no_grad()
def evaluate_gold_nll(
    adapter: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    seq_len: int = 384,
    batch_size: int = 8,
    amp_bf16: bool = True,
) -> tuple[float, list[tuple[float, int]]]:
    """Compute token-weighted gold CoT+EOS NLL and per-question `(nll_sum, count)` pairs."""
    adapter.eval()
    losses: list[tuple[float, int]] = []
    for x, y, attention in _iter_encoded_batches(adapter, rows, seq_len=seq_len, batch_size=batch_size):
        mask = y.ne(IGNORE)
        with torch.autocast("cuda", torch.bfloat16, enabled=bool(amp_bf16 and x.is_cuda)):
            logits = adapter.forward_masked_logits(x, mask, attention)
        targets = y[mask]
        ce = torch.cat([
            F.cross_entropy(l.float(), t, reduction="none")
            for l, t in zip(logits.split(128), targets.split(128), strict=True)
        ])
        counts = mask.sum(1).tolist()
        losses.extend((float(part.sum().item()), int(part.numel())) for part in ce.split(counts))
        del logits
    total_tokens = sum(n for _, n in losses)
    if total_tokens <= 0:
        raise ValueError("no supervised gold tokens found")
    mean_nll = sum(s for s, _ in losses) / float(total_tokens)
    return mean_nll, losses


@torch.no_grad()
def compute_channel_importance(
    adapter: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    seq_len: int = 384,
    batch_size: int = 8,
    amp_bf16: bool = True,
) -> tuple[Tensor, float, int]:
    """Accumulate FP64 gated-activation energy * ||W_down||_2^2 on valid response+EOS tokens."""
    adapter.eval()
    layers = adapter.model.model.layers
    n_layers = len(layers)
    d_inter = int(adapter.model.config.intermediate_size)
    device = next(adapter.parameters()).device
    energy = torch.zeros(n_layers, d_inter, device=device, dtype=torch.float64)
    losses: list[tuple[float, int]] = []

    for x, y, attention in _iter_encoded_batches(adapter, rows, seq_len=seq_len, batch_size=batch_size):
        mask = y.ne(IGNORE)
        with ExitStack() as hooks, torch.autocast("cuda", torch.bfloat16, enabled=bool(amp_bf16 and x.is_cuda)):
            for i, block in enumerate(layers):
                def _hook(_mod, args, index=i, m=mask):
                    h = args[0][m].to(torch.float64)
                    energy[index].add_(h.square().sum(0))
                hooks.enter_context(block.mlp.down_proj.register_forward_pre_hook(_hook))
            logits = adapter.forward_masked_logits(x, mask, attention)
        targets = y[mask]
        ce = torch.cat([
            F.cross_entropy(l.float(), t, reduction="none")
            for l, t in zip(logits.split(128), targets.split(128), strict=True)
        ])
        counts = mask.sum(1).tolist()
        losses.extend((float(part.sum().item()), int(part.numel())) for part in ce.split(counts))
        del logits

    scores = torch.stack([
        energy[i] * block.mlp.down_proj.weight.detach().to(torch.float64).square().sum(0)
        for i, block in enumerate(layers)
    ])
    total_tokens = sum(n for _, n in losses)
    mean_nll = sum(s for s, _ in losses) / float(total_tokens)
    return scores.cpu(), mean_nll, total_tokens


@torch.no_grad()
def accumulate_independent_stats(
    adapter: Any,
    rows: Sequence[Mapping[str, Any]],
    channel_ids: Sequence[Sequence[int]],
    *,
    seq_len: int = 384,
    batch_size: int = 8,
    amp_bf16: bool = True,
    stats_device: Optional[torch.device | str] = None,
) -> dict[str, Any]:
    """Single FP64 streaming pass accumulating `(G^(l), C^(l))` for all layers simultaneously."""
    adapter.eval()
    body = adapter.model.model
    layers = body.layers
    if len(channel_ids) != len(layers):
        raise ValueError(f"expected {len(layers)} channel index lists, got {len(channel_ids)}")

    model_device = next(adapter.parameters()).device
    acc_dev = model_device if stats_device is None else torch.device(stats_device)
    d_hidden = int(adapter.model.config.hidden_size)

    kept_tensors = [torch.tensor(ids, dtype=torch.long, device=model_device) for ids in channel_ids]
    w_down_t_f64 = [
        block.mlp.down_proj.weight.detach().to(device=model_device, dtype=torch.float64).T
        for block in layers
    ]
    grams = [torch.zeros(len(ids), len(ids), device=acc_dev, dtype=torch.float64) for ids in channel_ids]
    crosses = [torch.zeros(len(ids), d_hidden, device=acc_dev, dtype=torch.float64) for ids in channel_ids]
    total_tokens = 0

    for x, y, attention in _iter_encoded_batches(adapter, rows, seq_len=seq_len, batch_size=batch_size):
        mask = y.ne(IGNORE)
        total_tokens += int(mask.sum().item())
        with ExitStack() as hooks, torch.autocast("cuda", torch.bfloat16, enabled=bool(amp_bf16 and x.is_cuda)):
            for i, block in enumerate(layers):
                def _hook(_mod, args, index=i, m=mask):
                    h = args[0][m].to(torch.float64)
                    if h.numel() == 0:
                        return
                    h_sub = h.index_select(1, kept_tensors[index])
                    y_orig = h @ w_down_t_f64[index]
                    g_batch = h_sub.T @ h_sub
                    c_batch = h_sub.T @ y_orig
                    if acc_dev != h.device:
                        grams[index].add_(g_batch.to(acc_dev))
                        crosses[index].add_(c_batch.to(acc_dev))
                    else:
                        grams[index].add_(g_batch)
                        crosses[index].add_(c_batch)
                hooks.enter_context(block.mlp.down_proj.register_forward_pre_hook(_hook))
            body(input_ids=x, attention_mask=attention, use_cache=False)

    return {
        "grams": grams,
        "crosses": crosses,
        "total_tokens": total_tokens,
        "channel_ids": [list(ids) for ids in channel_ids],
    }


@torch.no_grad()
def build_compensated_model(
    source_model: nn.Module,
    width: int,
    importance: Tensor,
    compensated_down_weights: Optional[Sequence[Tensor]] = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Construct uniform width-pruned Qwen3.5 model with optional compensated `down_proj` weights."""
    depth = int(source_model.config.num_hidden_layers)
    imp = importance.to(device=source_model.lm_head.weight.device)
    dst, record = transplant(source_model, depth, width, 0, imp)
    if compensated_down_weights is not None:
        if len(compensated_down_weights) != depth:
            raise ValueError(f"expected {depth} down_proj weights, got {len(compensated_down_weights)}")
        for i, (block, w_new) in enumerate(zip(dst.model.layers, compensated_down_weights, strict=True)):
            dst_w = block.mlp.down_proj.weight
            if tuple(w_new.shape) != tuple(dst_w.shape):
                raise ValueError(
                    f"layer {i} weight shape {tuple(w_new.shape)} != expected {tuple(dst_w.shape)}"
                )
            dst_w.copy_(w_new.to(device=dst_w.device, dtype=dst_w.dtype))
    structure(dst)
    return dst, record


@torch.no_grad()
def solve_independent_weights(
    source_model: nn.Module,
    stats: Mapping[str, Any],
    *,
    alpha: float,
    mode: str,
) -> tuple[list[Tensor], list[dict[str, Any]]]:
    """Solve compensated `down_proj` weights for all layers from independent `(G, C)` stats."""
    layers = source_model.model.layers
    grams = stats["grams"]
    crosses = stats["crosses"]
    channel_ids = stats["channel_ids"]
    weights: list[Tensor] = []
    diags: list[dict[str, Any]] = []
    for i, block in enumerate(layers):
        orig_w = block.mlp.down_proj.weight.detach()
        ids_t = torch.tensor(channel_ids[i], dtype=torch.long, device=orig_w.device)
        w_sub = orig_w.index_select(1, ids_t)
        w_new, info = solve_down_proj_ridge(
            grams[i], crosses[i], w_sub, alpha=alpha, mode=mode
        )
        weights.append(w_new.to(device=orig_w.device, dtype=orig_w.dtype))
        diags.append({"layer": i, **info})
    return weights, diags


@torch.no_grad()
def solve_sequential_weights(
    adapter: Any,
    rows: Sequence[Mapping[str, Any]],
    channel_ids: Sequence[Sequence[int]],
    *,
    alpha: float,
    mode: str,
    seq_len: int = 384,
    batch_size: int = 8,
    amp_bf16: bool = True,
    layer0_gram_cross: Optional[tuple[Tensor, Tensor]] = None,
) -> tuple[list[Tensor], list[dict[str, Any]], int]:
    """Sequential covariate-shift-corrected Ridge fitting across layers `0..L-1`.

    At layer `l`, layers `0..l-1` have their pruned + compensated MLP installed,
    while layer `l` retains its original unpruned MLP so that `H_sub^(l)` and
    `Y_orig^(l) = H^(l) W_down_orig^(l)^T` reflect exact upstream covariate shift.
    Always restores `adapter` to its exact original unpruned MLPs before returning.
    """
    if mode not in VALID_RIDGE_MODES:
        raise ValueError(f"mode must be one of {sorted(VALID_RIDGE_MODES)}, got {mode!r}")
    adapter.eval()
    body = adapter.model.model
    layers = body.layers
    n_layers = len(layers)
    if len(channel_ids) != n_layers:
        raise ValueError(f"expected {n_layers} channel index lists, got {len(channel_ids)}")

    model_device = next(adapter.parameters()).device
    d_hidden = int(adapter.model.config.hidden_size)
    original_mlps = [block.mlp for block in layers]

    # Pre-encode all batches once so tokenization is not repeated 24 times.
    cached_batches = list(
        _iter_encoded_batches(adapter, rows, seq_len=seq_len, batch_size=batch_size)
    )
    total_tokens = sum(int(y.ne(IGNORE).sum().item()) for _, y, _ in cached_batches)

    weights: list[Tensor] = []
    diags: list[dict[str, Any]] = []

    try:
        for layer_idx in range(n_layers):
            block = layers[layer_idx]
            orig_mlp = original_mlps[layer_idx]
            orig_w = orig_mlp.down_proj.weight.detach()
            ids = list(channel_ids[layer_idx])
            ids_t = torch.tensor(ids, dtype=torch.long, device=model_device)
            k_dim = len(ids)

            if layer_idx == 0 and layer0_gram_cross is not None:
                gram, cross = layer0_gram_cross
            else:
                gram = torch.zeros(k_dim, k_dim, device=model_device, dtype=torch.float64)
                cross = torch.zeros(k_dim, d_hidden, device=model_device, dtype=torch.float64)
                w_down_t_f64 = orig_w.to(device=model_device, dtype=torch.float64).T

                for x, y, attention in cached_batches:
                    mask = y.ne(IGNORE)

                    def _capture_and_stop(_mod, args, m=mask):
                        h = args[0][m].to(torch.float64)
                        if h.numel() > 0:
                            h_sub = h.index_select(1, ids_t)
                            y_orig = h @ w_down_t_f64
                            gram.add_(h_sub.T @ h_sub)
                            cross.add_(h_sub.T @ y_orig)
                        raise _StopAfterLayer()

                    handle = orig_mlp.down_proj.register_forward_pre_hook(_capture_and_stop)
                    try:
                        with torch.autocast(
                            "cuda", torch.bfloat16, enabled=bool(amp_bf16 and x.is_cuda)
                        ):
                            body(input_ids=x, attention_mask=attention, use_cache=False)
                    except _StopAfterLayer:
                        pass
                    finally:
                        handle.remove()

            w_sub = orig_w.index_select(1, ids_t)
            w_new_f64, info = solve_down_proj_ridge(
                gram, cross, w_sub, alpha=alpha, mode=mode
            )
            w_new = w_new_f64.to(device=orig_w.device, dtype=orig_w.dtype)
            weights.append(w_new)
            diags.append({"layer": layer_idx, **info})

            # Install pruned + compensated MLP for downstream layers (unless last layer).
            if layer_idx + 1 < n_layers:
                with torch.device(model_device):
                    pruned_mlp = type(orig_mlp)(adapter.model.config, k_dim).to(dtype=orig_w.dtype)
                transfer_mlp(orig_mlp, pruned_mlp, ids_t)
                pruned_mlp.down_proj.weight.copy_(w_new)
                block.mlp = pruned_mlp.eval()
    finally:
        for block, orig_mlp in zip(layers, original_mlps, strict=True):
            block.mlp = orig_mlp

    return weights, diags, total_tokens


@torch.no_grad()
def evaluate_weights_on_calib_val(
    adapter: Any,
    val_rows: Sequence[Mapping[str, Any]],
    channel_ids: Sequence[Sequence[int]],
    down_weights: Sequence[Tensor],
    *,
    seq_len: int = 384,
    batch_size: int = 8,
    amp_bf16: bool = True,
) -> tuple[float, list[tuple[float, int]]]:
    """Evaluate a candidate set of pruned+compensated MLPs in-place, then restore original MLPs."""
    layers = adapter.model.model.layers
    original_mlps = [block.mlp for block in layers]
    model_device = next(adapter.parameters()).device
    try:
        for i, block in enumerate(layers):
            orig_mlp = original_mlps[i]
            orig_w = orig_mlp.down_proj.weight
            ids_t = torch.tensor(channel_ids[i], dtype=torch.long, device=model_device)
            with torch.device(model_device):
                pruned_mlp = type(orig_mlp)(adapter.model.config, len(channel_ids[i])).to(
                    dtype=orig_w.dtype
                )
            transfer_mlp(orig_mlp, pruned_mlp, ids_t)
            pruned_mlp.down_proj.weight.copy_(
                down_weights[i].to(device=model_device, dtype=orig_w.dtype)
            )
            block.mlp = pruned_mlp.eval()
        return evaluate_gold_nll(
            adapter, val_rows, seq_len=seq_len, batch_size=batch_size, amp_bf16=amp_bf16
        )
    finally:
        for block, orig_mlp in zip(layers, original_mlps, strict=True):
            block.mlp = orig_mlp


def compute_channel_maps(importance: Tensor, width: int) -> list[list[int]]:
    """Return sorted kept channel IDs per layer for uniform FFN width pruning."""
    if importance.ndim != 2:
        raise ValueError(f"importance must be 2D (L, D), got {tuple(importance.shape)}")
    return [channel_map(row, width).tolist() for row in importance]
