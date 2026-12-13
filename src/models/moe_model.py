"""Sparse Mixture-of-Experts (MoE) decoder-only GPT language model.

Architecture:

    token embedding + position embedding
                    ↓
       N × MoETransformerBlock
           (Pre-Norm Causal Self-Attention with optional KV Cache
            + Pre-Norm Sparse Top-K SwiGLU MoE FFN)
                    ↓
              final RMSNorm
                    ↓
                 LM head

Each `SparseMoEFeedForward` layer routes every token to its top-k experts via
`TopKRouter`, executes each expert strictly on the subset of tokens assigned to
it (true sparse dispatch), aggregates weighted expert outputs, and computes a
differentiable Switch-Transformer load-balancing auxiliary loss.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .dense_model import RMSNorm

KVCacheLayer = Tuple[Tensor, Tensor]
PastKeyValues = Tuple[KVCacheLayer, ...]


@dataclass
class MoEGPTConfig:
    """Configuration for `MoEGPT`."""

    vocab_size: int = 50_304
    max_seq_len: int = 1_024
    num_layers: int = 6
    num_heads: int = 6
    hidden_size: int = 384
    intermediate_size: Optional[int] = None
    num_experts: int = 4
    top_k_experts: int = 2
    aux_loss_coef: float = 0.01
    dropout: float = 0.0
    bias: bool = False
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.intermediate_size is None:
            self.intermediate_size = 4 * self.hidden_size

        positive_int_fields = {
            "vocab_size": self.vocab_size,
            "max_seq_len": self.max_seq_len,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_experts": self.num_experts,
            "top_k_experts": self.top_k_experts,
        }
        for name, value in positive_int_fields.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

        if self.hidden_size % self.num_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by num_heads ({self.num_heads})"
            )
        if not 1 <= self.top_k_experts <= self.num_experts:
            raise ValueError(
                f"top_k_experts ({self.top_k_experts}) must satisfy 1 <= top_k_experts <= num_experts ({self.num_experts})"
            )
        if (
            isinstance(self.aux_loss_coef, bool)
            or not isinstance(self.aux_loss_coef, (int, float))
            or not math.isfinite(self.aux_loss_coef)
            or self.aux_loss_coef < 0.0
        ):
            raise ValueError(f"aux_loss_coef must be finite and >= 0, got {self.aux_loss_coef!r}")
        if (
            isinstance(self.dropout, bool)
            or not isinstance(self.dropout, (int, float))
            or not math.isfinite(self.dropout)
            or not 0.0 <= self.dropout < 1.0
        ):
            raise ValueError(f"dropout must be finite and in [0, 1), got {self.dropout!r}")
        if (
            isinstance(self.rms_norm_eps, bool)
            or not isinstance(self.rms_norm_eps, (int, float))
            or not math.isfinite(self.rms_norm_eps)
            or self.rms_norm_eps <= 0.0
        ):
            raise ValueError(f"rms_norm_eps must be finite and > 0, got {self.rms_norm_eps!r}")
        if (
            isinstance(self.init_std, bool)
            or not isinstance(self.init_std, (int, float))
            or not math.isfinite(self.init_std)
            or self.init_std <= 0.0
        ):
            raise ValueError(f"init_std must be finite and > 0, got {self.init_std!r}")


class TopKRouter(nn.Module):
    """Top-K gating router with Switch-Transformer load-balancing auxiliary loss."""

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        top_k: int,
        *,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}")
        if num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {num_experts}")
        if not 1 <= top_k <= num_experts:
            raise ValueError(f"top_k ({top_k}) must satisfy 1 <= top_k <= num_experts ({num_experts})")

        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(hidden_size, num_experts, bias=bias)

    def forward(
        self, hidden_states: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor, dict[str, Any]]:
        """Route flattened or 3D token representations to top-k experts.

        Returns `(top_k_indices, top_k_weights, aux_loss, router_stats)` where:
        - `top_k_indices`: `(num_tokens, top_k)` int64 expert indices
        - `top_k_weights`: `(num_tokens, top_k)` normalized gating weights
        - `aux_loss`: scalar differentiable load-balancing loss
          `num_experts * sum_i(fraction_routed_i * mean_prob_i)`
        - `router_stats`: detached dict with expert fractions and routing entropy
        """
        flat = hidden_states.reshape(-1, self.hidden_size)
        num_tokens = flat.size(0)

        router_logits = self.gate(flat)
        router_probs = F.softmax(router_logits.float(), dim=-1)

        top_k_probs, top_k_indices = torch.topk(router_probs, k=self.top_k, dim=-1)
        top_k_weights = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        # Switch-Transformer load-balancing loss: E * sum_i (f_i * P_i).
        # f_i is detached routing assignment fraction; P_i carries gradients to gate.
        one_hot = F.one_hot(top_k_indices, num_classes=self.num_experts).float()
        fraction_routed = one_hot.sum(dim=(0, 1)) / float(num_tokens * self.top_k)
        mean_prob = router_probs.mean(dim=0)
        aux_loss = float(self.num_experts) * torch.sum(fraction_routed.detach() * mean_prob)

        entropy = -(router_probs * router_probs.clamp_min(1e-12).log()).sum(dim=-1).mean()
        router_stats = {
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "expert_fractions": fraction_routed.detach().cpu().tolist(),
            "mean_router_probs": mean_prob.detach().cpu().tolist(),
            "router_entropy": float(entropy.detach().item()),
        }
        return (
            top_k_indices,
            top_k_weights.to(hidden_states.dtype),
            aux_loss,
            router_stats,
        )


class SwiGLUExpert(nn.Module):
    """Single SwiGLU feed-forward expert."""

    def __init__(self, config: MoEGPTConfig) -> None:
        super().__init__()
        assert config.intermediate_size is not None
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=config.bias
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=config.bias
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=config.bias
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        gated = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.dropout(self.down_proj(gated))


class SparseMoEFeedForward(nn.Module):
    """Sparse MoE FFN with top-k token dispatch across independent SwiGLU experts."""

    def __init__(self, config: MoEGPTConfig) -> None:
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.top_k_experts
        self.router = TopKRouter(
            config.hidden_size,
            config.num_experts,
            config.top_k_experts,
            bias=config.bias,
        )
        self.experts = nn.ModuleList(
            [SwiGLUExpert(config) for _ in range(config.num_experts)]
        )

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, dict[str, Any]]:
        batch_size, seq_len, hidden_size = x.shape
        flat_x = x.reshape(-1, hidden_size)
        top_k_indices, top_k_weights, aux_loss, router_stats = self.router(flat_x)

        output = torch.zeros_like(flat_x)
        for expert_idx, expert in enumerate(self.experts):
            token_mask = top_k_indices == expert_idx
            if not token_mask.any():
                continue
            token_positions, slot_positions = torch.where(token_mask)
            expert_input = flat_x.index_select(0, token_positions)
            expert_output = expert(expert_input)
            weights = top_k_weights[token_positions, slot_positions].unsqueeze(-1)
            output.index_add_(
                0, token_positions, (expert_output * weights).to(output.dtype)
            )

        return output.view(batch_size, seq_len, hidden_size), aux_loss, router_stats


class CausalSelfAttention(nn.Module):
    """Causal multi-head self-attention with optional incremental KV Cache."""

    def __init__(self, config: MoEGPTConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_size // config.num_heads
        self.dropout = config.dropout

        self.qkv_proj = nn.Linear(
            config.hidden_size, 3 * config.hidden_size, bias=config.bias
        )
        self.out_proj = nn.Linear(
            config.hidden_size, config.hidden_size, bias=config.bias
        )
        self.residual_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: Tensor,
        *,
        past_key_value: Optional[KVCacheLayer] = None,
        use_cache: bool = False,
    ) -> Tuple[Tensor, Optional[KVCacheLayer]]:
        batch_size, seq_len, hidden_size = x.shape

        qkv = self.qkv_proj(x).view(
            batch_size, seq_len, 3, self.num_heads, self.head_dim
        )
        query, key, value = qkv.unbind(dim=2)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        past_len = 0
        if past_key_value is not None:
            past_key, past_value = past_key_value
            past_len = past_key.size(2)
            key = torch.cat((past_key, key), dim=2)
            value = torch.cat((past_value, value), dim=2)

        present = (key, value) if use_cache else None
        total_len = key.size(2)
        dropout_p = self.dropout if self.training else 0.0

        if hasattr(F, "scaled_dot_product_attention"):
            if past_len == 0:
                attended = F.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=None,
                    dropout_p=dropout_p,
                    is_causal=seq_len > 1,
                )
            elif seq_len == 1:
                attended = F.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=None,
                    dropout_p=dropout_p,
                    is_causal=False,
                )
            else:
                q_positions = torch.arange(past_len, total_len, device=x.device).unsqueeze(1)
                k_positions = torch.arange(total_len, device=x.device).unsqueeze(0)
                attn_mask = k_positions <= q_positions
                attended = F.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=attn_mask,
                    dropout_p=dropout_p,
                    is_causal=False,
                )
        else:  # pragma: no cover - PyTorch < 2.0 fallback
            scores = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if seq_len > 1:
                q_positions = torch.arange(past_len, total_len, device=x.device).unsqueeze(1)
                k_positions = torch.arange(total_len, device=x.device).unsqueeze(0)
                causal_mask = k_positions <= q_positions
                scores = scores.masked_fill(~causal_mask, float("-inf"))
            attention_weights = F.softmax(scores, dim=-1)
            attention_weights = F.dropout(
                attention_weights, p=self.dropout, training=self.training
            )
            attended = attention_weights @ value

        attended = attended.transpose(1, 2).contiguous().view(
            batch_size, seq_len, hidden_size
        )
        return self.residual_dropout(self.out_proj(attended)), present


class MoETransformerBlock(nn.Module):
    """Pre-Norm decoder block combining CausalSelfAttention and SparseMoEFeedForward."""

    def __init__(self, config: MoEGPTConfig) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attention = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.ffn = SparseMoEFeedForward(config)

    def forward(
        self,
        x: Tensor,
        *,
        past_key_value: Optional[KVCacheLayer] = None,
        use_cache: bool = False,
    ) -> Tuple[Tensor, Tensor, dict[str, Any], Optional[KVCacheLayer]]:
        attn_out, present = self.attention(
            self.attention_norm(x),
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        x = x + attn_out
        ffn_out, aux_loss, router_stats = self.ffn(self.ffn_norm(x))
        x = x + ffn_out
        return x, aux_loss, router_stats, present


class MoEGPT(nn.Module):
    """Sparse Mixture-of-Experts decoder-only GPT language model."""

    def __init__(self, config: MoEGPTConfig) -> None:
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.hidden_size)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [MoETransformerBlock(config) for _ in range(config.num_layers)]
        )
        self.final_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)
        self._scale_residual_projections()

        self.last_aux_loss: Optional[Tensor] = None
        self.last_router_stats: list[dict[str, Any]] = []

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)

    def _scale_residual_projections(self) -> None:
        std = self.config.init_std / math.sqrt(2 * self.config.num_layers)
        for block in self.blocks:
            nn.init.normal_(block.attention.out_proj.weight, mean=0.0, std=std)
            for expert in block.ffn.experts:
                nn.init.normal_(expert.down_proj.weight, mean=0.0, std=std)

    def forward(
        self,
        input_ids: Tensor,
        *,
        return_aux_loss: bool = False,
        past_key_values: Optional[Sequence[KVCacheLayer]] = None,
        use_cache: bool = False,
    ) -> Any:
        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must be a 2D tensor of shape (batch_size, sequence_length)"
            )
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must have integer dtype (int32 or int64)")

        _, seq_len = input_ids.shape
        if seq_len == 0:
            raise ValueError("sequence_length must be greater than 0")

        past_len = 0
        if past_key_values is not None:
            if len(past_key_values) != len(self.blocks):
                raise ValueError(
                    f"past_key_values length ({len(past_key_values)}) must match num_layers ({len(self.blocks)})"
                )
            past_len = past_key_values[0][0].size(2)

        if past_len + seq_len > self.config.max_seq_len:
            raise ValueError(
                f"total sequence length {past_len + seq_len} exceeds max_seq_len={self.config.max_seq_len}"
            )

        positions = torch.arange(past_len, past_len + seq_len, device=input_ids.device)
        hidden_states = self.token_embedding(input_ids) + self.position_embedding(positions)
        hidden_states = self.embedding_dropout(hidden_states)

        aux_losses: list[Tensor] = []
        router_stats: list[dict[str, Any]] = []
        present_key_values: list[KVCacheLayer] = []

        for layer_idx, block in enumerate(self.blocks):
            layer_past = past_key_values[layer_idx] if past_key_values is not None else None
            hidden_states, layer_aux_loss, layer_stats, layer_present = block(
                hidden_states,
                past_key_value=layer_past,
                use_cache=use_cache,
            )
            aux_losses.append(layer_aux_loss)
            router_stats.append({"layer": layer_idx, **layer_stats})
            if use_cache:
                assert layer_present is not None
                present_key_values.append(layer_present)

        mean_aux_loss = torch.stack(aux_losses).mean()
        self.last_aux_loss = mean_aux_loss
        self.last_router_stats = router_stats

        hidden_states = self.final_norm(hidden_states)
        logits = self.lm_head(hidden_states)

        if return_aux_loss and use_cache:
            return logits, mean_aux_loss, tuple(present_key_values)
        if return_aux_loss:
            return logits, mean_aux_loss
        if use_cache:
            return logits, tuple(present_key_values)
        return logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        max_token_id: Optional[int] = None,
        use_cache: bool = True,
    ) -> Tensor:
        """Autoregressively generate tokens with optional KV Cache, EOS early stop, and vocab mask."""
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError("input_ids must be a non-empty 2D tensor")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be a non-negative integer, got {max_new_tokens!r}")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or temperature < 0.0
        ):
            raise ValueError(f"temperature must be finite and >= 0, got {temperature!r}")
        if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0):
            raise ValueError(f"top_k must be a positive integer or None, got {top_k!r}")
        if max_token_id is not None and (
            isinstance(max_token_id, bool)
            or not isinstance(max_token_id, int)
            or not 0 <= max_token_id < self.config.vocab_size
        ):
            raise ValueError(
                f"max_token_id must be in [0, {self.config.vocab_size - 1}], got {max_token_id!r}"
            )
        if eos_token_id is not None and (
            isinstance(eos_token_id, bool)
            or not isinstance(eos_token_id, int)
            or not 0 <= eos_token_id < self.config.vocab_size
        ):
            raise ValueError(
                f"eos_token_id must be in [0, {self.config.vocab_size - 1}], got {eos_token_id!r}"
            )

        generated = input_ids
        if max_new_tokens == 0:
            return generated.clone()

        batch_size = generated.size(0)
        finished = (
            torch.zeros(batch_size, dtype=torch.bool, device=generated.device)
            if eos_token_id is not None
            else None
        )

        context = generated[:, -self.config.max_seq_len :]
        past_key_values: Optional[PastKeyValues] = None
        if use_cache:
            logits, past_key_values = self(context, use_cache=True)
        else:
            logits = self(context, use_cache=False)

        vocab_limit = max_token_id + 1 if max_token_id is not None else self.config.vocab_size

        for step_idx in range(max_new_tokens):
            next_logits = logits[:, -1, :]
            if max_token_id is not None:
                next_logits = next_logits.clone()
                next_logits[:, vocab_limit:] = float("-inf")

            if temperature == 0.0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                scaled_logits = next_logits / float(temperature)
                if top_k is not None:
                    k = min(top_k, vocab_limit)
                    threshold = torch.topk(scaled_logits, k, dim=-1).values[:, [-1]]
                    scaled_logits = scaled_logits.masked_fill(
                        scaled_logits < threshold, float("-inf")
                    )
                probabilities = F.softmax(scaled_logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)

            if eos_token_id is not None and finished is not None:
                next_token = torch.where(
                    finished.unsqueeze(1),
                    torch.full_like(next_token, eos_token_id),
                    next_token,
                )
                finished = finished | (next_token.squeeze(1) == eos_token_id)

            generated = torch.cat((generated, next_token), dim=1)

            if finished is not None and bool(finished.all()):
                break

            if step_idx + 1 < max_new_tokens:
                if use_cache and past_key_values is not None:
                    cache_len = past_key_values[0][0].size(2)
                    if cache_len + 1 <= self.config.max_seq_len:
                        logits, past_key_values = self(
                            next_token,
                            past_key_values=past_key_values,
                            use_cache=True,
                        )
                    else:
                        context = generated[:, -self.config.max_seq_len :]
                        logits, past_key_values = self(context, use_cache=True)
                else:
                    context = generated[:, -self.config.max_seq_len :]
                    logits = self(context, use_cache=False)

        return generated

    def num_parameters(self, exclude_position_embeddings: bool = False) -> int:
        """Total parameter count across all experts."""
        count = sum(parameter.numel() for parameter in self.parameters())
        if exclude_position_embeddings:
            count -= self.position_embedding.weight.numel()
        return count

    def active_parameters(self, exclude_position_embeddings: bool = False) -> int:
        """Parameters activated per single token (`top_k_experts` out of `num_experts`)."""
        total = self.num_parameters(
            exclude_position_embeddings=exclude_position_embeddings
        )
        inactive_experts = self.config.num_experts - self.config.top_k_experts
        if inactive_experts == 0:
            return total
        inactive_params = 0
        for block in self.blocks:
            per_expert = sum(p.numel() for p in block.ffn.experts[0].parameters())
            inactive_params += per_expert * inactive_experts
        return total - inactive_params


MoEConfig = MoEGPTConfig
MoEModel = MoEGPT

__all__ = [
    "MoEGPTConfig",
    "MoEConfig",
    "TopKRouter",
    "SwiGLUExpert",
    "SparseMoEFeedForward",
    "CausalSelfAttention",
    "MoETransformerBlock",
    "MoEGPT",
    "MoEModel",
]
