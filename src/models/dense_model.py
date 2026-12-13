"""一个小型、完整的稠密（Dense）decoder-only GPT 模型。

模型结构如下：

    token embedding + position embedding
                    ↓
     N × DenseTransformerBlock
                    ↓
              final RMSNorm
                    ↓
                 LM head

每个 DenseTransformerBlock 都使用 Pre-Norm 结构：先归一化，再依次执行
因果自注意力和稠密 SwiGLU 前馈网络，并在两个子层外添加残差连接。与 MoE
不同，每个 token 都经过同一组 FFN 参数，不包含路由器和专家选择。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class DenseGPTConfig:
    """Dense GPT 的结构和正则化配置。

    默认值刻意保持较小，便于在单卡或 CPU 上做教学实验。实际使用时至少应让
    ``vocab_size`` 与 tokenizer 的词表大小保持一致。
    """

    vocab_size: int = 50_304
    max_seq_len: int = 1_024
    num_layers: int = 6
    num_heads: int = 6
    hidden_size: int = 384
    intermediate_size: Optional[int] = None
    dropout: float = 0.0
    bias: bool = False
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    init_std: float = 0.02

    def __post_init__(self) -> None:
        """补全派生配置，并尽早暴露不合法的超参数。"""
        if self.intermediate_size is None:
            self.intermediate_size = 4 * self.hidden_size

        positive_fields = {
            "vocab_size": self.vocab_size,
            "max_seq_len": self.max_seq_len,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
        }
        for name, value in positive_fields.items():
            if value <= 0:
                raise ValueError(f"{name} 必须大于 0，当前值为 {value}")

        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size 必须能被 num_heads 整除")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout 必须位于 [0, 1) 区间")
        if self.rms_norm_eps <= 0:
            raise ValueError("rms_norm_eps 必须大于 0")
        if self.init_std <= 0:
            raise ValueError("init_std 必须大于 0")


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization。

    归一化计算临时提升到 float32，以减小 fp16/bf16 下的数值误差；输出仍恢复
    为输入 dtype。
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: Tensor) -> Tensor:
        input_dtype = x.dtype
        normalized = x.float()
        normalized = normalized * torch.rsqrt(
            normalized.pow(2).mean(dim=-1, keepdim=True) + self.eps
        )
        # 参数可能仍是 float32（例如 autocast 场景），最后显式恢复输入 dtype。
        return (self.weight.float() * normalized).to(input_dtype)


class CausalSelfAttention(nn.Module):
    """带因果掩码的多头自注意力。

    因果掩码保证位置 ``t`` 只能读取位置 ``<= t`` 的 token，从而满足自回归
    语言模型的训练要求。PyTorch 2.0+ 会自动使用高效的 SDPA/Flash Attention
    内核；旧版本则回退到显式注意力实现。
    """

    def __init__(self, config: DenseGPTConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_size // config.num_heads
        self.dropout = config.dropout

        # 一次线性投影同时计算 Q、K、V，减少小算子的调用开销。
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
        past_key_value: Optional[tuple[Tensor, Tensor]] = None,
        use_cache: bool = False,
    ) -> Tensor | tuple[Tensor, tuple[Tensor, Tensor]]:
        batch_size, seq_len, hidden_size = x.shape

        qkv = self.qkv_proj(x).view(
            batch_size, seq_len, 3, self.num_heads, self.head_dim
        )
        query, key, value = qkv.unbind(dim=2)
        # (B, T, H, D) -> (B, H, T, D)，让注意力头成为独立批次维度。
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        past_len = 0
        if past_key_value is not None:
            past_key, past_value = past_key_value
            past_len = past_key.size(2)
            key = torch.cat((past_key, key), dim=2)
            value = torch.cat((past_value, value), dim=2)
        total_len = key.size(2)

        if hasattr(F, "scaled_dot_product_attention"):
            if past_len == 0:
                attended = F.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=None,
                    dropout_p=self.dropout if self.training else 0.0,
                    is_causal=True,
                )
            elif seq_len == 1:
                attended = F.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=None,
                    dropout_p=self.dropout if self.training else 0.0,
                    is_causal=False,
                )
            else:
                q_pos = torch.arange(past_len, total_len, device=x.device)
                k_pos = torch.arange(total_len, device=x.device)
                causal_mask = q_pos[:, None] >= k_pos[None, :]
                attended = F.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=causal_mask,
                    dropout_p=self.dropout if self.training else 0.0,
                    is_causal=False,
                )
        else:  # pragma: no cover - 仅供 PyTorch 2.0 以下版本使用
            scores = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_dim)
            q_pos = torch.arange(past_len, total_len, device=x.device)
            k_pos = torch.arange(total_len, device=x.device)
            causal_mask = q_pos[:, None] >= k_pos[None, :]
            scores = scores.masked_fill(~causal_mask, float("-inf"))
            attention_weights = F.softmax(scores, dim=-1)
            attention_weights = F.dropout(
                attention_weights, p=self.dropout, training=self.training
            )
            attended = attention_weights @ value

        # 重新拼接所有注意力头：(B, H, T, D) -> (B, T, C)。
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size, seq_len, hidden_size
        )
        output = self.residual_dropout(self.out_proj(attended))
        if use_cache:
            return output, (key, value)
        return output


class DenseFeedForward(nn.Module):
    """所有 token 共享同一组参数的稠密 SwiGLU 前馈网络。"""

    def __init__(self, config: DenseGPTConfig) -> None:
        super().__init__()
        intermediate_size = config.intermediate_size
        if intermediate_size is None:  # __post_init__ 已补全；用于静态类型收窄。
            raise ValueError("intermediate_size 不能为空")

        self.gate_proj = nn.Linear(
            config.hidden_size, intermediate_size, bias=config.bias
        )
        self.up_proj = nn.Linear(
            config.hidden_size, intermediate_size, bias=config.bias
        )
        self.down_proj = nn.Linear(
            intermediate_size, config.hidden_size, bias=config.bias
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        gated = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.dropout(self.down_proj(gated))


class DenseTransformerBlock(nn.Module):
    """由因果自注意力和稠密 FFN 组成的 Pre-Norm 解码器层。"""

    def __init__(self, config: DenseGPTConfig) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attention = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.ffn = DenseFeedForward(config)

    def forward(
        self,
        x: Tensor,
        past_key_value: Optional[tuple[Tensor, Tensor]] = None,
        use_cache: bool = False,
    ) -> Tensor | tuple[Tensor, tuple[Tensor, Tensor]]:
        # Pre-Norm + residual：深层网络通常比 Post-Norm 更容易稳定训练。
        if use_cache:
            attn_out, present = self.attention(
                self.attention_norm(x),
                past_key_value=past_key_value,
                use_cache=True,
            )
            x = x + attn_out
            x = x + self.ffn(self.ffn_norm(x))
            return x, present
        x = x + self.attention(
            self.attention_norm(x),
            past_key_value=past_key_value,
            use_cache=False,
        )
        x = x + self.ffn(self.ffn_norm(x))
        return x


class DenseGPT(nn.Module):
    """用于 next-token prediction 的小型稠密 GPT 语言模型。

    输入是形状 ``(batch_size, sequence_length)`` 的 token id，输出是形状
    ``(batch_size, sequence_length, vocab_size)`` 的未归一化 logits。损失计算
    留给训练代码处理，模型本身保持简单且易于复用。
    """

    def __init__(self, config: DenseGPTConfig) -> None:
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embedding = nn.Embedding(
            config.max_seq_len, config.hidden_size
        )
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [DenseTransformerBlock(config) for _ in range(config.num_layers)]
        )
        self.final_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False
        )

        # 词嵌入与输出分类器共享权重，可减少参数并常常改善语言建模效果。
        if config.tie_word_embeddings:
            self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)
        self._scale_residual_projections()

    def _init_weights(self, module: nn.Module) -> None:
        """采用 GPT 风格的正态分布初始化。"""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)

    def _scale_residual_projections(self) -> None:
        """按残差层数缩小输出投影初始化，避免残差流方差持续增长。"""
        std = self.config.init_std / math.sqrt(2 * self.config.num_layers)
        for block in self.blocks:
            nn.init.normal_(block.attention.out_proj.weight, mean=0.0, std=std)
            nn.init.normal_(block.ffn.down_proj.weight, mean=0.0, std=std)

    def forward(
        self,
        input_ids: Tensor,
        past_key_values: Optional[list[tuple[Tensor, Tensor]]] = None,
        use_cache: bool = False,
    ) -> Tensor | tuple[Tensor, list[tuple[Tensor, Tensor]]]:
        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids 必须是 (batch_size, sequence_length) 的二维张量"
            )
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids 必须包含整数 token id")

        _, seq_len = input_ids.shape
        if seq_len == 0:
            raise ValueError("sequence_length 必须大于 0")

        past_len = 0
        if past_key_values is not None:
            if len(past_key_values) != len(self.blocks):
                raise ValueError(
                    f"past_key_values 层数 {len(past_key_values)} 与模型层数 {len(self.blocks)} 不匹配"
                )
            past_len = past_key_values[0][0].size(2)

        total_len = past_len + seq_len
        if total_len > self.config.max_seq_len:
            raise ValueError(
                f"输入长度 {total_len} 超过 max_seq_len={self.config.max_seq_len}"
            )

        positions = torch.arange(past_len, total_len, device=input_ids.device)
        hidden_states = self.token_embedding(input_ids)
        hidden_states = hidden_states + self.position_embedding(positions)
        hidden_states = self.embedding_dropout(hidden_states)

        presents: list[tuple[Tensor, Tensor]] = []
        for idx, block in enumerate(self.blocks):
            layer_past = past_key_values[idx] if past_key_values is not None else None
            if use_cache:
                hidden_states, present = block(
                    hidden_states, past_key_value=layer_past, use_cache=True
                )
                presents.append(present)
            else:
                hidden_states = block(
                    hidden_states, past_key_value=layer_past, use_cache=False
                )

        hidden_states = self.final_norm(hidden_states)
        logits = self.lm_head(hidden_states)
        if use_cache:
            return logits, presents
        return logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        max_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        use_cache: bool = True,
    ) -> Tensor:
        """使用 KV Cache、EOS 早停、贪心或温度/top-k 采样自回归生成 token。"""
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens 不能小于 0")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature 必须为有限非负数")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k 必须大于 0")
        if max_token_id is not None and not 0 <= max_token_id < self.config.vocab_size:
            raise ValueError(
                f"max_token_id 必须位于 [0, {self.config.vocab_size - 1}] 区间"
            )
        if eos_token_id is not None and not 0 <= eos_token_id < self.config.vocab_size:
            raise ValueError(
                f"eos_token_id 必须位于 [0, {self.config.vocab_size - 1}] 区间"
            )

        if max_new_tokens == 0:
            return input_ids

        ended = (
            torch.zeros(input_ids.size(0), 1, dtype=torch.bool, device=input_ids.device)
            if eos_token_id is not None
            else None
        )
        past_key_values: Optional[list[tuple[Tensor, Tensor]]] = None

        for step in range(max_new_tokens):
            if use_cache:
                if step == 0:
                    context = input_ids[:, -self.config.max_seq_len :]
                    logits, past_key_values = self(context, use_cache=True)
                elif (
                    past_key_values is not None
                    and past_key_values[0][0].size(2) < self.config.max_seq_len
                ):
                    logits, past_key_values = self(
                        input_ids[:, -1:],
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                else:
                    # 上下文触及绝对位置嵌入上限，裁窗回退重算。
                    past_key_values = None
                    context = input_ids[:, -self.config.max_seq_len :]
                    logits = self(context, use_cache=False)
            else:
                context = input_ids[:, -self.config.max_seq_len :]
                logits = self(context, use_cache=False)

            next_token_logits = logits[:, -1, :]
            if max_token_id is not None:
                next_token_logits = next_token_logits[:, : max_token_id + 1]

            if temperature == 0:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            else:
                next_token_logits = next_token_logits / temperature
                if top_k is not None:
                    k = min(top_k, next_token_logits.size(-1))
                    threshold = torch.topk(next_token_logits, k).values[:, [-1]]
                    next_token_logits = next_token_logits.masked_fill(
                        next_token_logits < threshold, float("-inf")
                    )
                probabilities = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)

            if ended is not None:
                next_token = next_token.masked_fill(ended, eos_token_id)
                ended = ended | next_token.eq(eos_token_id)

            input_ids = torch.cat((input_ids, next_token), dim=1)
            if ended is not None and ended.all():
                break

        return input_ids

    def num_parameters(self, exclude_position_embeddings: bool = False) -> int:
        """返回参数量；可选不统计位置嵌入，便于比较不同上下文长度。"""
        count = sum(parameter.numel() for parameter in self.parameters())
        if exclude_position_embeddings:
            count -= self.position_embedding.weight.numel()
        return count


# 核心名称显式标明 Dense；兼容别名让已有 GPT/Transformer 调用无需修改。
DenseConfig = DenseGPTConfig
DenseModel = DenseGPT
GPTConfig = DenseGPTConfig
GPT = DenseGPT
TransformerConfig = DenseGPTConfig
Transformer = DenseGPT


__all__ = [
    "DenseGPTConfig",
    "DenseGPT",
    "DenseConfig",
    "DenseModel",
    "GPTConfig",
    "GPT",
    "TransformerConfig",
    "Transformer",
    "RMSNorm",
    "CausalSelfAttention",
    "DenseFeedForward",
    "DenseTransformerBlock",
]
