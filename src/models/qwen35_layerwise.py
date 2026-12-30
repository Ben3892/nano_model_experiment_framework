"""Rebuild physically pruned Qwen3.5 projections before HF tensor loading."""
from __future__ import annotations

try:
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5ForCausalLM,
        Qwen3_5MLP,
    )
except ImportError:  # pragma: no cover - optional HF dependency in pure-Torch CI
    Qwen3_5ForCausalLM = None  # type: ignore[assignment,misc]
    Qwen3_5MLP = None  # type: ignore[assignment,misc]


if Qwen3_5ForCausalLM is not None:

    class LayerwiseQwen35ForCausalLM(Qwen3_5ForCausalLM):
        def __init__(self, config):
            widths = config.ffn_intermediate_sizes
            if (
                not isinstance(widths, list)
                or len(widths) != config.num_hidden_layers
                or any(type(w) is not int or w <= 0 for w in widths)
            ):
                raise ValueError("Expected one positive FFN width per layer")
            super().__init__(config)
            for block, width in zip(self.model.layers, widths, strict=True):
                if width != config.intermediate_size:
                    block.mlp = Qwen3_5MLP(config, width)

else:

    class LayerwiseQwen35ForCausalLM:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "LayerwiseQwen35ForCausalLM requires 'transformers' with Qwen3.5 support."
            )

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            raise ImportError(
                "LayerwiseQwen35ForCausalLM requires 'transformers' with Qwen3.5 support."
            )
