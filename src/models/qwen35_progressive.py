"""Temporary frozen LLLF group for a controlled Qwen3.5 depth transition."""
from __future__ import annotations

import math

import torch
from torch import nn

from src.models.qwen35_surgery import GROUP, structure


def gate_value(arm: str, step: int) -> float:
    if arm not in ("A", "B") or step < 1:
        raise ValueError("Expected arm A/B and a one-based optimizer step")
    if arm == "A" or step >= 16:
        return 0.0
    return (1.0 + math.cos(math.pi * (step - 1) / 15)) / 2


def _set_layers(model, layers):
    """Rebuild layer order and both kinds of cache slots without changing parameters."""
    model.model.layers = nn.ModuleList(layers)
    model.config.num_hidden_layers = len(layers)
    model.config.layer_types = GROUP * (len(layers) // len(GROUP))
    for i, block in enumerate(layers):
        mixer = block.linear_attn if hasattr(block, "linear_attn") else block.self_attn
        mixer.layer_idx = i


class FrozenGroup:
    """Temporarily reinsert four seed blocks in a compact student.

    The seed donates the blocks, so callers must discard the seed afterwards.
    Only the compact student has uniform FFN widths and can be serialized.
    """

    def __init__(self, student, seed, group: int):
        target, source = structure(student), structure(seed)
        self.start = group * len(GROUP)
        if (source["num_hidden_layers"] != target["num_hidden_layers"] + len(GROUP)
                or not 0 <= self.start <= target["num_hidden_layers"]
                or source["hidden_size"] != target["hidden_size"] or student is seed):
            raise ValueError("Incompatible student, seed or insertion group")
        self.model = student
        self.compact_structure = target
        self.blocks = seed.model.layers[self.start:self.start + len(GROUP)]
        self.blocks.requires_grad_(False)
        layers = list(student.model.layers)
        layers[self.start:self.start] = list(self.blocks)
        _set_layers(student, layers)
        self.z = 0.0
        self.handles = []
        self.calls = {}
        for i, block in enumerate(self.blocks, self.start):
            attn = block.linear_attn.out_proj if hasattr(block, "linear_attn") else block.self_attn.o_proj
            for branch, proj in (("attention", attn), ("mlp", block.mlp.down_proj)):
                name = f"{i}.{branch}"
                self.handles.append(proj.register_forward_hook(self._scale(name)))

    def _scale(self, name):
        # Terminal projections, immediately before residual addition. Do not detach:
        # gradients through the frozen group are needed by preceding trainable layers.
        def hook(module, inputs, output):
            kind = "grad" if torch.is_grad_enabled() else "decode"
            key = f"{name}.{kind}"
            self.calls[key] = self.calls.get(key, 0) + 1
            return output * self.z
        return hook

    def set_gate(self, z: float):
        if not self.handles or not 0 <= z <= 1:
            raise ValueError("Invalid gate or group already removed")
        self.z = z
        self.calls.clear()

    def remove(self):
        if not self.handles or self.z != 0:
            raise ValueError("Close the active gate before removing the group")
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        layers = list(self.model.model.layers)
        del layers[self.start:self.start + len(GROUP)]
        _set_layers(self.model, layers)
        if structure(self.model) != self.compact_structure:
            raise ValueError("Compact layout or tied weights changed")
