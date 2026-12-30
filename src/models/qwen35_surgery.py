"""Whole-block depth changes and synchronized SwiGLU channel maps for Qwen3.5 text."""
from __future__ import annotations

from copy import deepcopy

import torch

from src.contracts import manifest_sha256

GROUP = ["linear_attention"] * 3 + ["full_attention"]
CANDIDATES = {"original": (24, 3584), "shallow": (20, 4864), "deep": (28, 2560)}


def structure(model):
    """Describe a *text* model, including cache slots and shared weights."""
    cfg = model.config
    layers = model.model.layers
    layout = list(cfg.layer_types)
    if (cfg.model_type != "qwen3_5_text" or cfg.num_hidden_layers != len(layers)
            or len(layers) % 4 or layout != GROUP * (len(layers) // 4)):
        raise ValueError("Expected complete Qwen3.5 LLLF groups")
    if model.lm_head.weight is not model.model.embed_tokens.weight:
        raise ValueError("Expected tied embeddings")
    widths = getattr(cfg, "ffn_intermediate_sizes", [cfg.intermediate_size] * len(layers))
    if len(widths) != len(layers):
        raise ValueError("Invalid width count")
    for i, block in enumerate(layers):
        attn = block.linear_attn if layout[i] == "linear_attention" else block.self_attn
        shape = (widths[i], cfg.hidden_size)
        if (attn.layer_idx != i or block.mlp.down_proj.weight.shape != shape[::-1]
                or any(p.weight.shape != shape for p in (block.mlp.up_proj, block.mlp.gate_proj))):
            raise ValueError(f"Inconsistent dimensions or cache slot at layer {i}")
    desc = {k: getattr(cfg, k) for k in (
        "model_type", "hidden_size", "num_hidden_layers", "intermediate_size",
        "vocab_size", "num_attention_heads", "num_key_value_heads", "head_dim",
        "linear_key_head_dim", "linear_value_head_dim", "linear_num_key_heads",
        "linear_num_value_heads", "linear_conv_kernel_dim", "tie_word_embeddings", "layer_types",
    )}
    if hasattr(cfg, "ffn_intermediate_sizes"):
        desc["ffn_intermediate_sizes"] = list(widths)
    desc["parameters"] = sum(p.numel() for p in model.parameters())
    desc["sha256"] = manifest_sha256(desc)
    return desc


def layer_map(depth, target, group):
    if depth % 4 or target <= 0 or target - depth not in (-4, 0, 4) or not 0 <= group < depth // 4:
        raise ValueError("Expected identity or one whole group change")
    start = group * 4
    layers = list(range(depth))
    inserted = []
    if target < depth:
        del layers[start:start + 4]
    elif target > depth:
        layers[start + 4:start + 4] = layers[start:start + 4]
        inserted = list(range(start + 4, start + 8))
    return layers, inserted


def channel_map(importance, width):
    """Duplicate or retain the most important channels. Index ties favor lower IDs."""
    size = importance.numel()
    if importance.ndim != 1 or not 0 < width <= 2 * size or not torch.isfinite(importance).all():
        raise ValueError("Invalid channel importance or target width")
    original = torch.arange(size, device=importance.device)
    ranked = torch.argsort(importance, descending=True, stable=True)
    if width < size:
        return ranked[:width].sort().values
    return torch.cat([original, ranked[:width - size]])


@torch.no_grad()
def transfer_mlp(src, dst, indices):
    """Net2Wider with both SwiGLU inputs duplicated and output mass split."""
    for name in ("gate_proj", "up_proj"):
        getattr(dst, name).weight.copy_(getattr(src, name).weight.index_select(0, indices))
    down = src.down_proj.weight
    multiplicity = torch.bincount(indices, minlength=down.size(1))
    dst.down_proj.weight.copy_(down.index_select(1, indices) / multiplicity[indices])
    return int((multiplicity[indices] > 1).sum()) * down.size(0)


@torch.no_grad()
def transplant(src, depth, width, group, importance):
    """Construct new decoder blocks to ensure current indices in every hybrid cache."""
    before = structure(src)
    if "ffn_intermediate_sizes" in before:
        raise ValueError("Transplant requires a uniform source")
    cfg = deepcopy(src.config)
    mapping, inserted = layer_map(cfg.num_hidden_layers, depth, group)
    if tuple(importance.shape) != (cfg.num_hidden_layers, cfg.intermediate_size):
        raise ValueError("Need one score per source layer and FFN channel")
    model_cls = type(src)
    if isinstance(width, (list, tuple)):
        if (depth != cfg.num_hidden_layers or len(width) != depth
                or any(type(w) is not int or not 0 < w <= cfg.intermediate_size for w in width)):
            raise ValueError("Layerwise pruning requires one retained width per source layer")
        from .qwen35_layerwise import LayerwiseQwen35ForCausalLM
        model_cls = LayerwiseQwen35ForCausalLM
        widths = cfg.ffn_intermediate_sizes = list(width)
        cfg.intermediate_size = sum(widths) // depth  # nominal width for HF config
    else:
        widths = [width] * depth
        cfg.intermediate_size = width
    cfg.num_hidden_layers = depth
    cfg.layer_types = GROUP * (depth // 4)
    with torch.device(src.lm_head.weight.device):
        dst = model_cls(cfg).to(dtype=src.lm_head.weight.dtype)
    dst.model.embed_tokens.load_state_dict(src.model.embed_tokens.state_dict())
    dst.model.norm.load_state_dict(src.model.norm.state_dict())
    dst.tie_weights()
    channel_ids = []
    zeroed = rescaled = 0
    for i, j in enumerate(mapping):
        old, new = src.model.layers[j], dst.model.layers[i]
        for name, child in old.named_children():
            if name != "mlp":
                getattr(new, name).load_state_dict(child.state_dict(), strict=True)
        ids = channel_map(importance[j], widths[i])
        rescaled += transfer_mlp(old.mlp, new.mlp, ids)
        channel_ids.append(ids.tolist())
        if i in inserted:
            output = new.linear_attn.out_proj if hasattr(new, "linear_attn") else new.self_attn.o_proj
            for proj in (output, new.mlp.down_proj):
                proj.weight.zero_()
                zeroed += proj.weight.numel()

    after = structure(dst)
    # Unique source scalars retained, counting duplicated/split units only once.
    retained = before["parameters"]
    for j, block in enumerate(src.model.layers):
        if j not in mapping:
            retained -= sum(p.numel() for p in block.parameters())
        else:
            retained -= max(0, before["intermediate_size"] - widths[mapping.index(j)]) * 3 * cfg.hidden_size
    record = {
        "structure": after, "source_structure": before, "layer_sources": mapping,
        "zero_residual_layers": inserted, "channel_sources": channel_ids,
        "zeroed_parameters": zeroed, "rescaled_parameters": rescaled,
        "unchanged_target_fraction": 1 - (zeroed + rescaled) / after["parameters"],
        "retained_source_fraction": retained / before["parameters"],
    }
    record["mapping_sha256"] = manifest_sha256(record)
    return dst, record
