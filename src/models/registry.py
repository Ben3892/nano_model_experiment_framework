"""Unified model architecture registry and checkpoint loader."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Optional, Union

import torch
from torch import nn

from .dense_model import DenseGPT, DenseGPTConfig
from .hf_model import HFCausalLM, HFCausalLMConfig, is_hf_checkpoint_dir
from .moe_model import MoEGPT, MoEGPTConfig

ModelConfig = Union[DenseGPTConfig, MoEGPTConfig, HFCausalLMConfig]


class ModelSpec(NamedTuple):
    """Registered model class paired with its configuration dataclass."""

    model_cls: type[nn.Module]
    config_cls: type[Any]


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "dense": ModelSpec(DenseGPT, DenseGPTConfig),
    "hf": ModelSpec(HFCausalLM, HFCausalLMConfig),
    "moe": ModelSpec(MoEGPT, MoEGPTConfig),
}


def list_architectures() -> tuple[str, ...]:
    """Return all registered architecture names in sorted order."""
    return tuple(sorted(MODEL_REGISTRY.keys()))


def infer_arch_from_model(model: nn.Module) -> str:
    """Resolve the registered architecture name for a model instance."""
    for arch, spec in MODEL_REGISTRY.items():
        if isinstance(model, spec.model_cls):
            return arch
    raise ValueError(
        f"unregistered model class {type(model).__name__}; expected one of {list_architectures()}"
    )


def build_model(
    arch: str,
    config: Mapping[str, Any] | DenseGPTConfig | MoEGPTConfig | HFCausalLMConfig,
) -> nn.Module:
    """Instantiate a registered model from a config mapping or config dataclass."""
    if not isinstance(arch, str) or arch not in MODEL_REGISTRY:
        raise ValueError(
            f"unsupported model architecture {arch!r}; available: {list_architectures()}"
        )
    spec = MODEL_REGISTRY[arch]
    if isinstance(config, Mapping):
        cfg = spec.config_cls(**dict(config))
    elif isinstance(config, spec.config_cls):
        cfg = config
    else:
        raise TypeError(
            f"config for arch={arch!r} must be a mapping or {spec.config_cls.__name__}, "
            f"got {type(config).__name__}"
        )
    return spec.model_cls(cfg)


def serialize_model_checkpoint(
    model: nn.Module,
    *,
    stage: str,
    step: int,
    extra: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build a standard serializable Torch checkpoint dict with explicit `arch`."""
    arch = infer_arch_from_model(model)
    payload: dict[str, Any] = {
        "arch": arch,
        "stage": stage,
        "step": step,
        "model_config": asdict(model.config),
        "model": model.state_dict(),
    }
    if extra:
        payload.update(extra)
    return payload


def load_model_from_checkpoint(
    state: Mapping[str, Any] | Path | str,
    *,
    map_location: Any = "cpu",
    hf_dtype: str = "auto",
    hf_amp: str = "none",
    hf_frozen: bool = False,
    hf_use_kernels: bool = False,
) -> nn.Module:
    """Load a registered model from a checkpoint dict, `.pt` file, or HF directory.

    Backward compatible with legacy `checkpoint.pt` dicts that omit `"arch"`,
    which default to `"dense"`.
    """
    if isinstance(state, (str, Path)):
        path = Path(state)
        if is_hf_checkpoint_dir(path):
            device = map_location if isinstance(map_location, (torch.device, str)) else None
            return HFCausalLM.from_pretrained(
                path,
                dtype=hf_dtype,
                device=device,
                amp=hf_amp,
                frozen=hf_frozen,
                use_kernels=hf_use_kernels,
            )
        loaded = torch.load(path, map_location=map_location, weights_only=True)
    else:
        loaded = state

    if not isinstance(loaded, Mapping):
        raise ValueError(
            f"checkpoint state must be a mapping, got {type(loaded).__name__}"
        )

    arch = loaded["arch"] if "arch" in loaded else "dense"
    if "model_config" not in loaded or not isinstance(loaded["model_config"], Mapping):
        raise ValueError("checkpoint state missing valid 'model_config' mapping")
    if "model" not in loaded or not isinstance(loaded["model"], Mapping):
        raise ValueError("checkpoint state missing valid 'model' state_dict")

    model = build_model(arch, loaded["model_config"])
    model.load_state_dict(loaded["model"])
    return model


__all__ = [
    "ModelSpec",
    "MODEL_REGISTRY",
    "list_architectures",
    "infer_arch_from_model",
    "build_model",
    "serialize_model_checkpoint",
    "load_model_from_checkpoint",
]
