"""Unified HuggingFace CausalLM adapter for Pretrain, SFT, OPD, and RSI tracks.

This module wraps any HuggingFace `AutoModelForCausalLM` + `AutoTokenizer` pair
(such as `Qwen/Qwen3.5-0.8B-Base`) behind the same lightweight interface used by
`DenseGPT` and `MoEGPT`:

- Deterministic prompt / SFT / rollout encoding (`User: ...\nAssistant: `) so
  SFT training, OPD rollout + distillation, and RSI rollout + verification + SFT
  share identical token prefixes with zero template drift.
- Safe defaults for offline local loading (`use_kernels=False`, `pad_token_id`
  fallback to `eos_token_id`, `local_files_only=True` for local directories).
- Standard HuggingFace directory checkpointing paired with `nano_checkpoint.json`
  SHA-256 manifests and optional `trainer_state.pt` for exact `--resume-from`,
  seamlessly compatible with `CheckpointRef`, `RunSummary`, and `verl-opd`.
- Lazy `transformers` imports so pure-PyTorch CPU environments and CI remain
  importable even when `transformers` is not installed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
from typing import Any, Callable, Mapping, Optional, Sequence
import unicodedata

import torch
from torch import Tensor, nn

from ..contracts import SCHEMA_VERSION, CheckpointRef, file_sha256, manifest_sha256
from ..experiment_data import IGNORE

DEFAULT_PROMPT_PREFIX = "User: "
DEFAULT_PROMPT_SUFFIX = "\nAssistant: "
NANO_CHECKPOINT_META = "nano_checkpoint.json"
TRAINER_STATE_FILE = "trainer_state.pt"

_TOKENIZER_FILES = (
    "tokenizer_config.json",
    "tokenizer.json",
    "tokenizer.model",
    "spiece.model",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
)
_CORE_MODEL_CONFIG_FILES = (
    "config.json",
    "generation_config.json",
)
_VALID_HF_DTYPES = frozenset({"auto", "float32", "bfloat16", "float16"})
_TORCH_DTYPE_MAP = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def _import_transformers():
    try:
        import transformers
    except ImportError as error:
        raise ImportError(
            "HuggingFace CausalLM support (--arch hf) requires the 'transformers' package"
        ) from error
    return transformers


def _normalize_token_id(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, int) and not isinstance(item, bool):
                return int(item)
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    return None


def resolve_hf_dtype(
    dtype_choice: str = "auto",
    *,
    device: Optional[torch.device | str] = None,
    amp: str = "none",
    frozen: bool = False,
) -> Optional[torch.dtype]:
    """Resolve weight dtype for loading an HF CausalLM.

    - Explicit choices (`float32`, `bfloat16`, `float16`) are honored directly.
    - `auto`:
      - Frozen models (e.g. OPD teacher) on CUDA with `--amp bf16`/`fp16` use
        `bfloat16`/`float16` to cut VRAM in half with zero optimizer overhead.
      - Trainable models on CUDA with `--amp bf16`/`fp16` keep `float32` master
        weights for exact low-LR AdamW updates under autocast, while staying
        within ~10-15 GB VRAM for colocated 0.8B teacher+student on A800.
      - CPU / `--amp none` defaults to `float32`.
    """
    if dtype_choice not in _VALID_HF_DTYPES:
        raise ValueError(
            f"hf_dtype must be one of {sorted(_VALID_HF_DTYPES)}, got {dtype_choice!r}"
        )
    if dtype_choice != "auto":
        return _TORCH_DTYPE_MAP[dtype_choice]

    resolved_device = (
        torch.device(device) if isinstance(device, str) else device
    )
    if resolved_device is not None and resolved_device.type == "cuda":
        if frozen and amp == "bf16":
            return torch.bfloat16
        if frozen and amp == "fp16":
            return torch.float16
        return torch.float32
    return torch.float32


def is_hf_checkpoint_dir(path: Path | str) -> bool:
    """Return True if `path` looks like a local HuggingFace CausalLM directory."""
    root = Path(path)
    if not root.is_dir():
        return False
    config_file = root / "config.json"
    if not config_file.is_file() or config_file.stat().st_size == 0:
        return False
    has_weights = any(
        (root / name).is_file() and (root / name).stat().st_size > 0
        for name in (
            "model.safetensors",
            "model.safetensors.index.json",
            "pytorch_model.bin",
            "pytorch_model.bin.index.json",
        )
    )
    has_tokenizer = any(
        (root / name).is_file() and (root / name).stat().st_size > 0
        for name in (
            "tokenizer.json",
            "tokenizer_config.json",
            "tokenizer.model",
            "spiece.model",
            "vocab.json",
        )
    )
    return has_weights and has_tokenizer


def is_hf_model(model: Any) -> bool:
    """Return True if `model` is an `HFCausalLM` or implements its codec surface."""
    return isinstance(model, HFCausalLM) or (
        hasattr(model, "tokenizer")
        and getattr(model, "tokenizer", None) is not None
        and callable(getattr(model, "encode_prompt", None))
        and callable(getattr(model, "decode_tokens", None))
    )


def compute_hf_tokenizer_fingerprint(
    tokenizer: Any,
    *,
    model_vocab_size: Optional[int] = None,
) -> tuple[str, dict[str, Any]]:
    """Compute a deterministic SHA-256 over an HF tokenizer's vocab & special tokens."""
    if not callable(getattr(tokenizer, "get_vocab", None)):
        raise ValueError("HF tokenizer must implement get_vocab()")
    vocab = tokenizer.get_vocab()
    if not isinstance(vocab, Mapping) or not vocab:
        raise ValueError("HF tokenizer get_vocab() returned an empty or invalid mapping")

    eos_id = _normalize_token_id(getattr(tokenizer, "eos_token_id", None))
    pad_id = _normalize_token_id(getattr(tokenizer, "pad_token_id", None))
    bos_id = _normalize_token_id(getattr(tokenizer, "bos_token_id", None))
    raw_specials = getattr(tokenizer, "special_tokens_map", None) or {}
    specials: dict[str, Any] = {}
    if isinstance(raw_specials, Mapping):
        for key, value in sorted(raw_specials.items()):
            if isinstance(value, list):
                specials[str(key)] = [str(item) for item in value]
            elif value is not None:
                specials[str(key)] = str(value)

    digest = hashlib.sha256()
    header = {
        "encoding": "hf-tokenizer",
        "model_vocab_size": model_vocab_size,
        "tokenizer_len": len(vocab),
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
        "bos_token_id": bos_id,
        "special_tokens_map": specials,
    }
    digest.update(
        json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    digest.update(b"\x00")
    for token_id, token_str in sorted((int(idx), str(tok)) for tok, idx in vocab.items()):
        digest.update(f"{token_id}\t{token_str}\n".encode("utf-8"))

    sha_hex = digest.hexdigest()
    meta = {
        **header,
        "tokenizer_sha256": sha_hex,
    }
    return sha_hex, meta


def _collect_hf_manifest_files(directory: Path) -> dict[str, str]:
    root = directory.resolve()
    candidates: set[Path] = set()
    for name in (*_CORE_MODEL_CONFIG_FILES, *_TOKENIZER_FILES):
        target = root / name
        if target.is_file():
            candidates.add(target)

    for weight_name in ("model.safetensors", "pytorch_model.bin"):
        weight_file = root / weight_name
        if weight_file.is_file():
            candidates.add(weight_file)
        index_file = root / f"{weight_name}.index.json"
        if index_file.is_file():
            candidates.add(index_file)
            try:
                payload = json.loads(index_file.read_text(encoding="utf-8"))
                weight_map = payload.get("weight_map", {}) if isinstance(payload, dict) else {}
                if isinstance(weight_map, dict):
                    for shard in weight_map.values():
                        if isinstance(shard, str) and shard.strip():
                            shard_path = (root / shard).resolve()
                            if shard_path.is_relative_to(root) and shard_path.is_file():
                                candidates.add(shard_path)
            except (OSError, UnicodeError, json.JSONDecodeError):
                pass

    files_sha256: dict[str, str] = {}
    for target in sorted(candidates, key=lambda p: p.relative_to(root).as_posix()):
        rel = target.relative_to(root).as_posix()
        files_sha256[rel] = file_sha256(target)
    return files_sha256


def hf_checkpoint_manifest(directory: Path | str) -> dict[str, Any]:
    """Build or verify a deterministic SHA-256 manifest for an HF directory."""
    root = Path(directory).expanduser().resolve()
    if not is_hf_checkpoint_dir(root):
        raise ValueError(f"missing or incomplete HuggingFace checkpoint directory: {root}")
    files_sha256 = _collect_hf_manifest_files(root)
    digest = manifest_sha256(files_sha256)
    nano_meta: Optional[dict[str, Any]] = None
    meta_path = root / NANO_CHECKPOINT_META
    if meta_path.is_file():
        try:
            parsed = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                nano_meta = parsed
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError(f"invalid {meta_path}: {error}") from error
    return {
        "path": str(root),
        "sha256": digest,
        "files_sha256": files_sha256,
        "nano_checkpoint": nano_meta,
    }


def load_hf_trainer_state(directory: Path | str) -> dict[str, Any]:
    """Load optional `trainer_state.pt` saved alongside an HF checkpoint."""
    root = Path(directory).expanduser().resolve()
    state_path = root / TRAINER_STATE_FILE
    if not state_path.is_file():
        raise ValueError(f"HF checkpoint missing resume state: {state_path}")
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping):
        raise ValueError(f"invalid trainer state in {state_path}")
    return dict(state)


@dataclass
class HFCausalLMConfig:
    """Serializable configuration for an adapted HuggingFace CausalLM."""

    model_name_or_path: str
    vocab_size: int = 0
    max_seq_len: int = 0
    eos_token_id: int = 0
    pad_token_id: int = 0
    tokenizer_vocab_size: Optional[int] = None
    tokenizer_len: Optional[int] = None
    model_type: str = "causal_lm"
    architectures: tuple[str, ...] = ()
    dtype: str = "auto"
    use_kernels: bool = False
    local_files_only: bool = True
    prompt_prefix: str = DEFAULT_PROMPT_PREFIX
    prompt_suffix: str = DEFAULT_PROMPT_SUFFIX

    def __post_init__(self) -> None:
        if isinstance(self.model_name_or_path, Path):
            self.model_name_or_path = str(self.model_name_or_path)
        if not isinstance(self.model_name_or_path, str) or not self.model_name_or_path.strip():
            raise ValueError(
                f"model_name_or_path must be a non-empty string, got {self.model_name_or_path!r}"
            )
        if isinstance(self.architectures, list):
            self.architectures = tuple(str(item) for item in self.architectures)
        elif not isinstance(self.architectures, tuple):
            self.architectures = tuple(str(item) for item in self.architectures)
        if self.dtype not in _VALID_HF_DTYPES:
            raise ValueError(
                f"dtype must be one of {sorted(_VALID_HF_DTYPES)}, got {self.dtype!r}"
            )
        if not isinstance(self.use_kernels, bool):
            raise ValueError(f"use_kernels must be a bool, got {self.use_kernels!r}")
        if not isinstance(self.local_files_only, bool):
            raise ValueError(
                f"local_files_only must be a bool, got {self.local_files_only!r}"
            )


def _from_pretrained_with_compat(
    auto_model_cls: Any,
    model_name_or_path: str,
    *,
    torch_dtype: Optional[torch.dtype],
    use_kernels: bool,
    local_files_only: bool,
) -> nn.Module:
    """Load an HF CausalLM across Transformers 4.x and 5.x parameter conventions."""
    transformers = _import_transformers()
    base_kwargs: dict[str, Any] = {"local_files_only": local_files_only}

    # Check whether PreTrainedModel.from_pretrained inspects `use_kernels` (Transformers 5.x).
    pretrained_src = ""
    try:
        pretrained_src = inspect.getsource(transformers.PreTrainedModel.from_pretrained)
    except (OSError, TypeError):
        pretrained_src = ""
    supports_use_kernels = "use_kernels" in pretrained_src

    # Transformers 5.x prefers `dtype=...`; Transformers 4.x expects `torch_dtype=...`.
    dtype_keys = ("dtype", "torch_dtype") if torch_dtype is not None else (None,)
    kernel_options = (True, False) if supports_use_kernels else (False,)

    last_error: Optional[Exception] = None
    for pass_kernels in kernel_options:
        for dtype_key in dtype_keys:
            kwargs = dict(base_kwargs)
            if dtype_key is not None and torch_dtype is not None:
                kwargs[dtype_key] = torch_dtype
            if pass_kernels:
                kwargs["use_kernels"] = use_kernels
            try:
                return auto_model_cls.from_pretrained(model_name_or_path, **kwargs)
            except TypeError as error:
                last_error = error
                continue
    assert last_error is not None
    raise last_error


class HFCausalLM(nn.Module):
    """Adapter wrapping a HuggingFace CausalLM + Tokenizer with unified framework APIs."""

    def __init__(
        self,
        config: HFCausalLMConfig,
        *,
        model: Optional[nn.Module] = None,
        tokenizer: Optional[Any] = None,
        source_dir: Optional[Path | str] = None,
    ) -> None:
        super().__init__()
        if not isinstance(config, HFCausalLMConfig):
            raise TypeError(
                f"config must be an HFCausalLMConfig, got {type(config).__name__}"
            )

        if model is None or tokenizer is None:
            loaded = self.from_pretrained(
                config.model_name_or_path,
                dtype=config.dtype,
                use_kernels=config.use_kernels,
                local_files_only=config.local_files_only,
                prompt_prefix=config.prompt_prefix,
                prompt_suffix=config.prompt_suffix,
            )
            self.config = loaded.config
            self.model = loaded.model
            self.tokenizer = loaded.tokenizer
            self.source_dir = loaded.source_dir
        else:
            self.config = config
            self.model = model
            self.tokenizer = tokenizer
            self.source_dir = Path(source_dir).expanduser().resolve() if source_dir is not None else None

        self.eos_token_id = int(self.config.eos_token_id)
        self.pad_token_id = int(self.config.pad_token_id)
        self._gradient_checkpointing = False
        try:
            fwd_params = inspect.signature(self.model.forward).parameters
            self._accepts_position_ids = "position_ids" in fwd_params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in fwd_params.values()
            )
        except (TypeError, ValueError):
            self._accepts_position_ids = False
        base_model = getattr(self.model, "model", None)
        if base_model is not None and callable(getattr(base_model, "forward", None)):
            try:
                base_params = inspect.signature(base_model.forward).parameters
                self._base_accepts_position_ids = "position_ids" in base_params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in base_params.values()
                )
            except (TypeError, ValueError):
                self._base_accepts_position_ids = False
        else:
            self._base_accepts_position_ids = False

    @classmethod
    def from_model_and_tokenizer(
        cls,
        model: nn.Module,
        tokenizer: Any,
        *,
        model_name_or_path: str = "<in-memory>",
        dtype: str = "auto",
        use_kernels: bool = False,
        local_files_only: bool = True,
        prompt_prefix: str = DEFAULT_PROMPT_PREFIX,
        prompt_suffix: str = DEFAULT_PROMPT_SUFFIX,
        source_dir: Optional[Path | str] = None,
    ) -> HFCausalLM:
        """Construct an adapter directly from an already-instantiated model & tokenizer."""
        raw_cfg = getattr(model, "config", None)
        text_cfg = (
            raw_cfg.get_text_config()
            if raw_cfg is not None and callable(getattr(raw_cfg, "get_text_config", None))
            else raw_cfg
        )

        # Resolve EOS and safe PAD fallback to EOS.
        eos_id = _normalize_token_id(getattr(tokenizer, "eos_token_id", None))
        if eos_id is None and text_cfg is not None:
            eos_id = _normalize_token_id(getattr(text_cfg, "eos_token_id", None))
        if eos_id is None:
            raise ValueError("HF model/tokenizer must define a valid eos_token_id")

        pad_id = _normalize_token_id(getattr(tokenizer, "pad_token_id", None))
        if pad_id is None and text_cfg is not None:
            pad_id = _normalize_token_id(getattr(text_cfg, "pad_token_id", None))
        if pad_id is None:
            pad_id = eos_id
            if hasattr(tokenizer, "pad_token_id"):
                try:
                    tokenizer.pad_token_id = pad_id
                except (AttributeError, TypeError):
                    pass
            eos_tok = getattr(tokenizer, "eos_token", None)
            if eos_tok is not None and getattr(tokenizer, "pad_token", None) is None:
                try:
                    tokenizer.pad_token = eos_tok
                except (AttributeError, TypeError):
                    pass

        if text_cfg is not None and getattr(text_cfg, "pad_token_id", None) is None:
            try:
                text_cfg.pad_token_id = pad_id
            except (AttributeError, TypeError):
                pass
        gen_cfg = getattr(model, "generation_config", None)
        if gen_cfg is not None and getattr(gen_cfg, "pad_token_id", None) is None:
            try:
                gen_cfg.pad_token_id = pad_id
            except (AttributeError, TypeError):
                pass

        # Extract true model logits vocab size & context window.
        vocab_size = None
        if text_cfg is not None:
            vocab_size = getattr(text_cfg, "vocab_size", None)
        if vocab_size is None:
            out_emb = (
                model.get_output_embeddings()
                if callable(getattr(model, "get_output_embeddings", None))
                else None
            )
            if out_emb is not None and hasattr(out_emb, "weight"):
                vocab_size = int(out_emb.weight.size(0))
        if vocab_size is None:
            vocab_size = len(tokenizer)

        max_seq_len = None
        if text_cfg is not None:
            for attr in ("max_position_embeddings", "max_seq_len", "n_positions", "seq_length"):
                val = getattr(text_cfg, attr, None)
                if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                    max_seq_len = val
                    break
        if max_seq_len is None:
            max_seq_len = 2048

        tok_vocab_size = getattr(tokenizer, "vocab_size", None)
        tok_len = len(tokenizer) if hasattr(tokenizer, "__len__") else None
        model_type = str(getattr(text_cfg, "model_type", "causal_lm"))
        raw_arches = getattr(raw_cfg, "architectures", None) or ()
        architectures = tuple(str(a) for a in raw_arches)

        adapter_cfg = HFCausalLMConfig(
            model_name_or_path=str(model_name_or_path),
            vocab_size=int(vocab_size),
            max_seq_len=int(max_seq_len),
            eos_token_id=int(eos_id),
            pad_token_id=int(pad_id),
            tokenizer_vocab_size=int(tok_vocab_size) if isinstance(tok_vocab_size, int) else None,
            tokenizer_len=int(tok_len) if isinstance(tok_len, int) else None,
            model_type=model_type,
            architectures=architectures,
            dtype=dtype,
            use_kernels=use_kernels,
            local_files_only=local_files_only,
            prompt_prefix=prompt_prefix,
            prompt_suffix=prompt_suffix,
        )
        return cls(adapter_cfg, model=model, tokenizer=tokenizer, source_dir=source_dir)

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: Path | str,
        *,
        dtype: str = "auto",
        device: Optional[torch.device | str] = None,
        amp: str = "none",
        frozen: bool = False,
        use_kernels: bool = False,
        gradient_checkpointing: bool = False,
        local_files_only: Optional[bool] = None,
        prompt_prefix: str = DEFAULT_PROMPT_PREFIX,
        prompt_suffix: str = DEFAULT_PROMPT_SUFFIX,
    ) -> HFCausalLM:
        """Load a local or cached HuggingFace CausalLM and wrap it as `HFCausalLM`."""
        transformers = _import_transformers()
        spec = str(model_name_or_path)
        candidate_path = Path(spec).expanduser()
        is_local_dir = candidate_path.is_dir()
        resolved_spec = str(candidate_path.resolve()) if is_local_dir else spec

        if local_files_only is None:
            offline_env = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in (
                "1",
                "true",
                "yes",
            )
            local_files_only = is_local_dir or offline_env

        if not use_kernels:
            # Ensure Transformers 5.x does not attempt HF Hub kernel downloads.
            os.environ.setdefault("USE_HUB_KERNELS", "0")

        resolved_dtype = resolve_hf_dtype(
            dtype, device=device, amp=amp, frozen=frozen
        )
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            resolved_spec,
            local_files_only=local_files_only,
        )
        model_cls = transformers.AutoModelForCausalLM
        config_path = candidate_path / "config.json"
        if is_local_dir and config_path.is_file():
            raw = json.loads(config_path.read_text(encoding="utf-8"))
            if raw.get("model_type") == "qwen3_5_text" and "ffn_intermediate_sizes" in raw:
                # Local, explicitly supported subclass. No checkpoint-provided code.
                from .qwen35_layerwise import LayerwiseQwen35ForCausalLM
                model_cls = LayerwiseQwen35ForCausalLM
        hf_model = _from_pretrained_with_compat(
            model_cls,
            resolved_spec,
            torch_dtype=resolved_dtype,
            use_kernels=use_kernels,
            local_files_only=local_files_only,
        )
        adapter = cls.from_model_and_tokenizer(
            hf_model,
            tokenizer,
            model_name_or_path=resolved_spec,
            dtype=dtype,
            use_kernels=use_kernels,
            local_files_only=local_files_only,
            prompt_prefix=prompt_prefix,
            prompt_suffix=prompt_suffix,
            source_dir=candidate_path.resolve() if is_local_dir else None,
        )
        if device is not None:
            adapter = adapter.to(torch.device(device))
        if gradient_checkpointing and not frozen:
            adapter.enable_gradient_checkpointing(use_reentrant=False)
        return adapter

    @property
    def is_gradient_checkpointing(self) -> bool:
        return bool(self._gradient_checkpointing)

    def enable_gradient_checkpointing(self, *, use_reentrant: bool = False) -> bool:
        """Enable activation/gradient checkpointing on the underlying HF CausalLM."""
        ckpt_kwargs = {"use_reentrant": bool(use_reentrant)}
        act_fn = getattr(self.model, "activation_checkpointing_enable", None)
        if callable(act_fn):
            try:
                act_fn(activation_checkpointing_kwargs=ckpt_kwargs)
            except TypeError:
                act_fn()
            self._gradient_checkpointing = True
            return True
        grad_fn = getattr(self.model, "gradient_checkpointing_enable", None)
        if callable(grad_fn):
            try:
                grad_fn(gradient_checkpointing_kwargs=ckpt_kwargs)
            except TypeError:
                grad_fn()
            self._gradient_checkpointing = True
            return True
        return False

    # --- Unified prompt / SFT / rollout codec ---

    def format_sft_prompt(self, prompt: str) -> str:
        normalized = unicodedata.normalize("NFC", prompt)
        return f"{self.config.prompt_prefix}{normalized}{self.config.prompt_suffix}"

    def encode_text(self, text: str) -> list[int]:
        normalized = unicodedata.normalize("NFC", text)
        ids = self.tokenizer.encode(normalized, add_special_tokens=False)
        return [int(tok) for tok in ids]

    def encode_prompt(self, prompt: str) -> list[int]:
        return self.encode_text(self.format_sft_prompt(prompt))

    def encode_response(self, response: str, *, add_eos: bool = True) -> list[int]:
        ids = self.encode_text(response)
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def encode_sft_example(
        self, row: Mapping[str, str], seq_len: int
    ) -> tuple[list[int], list[int], list[int]]:
        """Encode `(prompt, response)` into `(input_ids, labels, attention_mask)`.

        Matches `experiment_data.sft_example` shift semantics exactly:
        - Prompt positions have label `IGNORE` (-100).
        - `labels[len(prefix) - 1]` predicts `response[0]`, through `EOS`.
        - Padding positions have `attention_mask = 0` and label `IGNORE`.
        """
        prefix = self.encode_prompt(row["prompt"])
        if not prefix:
            raise ValueError("SFT prompt encoded to zero tokens")
        response = self.encode_response(row["response"], add_eos=True)
        tokens = prefix + response
        if len(tokens) > seq_len:
            raise ValueError(
                f"SFT example needs seq_len >= {len(tokens)} for response and EOS"
            )
        pad_count = seq_len + 1 - len(tokens)
        inputs = (tokens + [self.pad_token_id] * pad_count)[:-1]
        labels = [IGNORE] * (len(prefix) - 1) + response
        labels += [IGNORE] * (seq_len - len(labels))
        attention_mask = [1] * len(tokens) + [0] * (seq_len - len(tokens))
        return inputs, labels, attention_mask

    def decode_tokens(
        self, token_ids: Sequence[int], *, skip_special_tokens: bool = False
    ) -> str:
        return str(
            self.tokenizer.decode(
                [int(t) for t in token_ids],
                skip_special_tokens=skip_special_tokens,
            )
        )

    def tokenizer_fingerprint(self) -> tuple[str, dict[str, Any]]:
        return compute_hf_tokenizer_fingerprint(
            self.tokenizer, model_vocab_size=self.config.vocab_size
        )

    # --- Forward / Generate / Inspection ---

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        past_key_values: Any = None,
        use_cache: bool = False,
    ) -> Tensor | tuple[Tensor, Any]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must be a 2D tensor of shape (batch_size, seq_len)")
        if input_ids.size(1) == 0:
            raise ValueError("sequence_length must be greater than 0")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)

        call_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "use_cache": use_cache,
        }
        if (
            self._accepts_position_ids
            and past_key_values is None
            and attention_mask is not None
            and bool((attention_mask[:, 0] == 0).any().item())
        ):
            call_kwargs["position_ids"] = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)
        if past_key_values is not None:
            call_kwargs["past_key_values"] = past_key_values

        outputs = self.model(**call_kwargs)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs
        if use_cache:
            presents = getattr(outputs, "past_key_values", None)
            return logits, presents
        return logits

    def forward_masked_logits(
        self,
        input_ids: Tensor,
        mask: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute `(num_masked_tokens, vocab_size)` logits only on `mask` positions.

        For standard HF CausalLMs exposing `.model` + `.lm_head`, slices hidden
        states *before* `lm_head` so full `(batch_size, seq_len, vocab_size)`
        tensors are never materialized on large vocabularies (e.g. 248,320).
        """
        if input_ids.ndim != 2:
            raise ValueError("input_ids must be a 2D tensor of shape (batch_size, seq_len)")
        if input_ids.size(1) == 0:
            raise ValueError("sequence_length must be greater than 0")
        if mask.ndim != 2 or mask.shape != input_ids.shape:
            raise ValueError(
                f"mask shape {tuple(mask.shape)} must match input_ids shape {tuple(input_ids.shape)}"
            )
        if mask.dtype != torch.bool:
            raise TypeError(f"mask must have dtype torch.bool, got {mask.dtype}")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)

        base_model = getattr(self.model, "model", None)
        lm_head = getattr(self.model, "lm_head", None)
        if (
            isinstance(base_model, nn.Module)
            and isinstance(lm_head, nn.Module)
            and not hasattr(self.model, "logit_scale")
        ):
            call_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "use_cache": False,
            }
            if (
                self._base_accepts_position_ids
                and attention_mask is not None
                and bool((attention_mask[:, 0] == 0).any().item())
            ):
                call_kwargs["position_ids"] = (
                    attention_mask.long().cumsum(-1) - 1
                ).clamp_min(0)
            base_out = base_model(**call_kwargs)
            hidden_states = (
                base_out.last_hidden_state
                if hasattr(base_out, "last_hidden_state")
                else base_out[0]
            )
            masked_hidden = hidden_states[mask.to(device=hidden_states.device)]
            return lm_head(masked_hidden)

        full_logits = self.forward(input_ids, attention_mask=attention_mask, use_cache=False)
        assert isinstance(full_logits, Tensor)
        return full_logits[mask.to(device=full_logits.device)]

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        max_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        attention_mask: Optional[Tensor] = None,
        use_cache: bool = True,
    ) -> Tensor:
        """Autoregressively generate tokens via the HF model with KV Cache."""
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

        if max_new_tokens == 0:
            return input_ids.clone()

        eos_id = self.eos_token_id if eos_token_id is None else int(eos_token_id)
        pad_id = self.pad_token_id
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)

        do_sample = float(temperature) > 0.0

        # Use an explicit GenerationConfig for real Transformers models so shipped
        # model defaults (like top_p=0.9 or top_k=50) never silently alter sampling.
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if hasattr(self.model, "generation_config") and self.model.generation_config is not None:
            transformers = _import_transformers()
            cfg_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "eos_token_id": eos_id,
                "pad_token_id": pad_id,
                "use_cache": use_cache,
            }
            if do_sample:
                cfg_kwargs["temperature"] = float(temperature)
                cfg_kwargs["top_k"] = int(top_k) if top_k is not None else 0
                cfg_kwargs["top_p"] = 1.0
            gen_kwargs["generation_config"] = transformers.GenerationConfig(**cfg_kwargs)
            if max_token_id is not None and max_token_id < self.config.vocab_size - 1:
                class _MaxTokenIdProcessor(transformers.LogitsProcessor):
                    def __call__(self, _ids, scores):
                        scores = scores.clone()
                        scores[:, max_token_id + 1 :] = float("-inf")
                        return scores

                gen_kwargs["logits_processor"] = transformers.LogitsProcessorList(
                    [_MaxTokenIdProcessor()]
                )
        else:
            gen_kwargs.update(
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
                use_cache=use_cache,
            )
            if do_sample:
                gen_kwargs["temperature"] = float(temperature)
                if top_k is not None:
                    gen_kwargs["top_k"] = int(top_k)
            if max_token_id is not None:
                gen_kwargs["max_token_id"] = max_token_id

        return self.model.generate(**gen_kwargs)

    @torch.no_grad()
    def generate_batch(
        self,
        prefixes: Sequence[Sequence[int]],
        max_new_tokens: int,
        *,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        max_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        batch_size: Optional[int] = None,
        allow_left_pad: bool = True,
        use_cache: bool = True,
        seed_fn: Optional[Callable[[list[int]], None]] = None,
    ) -> list[list[int]]:
        """Batch-generate token suffixes for variable-length prompts with KV Cache.

        - When `allow_left_pad=True` (default), prompts are stably sorted by length
          and grouped into chunks of `batch_size`, keeping identical-length prompts
          (such as `k` samples of the same question) adjacent with zero padding and
          minimizing left-padding across neighboring prompts.
        - When `allow_left_pad=False`, prompts are grouped strictly by exact length
          (100% zero padding) and chunked to `batch_size`.
        """
        if not prefixes:
            return []
        if batch_size is not None and (
            isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1
        ):
            raise ValueError(f"batch_size must be a positive integer or None, got {batch_size!r}")
        if any(len(prefix) == 0 for prefix in prefixes):
            raise ValueError("every prefix in generate_batch must be non-empty")

        effective_bs = len(prefixes) if batch_size is None else int(batch_size)
        device = torch.device("cpu")
        for param in self.model.parameters():
            device = param.device
            break
        else:
            for buf in self.model.buffers():
                device = buf.device
                break

        chunks: list[list[int]] = []
        if allow_left_pad:
            ordered_indices = sorted(range(len(prefixes)), key=lambda i: (len(prefixes[i]), i))
            for start in range(0, len(ordered_indices), effective_bs):
                chunks.append(ordered_indices[start : start + effective_bs])
        else:
            by_len: dict[int, list[int]] = {}
            for idx, prefix in enumerate(prefixes):
                by_len.setdefault(len(prefix), []).append(idx)
            for _, group in sorted(by_len.items()):
                for start in range(0, len(group), effective_bs):
                    chunks.append(group[start : start + effective_bs])

        results: list[Optional[list[int]]] = [None] * len(prefixes)
        pad_id = int(self.pad_token_id)

        for chunk in chunks:
            if seed_fn is not None:
                seed_fn(chunk)
            chunk_prefixes = [list(prefixes[i]) for i in chunk]
            max_len = max(len(p) for p in chunk_prefixes)
            min_len = min(len(p) for p in chunk_prefixes)
            if min_len == max_len:
                input_ids = torch.tensor(chunk_prefixes, dtype=torch.long, device=device)
                attention_mask = torch.ones_like(input_ids, dtype=torch.long)
            else:
                padded_inputs = [[pad_id] * (max_len - len(p)) + p for p in chunk_prefixes]
                padded_masks = [[0] * (max_len - len(p)) + [1] * len(p) for p in chunk_prefixes]
                input_ids = torch.tensor(padded_inputs, dtype=torch.long, device=device)
                attention_mask = torch.tensor(padded_masks, dtype=torch.long, device=device)

            output = self.generate(
                input_ids,
                max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                max_token_id=max_token_id,
                eos_token_id=eos_token_id,
                attention_mask=attention_mask,
                use_cache=use_cache,
            )
            generated = output[:, max_len:].tolist()
            for local_idx, orig_idx in enumerate(chunk):
                results[orig_idx] = [int(tok) for tok in generated[local_idx]]

        return [seq if seq is not None else [] for seq in results]

    def num_parameters(self, exclude_position_embeddings: bool = False) -> int:
        del exclude_position_embeddings
        return sum(param.numel() for param in self.model.parameters())

    def get_input_embeddings(self) -> Optional[nn.Module]:
        fn = getattr(self.model, "get_input_embeddings", None)
        return fn() if callable(fn) else None

    def get_output_embeddings(self) -> Optional[nn.Module]:
        fn = getattr(self.model, "get_output_embeddings", None)
        return fn() if callable(fn) else None


def save_hf_checkpoint(
    adapter: HFCausalLM,
    directory: Path | str,
    *,
    stage: str,
    step: int,
    extra: Optional[Mapping[str, Any]] = None,
    trainer_state: Optional[Mapping[str, Any]] = None,
) -> tuple[CheckpointRef, dict[str, Any]]:
    """Persist an `HFCausalLM` as a standard HF directory plus `CheckpointRef`.

    Preserves unmodified tokenizer files from `adapter.source_dir` when present
    so downstream HF/verl file-hash alignment checks succeed without spurious
    reformatting drift.
    """
    out_dir = Path(directory).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter.model.save_pretrained(out_dir)

    # Save tokenizer: copy intact files from source_dir if available, then ensure
    # tokenizer_config.json + tokenizer file exist via save_pretrained fallback.
    copied_any = False
    if adapter.source_dir is not None and adapter.source_dir.is_dir():
        for name in _TOKENIZER_FILES:
            src_file = adapter.source_dir / name
            if src_file.is_file() and src_file.stat().st_size > 0:
                shutil.copy2(src_file, out_dir / name)
                copied_any = True

    if not copied_any or not (out_dir / "tokenizer_config.json").is_file():
        if callable(getattr(adapter.tokenizer, "save_pretrained", None)):
            adapter.tokenizer.save_pretrained(out_dir)

    if trainer_state is not None:
        torch.save(dict(trainer_state), out_dir / TRAINER_STATE_FILE)

    tok_sha256, tok_meta = adapter.tokenizer_fingerprint()
    files_sha256 = _collect_hf_manifest_files(out_dir)
    ckpt_sha256 = manifest_sha256(files_sha256)

    saved_config = asdict(adapter.config)
    saved_config["model_name_or_path"] = str(out_dir)
    saved_config["architectures"] = list(adapter.config.architectures)

    nano_meta: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "arch": "hf",
        "stage": stage,
        "step": int(step),
        "model_config": saved_config,
        "tokenizer_sha256": tok_sha256,
        "tokenizer_meta": tok_meta,
        "files_sha256": files_sha256,
        "sha256": ckpt_sha256,
    }
    if extra:
        nano_meta["extra"] = dict(extra)

    (out_dir / NANO_CHECKPOINT_META).write_text(
        json.dumps(nano_meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    ckpt_ref = CheckpointRef(
        backend="torch",
        format="hf",
        path=str(out_dir),
        step=int(step),
        sha256=ckpt_sha256,
        manifest={
            "files_sha256": files_sha256,
            "tokenizer_sha256": tok_sha256,
        },
        metadata={
            "arch": "hf",
            "stage": stage,
            "model_type": adapter.config.model_type,
            "vocab_size": adapter.config.vocab_size,
            "parameters": adapter.num_parameters(),
        },
    )
    return ckpt_ref, nano_meta


__all__ = [
    "DEFAULT_PROMPT_PREFIX",
    "DEFAULT_PROMPT_SUFFIX",
    "NANO_CHECKPOINT_META",
    "TRAINER_STATE_FILE",
    "HFCausalLMConfig",
    "HFCausalLM",
    "resolve_hf_dtype",
    "is_hf_checkpoint_dir",
    "is_hf_model",
    "compute_hf_tokenizer_fingerprint",
    "hf_checkpoint_manifest",
    "load_hf_trainer_state",
    "save_hf_checkpoint",
]
