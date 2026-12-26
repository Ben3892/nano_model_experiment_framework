"""Configuration contracts for On-Policy Distillation (OPD)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Optional

from src.contracts import CheckpointRef, validate_checkpoint_ref
from src.experiment_data import VOCAB_SIZE

VALID_TRAJECTORY_MODES = frozenset(
    {"student_on_policy", "teacher_off_policy", "mixed"}
)
VALID_ALIGNMENT_MODES = frozenset({"exact_vocab"})
VALID_OBJECTIVES = frozenset({"reverse_kl", "forward_kl", "jsd"})
VALID_TOKEN_MASKS = frozenset({"response_and_eos"})
VALID_PLACEMENT_MODES = frozenset({"colocated_single_device", "split_devices"})
VALID_AMP_MODES = frozenset({"none", "bf16", "fp16"})
VALID_LR_SCHEDULES = frozenset({"constant", "cosine"})


def _check_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _check_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _check_finite_float(
    value: Any, name: str, *, min_value: Optional[float] = None, strict_min: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None:
        if strict_min and not (num > min_value):
            raise ValueError(f"{name} must be > {min_value}, got {num!r}")
        if not strict_min and not (num >= min_value):
            raise ValueError(f"{name} must be >= {min_value}, got {num!r}")
    return num


@dataclass
class ModelEndpointConfig:
    """Contract describing a teacher or student model endpoint."""

    path: Optional[str] = None
    checkpoint_ref: Optional[CheckpointRef] = None
    init_checkpoint_ref: Optional[CheckpointRef] = None
    arch: Optional[str] = None
    model_config: Optional[dict[str, Any]] = None
    parameters: Optional[int] = None
    frozen: bool = False
    weights_sha256: Optional[str] = None
    device: Optional[str] = None

    def __post_init__(self) -> None:
        if self.path is not None and (not isinstance(self.path, str) or not self.path.strip()):
            raise ValueError(f"path must be a non-empty string or None, got {self.path!r}")
        if self.checkpoint_ref is not None:
            self.checkpoint_ref = validate_checkpoint_ref(self.checkpoint_ref)
        if self.init_checkpoint_ref is not None:
            self.init_checkpoint_ref = validate_checkpoint_ref(self.init_checkpoint_ref)
        if self.parameters is not None:
            self.parameters = _check_positive_int(self.parameters, "parameters")
        if not isinstance(self.frozen, bool):
            raise ValueError(f"frozen must be a bool, got {self.frozen!r}")
        if self.model_config is not None and not isinstance(self.model_config, dict):
            self.model_config = dict(self.model_config)
        if self.device is not None and (not isinstance(self.device, str) or not self.device.strip()):
            raise ValueError(f"device must be a non-empty string or None, got {self.device!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "checkpoint_ref": (
                self.checkpoint_ref.to_dict() if self.checkpoint_ref is not None else None
            ),
            "init_checkpoint_ref": (
                self.init_checkpoint_ref.to_dict()
                if self.init_checkpoint_ref is not None
                else None
            ),
            "arch": self.arch,
            "model_config": self.model_config,
            "parameters": self.parameters,
            "frozen": self.frozen,
            "weights_sha256": self.weights_sha256,
            "device": self.device,
        }


@dataclass
class TrajectorySourceConfig:
    """Contract describing how OPD training trajectories are generated."""

    mode: str = "student_on_policy"
    student_ratio: Optional[float] = None
    temperature: float = 1.0
    top_k: Optional[int] = None
    max_new_tokens: int = 16
    seed: int = 42

    def __post_init__(self) -> None:
        if not isinstance(self.mode, str) or self.mode not in VALID_TRAJECTORY_MODES:
            raise ValueError(
                f"trajectory_source.mode must be one of {sorted(VALID_TRAJECTORY_MODES)}, got {self.mode!r}"
            )
        if self.student_ratio is None:
            self.student_ratio = {
                "student_on_policy": 1.0,
                "teacher_off_policy": 0.0,
                "mixed": 0.5,
            }[self.mode]
        else:
            self.student_ratio = _check_finite_float(
                self.student_ratio, "trajectory_source.student_ratio", min_value=0.0
            )
            if self.student_ratio > 1.0:
                raise ValueError(
                    f"trajectory_source.student_ratio must be in [0, 1], got {self.student_ratio!r}"
                )

        if self.mode == "student_on_policy" and self.student_ratio != 1.0:
            raise ValueError("student_on_policy requires student_ratio == 1.0")
        if self.mode == "teacher_off_policy" and self.student_ratio != 0.0:
            raise ValueError("teacher_off_policy requires student_ratio == 0.0")
        if self.mode == "mixed" and not (0.0 < self.student_ratio < 1.0):
            raise ValueError(
                f"mixed trajectory mode requires 0 < student_ratio < 1, got {self.student_ratio!r}"
            )

        self.temperature = _check_finite_float(
            self.temperature, "trajectory_source.temperature", min_value=0.0
        )
        if self.top_k is not None:
            self.top_k = _check_positive_int(self.top_k, "trajectory_source.top_k")
        self.max_new_tokens = _check_positive_int(
            self.max_new_tokens, "trajectory_source.max_new_tokens"
        )
        self.seed = _check_positive_int(self.seed, "trajectory_source.seed")

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "student_ratio": self.student_ratio,
            "temperature": self.temperature,
            "top_k": self.top_k,
            "max_new_tokens": self.max_new_tokens,
            "seed": self.seed,
        }


@dataclass
class TokenizerAlignmentConfig:
    """Contract capturing verified teacher-student tokenizer and vocab alignment."""

    mode: str = "exact_vocab"
    vocab_size: int = VOCAB_SIZE
    vocab_sha256: str = ""
    max_seq_len: int = 64
    teacher_vocab_size: Optional[int] = None
    student_vocab_size: Optional[int] = None
    teacher_max_seq_len: Optional[int] = None
    student_max_seq_len: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.mode, str) or self.mode not in VALID_ALIGNMENT_MODES:
            raise ValueError(
                f"tokenizer_alignment.mode must be one of {sorted(VALID_ALIGNMENT_MODES)}, got {self.mode!r}"
            )
        self.vocab_size = _check_positive_int(
            self.vocab_size, "tokenizer_alignment.vocab_size"
        )
        if not isinstance(self.vocab_sha256, str):
            raise ValueError("tokenizer_alignment.vocab_sha256 must be a string")
        self.max_seq_len = _check_positive_int(
            self.max_seq_len, "tokenizer_alignment.max_seq_len"
        )
        for attr in (
            "teacher_vocab_size",
            "student_vocab_size",
            "teacher_max_seq_len",
            "student_max_seq_len",
        ):
            val = getattr(self, attr)
            if val is not None:
                setattr(self, attr, _check_positive_int(val, f"tokenizer_alignment.{attr}"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "vocab_size": self.vocab_size,
            "vocab_sha256": self.vocab_sha256,
            "max_seq_len": self.max_seq_len,
            "teacher_vocab_size": self.teacher_vocab_size,
            "student_vocab_size": self.student_vocab_size,
            "teacher_max_seq_len": self.teacher_max_seq_len,
            "student_max_seq_len": self.student_max_seq_len,
        }


@dataclass
class DistillationLossConfig:
    """Contract describing the per-token masked distillation loss."""

    objective: str = "reverse_kl"
    temperature: float = 1.0
    sft_alpha: float = 0.0
    token_mask: str = "response_and_eos"

    def __post_init__(self) -> None:
        if not isinstance(self.objective, str) or self.objective not in VALID_OBJECTIVES:
            raise ValueError(
                f"distillation_loss.objective must be one of {sorted(VALID_OBJECTIVES)}, got {self.objective!r}"
            )
        self.temperature = _check_finite_float(
            self.temperature, "distillation_loss.temperature", min_value=0.0, strict_min=True
        )
        self.sft_alpha = _check_finite_float(
            self.sft_alpha, "distillation_loss.sft_alpha", min_value=0.0
        )
        if not isinstance(self.token_mask, str) or self.token_mask not in VALID_TOKEN_MASKS:
            raise ValueError(
                f"distillation_loss.token_mask must be one of {sorted(VALID_TOKEN_MASKS)}, got {self.token_mask!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "objective": self.objective,
            "temperature": self.temperature,
            "sft_alpha": self.sft_alpha,
            "token_mask": self.token_mask,
        }


@dataclass
class OPDConfig:
    """Full On-Policy Distillation configuration covering all five OPD contracts."""

    teacher: ModelEndpointConfig
    student: ModelEndpointConfig
    trajectory_source: TrajectorySourceConfig = field(default_factory=TrajectorySourceConfig)
    tokenizer_alignment: TokenizerAlignmentConfig = field(
        default_factory=TokenizerAlignmentConfig
    )
    distillation_loss: DistillationLossConfig = field(default_factory=DistillationLossConfig)
    steps: int = 20
    seq_len: int = 64
    batch_size: int = 4
    eval_batches: int = 2
    lr: float = 0.002
    lr_schedule: str = "constant"
    warmup_steps: int = 0
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    seed: int = 42
    student_device: str = "cpu"
    teacher_device: str = "cpu"
    placement_mode: str = "colocated_single_device"
    amp: str = "none"
    grad_accum_steps: int = 1
    gradient_checkpointing: bool = False
    loss_chunk_size: int = 256
    replay_data: Optional[str] = None
    replay_fraction: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.teacher, ModelEndpointConfig):
            raise TypeError("teacher must be a ModelEndpointConfig")
        if not isinstance(self.student, ModelEndpointConfig):
            raise TypeError("student must be a ModelEndpointConfig")
        if not self.teacher.frozen:
            raise ValueError("OPD requires teacher.frozen == True")
        if self.student.frozen:
            raise ValueError("OPD requires student.frozen == False")
        if not isinstance(self.trajectory_source, TrajectorySourceConfig):
            raise TypeError("trajectory_source must be a TrajectorySourceConfig")
        if not isinstance(self.tokenizer_alignment, TokenizerAlignmentConfig):
            raise TypeError("tokenizer_alignment must be a TokenizerAlignmentConfig")
        if not isinstance(self.distillation_loss, DistillationLossConfig):
            raise TypeError("distillation_loss must be a DistillationLossConfig")

        self.steps = _check_positive_int(self.steps, "steps")
        self.seq_len = _check_positive_int(self.seq_len, "seq_len")
        self.batch_size = _check_positive_int(self.batch_size, "batch_size")
        self.eval_batches = _check_positive_int(self.eval_batches, "eval_batches")
        self.lr = _check_finite_float(self.lr, "lr", min_value=0.0, strict_min=True)
        if self.lr_schedule not in VALID_LR_SCHEDULES:
            raise ValueError(
                f"lr_schedule must be one of {sorted(VALID_LR_SCHEDULES)}, got {self.lr_schedule!r}"
            )
        self.warmup_steps = _check_non_negative_int(self.warmup_steps, "warmup_steps")
        self.weight_decay = _check_finite_float(
            self.weight_decay, "weight_decay", min_value=0.0
        )
        self.grad_clip = _check_finite_float(
            self.grad_clip, "grad_clip", min_value=0.0, strict_min=True
        )
        self.seed = _check_positive_int(self.seed, "seed")
        if not isinstance(self.student_device, str) or not self.student_device.strip():
            raise ValueError(f"student_device must be a non-empty string, got {self.student_device!r}")
        if not isinstance(self.teacher_device, str) or not self.teacher_device.strip():
            raise ValueError(f"teacher_device must be a non-empty string, got {self.teacher_device!r}")
        if self.placement_mode not in VALID_PLACEMENT_MODES:
            raise ValueError(
                f"placement_mode must be one of {sorted(VALID_PLACEMENT_MODES)}, got {self.placement_mode!r}"
            )
        if self.amp not in VALID_AMP_MODES:
            raise ValueError(
                f"amp must be one of {sorted(VALID_AMP_MODES)}, got {self.amp!r}"
            )
        self.grad_accum_steps = _check_positive_int(
            self.grad_accum_steps, "grad_accum_steps"
        )
        if not isinstance(self.gradient_checkpointing, bool):
            raise ValueError(
                f"gradient_checkpointing must be a bool, got {self.gradient_checkpointing!r}"
            )
        self.loss_chunk_size = _check_positive_int(self.loss_chunk_size, "loss_chunk_size")
        if self.replay_data is not None and (
            not isinstance(self.replay_data, str) or not self.replay_data.strip()
        ):
            raise ValueError(
                f"replay_data must be a non-empty string or None, got {self.replay_data!r}"
            )
        self.replay_fraction = _check_finite_float(
            self.replay_fraction, "replay_fraction", min_value=0.0
        )
        if self.replay_fraction > 1.0:
            raise ValueError(
                f"replay_fraction must be in [0, 1], got {self.replay_fraction!r}"
            )

    def contracts_dict(self) -> dict[str, Any]:
        """Return the five canonical OPD contract sections."""
        return {
            "teacher": self.teacher.to_dict(),
            "student": self.student.to_dict(),
            "trajectory_source": self.trajectory_source.to_dict(),
            "tokenizer_alignment": self.tokenizer_alignment.to_dict(),
            "distillation_loss": self.distillation_loss.to_dict(),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.contracts_dict(),
            "device_placement": {
                "student_device": self.student_device,
                "teacher_device": self.teacher_device,
                "placement_mode": self.placement_mode,
            },
            "training": {
                "steps": self.steps,
                "seq_len": self.seq_len,
                "batch_size": self.batch_size,
                "eval_batches": self.eval_batches,
                "lr": self.lr,
                "lr_schedule": self.lr_schedule,
                "warmup_steps": self.warmup_steps,
                "weight_decay": self.weight_decay,
                "grad_clip": self.grad_clip,
                "seed": self.seed,
                "amp": self.amp,
                "grad_accum_steps": self.grad_accum_steps,
                "gradient_checkpointing": self.gradient_checkpointing,
                "loss_chunk_size": self.loss_chunk_size,
                "replay_data": self.replay_data,
                "replay_fraction": self.replay_fraction,
            },
        }


__all__ = [
    "VALID_TRAJECTORY_MODES",
    "VALID_ALIGNMENT_MODES",
    "VALID_OBJECTIVES",
    "VALID_TOKEN_MASKS",
    "VALID_PLACEMENT_MODES",
    "VALID_AMP_MODES",
    "VALID_LR_SCHEDULES",
    "ModelEndpointConfig",
    "TrajectorySourceConfig",
    "TokenizerAlignmentConfig",
    "DistillationLossConfig",
    "OPDConfig",
]
