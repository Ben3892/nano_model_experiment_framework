"""On-Policy Distillation (OPD) configuration, alignment, losses, and runner."""

from __future__ import annotations

from .align import compute_vocab_sha256, verify_tokenizer_alignment
from .config import (
    VALID_LR_SCHEDULES,
    VALID_OBJECTIVES,
    VALID_TOKEN_MASKS,
    VALID_TRAJECTORY_MODES,
    DistillationLossConfig,
    ModelEndpointConfig,
    OPDConfig,
    TokenizerAlignmentConfig,
    TrajectorySourceConfig,
)
from .losses import chunked_cross_entropy, distillation_loss, masked_distillation_loss
from .run_opd import main, model_weights_sha256, parse_args, run_opd

__all__ = [
    "VALID_LR_SCHEDULES",
    "VALID_OBJECTIVES",
    "VALID_TOKEN_MASKS",
    "VALID_TRAJECTORY_MODES",
    "ModelEndpointConfig",
    "TrajectorySourceConfig",
    "TokenizerAlignmentConfig",
    "DistillationLossConfig",
    "OPDConfig",
    "compute_vocab_sha256",
    "verify_tokenizer_alignment",
    "chunked_cross_entropy",
    "masked_distillation_loss",
    "distillation_loss",
    "model_weights_sha256",
    "parse_args",
    "run_opd",
    "main",
]
