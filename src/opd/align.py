"""Strict teacher-student tokenizer and sequence-length alignment checks."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Optional

from torch import nn

from src.experiment_data import SPECIAL_TOKENS, VOCAB_SIZE
from src.models.hf_model import compute_hf_tokenizer_fingerprint, is_hf_model

from .config import TokenizerAlignmentConfig


def compute_vocab_sha256(
    vocab_size: int,
    *,
    special_tokens: Optional[Mapping[str, int]] = None,
) -> str:
    """Return a deterministic SHA-256 fingerprint for the byte-token vocabulary."""
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError(f"vocab_size must be a positive integer, got {vocab_size!r}")
    resolved_specials = (
        dict(sorted(special_tokens.items()))
        if special_tokens is not None
        else (dict(sorted(SPECIAL_TOKENS.items())) if vocab_size == VOCAB_SIZE else {})
    )
    payload = {
        "encoding": "utf-8-bytes",
        "vocab_size": vocab_size,
        "byte_tokens": min(256, vocab_size),
        "special_tokens": resolved_specials,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_hf_tokenizer_sha256(
    tokenizer: Any,
    *,
    model_vocab_size: Optional[int] = None,
) -> str:
    """Return a deterministic SHA-256 fingerprint for an HF tokenizer vocab + special tokens."""
    digest, _ = compute_hf_tokenizer_fingerprint(
        tokenizer, model_vocab_size=model_vocab_size
    )
    return digest


def _extract_model_dimensions(model: nn.Module, role: str) -> tuple[int, int]:
    config: Any = getattr(model, "config", None)
    if config is None:
        raise ValueError(f"{role} model is missing a .config attribute")
    vocab_size = getattr(config, "vocab_size", None)
    max_seq_len = getattr(config, "max_seq_len", None)
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError(f"{role} config has invalid vocab_size: {vocab_size!r}")
    if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int) or max_seq_len <= 0:
        raise ValueError(f"{role} config has invalid max_seq_len: {max_seq_len!r}")

    # Defensive check against corrupted state_dict vs config mismatches.
    token_emb = getattr(model, "token_embedding", None)
    if token_emb is None and callable(getattr(model, "get_input_embeddings", None)):
        token_emb = model.get_input_embeddings()
    if token_emb is not None and hasattr(token_emb, "weight"):
        if token_emb.weight.size(0) != vocab_size:
            raise ValueError(
                f"{role} input embedding rows ({token_emb.weight.size(0)}) != config.vocab_size ({vocab_size})"
            )
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None and callable(getattr(model, "get_output_embeddings", None)):
        lm_head = model.get_output_embeddings()
    if lm_head is not None and hasattr(lm_head, "weight"):
        if lm_head.weight.size(0) != vocab_size:
            raise ValueError(
                f"{role} output lm_head rows ({lm_head.weight.size(0)}) != config.vocab_size ({vocab_size})"
            )
    pos_emb = getattr(model, "position_embedding", None)
    if pos_emb is not None and hasattr(pos_emb, "weight"):
        if pos_emb.weight.size(0) < max_seq_len:
            raise ValueError(
                f"{role} position_embedding rows ({pos_emb.weight.size(0)}) < config.max_seq_len ({max_seq_len})"
            )
    return vocab_size, max_seq_len


def verify_tokenizer_alignment(
    teacher: nn.Module,
    student: nn.Module,
    vocab_size: int,
    seq_len: int,
    *,
    special_tokens: Optional[Mapping[str, int]] = None,
) -> TokenizerAlignmentConfig:
    """Strictly verify teacher and student share exact vocab and cover `seq_len`.

    Supports both byte-token (`DenseGPT` / `MoEGPT`) and HuggingFace (`HFCausalLM`)
    model pairs. Raises `ValueError` immediately on any mismatch so distillation
    never computes KL across misaligned token spaces or truncated contexts.
    """
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError(f"vocab_size must be a positive integer, got {vocab_size!r}")
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len <= 0:
        raise ValueError(f"seq_len must be a positive integer, got {seq_len!r}")

    teacher_is_hf = is_hf_model(teacher)
    student_is_hf = is_hf_model(student)
    if teacher_is_hf != student_is_hf:
        raise ValueError(
            "tokenizer alignment failed: teacher and student must both use HuggingFace "
            "tokenizers or both use the byte-token vocabulary"
        )

    teacher_vocab, teacher_max_seq = _extract_model_dimensions(teacher, "teacher")
    student_vocab, student_max_seq = _extract_model_dimensions(student, "student")

    if teacher_vocab != student_vocab:
        raise ValueError(
            f"tokenizer alignment failed: teacher vocab_size ({teacher_vocab}) "
            f"!= student vocab_size ({student_vocab})"
        )
    if teacher_vocab != vocab_size:
        raise ValueError(
            f"tokenizer alignment failed: model vocab_size ({teacher_vocab}) "
            f"!= expected tokenizer vocab_size ({vocab_size})"
        )
    if teacher_max_seq < seq_len:
        raise ValueError(
            f"tokenizer alignment failed: teacher max_seq_len ({teacher_max_seq}) "
            f"< required seq_len ({seq_len})"
        )
    if student_max_seq < seq_len:
        raise ValueError(
            f"tokenizer alignment failed: student max_seq_len ({student_max_seq}) "
            f"< required seq_len ({seq_len})"
        )

    if teacher_is_hf:
        teacher_tok_sha = compute_hf_tokenizer_sha256(
            teacher.tokenizer, model_vocab_size=teacher_vocab
        )
        student_tok_sha = compute_hf_tokenizer_sha256(
            student.tokenizer, model_vocab_size=student_vocab
        )
        if teacher_tok_sha != student_tok_sha:
            raise ValueError(
                "tokenizer alignment failed: teacher and student HuggingFace tokenizers "
                f"differ (teacher={teacher_tok_sha[:12]}, student={student_tok_sha[:12]})"
            )
        vocab_sha256 = teacher_tok_sha
    else:
        vocab_sha256 = compute_vocab_sha256(vocab_size, special_tokens=special_tokens)

    return TokenizerAlignmentConfig(
        mode="exact_vocab",
        vocab_size=vocab_size,
        vocab_sha256=vocab_sha256,
        max_seq_len=seq_len,
        teacher_vocab_size=teacher_vocab,
        student_vocab_size=student_vocab,
        teacher_max_seq_len=teacher_max_seq,
        student_max_seq_len=student_max_seq,
    )


__all__ = [
    "compute_vocab_sha256",
    "compute_hf_tokenizer_sha256",
    "verify_tokenizer_alignment",
]
