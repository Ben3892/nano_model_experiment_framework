"""CLI and reference CPU/Torch runner for On-Policy Distillation (OPD)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import inspect
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.contracts import (
    SCHEMA_VERSION,
    CheckpointRef,
    RunSummary,
    file_sha256,
    validate_run_summary,
)
from src.experiment_data import (
    EOS,
    IGNORE,
    PAD,
    VOCAB_SIZE,
    load_rows,
    sft_example,
    sft_prompt_tokens,
    validate_rows,
)
from src.models.dense_model import DenseGPTConfig
from src.models.moe_model import MoEGPT, MoEGPTConfig
from src.models.registry import (
    build_model,
    infer_arch_from_model,
    list_architectures,
    load_model_from_checkpoint,
    serialize_model_checkpoint,
)

from .align import verify_tokenizer_alignment
from .config import (
    VALID_OBJECTIVES,
    VALID_TRAJECTORY_MODES,
    DistillationLossConfig,
    ModelEndpointConfig,
    OPDConfig,
    TrajectorySourceConfig,
)
from .losses import distillation_loss


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def model_weights_sha256(model: nn.Module) -> str:
    """Compute a deterministic byte-level SHA-256 across all state_dict tensors."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        cpu_copy = tensor.detach().cpu().contiguous().clone()
        digest.update(name.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(str(cpu_copy.dtype).encode("utf-8"))
        digest.update(str(tuple(cpu_copy.shape)).encode("utf-8"))
        digest.update(bytes(cpu_copy.untyped_storage()))
    return digest.hexdigest()


def _supports_kv_cache(model: nn.Module) -> bool:
    params = inspect.signature(model.forward).parameters
    return "past_key_values" in params and "use_cache" in params


@torch.no_grad()
def _sample_responses_for_rows(
    model: nn.Module,
    rows: Sequence[Mapping[str, str]],
    *,
    seq_len: int,
    max_new_tokens: int,
    temperature: float,
    top_k: Optional[int],
    generator: torch.Generator,
) -> list[tuple[list[int], list[int]]]:
    """Generate response token sequences (ending at EOS or max_new_tokens) per row.

    Masks out invalid control tokens (`> EOS`), preserves exact position indices
    by grouping prompts with identical lengths, and uses KV Cache when supported.
    """
    was_training = model.training
    model.eval()
    try:
        prefixes = [sft_prompt_tokens(row["prompt"]) for row in rows]
        results: list[Optional[tuple[list[int], list[int]]]] = [None] * len(rows)

        groups: dict[int, list[int]] = {}
        for idx, prefix in enumerate(prefixes):
            groups.setdefault(len(prefix), []).append(idx)

        use_cache = _supports_kv_cache(model)
        max_model_seq = model.config.max_seq_len
        vocab_limit = EOS + 1

        for prefix_len, indices in groups.items():
            allowed_new = min(max_new_tokens, seq_len + 1 - prefix_len)
            if allowed_new < 1:
                raise ValueError(
                    f"prompt length {prefix_len} leaves no room for response within seq_len={seq_len}"
                )

            prompt_tensor = torch.tensor(
                [prefixes[i] for i in indices], dtype=torch.long
            )
            group_size = len(indices)
            collected: list[list[int]] = [[] for _ in range(group_size)]
            finished = [False] * group_size

            generated = prompt_tensor
            past_key_values = None
            if use_cache:
                logits, past_key_values = model(generated[:, -max_model_seq:], use_cache=True)
            else:
                logits = model(generated[:, -max_model_seq:])

            for step_idx in range(allowed_new):
                next_logits = logits[:, -1, :vocab_limit]
                if temperature == 0.0:
                    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    scaled = next_logits / float(temperature)
                    if top_k is not None:
                        k = min(top_k, vocab_limit)
                        threshold = torch.topk(scaled, k, dim=-1).values[:, [-1]]
                        scaled = scaled.masked_fill(scaled < threshold, float("-inf"))
                    probs = F.softmax(scaled, dim=-1)
                    next_token = torch.multinomial(
                        probs, num_samples=1, generator=generator
                    )

                for local_idx in range(group_size):
                    if not finished[local_idx]:
                        token_id = int(next_token[local_idx, 0].item())
                        collected[local_idx].append(token_id)
                        if token_id == EOS:
                            finished[local_idx] = True

                if all(finished):
                    break

                generated = torch.cat((generated, next_token), dim=1)
                if step_idx + 1 < allowed_new:
                    if use_cache and past_key_values is not None:
                        cache_len = past_key_values[0][0].size(2)
                        if cache_len + 1 <= max_model_seq:
                            logits, past_key_values = model(
                                next_token,
                                past_key_values=past_key_values,
                                use_cache=True,
                            )
                        else:
                            logits, past_key_values = model(
                                generated[:, -max_model_seq:], use_cache=True
                            )
                    else:
                        logits = model(generated[:, -max_model_seq:])

            for local_idx, row_idx in enumerate(indices):
                results[row_idx] = (prefixes[row_idx], collected[local_idx])

        return [item for item in results if item is not None]
    finally:
        if was_training:
            model.train()


def _pack_trajectories(
    trajectories: Sequence[tuple[list[int], list[int]]],
    seq_len: int,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Pack `(prefix, response)` trajectories into `(inputs, labels, response_mask)`."""
    batch_size = len(trajectories)
    inputs = torch.full((batch_size, seq_len), PAD, dtype=torch.long)
    labels = torch.full((batch_size, seq_len), IGNORE, dtype=torch.long)
    mask = torch.zeros((batch_size, seq_len), dtype=torch.bool)

    for idx, (prefix, response) in enumerate(trajectories):
        if not response:
            raise ValueError("trajectory response must contain at least one token")
        full = prefix + response
        if len(full) > seq_len + 1:
            raise ValueError(
                f"trajectory length {len(full)} exceeds seq_len + 1 ({seq_len + 1})"
            )
        padded = full + [PAD] * (seq_len + 1 - len(full))
        inputs[idx] = torch.tensor(padded[:-1], dtype=torch.long)

        start = len(prefix) - 1
        end = start + len(response)
        labels[idx, start:end] = torch.tensor(response, dtype=torch.long)
        mask[idx, start:end] = True

    return inputs, labels, mask


def _pack_sft_batch(
    rows: Sequence[Mapping[str, str]], seq_len: int
) -> Tuple[Tensor, Tensor, Tensor]:
    inputs_list, labels_list = zip(*(sft_example(row, seq_len) for row in rows))
    inputs = torch.tensor(inputs_list, dtype=torch.long)
    labels = torch.tensor(labels_list, dtype=torch.long)
    mask = labels.ne(IGNORE)
    return inputs, labels, mask


def _deterministic_eval_batches(
    rows: Sequence[Mapping[str, str]],
    seq_len: int,
    batch_size: int,
    eval_batches: int,
) -> list[Tuple[Tensor, Tensor, Tensor]]:
    batches: list[Tuple[Tensor, Tensor, Tensor]] = []
    max_rows = min(len(rows), eval_batches * batch_size)
    for start in range(0, max_rows, batch_size):
        chunk = rows[start : start + batch_size]
        if chunk:
            batches.append(_pack_sft_batch(chunk, seq_len))
    return batches


def _build_student_from_args(args: argparse.Namespace) -> nn.Module:
    if args.student_arch == "dense":
        config = DenseGPTConfig(
            vocab_size=VOCAB_SIZE,
            max_seq_len=args.seq_len,
            num_layers=args.student_num_layers,
            num_heads=args.student_num_heads,
            hidden_size=args.student_hidden_size,
            intermediate_size=args.student_intermediate_size,
        )
        return build_model("dense", config)
    config = MoEGPTConfig(
        vocab_size=VOCAB_SIZE,
        max_seq_len=args.seq_len,
        num_layers=args.student_num_layers,
        num_heads=args.student_num_heads,
        hidden_size=args.student_hidden_size,
        intermediate_size=args.student_intermediate_size,
        num_experts=args.student_num_experts,
        top_k_experts=args.student_top_k_experts,
        aux_loss_coef=args.student_aux_loss_coef,
    )
    return build_model("moe", config)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--teacher-checkpoint",
        type=Path,
        required=True,
        help="Frozen teacher Torch checkpoint (.pt)",
    )
    parser.add_argument(
        "--student-checkpoint",
        type=Path,
        help="Optional student Torch checkpoint (.pt); if omitted, initializes a fresh student",
    )
    parser.add_argument("--output", type=Path, required=True, help="New output run directory")

    # Student architecture options (used when --student-checkpoint is omitted).
    parser.add_argument(
        "--student-arch", choices=list_architectures(), default="dense"
    )
    parser.add_argument("--student-num-layers", type=int, default=1)
    parser.add_argument("--student-num-heads", type=int, default=4)
    parser.add_argument("--student-hidden-size", type=int, default=64)
    parser.add_argument("--student-intermediate-size", type=int, default=128)
    parser.add_argument("--student-num-experts", type=int, default=4)
    parser.add_argument("--student-top-k-experts", type=int, default=2)
    parser.add_argument("--student-aux-loss-coef", type=float, default=0.01)

    # Trajectory source contract.
    parser.add_argument(
        "--trajectory-mode",
        choices=sorted(VALID_TRAJECTORY_MODES),
        default="student_on_policy",
    )
    parser.add_argument("--student-ratio", type=float, default=None)
    parser.add_argument("--rollout-temperature", type=float, default=1.0)
    parser.add_argument("--rollout-top-k", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--rollout-seed", type=int, default=None)

    # Distillation loss contract.
    parser.add_argument(
        "--objective", choices=sorted(VALID_OBJECTIVES), default="reverse_kl"
    )
    parser.add_argument("--distill-temperature", type=float, default=1.0)
    parser.add_argument("--sft-alpha", type=float, default=0.0)

    # Training hyperparameters.
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batches", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-data", type=Path)
    parser.add_argument("--valid-data", type=Path)

    args = parser.parse_args(argv)

    for key in ("steps", "seq_len", "batch_size", "eval_batches", "seed", "max_new_tokens"):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.rollout_seed is None:
        args.rollout_seed = args.seed
    elif args.rollout_seed < 1:
        parser.error("--rollout-seed must be positive")
    if bool(args.train_data) != bool(args.valid_data):
        parser.error("provide --train-data and --valid-data together")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be finite and non-negative")
    if not math.isfinite(args.grad_clip) or args.grad_clip <= 0:
        parser.error("--grad-clip must be finite and positive")

    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.expanduser().resolve())
    if args.train_data and args.train_data == args.valid_data:
        parser.error("train and validation must use different input files")
    return args


def _choose_mixed_split(
    batch_size: int, student_ratio: float, generator: torch.Generator
) -> Tuple[int, int]:
    if batch_size == 1:
        use_student = float(torch.rand((), generator=generator).item()) < student_ratio
        return (1, 0) if use_student else (0, 1)
    n_student = int(round(batch_size * student_ratio))
    n_student = max(1, min(batch_size - 1, n_student))
    return n_student, batch_size - n_student


def run_opd(args: argparse.Namespace) -> dict[str, Any]:
    """Execute a complete On-Policy Distillation run and write verified artifacts.

    All checkpoint, data, and tokenizer alignment validations execute BEFORE
    creating `args.output` so invalid launches never leave partial artifacts.
    """
    start_time = time.monotonic()
    torch.set_num_threads(1)

    # Validate trajectory and loss configs up front before loading weights or writing files.
    trajectory_cfg = TrajectorySourceConfig(
        mode=args.trajectory_mode,
        student_ratio=args.student_ratio,
        temperature=args.rollout_temperature,
        top_k=args.rollout_top_k,
        max_new_tokens=args.max_new_tokens,
        seed=args.rollout_seed,
    )
    loss_cfg = DistillationLossConfig(
        objective=args.objective,
        temperature=args.distill_temperature,
        sft_alpha=args.sft_alpha,
        token_mask="response_and_eos",
    )

    if not args.teacher_checkpoint.is_file():
        raise ValueError(f"missing teacher checkpoint: {args.teacher_checkpoint}")
    if args.student_checkpoint is not None and not args.student_checkpoint.is_file():
        raise ValueError(f"missing student checkpoint: {args.student_checkpoint}")

    rows = {
        split: load_rows("sft", split, path)
        for split, path in (("train", args.train_data), ("valid", args.valid_data))
    }
    for split, data in rows.items():
        validate_rows("sft", data, args.seq_len, args.batch_size, split)

    # Load and strictly freeze teacher.
    teacher_state = torch.load(
        args.teacher_checkpoint, map_location="cpu", weights_only=True
    )
    teacher = load_model_from_checkpoint(teacher_state)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad_(False)
    teacher_arch = infer_arch_from_model(teacher)
    teacher_weights_before = model_weights_sha256(teacher)
    teacher_ckpt_ref = CheckpointRef(
        backend="torch",
        format="pt",
        path=str(args.teacher_checkpoint),
        step=int(teacher_state.get("step", 0)),
        sha256=file_sha256(args.teacher_checkpoint),
        metadata={
            "arch": teacher_arch,
            "stage": str(teacher_state.get("stage", "unknown")),
            "parameters": teacher.num_parameters(),
        },
    )

    # Load or initialize student.
    torch.manual_seed(args.seed)
    student_init_ref: Optional[CheckpointRef] = None
    if args.student_checkpoint is not None:
        student_state = torch.load(
            args.student_checkpoint, map_location="cpu", weights_only=True
        )
        student = load_model_from_checkpoint(student_state)
        student_arch = infer_arch_from_model(student)
        student_init_ref = CheckpointRef(
            backend="torch",
            format="pt",
            path=str(args.student_checkpoint),
            step=int(student_state.get("step", 0)),
            sha256=file_sha256(args.student_checkpoint),
            metadata={
                "arch": student_arch,
                "stage": str(student_state.get("stage", "unknown")),
                "parameters": student.num_parameters(),
            },
        )
    else:
        student = _build_student_from_args(args)
        student_arch = infer_arch_from_model(student)

    # Enforce strict tokenizer/vocab/seq_len alignment BEFORE creating output directory.
    alignment_cfg = verify_tokenizer_alignment(
        teacher, student, VOCAB_SIZE, args.seq_len
    )

    teacher_endpoint = ModelEndpointConfig(
        path=str(args.teacher_checkpoint),
        checkpoint_ref=teacher_ckpt_ref,
        arch=teacher_arch,
        model_config=asdict(teacher.config),
        parameters=teacher.num_parameters(),
        frozen=True,
        weights_sha256=teacher_weights_before,
    )
    student_endpoint = ModelEndpointConfig(
        path=str(args.student_checkpoint) if args.student_checkpoint is not None else None,
        checkpoint_ref=student_init_ref,
        init_checkpoint_ref=student_init_ref,
        arch=student_arch,
        model_config=asdict(student.config),
        parameters=student.num_parameters(),
        frozen=False,
    )
    opd_config = OPDConfig(
        teacher=teacher_endpoint,
        student=student_endpoint,
        trajectory_source=trajectory_cfg,
        tokenizer_alignment=alignment_cfg,
        distillation_loss=loss_cfg,
        steps=args.steps,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        eval_batches=args.eval_batches,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        seed=args.seed,
    )

    # All pre-flight checks succeeded; now create the output directory and persist config.
    args.output.mkdir(parents=True, exist_ok=False)
    _write_json(args.output / "opd_config.json", opd_config.to_dict())

    torch.manual_seed(args.seed)
    optimizer = torch.optim.AdamW(
        student.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    data_gen = torch.Generator().manual_seed(args.seed)
    rollout_gen = torch.Generator().manual_seed(trajectory_cfg.seed)

    valid_batches = _deterministic_eval_batches(
        rows["valid"], args.seq_len, args.batch_size, args.eval_batches
    )
    if not valid_batches:
        raise ValueError("validation split produced zero evaluation batches")

    @torch.no_grad()
    def evaluate_validation() -> dict[str, float]:
        student.eval()
        total_ce = 0.0
        total_teacher_ce = 0.0
        total_kl = 0.0
        total_tokens = 0
        for inputs, labels, mask in valid_batches:
            s_logits = student(inputs)
            t_logits = teacher(inputs)
            _, stats = distillation_loss(
                s_logits,
                t_logits,
                mask,
                objective=loss_cfg.objective,
                temperature=loss_cfg.temperature,
                labels=labels,
                sft_alpha=0.0,
            )
            n_tok = stats["supervised_tokens"]
            total_ce += stats["student_nll"] * n_tok
            total_teacher_ce += stats["teacher_nll"] * n_tok
            total_kl += stats["kl_loss"] * n_tok
            total_tokens += n_tok
        student.train()
        return {
            "valid_loss": total_ce / total_tokens,
            "valid_kl_loss": total_kl / total_tokens,
            "teacher_valid_loss": total_teacher_ce / total_tokens,
        }

    total_supervised_tokens = 0
    total_student_trajectories = 0
    total_teacher_trajectories = 0
    train_kl_history: list[float] = []
    last_train_stats: dict[str, Any] = {}

    with (args.output / "metrics.jsonl").open("w", encoding="utf-8") as metrics_file:
        def write_metric(row: dict[str, Any]) -> None:
            metrics_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            metrics_file.flush()

        initial_eval = evaluate_validation()
        write_metric({"step": 0, "split": "valid", **initial_eval})

        train_rows = rows["train"]
        student.train()
        for step in range(1, args.steps + 1):
            batch_indices = torch.randint(
                len(train_rows), (args.batch_size,), generator=data_gen
            ).tolist()
            batch_rows = [train_rows[i] for i in batch_indices]

            # Collect trajectories according to trajectory_source contract.
            if trajectory_cfg.mode == "student_on_policy":
                trajectories = _sample_responses_for_rows(
                    student,
                    batch_rows,
                    seq_len=args.seq_len,
                    max_new_tokens=trajectory_cfg.max_new_tokens,
                    temperature=trajectory_cfg.temperature,
                    top_k=trajectory_cfg.top_k,
                    generator=rollout_gen,
                )
                n_student_traj = len(batch_rows)
                n_teacher_traj = 0
            elif trajectory_cfg.mode == "teacher_off_policy":
                trajectories = _sample_responses_for_rows(
                    teacher,
                    batch_rows,
                    seq_len=args.seq_len,
                    max_new_tokens=trajectory_cfg.max_new_tokens,
                    temperature=trajectory_cfg.temperature,
                    top_k=trajectory_cfg.top_k,
                    generator=rollout_gen,
                )
                n_student_traj = 0
                n_teacher_traj = len(batch_rows)
            else:
                n_student_traj, n_teacher_traj = _choose_mixed_split(
                    len(batch_rows), float(trajectory_cfg.student_ratio), rollout_gen
                )
                trajectories = []
                if n_student_traj > 0:
                    trajectories.extend(
                        _sample_responses_for_rows(
                            student,
                            batch_rows[:n_student_traj],
                            seq_len=args.seq_len,
                            max_new_tokens=trajectory_cfg.max_new_tokens,
                            temperature=trajectory_cfg.temperature,
                            top_k=trajectory_cfg.top_k,
                            generator=rollout_gen,
                        )
                    )
                if n_teacher_traj > 0:
                    trajectories.extend(
                        _sample_responses_for_rows(
                            teacher,
                            batch_rows[n_student_traj:],
                            seq_len=args.seq_len,
                            max_new_tokens=trajectory_cfg.max_new_tokens,
                            temperature=trajectory_cfg.temperature,
                            top_k=trajectory_cfg.top_k,
                            generator=rollout_gen,
                        )
                    )

            total_student_trajectories += n_student_traj
            total_teacher_trajectories += n_teacher_traj

            traj_inputs, traj_labels, traj_mask = _pack_trajectories(
                trajectories, args.seq_len
            )

            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                teacher_logits = teacher(traj_inputs)

            aux_loss_val = 0.0
            if isinstance(student, MoEGPT):
                student_logits, aux_loss = student(traj_inputs, return_aux_loss=True)
            else:
                student_logits = student(traj_inputs)
                aux_loss = None

            loss_tensor, stats = distillation_loss(
                student_logits,
                teacher_logits,
                traj_mask,
                objective=loss_cfg.objective,
                temperature=loss_cfg.temperature,
                labels=traj_labels,
                sft_alpha=0.0,
            )

            # When sft_alpha > 0, mix ground-truth SFT supervision for the same batch rows.
            if loss_cfg.sft_alpha > 0.0:
                sft_inputs, sft_labels, sft_mask = _pack_sft_batch(
                    batch_rows, args.seq_len
                )
                sft_logits = student(sft_inputs)
                sft_ce = F.cross_entropy(
                    sft_logits[sft_mask].float(), sft_labels[sft_mask], reduction="mean"
                )
                loss_tensor = loss_tensor + loss_cfg.sft_alpha * sft_ce
                stats["sft_loss"] = float(sft_ce.detach().item())
                stats["total_loss"] = float(loss_tensor.detach().item())

            if aux_loss is not None and student.config.aux_loss_coef > 0.0:
                aux_loss_val = float(aux_loss.detach().item())
                loss_tensor = loss_tensor + student.config.aux_loss_coef * aux_loss
                stats["total_loss"] = float(loss_tensor.detach().item())

            if not torch.isfinite(loss_tensor):
                raise RuntimeError(f"non-finite OPD loss at step {step}")

            loss_tensor.backward()
            torch.nn.utils.clip_grad_norm_(
                student.parameters(), args.grad_clip, error_if_nonfinite=True
            )
            optimizer.step()

            total_supervised_tokens += int(stats["supervised_tokens"])
            train_kl_history.append(float(stats["kl_loss"]))
            last_train_stats = dict(stats)
            write_metric(
                {
                    "step": step,
                    "split": "train",
                    "loss": stats["total_loss"],
                    "kl_loss": stats["kl_loss"],
                    "sft_loss": stats["sft_loss"],
                    "aux_loss": aux_loss_val,
                    "teacher_nll": stats["teacher_nll"],
                    "student_nll": stats["student_nll"],
                    "supervised_tokens": stats["supervised_tokens"],
                    "student_trajectories": n_student_traj,
                    "teacher_trajectories": n_teacher_traj,
                }
            )

        final_eval = evaluate_validation()
        write_metric({"step": args.steps, "split": "valid", **final_eval})

    # Defensive verification that frozen teacher weights never changed.
    teacher_weights_after = model_weights_sha256(teacher)
    if teacher_weights_after != teacher_weights_before:
        raise RuntimeError(
            "frozen teacher weights changed during OPD training: "
            f"before={teacher_weights_before}, after={teacher_weights_after}"
        )

    checkpoint_path = args.output / "checkpoint.pt"
    torch.save(
        serialize_model_checkpoint(
            student,
            stage="opd",
            step=args.steps,
            extra={
                "teacher_checkpoint": str(args.teacher_checkpoint),
                "teacher_weights_sha256": teacher_weights_before,
                "vocab_sha256": alignment_cfg.vocab_sha256,
            },
        ),
        checkpoint_path,
    )
    student_ckpt_ref = CheckpointRef(
        backend="torch",
        format="pt",
        path=str(checkpoint_path),
        step=args.steps,
        sha256=file_sha256(checkpoint_path),
        metadata={
            "arch": student_arch,
            "stage": "opd",
            "parameters": student.num_parameters(),
        },
    )

    # Update final student contract with saved checkpoint & final weights fingerprint.
    final_student_endpoint = ModelEndpointConfig(
        path=str(checkpoint_path),
        checkpoint_ref=student_ckpt_ref,
        init_checkpoint_ref=student_init_ref,
        arch=student_arch,
        model_config=asdict(student.config),
        parameters=student.num_parameters(),
        frozen=False,
        weights_sha256=model_weights_sha256(student),
    )

    elapsed_seconds = time.monotonic() - start_time
    contracts_payload = {
        "teacher": teacher_endpoint.to_dict(),
        "student": final_student_endpoint.to_dict(),
        "trajectory_source": trajectory_cfg.to_dict(),
        "tokenizer_alignment": alignment_cfg.to_dict(),
        "distillation_loss": loss_cfg.to_dict(),
    }

    run_summary = RunSummary(
        schema_version=SCHEMA_VERSION,
        backend="torch",
        stage="opd",
        status="completed",
        steps=args.steps,
        metrics={
            "initial_valid_loss": initial_eval["valid_loss"],
            "valid_loss": final_eval["valid_loss"],
            "initial_valid_kl_loss": initial_eval["valid_kl_loss"],
            "valid_kl_loss": final_eval["valid_kl_loss"],
            "teacher_valid_loss": final_eval["teacher_valid_loss"],
            "initial_train_kl_loss": train_kl_history[0],
            "final_train_kl_loss": train_kl_history[-1],
            "final_teacher_nll": float(last_train_stats["teacher_nll"]),
            "final_student_nll": float(last_train_stats["student_nll"]),
        },
        tokens={
            "train_token_slots": args.steps * args.batch_size * args.seq_len,
            "supervised_tokens": total_supervised_tokens,
        },
        checkpoint=student_ckpt_ref,
        elapsed_seconds=elapsed_seconds,
        extra={
            "teacher_weights_unchanged": True,
            "student_trajectories": total_student_trajectories,
            "teacher_trajectories": total_teacher_trajectories,
        },
    )

    summary_payload = {
        **run_summary.to_dict(),
        **contracts_payload,
    }
    # Verify summary strictly conforms to unified RunSummary contract.
    validate_run_summary(summary_payload)
    _write_json(args.output / "summary.json", summary_payload)
    return summary_payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        run_opd(args)
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
        print(f"OPD error: {error}", file=sys.stderr)
        return 1
    print(f"OPD output: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
