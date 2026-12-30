"""Unit and end-to-end tests for On-Policy Distillation (`src/opd/`)."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from src.contracts import validate_checkpoint_ref, validate_run_summary
from src.experiment_data import EOS, IGNORE, VOCAB_SIZE, builtin_rows, sft_example
from src.models.dense_model import DenseGPT, DenseGPTConfig
from src.models.moe_model import MoEGPT, MoEGPTConfig
from src.models.registry import load_model_from_checkpoint, serialize_model_checkpoint
from src.opd.align import compute_vocab_sha256, verify_tokenizer_alignment
from src.opd.losses import (
    _ChunkedCrossEntropyFunction,
    _ChunkedKLDivFunction,
    chunked_cross_entropy,
    distillation_loss,
    masked_distillation_loss,
)
from src.opd.run_opd import (
    _pack_trajectories,
    main,
    model_weights_sha256,
    parse_args,
    run_opd,
)


def _train_synthetic_teacher(
    checkpoint_path: Path,
    *,
    seq_len: int = 64,
    num_layers: int = 2,
    hidden_size: int = 96,
    intermediate_size: int = 192,
    num_heads: int = 4,
    steps: int = 35,
    seed: int = 101,
) -> tuple[DenseGPT, float]:
    """Train a stronger synthetic SFT teacher on builtin byte-token SFT rows."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    config = DenseGPTConfig(
        vocab_size=VOCAB_SIZE,
        max_seq_len=seq_len,
        num_layers=num_layers,
        num_heads=num_heads,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
    )
    teacher = DenseGPT(config)
    train_rows = builtin_rows("sft", "train")
    valid_rows = builtin_rows("sft", "valid")
    train_inputs, train_labels = zip(*(sft_example(row, seq_len) for row in train_rows))
    train_inputs_t = torch.tensor(train_inputs, dtype=torch.long)
    train_labels_t = torch.tensor(train_labels, dtype=torch.long)
    valid_inputs, valid_labels = zip(*(sft_example(row, seq_len) for row in valid_rows))
    valid_inputs_t = torch.tensor(valid_inputs, dtype=torch.long)
    valid_labels_t = torch.tensor(valid_labels, dtype=torch.long)

    gen = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(teacher.parameters(), lr=4e-3, weight_decay=0.01)
    teacher.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        idx = torch.randint(len(train_inputs_t), (8,), generator=gen)
        logits = teacher(train_inputs_t[idx])
        mask = train_labels_t[idx].ne(IGNORE)
        loss = F.cross_entropy(logits[mask], train_labels_t[idx][mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
        optimizer.step()

    teacher.eval()
    with torch.no_grad():
        v_logits = teacher(valid_inputs_t)
        v_mask = valid_labels_t.ne(IGNORE)
        teacher_valid_loss = float(F.cross_entropy(v_logits[v_mask], valid_labels_t[v_mask]).item())

    torch.save(
        serialize_model_checkpoint(teacher, stage="sft", step=steps),
        checkpoint_path,
    )
    return teacher, teacher_valid_loss


class OPDLossesAndAlignmentTest(unittest.TestCase):
    def test_distillation_losses_masking_temperature_and_sft_mix(self) -> None:
        torch.manual_seed(0)
        student_logits = torch.randn(2, 6, 16, requires_grad=True)
        teacher_logits = torch.randn(2, 6, 16, requires_grad=True)
        mask = torch.tensor(
            [
                [False, False, True, True, True, False],
                [False, True, True, False, False, False],
            ],
            dtype=torch.bool,
        )
        labels = torch.randint(0, 16, (2, 6))

        # Identical distributions yield ~0 divergence for all objectives.
        same = teacher_logits.detach().clone().requires_grad_(True)
        for obj in ("reverse_kl", "forward_kl", "jsd"):
            loss, stats = distillation_loss(same, teacher_logits, mask, objective=obj)
            self.assertAlmostEqual(loss.item(), 0.0, places=5)
            self.assertEqual(stats["supervised_tokens"], 5)
            self.assertTrue(torch.isfinite(torch.tensor(stats["teacher_nll"])))
            self.assertTrue(torch.isfinite(torch.tensor(stats["student_nll"])))

        # Temperature scaling scales by T^2 when comparing identical softened logits.
        loss_t1, _ = distillation_loss(
            student_logits, teacher_logits, mask, objective="reverse_kl", temperature=1.0
        )
        loss_t2, _ = distillation_loss(
            student_logits * 2.0, teacher_logits * 2.0, mask, objective="reverse_kl", temperature=2.0
        )
        self.assertAlmostEqual(loss_t2.item(), loss_t1.item() * 4.0, places=5)

        # Unmasked positions receive exactly zero gradient; teacher never receives gradient.
        s = student_logits.detach().clone().requires_grad_(True)
        t = teacher_logits.detach().clone().requires_grad_(True)
        total, stats = distillation_loss(
            s, t, mask, objective="reverse_kl", temperature=1.5, labels=labels, sft_alpha=0.25
        )
        self.assertGreater(stats["kl_loss"], 0.0)
        self.assertGreater(stats["sft_loss"], 0.0)
        self.assertAlmostEqual(
            stats["total_loss"], stats["kl_loss"] + 0.25 * stats["sft_loss"], places=5
        )
        total.backward()
        self.assertIsNone(t.grad)
        assert s.grad is not None
        self.assertTrue(bool((s.grad[~mask] == 0.0).all()))
        self.assertGreater(s.grad[mask].abs().max().item(), 0.0)

        # JSD is symmetric between student and teacher.
        jsd_st, _ = distillation_loss(student_logits, teacher_logits, mask, objective="jsd")
        jsd_ts, _ = distillation_loss(teacher_logits, student_logits, mask, objective="jsd")
        self.assertAlmostEqual(jsd_st.item(), jsd_ts.item(), places=6)

        # Zero valid tokens in one sample of a batch produces finite loss and zero grad on that sample.
        partial_zero_mask = torch.tensor(
            [
                [False, False, False, False, False, False],
                [False, True, True, False, False, False],
            ],
            dtype=torch.bool,
        )
        s_partial = student_logits.detach().clone().requires_grad_(True)
        loss_partial, stats_partial = distillation_loss(
            s_partial, teacher_logits, partial_zero_mask, objective="reverse_kl", labels=labels, sft_alpha=0.1
        )
        self.assertTrue(torch.isfinite(loss_partial))
        self.assertEqual(stats_partial["supervised_tokens"], 2)
        loss_partial.backward()
        assert s_partial.grad is not None
        self.assertTrue(torch.isfinite(s_partial.grad).all())
        self.assertTrue(bool((s_partial.grad[0] == 0.0).all()))
        self.assertGreater(s_partial.grad[1, 1:3].abs().max().item(), 0.0)

        # Zero valid tokens across the entire batch never divides by zero or produces NaN.
        empty_mask = torch.zeros_like(mask)
        for obj in ("reverse_kl", "forward_kl", "jsd"):
            s_zero = student_logits.detach().clone().requires_grad_(True)
            t_zero = teacher_logits.detach().clone().requires_grad_(True)
            loss_zero, stats_zero = distillation_loss(
                s_zero, t_zero, empty_mask, objective=obj, labels=labels, sft_alpha=0.2
            )
            self.assertTrue(torch.isfinite(loss_zero))
            self.assertEqual(loss_zero.item(), 0.0)
            self.assertEqual(stats_zero["supervised_tokens"], 0)
            self.assertEqual(stats_zero["kl_loss"], 0.0)
            self.assertEqual(stats_zero["teacher_nll"], 0.0)
            self.assertEqual(stats_zero["student_nll"], 0.0)
            loss_zero.backward()
            self.assertIsNone(t_zero.grad)
            assert s_zero.grad is not None
            self.assertTrue(torch.isfinite(s_zero.grad).all())
            self.assertTrue(bool((s_zero.grad == 0.0).all()))

        # sft_alpha > 0 without labels is still rejected.
        with self.assertRaises(ValueError):
            distillation_loss(student_logits, teacher_logits, mask, sft_alpha=0.5, labels=None)

    def test_chunked_distillation_loss_matches_full_autograd_and_gradcheck(self) -> None:
        torch.manual_seed(17)
        s_base = torch.randn(11, 23, dtype=torch.float32)
        t_base = torch.randn(11, 23, dtype=torch.float32)
        targets = torch.randint(0, 23, (11,), dtype=torch.long)

        def _ref_loss(s: torch.Tensor, t: torch.Tensor, objective: str, temp: float, y: torch.Tensor | None, alpha: float):
            inv_t = 1.0 / temp
            log_ps = F.log_softmax(s * inv_t, dim=-1)
            log_pt = F.log_softmax(t.detach() * inv_t, dim=-1)
            ps = log_ps.exp()
            pt = log_pt.exp()
            if objective == "reverse_kl":
                div = (ps * (log_ps - log_pt)).sum(dim=-1)
            elif objective == "forward_kl":
                div = (pt * (log_pt - log_ps)).sum(dim=-1)
            else:
                log_m = torch.logaddexp(log_ps, log_pt) - torch.log(torch.tensor(2.0))
                div = 0.5 * ((ps * (log_ps - log_m)).sum(dim=-1) + (pt * (log_pt - log_m)).sum(dim=-1))
            kl = div.mean() * (temp ** 2)
            if alpha > 0.0 and y is not None:
                return kl + alpha * F.cross_entropy(s, y, reduction="mean")
            return kl

        for objective in ("reverse_kl", "forward_kl", "jsd"):
            for temp in (1.0, 1.7):
                for alpha, use_y in ((0.0, False), (0.0, True), (0.35, True)):
                    y = targets if use_y else None
                    s_ref = s_base.clone().requires_grad_(True)
                    ref = _ref_loss(s_ref, t_base, objective, temp, y, alpha)
                    ref.backward()
                    assert s_ref.grad is not None

                    for chunk_size in (1, 3, 7, None):
                        s_chk = s_base.clone().requires_grad_(True)
                        t_chk = t_base.clone().requires_grad_(True)
                        loss, stats = masked_distillation_loss(
                            s_chk,
                            t_chk,
                            objective=objective,
                            temperature=temp,
                            target_tokens=y,
                            sft_alpha=alpha,
                            chunk_size=chunk_size,
                        )
                        loss.backward()
                        self.assertIsNone(t_chk.grad)
                        assert s_chk.grad is not None
                        self.assertAlmostEqual(loss.item(), ref.item(), places=5)
                        self.assertTrue(
                            torch.allclose(s_chk.grad, s_ref.grad, atol=1e-5, rtol=1e-4),
                            f"grad mismatch obj={objective} T={temp} alpha={alpha} chunk={chunk_size}",
                        )
                        self.assertEqual(stats["supervised_tokens"], 11)

        # Verify analytic gradients via finite-difference gradcheck in float64.
        torch.manual_seed(29)
        s64 = torch.randn(5, 7, dtype=torch.float64, requires_grad=True)
        t64 = torch.randn(5, 7, dtype=torch.float64)
        y64 = torch.randint(0, 7, (5,), dtype=torch.long)
        for objective in ("reverse_kl", "forward_kl", "jsd"):
            self.assertTrue(
                torch.autograd.gradcheck(
                    lambda x: _ChunkedKLDivFunction.apply(x, t64, objective, 1.3, 2),
                    (s64,),
                    eps=1e-6,
                    atol=1e-5,
                )
            )
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda x: _ChunkedCrossEntropyFunction.apply(x, y64, 2),
                (s64,),
                eps=1e-6,
                atol=1e-5,
            )
        )

        # Verify bf16 logits compute finite loss & bf16 gradients cleanly.
        s_bf16 = s_base.to(torch.bfloat16).requires_grad_(True)
        t_bf16 = t_base.to(torch.bfloat16)
        loss_bf16, _ = masked_distillation_loss(
            s_bf16, t_bf16, objective="reverse_kl", temperature=1.0, target_tokens=targets, sft_alpha=0.1, chunk_size=4
        )
        loss_bf16.backward()
        assert s_bf16.grad is not None
        self.assertEqual(s_bf16.grad.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(s_bf16.grad).all())
        ce_val = chunked_cross_entropy(s_base.clone().requires_grad_(True), targets, chunk_size=4)
        self.assertAlmostEqual(ce_val.item(), F.cross_entropy(s_base, targets).item(), places=6)

    def test_verify_tokenizer_alignment_accepts_aligned_and_rejects_mismatched(self) -> None:
        teacher = DenseGPT(
            DenseGPTConfig(
                vocab_size=VOCAB_SIZE, max_seq_len=64, num_layers=2, num_heads=4, hidden_size=64
            )
        )
        student = MoEGPT(
            MoEGPTConfig(
                vocab_size=VOCAB_SIZE,
                max_seq_len=64,
                num_layers=1,
                num_heads=4,
                hidden_size=32,
                num_experts=4,
                top_k_experts=2,
            )
        )
        aligned = verify_tokenizer_alignment(teacher, student, VOCAB_SIZE, 64)
        self.assertEqual(aligned.mode, "exact_vocab")
        self.assertEqual(aligned.vocab_size, VOCAB_SIZE)
        self.assertEqual(aligned.vocab_sha256, compute_vocab_sha256(VOCAB_SIZE))
        self.assertEqual(aligned.max_seq_len, 64)

        # Vocab mismatch fails loudly.
        bad_vocab_student = DenseGPT(
            DenseGPTConfig(
                vocab_size=VOCAB_SIZE + 1, max_seq_len=64, num_layers=1, num_heads=4, hidden_size=32
            )
        )
        with self.assertRaisesRegex(ValueError, "vocab_size"):
            verify_tokenizer_alignment(teacher, bad_vocab_student, VOCAB_SIZE, 64)

        # Sequence length underflow fails loudly.
        short_student = DenseGPT(
            DenseGPTConfig(
                vocab_size=VOCAB_SIZE, max_seq_len=32, num_layers=1, num_heads=4, hidden_size=32
            )
        )
        with self.assertRaisesRegex(ValueError, "max_seq_len"):
            verify_tokenizer_alignment(teacher, short_student, VOCAB_SIZE, 64)


class OPDEndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmpdir.name).resolve()
        cls.teacher_ckpt = cls.root / "teacher.pt"
        cls.teacher_model, cls.teacher_valid_loss = _train_synthetic_teacher(
            cls.teacher_ckpt, seq_len=64, steps=35
        )
        cls.teacher_tensors_before = {
            name: tensor.detach().cpu().clone()
            for name, tensor in cls.teacher_model.state_dict().items()
        }
        cls.teacher_hash_before = model_weights_sha256(cls.teacher_model)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_misaligned_vocab_or_seq_len_rejects_before_creating_output_dir(self) -> None:
        # 1) Student checkpoint with mismatched vocab_size
        bad_vocab_ckpt = self.root / "bad_vocab_student.pt"
        bad_student = DenseGPT(
            DenseGPTConfig(
                vocab_size=VOCAB_SIZE + 5,
                max_seq_len=64,
                num_layers=1,
                num_heads=4,
                hidden_size=32,
                intermediate_size=64,
            )
        )
        torch.save(
            serialize_model_checkpoint(bad_student, stage="pretrain", step=1),
            bad_vocab_ckpt,
        )
        out_vocab = self.root / "fail_vocab"
        args_vocab = parse_args(
            [
                "--teacher-checkpoint",
                str(self.teacher_ckpt),
                "--student-checkpoint",
                str(bad_vocab_ckpt),
                "--output",
                str(out_vocab),
                "--steps",
                "2",
            ]
        )
        with self.assertRaisesRegex(ValueError, "vocab_size"):
            run_opd(args_vocab)
        self.assertFalse(out_vocab.exists())

        # 2) Student checkpoint with max_seq_len < seq_len
        short_ckpt = self.root / "short_student.pt"
        short_student = DenseGPT(
            DenseGPTConfig(
                vocab_size=VOCAB_SIZE,
                max_seq_len=32,
                num_layers=1,
                num_heads=4,
                hidden_size=32,
                intermediate_size=64,
            )
        )
        torch.save(
            serialize_model_checkpoint(short_student, stage="pretrain", step=1),
            short_ckpt,
        )
        out_seq = self.root / "fail_seq"
        with contextlib.redirect_stderr(io.StringIO()) as err_buf:
            code = main(
                [
                    "--teacher-checkpoint",
                    str(self.teacher_ckpt),
                    "--student-checkpoint",
                    str(short_ckpt),
                    "--output",
                    str(out_seq),
                    "--seq-len",
                    "64",
                    "--steps",
                    "2",
                ]
            )
        self.assertEqual(code, 1)
        self.assertIn("max_seq_len", err_buf.getvalue())
        self.assertFalse(out_seq.exists())

    def test_self_distillation_teacher_equals_student_has_zero_kl_and_exact_shift(self) -> None:
        # Verify trajectory packing shift & mask alignment explicitly.
        prefix = [10, 20, 30]
        response = [40, 50, EOS]
        packed_in, packed_lbl, packed_mask = _pack_trajectories([(prefix, response)], seq_len=8)
        self.assertEqual(packed_in[0, :6].tolist(), [10, 20, 30, 40, 50, EOS])
        self.assertEqual(packed_mask[0].tolist(), [False, False, True, True, True, False, False, False])
        self.assertEqual(packed_lbl[0, 2:5].tolist(), response)
        self.assertTrue(bool((packed_lbl[0, ~packed_mask[0]] == IGNORE).all()))

        # Self-distillation (student initialized from exact teacher checkpoint) must produce
        # strictly ~0 KL (< 1e-6) on both validation and on-policy trajectories for all objectives.
        for objective in ("reverse_kl", "forward_kl", "jsd"):
            with self.subTest(objective=objective):
                out_dir = self.root / f"self_distill_{objective}"
                args = parse_args(
                    [
                        "--teacher-checkpoint",
                        str(self.teacher_ckpt),
                        "--student-checkpoint",
                        str(self.teacher_ckpt),
                        "--output",
                        str(out_dir),
                        "--trajectory-mode",
                        "student_on_policy",
                        "--objective",
                        objective,
                        "--distill-temperature",
                        "1.2",
                        "--rollout-temperature",
                        "0.8",
                        "--max-new-tokens",
                        "10",
                        "--steps",
                        "2",
                        "--batch-size",
                        "4",
                        "--lr",
                        "0.001",
                        "--seed",
                        "99",
                    ]
                )
                summary = run_opd(args)
                self.assertLess(summary["metrics"]["initial_valid_kl_loss"], 1e-6)
                self.assertLess(summary["metrics"]["initial_train_kl_loss"], 1e-6)
                self.assertAlmostEqual(
                    summary["metrics"]["initial_valid_loss"],
                    summary["metrics"]["teacher_valid_loss"],
                    places=6,
                )

    def test_on_policy_reverse_kl_distillation_converges_and_preserves_teacher_and_contracts(
        self,
    ) -> None:
        self.assertLess(self.teacher_valid_loss, 0.5)
        output_dir = self.root / "opd_on_policy_reverse_kl"

        args = parse_args(
            [
                "--teacher-checkpoint",
                str(self.teacher_ckpt),
                "--output",
                str(output_dir),
                "--student-arch",
                "dense",
                "--student-num-layers",
                "1",
                "--student-num-heads",
                "4",
                "--student-hidden-size",
                "48",
                "--student-intermediate-size",
                "96",
                "--trajectory-mode",
                "student_on_policy",
                "--objective",
                "reverse_kl",
                "--distill-temperature",
                "1.0",
                "--rollout-temperature",
                "0.8",
                "--max-new-tokens",
                "8",
                "--steps",
                "24",
                "--batch-size",
                "4",
                "--eval-batches",
                "4",
                "--lr",
                "0.005",
                "--seed",
                "42",
            ]
        )
        summary = run_opd(args)

        # 1) Student is strictly smaller than teacher, and both KL and valid loss drop significantly.
        self.assertLess(summary["student"]["parameters"], summary["teacher"]["parameters"])
        self.assertLess(
            summary["metrics"]["valid_kl_loss"],
            summary["metrics"]["initial_valid_kl_loss"] - 0.8,
        )
        self.assertLess(
            summary["metrics"]["final_train_kl_loss"],
            summary["metrics"]["initial_train_kl_loss"] * 0.8,
        )
        self.assertLess(
            summary["metrics"]["valid_loss"],
            summary["metrics"]["initial_valid_loss"] * 0.65,
        )

        # 2) Teacher checkpoint weights are completely unchanged byte-for-byte.
        reloaded_teacher = load_model_from_checkpoint(self.teacher_ckpt)
        self.assertEqual(model_weights_sha256(reloaded_teacher), self.teacher_hash_before)
        for name, before_tensor in self.teacher_tensors_before.items():
            self.assertTrue(
                torch.equal(before_tensor, reloaded_teacher.state_dict()[name]),
                f"teacher tensor {name} mutated",
            )
        self.assertEqual(summary["teacher"]["weights_sha256"], self.teacher_hash_before)
        self.assertTrue(summary["teacher"]["frozen"])

        # 3) Both opd_config.json and summary.json contain all 5 required OPD contracts.
        opd_config_data = json.loads((output_dir / "opd_config.json").read_text(encoding="utf-8"))
        summary_data = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
        required_contracts = (
            "teacher",
            "student",
            "trajectory_source",
            "tokenizer_alignment",
            "distillation_loss",
        )
        for section in required_contracts:
            self.assertIn(section, opd_config_data)
            self.assertIn(section, summary_data)

        self.assertEqual(summary_data["trajectory_source"]["mode"], "student_on_policy")
        self.assertEqual(summary_data["trajectory_source"]["student_ratio"], 1.0)
        self.assertEqual(summary_data["tokenizer_alignment"]["mode"], "exact_vocab")
        self.assertEqual(summary_data["tokenizer_alignment"]["vocab_size"], VOCAB_SIZE)
        self.assertEqual(summary_data["distillation_loss"]["objective"], "reverse_kl")
        self.assertEqual(summary_data["distillation_loss"]["token_mask"], "response_and_eos")

        # 4) Unified RunSummary and CheckpointRef contracts validate cleanly.
        validated_summary = validate_run_summary(summary_data)
        self.assertEqual(validated_summary.stage, "opd")
        self.assertEqual(validated_summary.status, "completed")
        self.assertIsNotNone(validated_summary.checkpoint)
        validate_checkpoint_ref(summary_data["teacher"]["checkpoint_ref"])
        validate_checkpoint_ref(summary_data["student"]["checkpoint_ref"])

        # 5) Saved student checkpoint reloads cleanly via registry.
        reloaded_student = load_model_from_checkpoint(Path(summary_data["checkpoint"]["path"]))
        self.assertIsInstance(reloaded_student, DenseGPT)
        self.assertEqual(reloaded_student.num_parameters(), summary_data["student"]["parameters"])

        # 6) metrics.jsonl contains step 0 valid, steps 1..24 train, and step 24 valid.
        metric_rows = [
            json.loads(line)
            for line in (output_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        train_steps = [row["step"] for row in metric_rows if row["split"] == "train"]
        self.assertEqual(train_steps, list(range(1, 25)))
        self.assertTrue(all(row["supervised_tokens"] > 0 for row in metric_rows if row["split"] == "train"))

    def test_forward_kl_and_jsd_distillation_objectives_converge(self) -> None:
        for objective in ("forward_kl", "jsd"):
            with self.subTest(objective=objective):
                output_dir = self.root / f"opd_{objective}"
                args = parse_args(
                    [
                        "--teacher-checkpoint",
                        str(self.teacher_ckpt),
                        "--output",
                        str(output_dir),
                        "--student-arch",
                        "dense",
                        "--student-num-layers",
                        "1",
                        "--student-num-heads",
                        "4",
                        "--student-hidden-size",
                        "48",
                        "--student-intermediate-size",
                        "96",
                        "--trajectory-mode",
                        "student_on_policy",
                        "--objective",
                        objective,
                        "--distill-temperature",
                        "1.5",
                        "--max-new-tokens",
                        "8",
                        "--steps",
                        "20",
                        "--batch-size",
                        "4",
                        "--lr",
                        "0.006",
                        "--seed",
                        "55",
                    ]
                )
                summary = run_opd(args)
                self.assertLess(
                    summary["metrics"]["valid_kl_loss"],
                    summary["metrics"]["initial_valid_kl_loss"] * 0.85,
                )
                self.assertLess(
                    summary["metrics"]["final_train_kl_loss"],
                    summary["metrics"]["initial_train_kl_loss"] * 0.85,
                )
                self.assertLess(
                    summary["metrics"]["valid_loss"],
                    summary["metrics"]["initial_valid_loss"] * 0.7,
                )
                self.assertEqual(summary["distillation_loss"]["objective"], objective)

    def test_mixed_and_teacher_off_policy_modes_and_moe_student(self) -> None:
        # Mixed mode with sft_alpha > 0 and MoE student (cross-architecture distillation!).
        mixed_dir = self.root / "opd_mixed_moe"
        mixed_args = parse_args(
            [
                "--teacher-checkpoint",
                str(self.teacher_ckpt),
                "--output",
                str(mixed_dir),
                "--student-arch",
                "moe",
                "--student-num-layers",
                "1",
                "--student-num-heads",
                "4",
                "--student-hidden-size",
                "48",
                "--student-intermediate-size",
                "64",
                "--student-num-experts",
                "4",
                "--student-top-k-experts",
                "2",
                "--trajectory-mode",
                "mixed",
                "--student-ratio",
                "0.5",
                "--objective",
                "reverse_kl",
                "--sft-alpha",
                "0.2",
                "--max-new-tokens",
                "10",
                "--steps",
                "10",
                "--batch-size",
                "4",
                "--lr",
                "0.004",
                "--seed",
                "77",
            ]
        )
        mixed_summary = run_opd(mixed_args)
        self.assertEqual(mixed_summary["trajectory_source"]["mode"], "mixed")
        self.assertGreater(mixed_summary["extra"]["student_trajectories"], 0)
        self.assertGreater(mixed_summary["extra"]["teacher_trajectories"], 0)
        self.assertLess(
            mixed_summary["metrics"]["valid_loss"],
            mixed_summary["metrics"]["initial_valid_loss"],
        )
        reloaded_moe = load_model_from_checkpoint(Path(mixed_summary["checkpoint"]["path"]))
        self.assertIsInstance(reloaded_moe, MoEGPT)

        # Teacher off-policy mode via CLI main().
        off_policy_dir = self.root / "opd_teacher_off_policy"
        with contextlib.redirect_stdout(io.StringIO()):
            code = main(
                [
                    "--teacher-checkpoint",
                    str(self.teacher_ckpt),
                    "--output",
                    str(off_policy_dir),
                    "--student-arch",
                    "dense",
                    "--student-num-layers",
                    "1",
                    "--student-num-heads",
                    "4",
                    "--student-hidden-size",
                    "48",
                    "--student-intermediate-size",
                    "96",
                    "--trajectory-mode",
                    "teacher_off_policy",
                    "--objective",
                    "forward_kl",
                    "--max-new-tokens",
                    "10",
                    "--steps",
                    "12",
                    "--batch-size",
                    "4",
                    "--lr",
                    "0.005",
                    "--seed",
                    "88",
                ]
            )
        self.assertEqual(code, 0)
        off_summary = json.loads((off_policy_dir / "summary.json").read_text(encoding="utf-8"))
        validate_run_summary(off_summary)
        self.assertEqual(off_summary["trajectory_source"]["mode"], "teacher_off_policy")
        self.assertEqual(off_summary["extra"]["student_trajectories"], 0)
        self.assertEqual(off_summary["extra"]["teacher_trajectories"], 48)
        self.assertLess(
            off_summary["metrics"]["valid_loss"],
            off_summary["metrics"]["initial_valid_loss"],
        )

    def test_opd_cosine_lr_warmup_and_unlabeled_prompt_only_with_replay(self) -> None:
        train_gold = builtin_rows("sft", "train")
        valid_gold = builtin_rows("sft", "valid")

        prompt_only_path = self.root / "unlabeled_prompts.jsonl"
        replay_path = self.root / "gold_replay.jsonl"
        valid_path = self.root / "gold_valid.jsonl"

        # Unlabeled exploration prompts (no "response", extra unused "answer" field).
        prompt_only_path.write_text(
            "\n".join(
                json.dumps({"id": f"p-{i}", "prompt": row["prompt"], "answer": "ignored"})
                for i, row in enumerate(train_gold[:48])
            )
            + "\n",
            encoding="utf-8",
        )
        replay_path.write_text(
            "\n".join(json.dumps(row) for row in train_gold[48:]) + "\n",
            encoding="utf-8",
        )
        valid_path.write_text(
            "\n".join(json.dumps(row) for row in valid_gold) + "\n",
            encoding="utf-8",
        )

        # 1) Pure unlabeled prompt-only OPD with cosine LR + warmup + small loss_chunk_size.
        out_unlabeled = self.root / "opd_unlabeled_cosine"
        args_unlabeled = parse_args(
            [
                "--teacher-checkpoint",
                str(self.teacher_ckpt),
                "--output",
                str(out_unlabeled),
                "--train-data",
                str(prompt_only_path),
                "--valid-data",
                str(valid_path),
                "--student-arch",
                "dense",
                "--student-num-layers",
                "1",
                "--student-num-heads",
                "4",
                "--student-hidden-size",
                "48",
                "--student-intermediate-size",
                "96",
                "--trajectory-mode",
                "student_on_policy",
                "--objective",
                "reverse_kl",
                "--sft-alpha",
                "0.0",
                "--loss-chunk-size",
                "5",
                "--steps",
                "12",
                "--batch-size",
                "4",
                "--lr",
                "0.006",
                "--lr-schedule",
                "cosine",
                "--warmup-steps",
                "3",
                "--max-new-tokens",
                "8",
                "--seed",
                "123",
            ]
        )
        summary_u = run_opd(args_unlabeled)
        validate_run_summary(summary_u)
        self.assertTrue(summary_u["extra"]["prompt_only_train_data"])
        self.assertEqual(summary_u["lr_schedule"], "cosine")
        self.assertEqual(summary_u["warmup_steps"], 3)
        self.assertEqual(summary_u["loss_chunk_size"], 5)
        self.assertLess(
            summary_u["metrics"]["valid_kl_loss"],
            summary_u["metrics"]["initial_valid_kl_loss"],
        )

        # Verify warmup ramp (steps 1..3) and cosine decay (steps 3..12) in metrics.jsonl.
        metric_rows = [
            json.loads(line)
            for line in (out_unlabeled / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        lrs = [row["lr"] for row in metric_rows if row["split"] == "train"]
        self.assertEqual(len(lrs), 12)
        self.assertAlmostEqual(lrs[0], 0.006 * (1 / 3), places=7)
        self.assertAlmostEqual(lrs[1], 0.006 * (2 / 3), places=7)
        self.assertAlmostEqual(lrs[2], 0.006, places=7)
        self.assertGreater(lrs[2], lrs[6])
        self.assertGreater(lrs[6], lrs[-1])

        # 2) Unlabeled prompt-only OPD + gold replay anti-drift mixing (sft_alpha + replay_fraction + grad_accum).
        out_replay = self.root / "opd_unlabeled_replay"
        args_replay = parse_args(
            [
                "--teacher-checkpoint",
                str(self.teacher_ckpt),
                "--output",
                str(out_replay),
                "--train-data",
                str(prompt_only_path),
                "--valid-data",
                str(valid_path),
                "--replay-data",
                str(replay_path),
                "--replay-fraction",
                "0.25",
                "--sft-alpha",
                "0.2",
                "--student-arch",
                "dense",
                "--student-num-layers",
                "1",
                "--student-num-heads",
                "4",
                "--student-hidden-size",
                "48",
                "--student-intermediate-size",
                "96",
                "--trajectory-mode",
                "mixed",
                "--student-ratio",
                "0.5",
                "--grad-accum-steps",
                "2",
                "--loss-chunk-size",
                "4",
                "--steps",
                "10",
                "--batch-size",
                "4",
                "--lr",
                "0.005",
                "--lr-schedule",
                "cosine",
                "--warmup-steps",
                "2",
                "--max-new-tokens",
                "8",
                "--seed",
                "321",
            ]
        )
        summary_r = run_opd(args_replay)
        validate_run_summary(summary_r)
        self.assertTrue(summary_r["extra"]["prompt_only_train_data"])
        self.assertGreater(summary_r["extra"]["replay_trajectories"], 0)
        self.assertGreater(summary_r["extra"]["student_trajectories"], 0)
        self.assertGreater(summary_r["extra"]["teacher_trajectories"], 0)
        for line in (out_replay / "metrics.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["split"] == "train":
                self.assertGreater(row["anchor_tokens"], 0)
                self.assertEqual(row["student_generated_tokens"] + row["teacher_generated_tokens"],
                                 row["supervised_tokens"])
                self.assertEqual(len(row["data_order_sha256"]), 64)
        self.assertLess(
            summary_r["metrics"]["valid_loss"],
            summary_r["metrics"]["initial_valid_loss"],
        )

        # 3) Prompt-only train_data with sft_alpha > 0 and NO --replay-data must fail before creating output dir.
        out_bad = self.root / "opd_unlabeled_bad_sft_alpha"
        args_bad = parse_args(
            [
                "--teacher-checkpoint",
                str(self.teacher_ckpt),
                "--output",
                str(out_bad),
                "--train-data",
                str(prompt_only_path),
                "--valid-data",
                str(valid_path),
                "--sft-alpha",
                "0.1",
                "--steps",
                "2",
            ]
        )
        with self.assertRaisesRegex(ValueError, "prompt and response"):
            run_opd(args_bad)
        self.assertFalse(out_bad.exists())


if __name__ == "__main__":
    unittest.main()
