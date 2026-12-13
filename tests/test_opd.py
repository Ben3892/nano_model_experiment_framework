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
from src.opd.losses import distillation_loss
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


if __name__ == "__main__":
    unittest.main()
