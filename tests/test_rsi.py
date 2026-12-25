import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from src.experiment_data import EOS, VOCAB_SIZE, sft_prompt_tokens
from src.models.dense_model import DenseGPT, DenseGPTConfig
from src.rsi.data import load_splits, make_demo, select_sft, write_jsonl
from src.rsi.evaluate import promotion, sample, verify
from src.rsi.planner import dsh_plan, dsh_plan_params
from src.rsi.run_round import main, parse_args, prefix_fingerprint, write_prefix_cache
from src.train import main as train_main, torch_config_from_args


class _StubGenerator:
    def __init__(self, sequences, device=None):
        self.sequences = sequences
        self.device = device
        self.seen_max_token_ids = []

    def eval(self):
        pass

    def generate(self, input_ids, max_new_tokens, temperature, top_k, max_token_id=None):
        self.seen_max_token_ids.append(max_token_id)
        rows = []
        for idx in range(input_ids.size(0)):
            suffix = self.sequences[idx % len(self.sequences)]
            rows.append(input_ids[idx].tolist() + suffix)
        return torch.tensor(rows, dtype=torch.long, device=input_ids.device)


class RsiTest(unittest.TestCase):
    def test_verifier_and_selection(self):
        self.assertEqual(verify("Check: 2+3=5\nFinal: +5", 5), "correct")
        self.assertEqual(verify("Reason\n  Final: -5", -5), "correct")
        self.assertEqual(verify("Reason\n\tFinal: +5 ", 5), "correct")
        self.assertEqual(verify("2+3=5", 5), "unparseable")
        self.assertEqual(verify("5", 5, ended=False), "no_eos")
        self.assertEqual(verify("6", 5), "wrong")
        questions = [{"id": "easy", "prompt": "easy"}, {"id": "mixed", "prompt": "mixed"}]
        rows, stats = select_sft(
            questions,
            [
                {"id": "easy", "response": "5", "result": "correct"},
                {"id": "easy", "response": " 5 ", "result": "correct"},
                {"id": "mixed", "response": "5", "result": "correct"},
                {"id": "mixed", "response": "6", "result": "wrong"},
            ],
            [{"prompt": "replay", "answer": 5}], 0.2, 42, 2,
        )
        self.assertEqual(rows, [{"prompt": "mixed", "response": "5"}])
        self.assertEqual(stats["always_correct_prompts"], 1)
        self.assertEqual(stats["replay_cycles"], 0)
        self.assertFalse(stats["replay_capped"])

    def test_sample_error_priority_and_rng_isolation(self):
        question = {"id": "q1", "family": "A", "prompt": "1+0=?", "answer": 1}
        prefix_len = len(sft_prompt_tokens(question["prompt"]))

        # Boundary: len(prefix) + max_new_tokens == seq_len without EOS -> no_eos (not too_long),
        # while invalid UTF-8 without EOS still takes precedence as invalid_bytes.
        args = SimpleNamespace(seq_len=prefix_len + 4, max_new_tokens=4, temperature=1.0, top_k=8)
        stub_no_eos = _StubGenerator([
            list(b"1234"),                  # full budget without EOS -> no_eos
            [0xFF, 0xFE, 0xFD, 0xFC],       # invalid UTF-8 without EOS -> invalid_bytes
        ])
        torch.manual_seed(12345)
        expected_after = torch.randint(0, 10000, (4,)).tolist()
        torch.manual_seed(12345)
        records_no_eos = sample(stub_no_eos, [question], 2, args, 42)
        actual_after = torch.randint(0, 10000, (4,)).tolist()
        self.assertEqual(actual_after, expected_after)
        self.assertEqual(stub_no_eos.seen_max_token_ids, [EOS])
        self.assertEqual([row["result"] for row in records_no_eos], ["no_eos", "invalid_bytes"])

        # With EOS present: reserved_token -> too_long -> verify(..., ended=True).
        stub_ended = _StubGenerator([
            list(b"<pad>") + [EOS],         # reserved token with EOS -> reserved_token
            list(b"1234") + [EOS, EOS],     # with EOS, 4 bytes + EOS > seq_len -> too_long
            list(b" 1") + [EOS, EOS, EOS, EOS],  # valid correct answer -> correct
        ])
        records_ended = sample(stub_ended, [question], 3, args, 42)
        self.assertEqual(
            [row["result"] for row in records_ended],
            ["reserved_token", "too_long", "correct"],
        )

        # Verify CUDA RNG device forwarding when CUDA is reported available.
        seen_devices = []

        @contextlib.contextmanager
        def fake_fork_rng(devices=None, **kwargs):
            seen_devices.append(list(devices))
            yield

        with patch("src.rsi.evaluate.torch.cuda.is_available", return_value=True), \
                patch("src.rsi.evaluate.torch.cuda.current_device", return_value=3), \
                patch("src.rsi.evaluate.torch.random.fork_rng", side_effect=fake_fork_rng):
            sample(_StubGenerator([list(b"1") + [EOS]]), [question], 1, args, 42)
        self.assertEqual(seen_devices, [[3]])

    def test_select_sft_edge_cases_and_replay_oversampling(self):
        # Unsampled questions (attempts == 0) must not count as always_correct_prompts.
        questions = [
            {"id": "q1", "prompt": "p1"},
            {"id": "q2", "prompt": "p2"},
        ]
        _, stats = select_sft(
            questions,
            [{"id": "q1", "response": "1", "result": "wrong"}],
            [{"prompt": "r1", "answer": 1}],
            0.2, 42, 100,
        )
        self.assertEqual(stats["always_correct_prompts"], 0)
        self.assertEqual(stats["zero_correct_prompts"], 2)

        # Unknown rollout question ID must raise ValueError even for non-correct rollouts.
        with self.assertRaisesRegex(ValueError, "unknown rollout question ID"):
            select_sft(
                questions,
                [{"id": "missing", "response": "1", "result": "wrong"}],
                [{"prompt": "r1", "answer": 1}],
                0.2, 42, 100,
            )

        # Oversample replay deterministically when replay pool < target_replay_tokens.
        fresh_questions = [{"id": f"q{i}", "prompt": f"p{i}"} for i in range(10)]
        rollouts = [{"id": f"q{i}", "response": "123", "result": "correct"} for i in range(10)]
        # fresh_tokens = 10 * (3 + 1) = 40; replay_fraction = 0.5 -> target = 40.
        # Single replay item has cost = 2 (response "5" + EOS), so needs 20 cycles.
        rows, stats = select_sft(
            fresh_questions,
            rollouts,
            [{"prompt": "r1", "answer": 5}],
            0.5, 42, 100,
        )
        self.assertEqual(stats["fresh_supervised_tokens"], 40)
        self.assertEqual(stats["replay_supervised_tokens"], 40)
        self.assertAlmostEqual(stats["actual_replay_fraction"], 0.5)
        self.assertEqual(stats["replay_cycles"], 20)
        self.assertFalse(stats["replay_capped"])
        self.assertEqual(len(rows), 10 + 20)

        # Respect max_replay_cycles cap and mark replay_capped=True.
        _, capped_stats = select_sft(
            fresh_questions,
            rollouts,
            [{"prompt": "r1", "answer": 5}],
            0.5, 42, 100,
            max_replay_cycles=5,
        )
        self.assertEqual(capped_stats["replay_cycles"], 5)
        self.assertTrue(capped_stats["replay_capped"])
        self.assertEqual(capped_stats["replay_supervised_tokens"], 10)

        # Single replay item larger than target_replay_tokens must terminate without looping.
        _, oversized_stats = select_sft(
            [{"id": "q0", "prompt": "p0"}],
            [{"id": "q0", "response": "1", "result": "correct"}],
            [{"prompt": "r1", "answer": 123456789}],
            0.5, 42, 100,
        )
        self.assertEqual(oversized_stats["replay_examples"], 0)
        self.assertEqual(oversized_stats["replay_cycles"], 0)
        self.assertFalse(oversized_stats["replay_capped"])

    def test_split_rejects_shared_family_and_malformed_json(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / "data"
            make_demo(root)
            blind = root / "blind.jsonl"
            original = blind.read_text(encoding="utf-8")
            blind.write_text(original.replace('"family": "K"', '"family": "A"'), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "family appears in multiple splits"):
                load_splits(root, 64, 4)

            blind.write_text(original.splitlines()[0] + "\n{bad json\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"blind\.jsonl:2: invalid JSON"):
                load_splits(root, 64, 4)

    def test_run_round_validates_config_and_budget_before_creating_output(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory).resolve()
            data = root / "data"
            make_demo(data)

            # Mismatched Torch model config (num_layers=3) fails before creating output dir.
            bad_config = DenseGPTConfig(
                vocab_size=VOCAB_SIZE,
                max_seq_len=64,
                num_layers=3,
                hidden_size=128,
                intermediate_size=256,
                num_heads=4,
            )
            bad_model = DenseGPT(bad_config)
            bad_ckpt = root / "bad_ckpt.pt"
            torch.save(
                {"stage": "sft", "step": 1, "model_config": vars(bad_config), "model": bad_model.state_dict()},
                bad_ckpt,
            )
            out_bad_cfg = root / "out-bad-cfg"
            with contextlib.redirect_stderr(io.StringIO()) as errors:
                rc = main([
                    "--data-dir", str(data), "--init-from", str(bad_ckpt),
                    "--output", str(out_bad_cfg), "--rounds", "1",
                ])
            self.assertEqual(rc, 1)
            self.assertIn("does not match expected model config", errors.getvalue())
            self.assertFalse(out_bad_cfg.exists())

            # Insufficient budget in --demo mode fails without creating output directory.
            out_budget = root / "out-low-budget"
            with contextlib.redirect_stderr(io.StringIO()) as errors:
                rc = main([
                    "--demo", "--output", str(out_budget), "--max-generated-tokens", "1",
                ])
            self.assertEqual(rc, 1)
            self.assertIn("budget", errors.getvalue())
            self.assertFalse(out_budget.exists())

    def test_family_regression_blocks_promotion(self):
        prior = [
            {"id": str(i), "family": "target" if i < 8 else "guardrail", "correct": 4, "samples": 8}
            for i in range(10)
        ]
        good = [dict(row, correct=6) for row in prior]
        regressed = [dict(row, correct=8 if i < 8 else 2) for i, row in enumerate(prior)]
        self.assertTrue(promotion(prior, good, 0.02, 0.02, 0)["promoted"])
        rejected = promotion(prior, regressed, 0.02, 0.02, 0)
        self.assertGreater(rejected["gain"], 0)
        self.assertFalse(rejected["promoted"])

    def test_dsh_only_accepts_replay_fraction(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory).resolve()
            for document, expected in [
                ('{"replay_fraction":0.4}', 0.4),
                ('Here is my plan:\n```json\n{"replay_fraction": 0.35}\n```', 0.35),
                ('{"replay_fraction":0.4,"min_gain":0}', 0.2),
                ('{"replay_fraction": true}', 0.2),
                ('{"replay_fraction": NaN}', 0.2),
                ('{"replay_fraction": Infinity}', 0.2),
                ('```json\n{"replay_fraction": 0.3}\n```\n```json\n{"replay_fraction": 0.4}\n```', 0.2),
            ]:
                with self.subTest(document=document), patch("src.rsi.planner.subprocess.run") as run_mock:
                    run_mock.return_value = subprocess.CompletedProcess([], 0, document, "")
                    fraction = dsh_plan("/dsh", 10, {"round": 1}, output, 0.2)
                    self.assertEqual(fraction, expected)
                    self.assertEqual(run_mock.call_args.args[0], ["/dsh", "--profile", "headless"])
                    self.assertEqual(run_mock.call_args.kwargs["env"]["DSH_PERMISSION_MODE"], "read-only")
                    self.assertIn("round", run_mock.call_args.kwargs["input"])

            # TimeoutExpired with bytes stdout/stderr must decode and persist partial logs.
            with patch(
                "src.rsi.planner.subprocess.run",
                side_effect=subprocess.TimeoutExpired(["/dsh"], 10, output=b"partial out\xff", stderr=b"partial err"),
            ):
                fraction = dsh_plan("/dsh", 10, {"round": 1}, output, 0.2)
            self.assertEqual(fraction, 0.2)
            self.assertIn("partial out", (output / "dsh.stdout").read_text(encoding="utf-8"))
            self.assertEqual((output / "dsh.stderr").read_text(encoding="utf-8"), "partial err")

            # Multi-parameter whitelist accepts valid bounded updates and rejects bool/out-of-range/unknown keys.
            current = {"replay_fraction": 0.2, "lr": 0.001, "temperature": 1.0}
            with patch("src.rsi.planner.subprocess.run") as run_mock:
                run_mock.return_value = subprocess.CompletedProcess(
                    [], 0, '```json\n{"replay_fraction": 0.3, "lr": 0.002, "temperature": 0.8}\n```', ""
                )
                updated = dsh_plan_params("/dsh", 10, {"round": 1}, output, current)
            self.assertEqual(updated, {"replay_fraction": 0.3, "lr": 0.002, "temperature": 0.8})

            for bad in (
                '{"replay_fraction": 0.3, "lr": true}',
                '{"replay_fraction": 0.3, "lr": 5.0}',
                '{"replay_fraction": 0.3, "unknown": 1}',
            ):
                with self.subTest(bad=bad), patch("src.rsi.planner.subprocess.run") as run_mock:
                    run_mock.return_value = subprocess.CompletedProcess([], 0, bad, "")
                    fallback = dsh_plan_params("/dsh", 10, {"round": 1}, output, current)
                    self.assertEqual(fallback, current)

    def test_verifiers_exact_match_and_numeric_tol(self):
        self.assertEqual(verify("Final:  Blue Sky ", "blue sky", verifier="exact_match"), "correct")
        self.assertEqual(verify("Red", "blue sky", verifier="exact_match"), "wrong")
        self.assertEqual(verify("   ", "blue", verifier="exact_match"), "unparseable")
        self.assertEqual(verify("blue", "blue", ended=False, verifier="exact_match"), "no_eos")

        self.assertEqual(verify("step\n  Final: 3.1415926", 3.1415927, verifier="numeric_tol"), "correct")
        self.assertEqual(verify("3.5", 3.14, verifier="numeric_tol"), "wrong")
        self.assertEqual(verify("not-a-number", 1.0, verifier="numeric_tol"), "unparseable")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / "exact-data"
            root.mkdir()
            for split, fam, ans in (
                ("rollout", "R", "jade"),
                ("replay", "P", "ruby"),
                ("monitor", "M", "gold"),
                ("dev", "D", "cyan"),
                ("blind", "B", "teal"),
            ):
                write_jsonl(root / f"{split}.jsonl", [
                    {"id": f"{split}-1", "family": fam, "prompt": f"color {split}?", "answer": ans},
                ])
            splits, _ = load_splits(root, 64, 8, verifier="exact_match")
            self.assertEqual(splits["dev"][0]["answer"], "cyan")
            with self.assertRaises(ValueError):
                load_splits(root, 64, 8, verifier="integer")

    def test_observability_model_cache_custom_arch_and_reuse_rollout(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory).resolve()
            # Run 1-round demo and verify raw samples, result_counts, and model caching.
            out_first = root / "first"
            with patch("src.rsi.run_round.load_torch_checkpoint", wraps=__import__("src.train", fromlist=["load_torch_checkpoint"]).load_torch_checkpoint) as loader:
                rc = main(["--demo", "--rounds", "1", "--skip-blind", "--output", str(out_first)])
                self.assertEqual(rc, 0)
                # Initial checkpoint loaded once (reused for dev_initial + round 1 rollout), candidate loaded once.
                self.assertLessEqual(loader.call_count, 2)

            self.assertTrue((out_first / "dev_initial.samples.jsonl").is_file())
            self.assertTrue((out_first / "round_001/dev.samples.jsonl").is_file())
            summary_first = json.loads((out_first / "summary.json").read_text(encoding="utf-8"))
            self.assertIn("initial_dev_result_counts", summary_first)
            decision_first = json.loads((out_first / "round_001/decision.json").read_text(encoding="utf-8"))
            self.assertIn("result_counts", decision_first)
            self.assertIn("rollout_result_counts", decision_first)

            # Build prefix cache from first run and verify --reuse-rollout reproduces identical dev metrics.
            run_manifest = json.loads((out_first / "run.json").read_text(encoding="utf-8"))
            init_meta = json.loads((out_first / "initial_checkpoint.json").read_text(encoding="utf-8"))
            parsed = parse_args(["--demo", "--rounds", "1", "--skip-blind", "--output", str(root / "reused")])
            fp = prefix_fingerprint(parsed, run_manifest["question_split_sha256"], torch_config_from_args(parsed))
            seed_summary = json.loads((out_first / "seed/training/summary.json").read_text(encoding="utf-8"))
            cache_dir = root / "prefix-cache"
            write_prefix_cache(
                cache_dir,
                fp,
                init_meta["path"],
                out_first / "dev_initial.jsonl",
                out_first / "dev_initial.samples.jsonl",
                out_first / "round_001/rollouts.jsonl",
                bootstrap_supervised_tokens=seed_summary["supervised_tokens"],
            )
            out_reused = root / "reused"
            rc_reused = main([
                "--demo", "--rounds", "1", "--skip-blind",
                "--reuse-rollout", str(cache_dir), "--output", str(out_reused),
            ])
            self.assertEqual(rc_reused, 0)
            summary_reused = json.loads((out_reused / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary_reused["reused_prefix"])
            self.assertGreater(summary_reused["cached_train_token_slots"], 0)
            self.assertGreater(summary_reused["cached_generation_token_slots"], 0)
            self.assertEqual(summary_reused["train_token_slots"], summary_first["train_token_slots"])
            self.assertEqual(summary_reused["generation_token_slots"], summary_first["generation_token_slots"])
            self.assertEqual(summary_reused["initial_dev"], summary_first["initial_dev"])
            self.assertEqual(summary_reused["rounds"][0]["candidate"], summary_first["rounds"][0]["candidate"])

            # Tampered prefix cache must be rejected before creating output dir.
            (cache_dir / "rollouts.jsonl").write_text("tampered\n", encoding="utf-8")
            out_bad_cache = root / "reused-bad"
            with contextlib.redirect_stderr(io.StringIO()):
                rc_bad = main([
                    "--demo", "--rounds", "1", "--skip-blind",
                    "--reuse-rollout", str(cache_dir), "--output", str(out_bad_cache),
                ])
            self.assertEqual(rc_bad, 1)
            self.assertFalse(out_bad_cache.exists())

            # Custom architecture checkpoint from src.train loads and validates in run_round.
            custom_pt = root / "custom-seed"
            self.assertEqual(
                train_main([
                    "--stage", "sft", "--steps", "2", "--num-layers", "3", "--hidden-size", "64",
                    "--intermediate-size", "128", "--num-heads", "4", "--output", str(custom_pt),
                ], stdout=io.StringIO(), stderr=io.StringIO()),
                0,
            )
            custom_data = root / "custom-data"
            make_demo(custom_data)
            custom_rsi = root / "custom-rsi"
            rc_custom = main([
                "--data-dir", str(custom_data), "--init-from", str(custom_pt / "checkpoint.pt"),
                "--num-layers", "3", "--hidden-size", "64", "--intermediate-size", "128", "--num-heads", "4",
                "--rounds", "1", "--steps", "2", "--samples", "2", "--eval-samples", "2", "--skip-blind",
                "--output", str(custom_rsi),
            ])
            self.assertEqual(rc_custom, 0)

    def test_actual_sft_recursive_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            output = Path(directory).resolve() / "rsi"
            self.assertEqual(
                main(["--demo", "--rounds", "5", "--min-gain", "0.18", "--output", str(output)]),
                0,
            )
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            rounds = summary["rounds"]
            # Across CPU BLAS backends (macOS Accelerate vs Linux x86_64 MKL), round 3 can
            # fall just above or below 0.18, so assert the full recursive lineage and
            # patience-exhaustion contract across rounds.
            self.assertGreaterEqual(len(rounds), 4)
            self.assertLessEqual(len(rounds), 5)
            promoted_rounds = [r for r in rounds if r["promoted"]]
            self.assertGreaterEqual(len(promoted_rounds), 2)
            self.assertTrue(rounds[0]["promoted"])
            self.assertTrue(rounds[1]["promoted"])

            current_best = rounds[0]["parent"]
            for round_item in rounds:
                self.assertEqual(round_item["parent"], current_best)
                self.assertEqual(round_item["generator"], current_best)
                if round_item["promoted"]:
                    current_best = round_item["checkpoint"]

            self.assertFalse(rounds[-1]["promoted"])
            self.assertFalse(rounds[-2]["promoted"])
            self.assertEqual(summary["stop_reason"], "patience_exhausted")
            self.assertEqual(summary["best_checkpoint"], promoted_rounds[-1]["checkpoint"])
            self.assertTrue(Path(summary["best_checkpoint"]).is_file())
            self.assertGreater(summary["supervised_tokens"], 0)
            self.assertLessEqual(summary["generation_token_slots"], 200_000)

    def test_select_sft_max_correct_per_prompt_and_exact_dedup(self):
        questions = [
            {"id": "easy", "prompt": "easy 1+1=?"},
            {"id": "boundary", "prompt": "hard 7+8=?"},
        ]
        # Easy question: 6/6 correct (3 exact/whitespace duplicates + 3 distinct texts).
        # Boundary question: 1/6 correct.
        rollouts = [
            {"id": "easy", "response": "step a\nFinal: 2", "result": "correct"},
            {"id": "easy", "response": " step a\nFinal: 2 ", "result": "correct"},
            {"id": "easy", "response": "step a\nFinal: 2", "result": "correct"},
            {"id": "easy", "response": "step b\nFinal: 2", "result": "correct"},
            {"id": "easy", "response": "step c\nFinal: 2", "result": "correct"},
            {"id": "easy", "response": "step d\nFinal: 2", "result": "correct"},
            {"id": "boundary", "response": "7+8=15\nFinal: 15", "result": "correct"},
            *[{"id": "boundary", "response": "wrong", "result": "wrong"} for _ in range(5)],
        ]
        replay = [{"prompt": "r1", "answer": 9}]

        # Cap = 1 prevents easy 6/6 prompt from dominating 1/6 boundary prompt.
        rows_cap1, stats_cap1 = select_sft(
            questions, rollouts, replay, 0.2, 42, 10_000, max_correct_per_prompt=1,
        )
        fresh_prompts_cap1 = [r["prompt"] for r in rows_cap1 if r["prompt"] != "r1"]
        self.assertEqual(fresh_prompts_cap1.count("easy 1+1=?"), 1)
        self.assertEqual(fresh_prompts_cap1.count("hard 7+8=?"), 1)
        self.assertEqual(stats_cap1["fresh_examples"], 2)
        self.assertEqual(stats_cap1["positive_prompts"], 2)
        self.assertEqual(stats_cap1["partially_correct_prompts"], 1)
        self.assertEqual(stats_cap1["always_correct_prompts"], 1)
        self.assertEqual(stats_cap1["total_correct_rollouts"], 7)
        self.assertEqual(stats_cap1["duplicate_correct_dropped"], 2)
        self.assertEqual(stats_cap1["capped_correct_dropped"], 3)
        self.assertEqual(stats_cap1["max_correct_per_prompt"], 1)

        # Cap = 3 keeps 3 unique responses for easy + 1 for boundary (dropping 2 dups + 1 cap overflow).
        rows_cap3, stats_cap3 = select_sft(
            questions, rollouts, replay, 0.2, 42, 10_000, max_correct_per_prompt=3,
        )
        fresh_prompts_cap3 = [r["prompt"] for r in rows_cap3 if r["prompt"] != "r1"]
        self.assertEqual(fresh_prompts_cap3.count("easy 1+1=?"), 3)
        self.assertEqual(fresh_prompts_cap3.count("hard 7+8=?"), 1)
        self.assertEqual(stats_cap3["duplicate_correct_dropped"], 2)
        self.assertEqual(stats_cap3["capped_correct_dropped"], 1)

        for invalid in (0, -1, True):
            with self.assertRaises(ValueError):
                select_sft(questions, rollouts, replay, 0.2, 42, 10_000, max_correct_per_prompt=invalid)

    def test_lr_schedule_warmup_max_correct_and_eval_temperature_passthrough(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory).resolve()
            out = root / "rsi_cosine"
            rc = main([
                "--demo", "--rounds", "1", "--steps", "4", "--skip-blind",
                "--lr-schedule", "cosine", "--warmup-steps", "2",
                "--max-correct-per-prompt", "1",
                "--temperature", "1.0", "--eval-temperature", "0.0",
                "--output", str(out),
            ])
            self.assertEqual(rc, 0)
            train_summary = json.loads((out / "round_001/training/summary.json").read_text(encoding="utf-8"))
            self.assertEqual(train_summary["lr_schedule"], "cosine")
            self.assertEqual(train_summary["warmup_steps"], 2)
            decision = json.loads((out / "round_001/decision.json").read_text(encoding="utf-8"))
            self.assertEqual(decision["lr_schedule"], "cosine")
            self.assertEqual(decision["warmup_steps"], 2)
            self.assertEqual(decision["temperature"], 1.0)
            self.assertEqual(decision["eval_temperature"], 0.0)
            self.assertEqual(decision["data"]["max_correct_per_prompt"], 1)
            self.assertLessEqual(decision["data"]["fresh_examples"], decision["data"]["positive_prompts"])

            # Verify prefix_fingerprint distinguishes eval_temperature and demo lr_schedule.
            hashes = {"rollout": "a"}
            a1 = parse_args(["--demo", "--eval-temperature", "0.0", "--output", str(root / "o1")])
            a2 = parse_args(["--demo", "--eval-temperature", "0.5", "--output", str(root / "o2")])
            a3 = parse_args(["--demo", "--lr-schedule", "cosine", "--output", str(root / "o3")])
            a4 = parse_args(["--demo", "--output", str(root / "o4")])
            self.assertNotEqual(prefix_fingerprint(a1, hashes), prefix_fingerprint(a2, hashes))
            self.assertNotEqual(prefix_fingerprint(a3, hashes), prefix_fingerprint(a4, hashes))
