"""Unit tests for GSM8K dataset builder, gsm8k verifier, batched HF generation, and HF research memory."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from src.datasets.gsm8k import (
    build_gsm8k_dataset,
    clean_gsm8k_solution,
    main as gsm8k_main,
    normalize_text_for_jsonl,
)
from src.models.hf_model import HFCausalLM, hf_checkpoint_manifest
from src.opd.run_opd import _sample_responses_for_rows
from src.research.run import (
    main as research_main,
    parse_args as parse_research_args,
    protocol_for,
    run as research_run,
)
from src.rsi.data import as_sft, load_splits, write_jsonl
from src.rsi.evaluate import GSM8KVerifier, parse_gsm8k_number, sample as rsi_sample, verify
from src.rsi.run_round import main as rsi_main
from src.train import main as train_main
from tests.test_hf_qwen35 import _MockHFCausalModel, _MockHFTokenizer, _create_tiny_qwen35_fixture

_HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
_HAS_PYARROW = importlib.util.find_spec("pyarrow") is not None


def _make_synthetic_gsm8k_files(root: Path) -> tuple[Path, Path]:
    """Create deterministic GSM8K-formatted train/test JSONL files with edge cases."""
    train_rows = []
    # Include a duplicate prompt that also appears in test (must be dropped from train, kept in test!).
    train_rows.append({
        "question": "Shared leak question: Alice has 10 apples and buys 5 more. How many apples?",
        "answer": "Alice starts with 10 and buys 5.\n10 + 5 = <<10+5=15>>15.\n#### 15",
    })
    # Include a Unicode U+2028 line separator and comma-formatted answer.
    train_rows.append({
        "question": "Factory makes 500 widgets/day.\u2028How many widgets in 3 days?",
        "answer": "Widgets per day = 500.\u2028In 3 days = 500 * 3 = <<500*3=1500>>1,500.\n#### 1,500",
    })
    # Include an intentionally overlong example that tokenizer filtering should drop.
    train_rows.append({
        "question": "Long prompt " + ("word " * 120) + "What is 1 + 1?",
        "answer": "1 + 1 = <<1+1=2>>2.\n#### 2",
    })
    for i in range(40):
        steps = 2 if i % 2 == 0 else 5
        step_lines = [f"Step {s}: intermediate value {i + s} = <<{i}+{s}={i + s}>>{i + s}." for s in range(1, steps + 1)]
        ans = (i + 1) * 10
        train_rows.append({
            "question": f"Train math problem #{i}: compute ({i} + 1) * 10.",
            "answer": "\n".join(step_lines) + f"\n#### {ans:,}",
        })

    test_rows = [
        {
            "question": "Shared leak question: Alice has 10 apples and buys 5 more. How many apples?",
            "answer": "Alice starts with 10 and buys 5.\n10 + 5 = <<10+5=15>>15.\n#### 15",
        }
    ]
    for i in range(15):
        steps = 2 if i % 2 == 0 else 4
        step_lines = [f"Test step {s}: {i + s}." for s in range(1, steps + 1)]
        ans = (i + 2) * 100
        test_rows.append({
            "question": f"Test blind problem #{i}: compute ({i} + 2) * 100.",
            "answer": "\n".join(step_lines) + f"\n#### {ans:,}",
        })

    train_path = root / "train.jsonl"
    test_path = root / "test.jsonl"
    with train_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in train_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with test_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in test_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return train_path, test_path


class GSM8KVerifierTest(unittest.TestCase):
    def test_valid_markers_and_numeric_normalization(self) -> None:
        v = GSM8KVerifier()
        self.assertTrue(v.validate_answer("72"))
        self.assertTrue(v.validate_answer("1,250"))
        self.assertTrue(v.validate_answer(-42))
        self.assertTrue(v.validate_answer(3.5))
        self.assertFalse(v.validate_answer(True))
        self.assertFalse(v.validate_answer("not a number"))
        self.assertFalse(v.validate_answer("1,2"))

        # Standard #### marker, currency, commas, negative, decimals, percent, trailing period.
        self.assertEqual(verify("Step 1: 48/2=24\nStep 2: 48+24=72\n#### 72", "72", verifier="gsm8k"), "correct")
        self.assertEqual(verify("Total cost:\n#### $1,250", "1250", verifier="gsm8k"), "correct")
        self.assertEqual(verify("Loss:\n#### -$1,250.50.", "-1250.5", verifier="gsm8k"), "correct")
        self.assertEqual(verify("Loss:\n#### $-1,250.50", "-1250.5", verifier="gsm8k"), "correct")
        self.assertEqual(verify("Rate:\n#### 25%", "25", verifier="gsm8k"), "correct")
        self.assertEqual(verify("Exact:\n#### 72.00", 72, verifier="gsm8k"), "correct")

        # Final: / Final Answer: markers.
        self.assertEqual(verify("Work...\nFinal: $1,250", "1250", verifier="gsm8k"), "correct")
        self.assertEqual(verify("Work...\nFinal Answer: +72.", "72", verifier="gsm8k"), "correct")
        self.assertEqual(verify("Work...\nFinal: \\boxed{1,250}", "1250", verifier="gsm8k"), "correct")

        # Trailing \boxed{...} marker (including LaTeX dollar delimiters & \text{}).
        self.assertEqual(verify("Work...\nTherefore the answer is $\\boxed{1,250}$.", "1250", verifier="gsm8k"), "correct")
        self.assertEqual(verify("Work...\n\\boxed{\\$42}", "42", verifier="gsm8k"), "correct")
        self.assertEqual(verify("Work...\n\\boxed{\\text{72}}", "72", verifier="gsm8k"), "correct")

        # Wrong numeric value.
        self.assertEqual(verify("Work...\n#### 73", "72", verifier="gsm8k"), "wrong")
        self.assertEqual(verify("Work...\nFinal: 1,251", "1250", verifier="gsm8k"), "wrong")
        self.assertEqual(verify("Work...\n\\boxed{71}", "72", verifier="gsm8k"), "wrong")

    def test_anti_reward_hacking_boundaries(self) -> None:
        # 1) Truncated generation (ended=False) MUST return no_eos even if answer is present.
        self.assertEqual(verify("Step 1...\n#### 72", "72", ended=False, verifier="gsm8k"), "no_eos")
        self.assertEqual(verify("Work...\n\\boxed{72}", "72", ended=False, verifier="gsm8k"), "no_eos")

        # 2) Intermediate numbers or bare numbers without explicit final marker MUST be unparseable.
        self.assertEqual(verify("Natalia sold 48 + 24 = 72 clips.", "72", verifier="gsm8k"), "unparseable")
        self.assertEqual(verify("The answer is 72.", "72", verifier="gsm8k"), "unparseable")
        self.assertEqual(verify("72", "72", verifier="gsm8k"), "unparseable")
        self.assertEqual(verify("   ", "72", verifier="gsm8k"), "unparseable")

        # 3) Marker NOT on the last non-empty line (rambling/correction afterwards) -> unparseable.
        self.assertEqual(verify("#### 72\nActually wait maybe 73", "72", verifier="gsm8k"), "unparseable")
        self.assertEqual(verify("First \\boxed{72} then more text 73", "72", verifier="gsm8k"), "unparseable")

        # 4) Multiple conflicting markers -> only last line counts (cannot hedge with two answers).
        self.assertEqual(verify("#### 72\n#### 73", "72", verifier="gsm8k"), "wrong")
        self.assertEqual(verify("#### 73\n#### 72", "72", verifier="gsm8k"), "correct")

        # 5) Malformed comma grouping or arithmetic expressions in final marker -> unparseable.
        self.assertEqual(verify("Work\n#### 1,2", "12", verifier="gsm8k"), "unparseable")
        self.assertEqual(verify("Work\n#### 70 + 2", "72", verifier="gsm8k"), "unparseable")
        self.assertEqual(verify("Work\n#### 72 clips", "72", verifier="gsm8k"), "unparseable")
        self.assertEqual(verify("Work\n#### +-72", "72", verifier="gsm8k"), "unparseable")
        self.assertIsNone(parse_gsm8k_number("NaN"))
        self.assertIsNone(parse_gsm8k_number("inf"))


class GSM8KDatasetBuilderTest(unittest.TestCase):
    def test_zero_leakage_5split_tokenizer_filter_and_load_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            raw_dir = root / "raw"
            raw_dir.mkdir()
            train_path, test_path = _make_synthetic_gsm8k_files(raw_dir)
            out_dir = root / "built"

            # Simple word-level counter to test overlong filtering without needing real tokenizer files.
            manifest = build_gsm8k_dataset(
                train_file=train_path,
                test_file=test_path,
                output_dir=out_dir,
                seed=42,
                sft_train_size=12,
                sft_valid_size=4,
                rollout_size=8,
                replay_size=8,
                monitor_size=4,
                dev_size=8,
                blind_size=8,
                seq_len=128,
                max_new_tokens=64,
                prompt_token_counter=lambda p: len(p.split()) + 3,
                text_token_counter=lambda t: len(t.split()),
                export_verl_parquet=_HAS_PYARROW,
            )

            self.assertTrue(manifest["disjoint_verified"])
            self.assertEqual(manifest["splits"]["sft_train"], 12)
            self.assertEqual(manifest["splits"]["rollout"], 8)
            self.assertEqual(manifest["splits"]["dev"], 8)
            self.assertEqual(manifest["splits"]["blind"], 8)
            # Duplicate prompt between train and test dropped from train; overlong prompt filtered out.
            self.assertEqual(manifest["filtered_counts"].get("train_duplicate_prompt"), 1)
            self.assertEqual(manifest["filtered_counts"].get("train_prompt_exceeds_decode_budget"), 1)
            self.assertTrue((out_dir / "manifest.json").is_file())

            # Verify zero prompt overlap across ALL 7 splits (sft_train, sft_valid, rollout, replay, monitor, dev, blind).
            all_prompts: dict[str, set[str]] = {}
            for name, rel in (
                ("sft_train", "sft_train.jsonl"),
                ("sft_valid", "sft_valid.jsonl"),
                ("rollout", "rsi/rollout.jsonl"),
                ("replay", "rsi/replay.jsonl"),
                ("monitor", "rsi/monitor.jsonl"),
                ("dev", "rsi/dev.jsonl"),
                ("blind", "rsi/blind.jsonl"),
            ):
                rows = [json.loads(line) for line in (out_dir / rel).read_text(encoding="utf-8").split("\n") if line.strip()]
                prompts = {r["prompt"] for r in rows}
                self.assertEqual(len(prompts), len(rows))
                for prev_name, prev_set in all_prompts.items():
                    self.assertTrue(
                        prompts.isdisjoint(prev_set),
                        f"prompt leakage between {prev_name} and {name}",
                    )
                all_prompts[name] = prompts

            # Calculator tags stripped and U+2028 normalized.
            sft_train_rows = [
                json.loads(line) for line in (out_dir / "sft_train.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()
            ]
            for row in sft_train_rows:
                self.assertNotIn("<<", row["response"])
                self.assertNotIn("\u2028", row["prompt"])
                self.assertNotIn("\u2028", row["response"])
                self.assertIn("\n#### ", row["response"])

            # Verify src/rsi/data.py load_splits validates the 5 RSI splits with verifier='gsm8k'
            # and preserves full CoT responses in replay/monitor via as_sft().
            splits, hashes = load_splits(out_dir / "rsi", seq_len=512, max_new_tokens=256, verifier="gsm8k")
            self.assertEqual(len(splits["rollout"]), 8)
            self.assertEqual(len(splits["replay"]), 8)
            self.assertEqual(len(splits["dev"]), 8)
            self.assertEqual(len(splits["blind"]), 8)
            self.assertEqual(len(hashes), 5)
            for row in splits["replay"]:
                sft_row = as_sft(row)
                self.assertIn("\n#### ", sft_row["response"])
                self.assertEqual(verify(sft_row["response"], row["answer"], ended=True, verifier="gsm8k"), "correct")
            for row in splits["monitor"]:
                sft_row = as_sft(row)
                self.assertIn("\n#### ", sft_row["response"])

            # Verify optional verl Parquet export schema.
            if _HAS_PYARROW:
                import pyarrow.parquet as pq

                train_tbl = pq.read_table(out_dir / "verl/train.parquet").to_pylist()
                test_tbl = pq.read_table(out_dir / "verl/test.parquet").to_pylist()
                self.assertEqual(len(train_tbl), 12)
                self.assertEqual(len(test_tbl), 8)
                self.assertEqual(train_tbl[0]["data_source"], "openai/gsm8k")
                self.assertEqual(train_tbl[0]["prompt"][0]["role"], "user")
                self.assertEqual(train_tbl[0]["reward_model"]["style"], "rule")
                self.assertTrue(GSM8KVerifier().validate_answer(train_tbl[0]["reward_model"]["ground_truth"]))

            # Verify CLI entrypoint works cleanly.
            cli_out = root / "cli_out"
            with contextlib.redirect_stdout(io.StringIO()) as out_buf:
                rc = gsm8k_main([
                    "--input-dir", str(raw_dir),
                    "--output-dir", str(cli_out),
                    "--sft-train-size", "10", "--sft-valid-size", "4",
                    "--rollout-size", "6", "--replay-size", "6", "--monitor-size", "4",
                    "--dev-size", "6", "--blind-size", "6",
                ])
            self.assertEqual(rc, 0)
            cli_summary = json.loads(out_buf.getvalue())
            self.assertTrue(cli_summary["disjoint_verified"])

    def test_clean_solution_and_normalize_helpers(self) -> None:
        resp, ans, steps = clean_gsm8k_solution(
            "Line 1 <<1+1=2>>2.\u2028Line 2 <<2+3=5>>5.\n#### $1,250",
            strip_calc_tags=True,
            answer_format="final",
        )
        self.assertEqual(ans, "1250")
        self.assertEqual(steps, 2)
        self.assertEqual(resp, "Line 1 2.\nLine 2 5.\nFinal: 1250")
        self.assertEqual(normalize_text_for_jsonl("a\r\nb\u2028c\u2029d"), "a\nb\nc\nd")


class BatchedSamplingAndHFResearchTest(unittest.TestCase):
    def test_mock_hf_batched_sample_ordering_and_gsm8k_verification(self) -> None:
        tok = _MockHFTokenizer()
        raw = _MockHFCausalModel(vocab_size=256, max_pos=128, eos_id=tok.eos_token_id)
        adapter = HFCausalLM.from_model_and_tokenizer(raw, tok)
        reply_text = "Step: ok\n#### 42"
        raw.forced_reply_ids = tok.encode(reply_text) + [tok.eos_token_id]

        questions = [
            {"id": "q_long", "family": "dev_a", "prompt": "A longer question with more characters?", "answer": "42"},
            {"id": "q_short", "family": "dev_b", "prompt": "Short?", "answer": "42"},
            {"id": "q_mid", "family": "dev_a", "prompt": "Medium length question?", "answer": "99"},
        ]
        for allow_left_pad in (True, False):
            args = SimpleNamespace(
                seq_len=96,
                max_new_tokens=32,
                temperature=0.0,
                top_k=8,
                amp="none",
                rollout_batch_size=4,
                rollout_left_pad=allow_left_pad,
            )
            records = rsi_sample(adapter, questions, 2, args, seed=7, verifier="gsm8k")
            self.assertEqual(len(records), 6)
            self.assertEqual(
                [(r["id"], r["sample"]) for r in records],
                [("q_long", 0), ("q_long", 1), ("q_short", 0), ("q_short", 1), ("q_mid", 0), ("q_mid", 1)],
            )
            self.assertEqual(
                [r["result"] for r in records],
                ["correct", "correct", "correct", "correct", "wrong", "wrong"],
            )

    @unittest.skipUnless(_HAS_TRANSFORMERS, "transformers not installed")
    def test_tiny_qwen35_batched_generation_equivalence_left_pad_and_zero_pad(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = _create_tiny_qwen35_fixture(Path(tmp).resolve() / "tiny_qwen35")
            adapter = HFCausalLM.from_pretrained(model_dir, dtype="float32", device="cpu", frozen=True)
            adapter.eval()

            prompts = [
                "Short 2+2=?",
                "Medium math prompt: compute 10 + 25 step by step.",
                "A significantly longer prompt with many extra tokens to force substantial left-padding alignment!",
                "Short 3+3=?",
            ]
            prefixes = [adapter.encode_prompt(p) for p in prompts]

            # Reference: batch_size=1 greedy generation.
            ref_outputs = []
            for prefix in prefixes:
                x = torch.tensor([prefix], dtype=torch.long)
                out = adapter.generate(x, 12, temperature=0.0, eos_token_id=adapter.eos_token_id, use_cache=True)
                ref_outputs.append(out[0, len(prefix):].tolist())

            # Batched with left-padding vs strict zero-pad same-length bucketing.
            batched_lp = adapter.generate_batch(
                prefixes, 12, temperature=0.0, batch_size=3, allow_left_pad=True, use_cache=True
            )
            batched_zp = adapter.generate_batch(
                prefixes, 12, temperature=0.0, batch_size=3, allow_left_pad=False, use_cache=True
            )
            self.assertEqual(batched_lp, ref_outputs)
            self.assertEqual(batched_zp, ref_outputs)

            # Verify OPD _sample_responses_for_rows handles variable-length HF prompts in one batch.
            opd_rows = [{"prompt": p, "response": "4"} for p in prompts]
            gen = torch.Generator().manual_seed(42)
            trajs = _sample_responses_for_rows(
                adapter,
                opd_rows,
                seq_len=160,
                max_new_tokens=10,
                temperature=0.0,
                top_k=None,
                generator=gen,
                rollout_batch_size=4,
                allow_left_pad=True,
            )
            self.assertEqual(len(trajs), len(prompts))
            for (pref, resp), expected_pref in zip(trajs, prefixes, strict=True):
                self.assertEqual(pref, expected_pref)
                self.assertGreaterEqual(len(resp), 1)
                self.assertLessEqual(len(pref) + len(resp), 161)

    @unittest.skipUnless(_HAS_TRANSFORMERS, "transformers not installed")
    def test_research_memory_hf_gsm8k_plan_run_status_and_prefix_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            base_dir = _create_tiny_qwen35_fixture(root / "tiny_qwen35")

            # Build tiny GSM8K-format RSI splits that fit seq_len=128 and share an answer pattern
            # a tiny 4-layer random fixture can learn in a few CPU SFT steps.
            rsi_dir = root / "gsm8k_rsi"
            rsi_dir.mkdir()
            for split, count, include_resp in (
                ("rollout", 4, False),
                ("replay", 4, True),
                ("monitor", 4, True),
                ("dev", 4, False),
                ("blind", 4, False),
            ):
                rows = []
                for i in range(count):
                    row = {
                        "id": f"{split}-{i}",
                        "family": f"{split}_fam",
                        "prompt": f"{split} case {i}: 2+3=?",
                        "answer": "5",
                    }
                    if include_resp:
                        row["response"] = "#### 5"
                    rows.append(row)
                write_jsonl(rsi_dir / f"{split}.jsonl", rows)

            # Train a tiny HF SFT checkpoint on replay so the model emits `#### 5` + EOS reliably.
            sft_train = root / "sft_train.jsonl"
            sft_valid = root / "sft_valid.jsonl"
            write_jsonl(
                sft_train,
                [{"prompt": f"replay case {i}: 2+3=?", "response": "#### 5"} for i in range(4)],
            )
            write_jsonl(
                sft_valid,
                [{"prompt": f"monitor case {i}: 2+3=?", "response": "#### 5"} for i in range(4)],
            )
            sft_out = root / "sft_init"
            self.assertEqual(
                train_main([
                    "--stage", "sft", "--arch", "hf", "--hf-model", str(base_dir),
                    "--train-data", str(sft_train), "--valid-data", str(sft_valid),
                    "--steps", "40", "--seq-len", "128", "--batch-size", "4", "--lr", "0.02",
                    "--output", str(sft_out),
                ], stdout=io.StringIO(), stderr=io.StringIO()),
                0,
            )
            init_hf = sft_out / "checkpoint"

            ws = root / "research_ws"
            common = [
                "--data-dir", str(rsi_dir),
                "--init-from", str(init_hf),
                "--arch", "hf",
                "--verifier", "gsm8k",
                "--device", "cpu",
                "--amp", "none",
                "--workspace", str(ws),
                "--baseline", "0.2",
                "--ratios", "0.4",
                "--seeds", "42",
                "--steps", "2",
                "--batch-size", "2",
                "--seq-len", "128",
                "--samples", "2",
                "--eval-samples", "2",
                "--temperature", "0.2",
                "--top-k", "2",
                "--max-new-tokens", "24",
                "--rollout-batch-size", "4",
                "--min-positive-prompts", "1",
                "--min-fresh-supervised-tokens", "1",
                "--train-token-cap-per-trial", "100000",
                "--generation-token-cap-per-trial", "100000",
                "--timeout-per-trial", "120",
            ]

            # 1) Protocol includes HF manifest sha256 and hf study name.
            parsed = parse_research_args(common)
            proto = protocol_for(parsed)
            self.assertEqual(proto["init"], hf_checkpoint_manifest(init_hf)["sha256"])
            self.assertIn("hf", proto["study"])
            self.assertEqual(proto["config"]["verifier"], "gsm8k")
            self.assertEqual(proto["config"]["rollout_batch_size"], 4)

            # 2) Plan (--max-trials 0) writes nothing and proposes baseline ratio=0.2 first.
            planned = research_run(parsed)
            self.assertFalse(ws.exists())
            self.assertEqual(planned["next_trial"]["ratio"], 0.2)

            # 3) Run 2 trials (baseline 0.2 + candidate 0.4) via CLI and verify SQLite WAL persistence + status.
            with contextlib.redirect_stdout(io.StringIO()) as out_buf:
                rc = research_main([*common, "--max-trials", "2"])
            self.assertEqual(rc, 0)
            report = json.loads(out_buf.getvalue())
            self.assertEqual(len(report["trials"]), 2)
            self.assertTrue((ws / "memory.sqlite3").is_file())
            by_ratio = {t["ratio"]: t for t in report["trials"]}
            self.assertEqual(by_ratio[0.2]["status"], "evaluated")
            self.assertEqual(by_ratio[0.4]["status"], "evaluated")
            # Baseline populates HF prefix cache; candidate reuses it without re-running initial dev/rollout.
            self.assertFalse(by_ratio[0.2]["evidence"]["reused_prefix"])
            self.assertTrue(by_ratio[0.4]["evidence"]["reused_prefix"])
            self.assertEqual(
                by_ratio[0.2]["evidence"]["initial_model_sha256"],
                by_ratio[0.4]["evidence"]["initial_model_sha256"],
            )
            self.assertEqual(
                by_ratio[0.2]["evidence"]["rollout_sha256"],
                by_ratio[0.4]["evidence"]["rollout_sha256"],
            )

            # 4) --status & --inspect-scope read persisted SQLite records cleanly.
            with contextlib.redirect_stdout(io.StringIO()) as status_buf:
                rc_status = research_main([*common, "--status"])
            self.assertEqual(rc_status, 0)
            status_report = json.loads(status_buf.getvalue())
            self.assertIsNone(status_report["next_trial"])
            self.assertEqual(len(status_report["trials"]), 2)

            with contextlib.redirect_stdout(io.StringIO()) as inspect_buf:
                rc_inspect = research_main(["--workspace", str(ws), "--inspect-scope", report["scope"]])
            self.assertEqual(rc_inspect, 0)
            inspected = json.loads(inspect_buf.getvalue())
            self.assertEqual(len(inspected["trials"]), 2)

            # 5) Also verify rsi_main runs cleanly with --arch hf --verifier gsm8k --rollout-batch-size 4.
            rsi_out = root / "rsi_direct"
            with contextlib.redirect_stdout(io.StringIO()):
                rc_rsi = rsi_main([
                    "--arch", "hf",
                    "--data-dir", str(rsi_dir),
                    "--init-from", str(init_hf),
                    "--verifier", "gsm8k",
                    "--rounds", "1", "--steps", "2", "--seq-len", "128", "--batch-size", "2",
                    "--samples", "2", "--eval-samples", "2", "--max-new-tokens", "24",
                    "--rollout-batch-size", "4",
                    "--min-positive-prompts", "1", "--min-fresh-supervised-tokens", "1",
                    "--skip-blind", "--output", str(rsi_out),
                ])
            self.assertEqual(rc_rsi, 0)
            self.assertTrue((rsi_out / "summary.json").is_file())

            # 6) Joint (ratio x temperature) HF AutoResearch with cosine LR, max_correct_per_prompt=1,
            #    fixed eval_temperature, and per-(seed, temperature) HF prefix cache isolation.
            joint_ws = root / "research_joint_hf"
            joint_argv = [
                "--data-dir", str(rsi_dir),
                "--init-from", str(init_hf),
                "--arch", "hf",
                "--verifier", "gsm8k",
                "--device", "cpu",
                "--amp", "none",
                "--workspace", str(joint_ws),
                "--baseline", "0.2",
                "--ratios", "0.2", "0.4",
                "--temperatures", "0.2", "0.9",
                "--eval-temperature", "0.0",
                "--lr-schedule", "cosine",
                "--warmup-steps", "1",
                "--max-correct-per-prompt", "1",
                "--seeds", "42",
                "--steps", "2",
                "--batch-size", "2",
                "--seq-len", "128",
                "--samples", "2",
                "--eval-samples", "2",
                "--top-k", "4",
                "--max-new-tokens", "24",
                "--rollout-batch-size", "4",
                "--min-positive-prompts", "1",
                "--min-fresh-supervised-tokens", "1",
                "--train-token-cap-per-trial", "100000",
                "--generation-token-cap-per-trial", "100000",
                "--timeout-per-trial", "120",
                "--max-trials", "4",
            ]
            with contextlib.redirect_stdout(io.StringIO()) as joint_buf:
                rc_joint = research_main(joint_argv)
            self.assertEqual(rc_joint, 0)
            joint_report = json.loads(joint_buf.getvalue())
            self.assertEqual(len(joint_report["trials"]), 4)
            by_arm = {(t["ratio"], t["temperature"]): t for t in joint_report["trials"]}
            self.assertEqual(set(by_arm), {(0.2, 0.2), (0.4, 0.2), (0.2, 0.9), (0.4, 0.9)})
            self.assertFalse(by_arm[(0.2, 0.2)]["evidence"]["reused_prefix"])
            self.assertTrue(by_arm[(0.4, 0.2)]["evidence"]["reused_prefix"])
            self.assertFalse(by_arm[(0.2, 0.9)]["evidence"]["reused_prefix"])
            self.assertTrue(by_arm[(0.4, 0.9)]["evidence"]["reused_prefix"])
            self.assertEqual(
                by_arm[(0.2, 0.2)]["evidence"]["rollout_sha256"],
                by_arm[(0.4, 0.2)]["evidence"]["rollout_sha256"],
            )
            self.assertEqual(
                by_arm[(0.2, 0.9)]["evidence"]["rollout_sha256"],
                by_arm[(0.4, 0.9)]["evidence"]["rollout_sha256"],
            )
            self.assertEqual(len(joint_report["leaderboard"]), 4)
            self.assertIsNotNone(joint_report["best_arm"])


if __name__ == "__main__":
    unittest.main()
