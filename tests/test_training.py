import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import torch

from src.experiment_data import EOS, IGNORE, PAD, UNK, VOCAB_SIZE, byte_tokens, sft_example
from src.megatron_patch_backend import write_sft_data
from src.models.dense_model import DenseGPT, DenseGPTConfig
from src.train import compute_batch_loss, main, torch_eval_batches
from src.utils import file_sha256


class TrainingSmokeTest(unittest.TestCase):
    def test_pretrain_then_sft(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory).resolve()
            pretrain = root / "pretrain"
            sft = root / "sft"
            self.assertEqual(main(["--steps", "8", "--output", str(pretrain)]), 0)
            self.assertEqual(
                main([
                    "--stage", "sft", "--steps", "8", "--output", str(sft),
                    "--init-from", str(pretrain / "checkpoint.pt"),
                ]),
                0,
            )
            for stage, output in (("pretrain", pretrain), ("sft", sft)):
                result = json.loads((output / "summary.json").read_text(encoding="utf-8"))
                self.assertLess(result["valid_loss"], result["initial_valid_loss"])
                metrics = [json.loads(line) for line in (output / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertEqual([row["step"] for row in metrics if row["split"] == "train"], list(range(1, 9)))
                checkpoint = torch.load(result["checkpoint"], weights_only=True)
                self.assertEqual((checkpoint["stage"], checkpoint["step"]), (stage, 8))
            with contextlib.redirect_stderr(io.StringIO()) as errors:
                self.assertEqual(main(["--output", str(pretrain)]), 1)
            self.assertIn("File exists", errors.getvalue())

    def test_sft_shifts_first_answer_token_and_masks_prompt_and_padding(self):
        prompt = "User: 问题\nAssistant: "
        response = "café"
        inputs, targets = sft_example({"prompt": "问题", "response": "cafe\u0301"}, 40)
        offset = len(byte_tokens(prompt)) - 1
        expected = byte_tokens(response) + [EOS]
        self.assertEqual(inputs[: offset + 1], byte_tokens(prompt))
        self.assertEqual(targets[:offset], [IGNORE] * offset)
        self.assertEqual(targets[offset : offset + len(expected)], expected)
        self.assertTrue(all(label == IGNORE for label in targets[offset + len(expected) :]))
        with self.assertRaisesRegex(ValueError, "response and EOS"):
            sft_example({"prompt": "问题", "response": response}, offset + len(expected))

    def test_sft_rejects_reserved_tokens(self):
        with self.assertRaisesRegex(ValueError, "reserved"):
            sft_example({"prompt": "question", "response": "<pad>"}, 64)

    def test_patch_sft_writes_upstream_json_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory).resolve() / "patch-data"
            write_sft_data(output, {"train": [{"prompt": "颜色？", "response": "红"}]})
            self.assertEqual(
                json.loads((output / "train.jsonl").read_text(encoding="utf-8")),
                {"query": "颜色？", "response": "红"},
            )

    def test_dense_gpt_generate_masks_tokens_above_max_token_id(self):
        config = DenseGPTConfig(
            vocab_size=VOCAB_SIZE,
            max_seq_len=16,
            num_layers=1,
            num_heads=2,
            hidden_size=16,
            intermediate_size=32,
            tie_word_embeddings=False,
        )
        model = DenseGPT(config)
        model.eval()
        with torch.no_grad():
            model.lm_head.weight.zero_()
            model.lm_head.weight[PAD].fill_(100.0)
            model.lm_head.weight[UNK].fill_(100.0)
            model.lm_head.weight[EOS].fill_(1.0)
            model.final_norm.weight.fill_(1.0)
            model.token_embedding.weight.fill_(1.0)
            model.position_embedding.weight.zero_()

        prompt = torch.tensor([[65, 66]], dtype=torch.long)
        unmasked = model.generate(prompt, max_new_tokens=4, temperature=1.0, top_k=2)
        self.assertTrue(any(token in (PAD, UNK) for token in unmasked[0, 2:].tolist()))

        masked = model.generate(prompt, max_new_tokens=4, temperature=1.0, top_k=2, max_token_id=EOS)
        self.assertTrue(all(token <= EOS for token in masked[0, 2:].tolist()))

        with self.assertRaises(ValueError):
            model.generate(prompt, max_new_tokens=1, max_token_id=-1)
        with self.assertRaises(ValueError):
            model.generate(prompt, max_new_tokens=1, max_token_id=VOCAB_SIZE)

    def test_file_sha256_and_packaging_metadata(self):
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            payload_path = Path(directory).resolve() / "payload.bin"
            payload = (b"nano-model-framework-" * 70_000) + b"tail"
            payload_path.write_bytes(payload)
            self.assertEqual(file_sha256(payload_path), hashlib.sha256(payload).hexdigest())

        pyproject = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('requires-python = ">=3.10"', pyproject)
        self.assertIn('"torch>=2.6"', pyproject)
        self.assertIn('"numpy>=1.26"', pyproject)
        requirements = (repo_root / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("torch>=2.6", requirements)
        self.assertIn("numpy", requirements)

    def test_kv_cache_matches_uncached_and_supports_early_stop_and_greedy(self):
        torch.manual_seed(7)
        config = DenseGPTConfig(
            vocab_size=VOCAB_SIZE,
            max_seq_len=16,
            num_layers=2,
            num_heads=4,
            hidden_size=32,
            intermediate_size=64,
        )
        model = DenseGPT(config)
        model.eval()
        tokens = torch.randint(0, 200, (2, 10), dtype=torch.long)

        # Prefill + step-by-step cached decode vs uncached forward logits.
        full_logits = model(tokens)
        prefill_logits, past = model(tokens[:, :6], use_cache=True)
        self.assertLess((prefill_logits - full_logits[:, :6]).abs().max().item(), 1e-5)
        for pos in range(6, 10):
            step_logits, past = model(tokens[:, pos : pos + 1], past_key_values=past, use_cache=True)
            self.assertLess((step_logits[:, 0] - full_logits[:, pos]).abs().max().item(), 1e-5)

        # Chunked prefill (seq_len > 1 with past_key_values).
        _, past_first = model(tokens[:, :4], use_cache=True)
        chunk_logits, _ = model(tokens[:, 4:10], past_key_values=past_first, use_cache=True)
        self.assertLess((chunk_logits - full_logits[:, 4:10]).abs().max().item(), 1e-5)

        # Cached vs uncached generate match identically even past max_seq_len sliding window.
        prompt = tokens[:, :12]
        torch.manual_seed(99)
        gen_cached = model.generate(prompt, max_new_tokens=8, temperature=1.0, top_k=16, max_token_id=EOS, use_cache=True)
        torch.manual_seed(99)
        gen_uncached = model.generate(prompt, max_new_tokens=8, temperature=1.0, top_k=16, max_token_id=EOS, use_cache=False)
        self.assertTrue(torch.equal(gen_cached, gen_uncached))

        # Greedy decoding (temperature=0) is deterministic and matches argmax.
        greedy_a = model.generate(prompt[:, :6], max_new_tokens=5, temperature=0.0, max_token_id=EOS, use_cache=True)
        greedy_b = model.generate(prompt[:, :6], max_new_tokens=5, temperature=0.0, max_token_id=EOS, use_cache=False)
        self.assertTrue(torch.equal(greedy_a, greedy_b))

        # EOS batch early stopping terminates before max_new_tokens and pads ended rows with EOS.
        stop_cfg = DenseGPTConfig(
            vocab_size=VOCAB_SIZE, max_seq_len=16, num_layers=1, num_heads=2,
            hidden_size=16, intermediate_size=32, tie_word_embeddings=False,
        )
        stop_model = DenseGPT(stop_cfg)
        stop_model.eval()
        with torch.no_grad():
            stop_model.lm_head.weight.zero_()
            stop_model.lm_head.weight[EOS].fill_(10.0)
            stop_model.final_norm.weight.fill_(1.0)
            stop_model.token_embedding.weight.fill_(1.0)
            stop_model.position_embedding.weight.zero_()
        stopped = stop_model.generate(
            torch.tensor([[65, 66], [67, 68]], dtype=torch.long),
            max_new_tokens=6, temperature=0.0, eos_token_id=EOS, use_cache=True,
        )
        self.assertEqual(stopped.shape, (2, 3))
        self.assertEqual(stopped[:, 2].tolist(), [EOS, EOS])

    def test_token_level_sft_loss_and_deterministic_eval_batches(self):
        # Short sample (2 valid tokens) vs long sample (6 valid tokens) with distinct per-token losses.
        logits = torch.zeros(2, 6, 4)
        labels = torch.tensor([
            [0, 0, IGNORE, IGNORE, IGNORE, IGNORE],
            [0, 0, 0, 0, 0, 0],
        ])
        logits[0, :, 0] = 5.0  # low loss on short sample
        logits[1, :, 1] = 5.0  # high loss on long sample
        token_loss, _, denom_tok = compute_batch_loss(logits, labels, "token")
        sample_loss, _, denom_samp = compute_batch_loss(logits, labels, "sample")
        per_tok = torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
        expected_token = per_tok.sum() / 8.0
        expected_sample = (per_tok[0].sum() / 2.0 + per_tok[1].sum() / 6.0) / 2.0
        self.assertEqual(denom_tok, 8)
        self.assertEqual(denom_samp, 2)
        self.assertAlmostEqual(token_loss.item(), expected_token.item(), places=6)
        self.assertAlmostEqual(sample_loss.item(), expected_sample.item(), places=6)
        self.assertGreater(token_loss.item(), sample_loss.item())

        # Deterministic without-replacement validation batches.
        sft_rows = [{"prompt": f"Q{i}", "response": f"A{i}"} for i in range(10)]
        batches_all = torch_eval_batches("sft", sft_rows, 32, 4, 0)
        self.assertEqual([b[0].size(0) for b in batches_all], [4, 4, 2])
        seen = [tuple(row.tolist()) for batch in batches_all for row in batch[0]]
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(len(torch_eval_batches("sft", sft_rows, 32, 4, 2)), 2)

        pt_rows = [f"Record {i:03d}: deterministic validation window line." for i in range(10)]
        pt_batches_a = torch_eval_batches("pretrain", pt_rows, 32, 2, 0)
        pt_batches_b = torch_eval_batches("pretrain", pt_rows, 32, 2, 0)
        self.assertEqual(len(pt_batches_a), len(pt_batches_b))
        for (xa, ya), (xb, yb) in zip(pt_batches_a, pt_batches_b):
            self.assertTrue(torch.equal(xa, xb) and torch.equal(ya, yb))

    def test_resume_from_matches_continuous_training_and_supports_legacy_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            full_out = root / "full8"
            part1_out = root / "part1"
            part2_out = root / "part2"
            out_buf = io.StringIO()
            self.assertEqual(main(["--steps", "8", "--output", str(full_out)], stdout=out_buf), 0)
            self.assertEqual(main(["--steps", "4", "--output", str(part1_out)], stdout=io.StringIO()), 0)
            self.assertEqual(
                main([
                    "--steps", "4", "--resume-from", str(part1_out / "checkpoint.pt"),
                    "--output", str(part2_out),
                ], stdout=io.StringIO()),
                0,
            )
            full_summary = json.loads((full_out / "summary.json").read_text(encoding="utf-8"))
            part2_summary = json.loads((part2_out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(part2_summary["resumed_from_step"], 4)
            self.assertEqual(part2_summary["total_steps"], 8)
            self.assertAlmostEqual(full_summary["valid_loss"], part2_summary["valid_loss"], places=6)

            full_metrics = [
                json.loads(line) for line in (full_out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
                if json.loads(line)["split"] == "train"
            ]
            part2_metrics = [
                json.loads(line) for line in (part2_out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
                if json.loads(line)["split"] == "train"
            ]
            self.assertEqual([r["step"] for r in part2_metrics], [5, 6, 7, 8])
            for a, b in zip(full_metrics[4:], part2_metrics):
                self.assertAlmostEqual(a["loss"], b["loss"], places=6)

            ckpt_full = torch.load(full_out / "checkpoint.pt", map_location="cpu", weights_only=True)
            ckpt_part2 = torch.load(part2_out / "checkpoint.pt", map_location="cpu", weights_only=True)
            for key, tensor in ckpt_full["model"].items():
                self.assertTrue(torch.allclose(tensor, ckpt_part2["model"][key], atol=1e-6))

            # Pretrain --init-from and legacy checkpoint (without optimizer/scheduler/rng_state) work.
            legacy_path = root / "legacy.pt"
            torch.save({
                "stage": "pretrain", "step": 4,
                "model_config": ckpt_full["model_config"], "model": ckpt_full["model"],
            }, legacy_path)
            warm_pt = root / "warm-pretrain"
            self.assertEqual(
                main(["--stage", "pretrain", "--steps", "2", "--init-from", str(legacy_path), "--output", str(warm_pt)],
                     stdout=io.StringIO()),
                0,
            )
            legacy_resume = root / "legacy-resume"
            self.assertEqual(
                main(["--stage", "pretrain", "--steps", "2", "--resume-from", str(legacy_path), "--output", str(legacy_resume)],
                     stdout=io.StringIO()),
                0,
            )

    def test_custom_architecture_cosine_grad_accum_and_stream_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory).resolve() / "custom"
            stdout_buf, stderr_buf = io.StringIO(), io.StringIO()
            rc = main([
                "--stage", "sft", "--steps", "6", "--num-layers", "4", "--hidden-size", "64",
                "--intermediate-size", "128", "--num-heads", "4",
                "--lr-schedule", "cosine", "--warmup-steps", "2", "--grad-accum-steps", "2",
                "--eval-batches", "all", "--loss-reduction", "token", "--output", str(out),
            ], stdout=stdout_buf, stderr=stderr_buf)
            self.assertEqual(rc, 0, msg=stderr_buf.getvalue())
            self.assertIn("Run output:", stdout_buf.getvalue())
            self.assertEqual(stderr_buf.getvalue(), "")
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["loss_reduction"], "token")
            self.assertEqual(summary["grad_accum_steps"], 2)
            self.assertEqual(summary["lr_schedule"], "cosine")
            self.assertEqual(summary["train_token_slots"], 6 * 4 * 2 * 64)
            self.assertLess(summary["valid_loss"], summary["initial_valid_loss"])

            # Non-finite temperature must be rejected by DenseGPT.generate.
            cfg = DenseGPTConfig(vocab_size=VOCAB_SIZE, max_seq_len=16, num_layers=1, num_heads=2, hidden_size=16)
            m = DenseGPT(cfg)
            for bad_temp in (float("nan"), float("inf"), -0.5):
                with self.assertRaises(ValueError):
                    m.generate(torch.tensor([[65, 66]]), 1, temperature=bad_temp)

    def test_moe_architecture_training_and_preflight_avoids_empty_output_dir(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            moe_pt = root / "moe-pretrain"
            rc = main([
                "--arch", "moe", "--num-experts", "4", "--top-k-experts", "2", "--aux-loss-coef", "0.02",
                "--steps", "8", "--hidden-size", "64", "--intermediate-size", "128", "--num-heads", "4",
                "--output", str(moe_pt),
            ], stdout=io.StringIO(), stderr=io.StringIO())
            self.assertEqual(rc, 0)
            summary = json.loads((moe_pt / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["arch"], "moe")
            self.assertGreater(summary["aux_loss"], 0.0)
            self.assertLess(summary["valid_loss"], summary["initial_valid_loss"])

            # Mismatched --resume-from stage or --arch fails BEFORE creating output directory.
            bad_resume_out = root / "should-not-create-stage"
            err = io.StringIO()
            rc_bad = main([
                "--stage", "sft", "--arch", "moe", "--hidden-size", "64", "--intermediate-size", "128",
                "--resume-from", str(moe_pt / "checkpoint.pt"), "--output", str(bad_resume_out),
            ], stdout=io.StringIO(), stderr=err)
            self.assertEqual(rc_bad, 1)
            self.assertIn("does not match --stage", err.getvalue())
            self.assertFalse(bad_resume_out.exists())

            bad_arch_out = root / "should-not-create-arch"
            rc_bad_arch = main([
                "--stage", "sft", "--arch", "dense", "--hidden-size", "64", "--intermediate-size", "128",
                "--init-from", str(moe_pt / "checkpoint.pt"), "--output", str(bad_arch_out),
            ], stdout=io.StringIO(), stderr=io.StringIO())
            self.assertEqual(rc_bad_arch, 1)
            self.assertFalse(bad_arch_out.exists())


if __name__ == "__main__":
    unittest.main()
