import contextlib
import io
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch

from src.experiment_data import EOS, PAD, UNK
from src.megatron_patch_backend import (
    CORE, ENTRYPOINT, PADDED_VOCAB_SIZE, TRACKER, build_command, check_warmstart, checkpoint_files,
    write_indexed_data, write_tokenizer,
)
from src.rsi.data import make_demo
from src.rsi.evaluate import sample as evaluate_sample
from src.rsi.megatron_rollout import MegatronGenerator, PatchCheckpoint, sample_patch, sample_patch_batch
from src.rsi.rollout_smoke import main as smoke_rollout
from src.rsi.run_round import main as run_rsi
from src.train import main as train, parse_args, write_json
from src.utils import run_managed_process


def fake_patch(root):
    for path in (root / ENTRYPOINT, root / CORE / "megatron/training/training.py"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


def write_checkpoint_files(root, iteration):
    step = root / f"iter_{iteration:07d}"
    step.mkdir(parents=True)
    for name in ("common.pt", ".metadata", "__0_0.distcp"):
        (step / name).write_bytes(b"test checkpoint bytes")
    write_json(step / "metadata.json", {"sharded_backend": "torch_dist", "sharded_backend_version": 1})
    (root / TRACKER).write_text(f"{iteration}\n")


def fake_checkpoint(run, iteration):
    run = Path(run).resolve()
    root = run / "checkpoint"
    write_checkpoint_files(root, iteration)
    tokenizer = run / "tokenizer"
    write_tokenizer(tokenizer)
    args = parse_args([
        "--backend", "megatron-patch", "--patch-root", str(run.parent),
        "--stage", "sft", "--steps", str(iteration), "--output", str(run),
    ])
    write_json(run / "config.json", {"backend": args.backend, "seq_len": args.seq_len})
    write_json(run / "launch.json", {"argv": build_command(args, tokenizer, root)})
    return root


def warmstart_log(parent, iteration):
    return (
        f" loading distributed checkpoint from {parent} at iteration {iteration}\n"
        f" successfully loaded checkpoint from {parent} [ t 1/1, p 1/1 ] at iteration 0\n"
    )


class PatchTests(unittest.TestCase):
    def test_checkpoint_rejects_missing_invalid_or_unsupported_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = fake_checkpoint(Path(directory).resolve() / "seed", 4)
            manifest = parent / "iter_0000004/metadata.json"
            manifest.unlink()
            with self.assertRaisesRegex(ValueError, "metadata.json"):
                checkpoint_files(parent)
            for contents in (
                "{", "null", "{}", '{"sharded_backend": "torch_dcp"}',
                '{"sharded_backend": "torch_dist", "sharded_backend_version": 2}',
                '{"sharded_backend": "torch_dist", "sharded_backend_version": true}',
                '{"sharded_backend": "torch_dist", "common_backend": "unknown"}',
                '{"sharded_backend": "torch_dist", "common_backend_version": 2}',
            ):
                with self.subTest(contents=contents), self.assertRaisesRegex(ValueError, "metadata.json"):
                    manifest.write_text(contents)
                    checkpoint_files(parent)
            write_json(manifest, {"sharded_backend": "torch_dist"})
            checkpoint = PatchCheckpoint.read(parent, 64)
            self.assertEqual(checkpoint.sha256["checkpoint/iter_0000004/metadata.json"],
                             hashlib.sha256(manifest.read_bytes()).hexdigest())

    def test_rollout_smoke_runs_one_sample_without_requiring_correct_answer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            patch_root, output = root / "patch", root / "probe"
            fake_patch(patch_root)
            parent = fake_checkpoint(root / "seed", 4)
            command = ["--patch-root", str(patch_root), "--init-from", str(parent), "--output", str(output)]
            row = {"id": "probe", "sample": 0, "response": "", "result": "no_eos"}

            def worker(argv, *, log_path, **kwargs):
                self.assertIn("--nproc-per-node=1", argv)
                self.assertEqual(argv[argv.index("--ckpt-step") + 1], "4")
                self.assertEqual(argv[argv.index("--pretrained-checkpoint") + 1], str(parent))
                request = json.loads((output / "probe.request.json").read_text(encoding="utf-8"))
                self.assertEqual((len(request["questions"]), request["count"], request["seed"]), (1, 1, 42))
                write_json(output / "probe.response.json", [row])
                Path(log_path).write_text(warmstart_log(parent, 4), encoding="utf-8")
                return 0

            with patch("src.rsi.rollout_smoke.check_gpus"), patch(
                "src.rsi.megatron_rollout.run_managed_process", side_effect=worker
            ) as launch:
                with self.assertRaisesRegex(ValueError, "changed from 3 to 4"):
                    smoke_rollout([*command, "--init-iteration", "3"])
                self.assertFalse(output.exists())
                smoke_rollout([*command, "--init-iteration", "4"])
                with self.assertRaises(FileExistsError):
                    smoke_rollout([*command, "--init-iteration", "4"])
                launch.assert_called_once()
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual((summary["status"], summary["sample"]), ("sampled", row))
            self.assertEqual(summary["checkpoint_metadata"]["iteration"], 4)
            for suffix in ("request.json", "launch.json", "response.json", "megatron.log"):
                self.assertTrue((output / f"probe.{suffix}").stat().st_size)

    def test_dp2_prepare_checks_parent_and_launch_paths(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory).resolve()
            patch_root, output = root / "patch", root / "sft"
            fake_patch(patch_root)
            parent = fake_checkpoint(root / "seed", 4)
            self.assertEqual(train([
                "--backend", "megatron-patch", "--patch-root", str(patch_root), "--stage", "sft",
                "--nproc-per-node", "2", "--steps", "2", "--init-from", str(parent),
                "--init-iteration", "4", "--prepare-only", "--output", str(output),
            ]), 0)
            launch = json.loads((output / "launch.json").read_text())["argv"]
            self.assertIn("--nproc-per-node=2", launch)
            for flag, value in {
                "--micro-batch-size": "2", "--global-batch-size": "4", "--ckpt-step": "4",
                "--load": str(output / "tokenizer"), "--pretrained-checkpoint": str(parent),
                "--save": str(output / "checkpoint"),
            }.items():
                self.assertEqual(launch[launch.index(flag) + 1], value)
            self.assertEqual(json.loads((output / "summary.json").read_text()), {"status": "prepared"})
            (parent / "iter_0000004" / ".metadata").unlink()
            with self.assertRaisesRegex(ValueError, "incomplete torch_dist checkpoint"):
                checkpoint_files(parent, 4)

    def test_patch_training_rejects_missing_warmstart_evidence(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory).resolve()
            patch_root, output = root / "patch", root / "sft"
            fake_patch(patch_root)
            parent = fake_checkpoint(root / "seed", 4)
            good_lines = (
                "using world size: 2, data-parallel size: 2, context-parallel size: 1, "
                "tensor-model-parallel size: 1, pipeline-model-parallel size: 1, encoder-pipeline-model-parallel size: 0\n"
                " iteration 1 / 1 | lm loss: 5.0 | number of skipped iterations: 0 | number of nan iterations: 0 |\n"
                " validation loss at iteration 1 on validation set | lm loss value: 4.0 |\n"
            )

            def fake_child(argv, **kwargs):
                checkpoint = Path(argv[argv.index("--save") + 1])
                write_checkpoint_files(checkpoint, 1)
                child = MagicMock()
                child.__enter__.return_value = child
                child.stdout = io.StringIO(good_lines)
                child.wait.return_value = 0
                return child

            errors = io.StringIO()
            with patch("src.megatron_patch_backend.check_gpus"), patch(
                "src.megatron_patch_backend.subprocess.Popen", side_effect=fake_child
            ), contextlib.redirect_stderr(errors):
                self.assertEqual(train([
                    "--backend", "megatron-patch", "--patch-root", str(patch_root), "--stage", "sft",
                    "--init-from", str(parent), "--nproc-per-node", "2", "--steps", "1", "--output", str(output),
                ]), 1)
            self.assertIn("could not confirm warm start", errors.getvalue())
            self.assertFalse((output / "summary.json").exists())

    def test_rollout_load_is_pinned_and_tracker_drift_fails_before_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            parent = fake_checkpoint(root / "seed", 4)
            checkpoint = PatchCheckpoint.read(parent, 64)
            questions = [{"id": "q", "prompt": "1+0", "answer": 1}]
            args = SimpleNamespace(patch_root=root, max_new_tokens=4, top_k=8, temperature=1, seed=42)
            rows = [{"id": "q", "sample": 0, "response": "1", "result": "correct"}]

            def worker(argv, *, log_path, **kwargs):
                self.assertIn("--nproc-per-node=1", argv)
                self.assertEqual(argv[argv.index("--ckpt-step") + 1], "4")
                self.assertEqual(argv[argv.index("--load") + 1], str(checkpoint.tokenizer))
                write_json(Path(argv[argv.index("--rsi-response") + 1]), rows)
                Path(log_path).write_text(warmstart_log(parent, 4), encoding="utf-8")
                return 0

            with patch("src.rsi.megatron_rollout.run_managed_process", side_effect=worker) as launch:
                self.assertEqual(sample_patch(checkpoint, questions, 1, args, 42, root / "rollout.jsonl"), rows)
                (parent / TRACKER).write_text("5\n")
                with self.assertRaisesRegex(ValueError, "changed from 4 to 5"):
                    sample_patch(checkpoint, questions, 1, args, 42, root / "rollout-next.jsonl")
                launch.assert_called_once()

    def test_generator_filters_unusable_ids_and_keeps_eos_per_sample(self):
        def model(tokens, positions, mask, runtime_gather_output):
            self.assertTrue(runtime_gather_output)
            length = tokens.size(1)
            self.assertEqual(positions[0].tolist(), list(range(length)))
            self.assertTrue(torch.equal(mask[0, 0], torch.ones(length, length, dtype=torch.bool).triu(1)))
            logits = torch.full((*tokens.shape, PADDED_VOCAB_SIZE), -100.0)
            logits[..., [PAD, UNK, PADDED_VOCAB_SIZE - 1]] = 100.0
            logits[0, -1, EOS] = 10.0
            logits[1, -1, ord("1") if length == 2 else EOS] = 10.0
            return logits

        generator = MegatronGenerator(model, torch.device("cpu"), 8)
        tokens = generator.generate(torch.tensor([[65, 66], [65, 66]]), 4, temperature=1, top_k=1)
        self.assertEqual(tokens.tolist(), [[65, 66, EOS, EOS], [65, 66, ord("1"), EOS]])

    def test_rsi_promotes_patch_candidate_with_pinned_parent_and_missing_token_metric(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory).resolve()
            patch_root, data, output = root / "patch", root / "data", root / "rsi"
            fake_patch(patch_root)
            make_demo(data)
            parent = fake_checkpoint(root / "seed", 4)

            def fit(command):
                args = parse_args(command)
                self.assertEqual(args.init_from, parent)
                self.assertEqual(args.init_iteration, 4)
                self.assertEqual(args.backend, "megatron-patch")
                checkpoint = fake_checkpoint(args.output, args.steps)
                write_json(args.output / "summary.json", {"checkpoint": str(checkpoint)})
                return 0

            def sample(checkpoint, questions, count, args, seed, path):
                is_correct = path.name == "rollouts.jsonl" or checkpoint.root != parent
                return [
                    {"id": q["id"], "sample": index,
                     "response": str(q["answer"] if is_correct else q["answer"] + 1),
                     "result": "correct" if is_correct else "wrong"}
                    for q in questions for index in range(count)
                ]

            with patch("src.rsi.run_round.check_gpus"), patch(
                "src.rsi.run_round.train_main", side_effect=fit
            ), patch("src.rsi.run_round.sample_patch", side_effect=sample):
                self.assertEqual(run_rsi([
                    "--backend", "megatron-patch", "--patch-root", str(patch_root), "--data-dir", str(data),
                    "--init-from", str(parent), "--output", str(output), "--rounds", "1", "--steps", "2",
                ]), 0)

            decision = json.loads((output / "round_001" / "decision.json").read_text())
            best = json.loads((output / "best.json").read_text())
            result = json.loads((output / "summary.json").read_text())
            self.assertEqual(decision["parent_iteration"], 4)
            self.assertTrue(decision["promoted"])
            self.assertEqual(best["checkpoint"], decision["checkpoint"])
            self.assertEqual(best["checkpoint_metadata"]["iteration"], 2)
            self.assertEqual(result["train_token_slots"], 2 * 4 * 64)
            self.assertIsNone(result["supervised_tokens"])

    def test_sample_with_megatron_generator_uses_device_and_max_token_id(self):
        def dummy_model(tokens, positions, mask, runtime_gather_output):
            self.assertEqual(tokens.device, torch.device("cpu"))
            logits = torch.full((*tokens.shape, PADDED_VOCAB_SIZE), -100.0)
            logits[..., [PAD, UNK, PADDED_VOCAB_SIZE - 1]] = 100.0
            if tokens[0, -1].item() == ord(" "):
                logits[:, -1, ord("1")] = 10.0
            else:
                logits[:, -1, EOS] = 10.0
            return logits

        generator = MegatronGenerator(dummy_model, torch.device("cpu"), 64)
        questions = [{"id": "q1", "family": "A", "prompt": "1+0=?", "answer": 1}]
        args = SimpleNamespace(seq_len=64, max_new_tokens=4, temperature=1.0, top_k=4)
        records = evaluate_sample(generator, questions, 2, args, 42)
        self.assertEqual(len(records), 2)
        self.assertTrue(all(row["result"] == "correct" and row["response"] == "1" for row in records))
        with self.assertRaises(ValueError):
            generator.generate(torch.tensor([[65, 66]]), 2, temperature=1.0, top_k=1, max_token_id=PAD)

    def test_a800_smoke_prepare_and_missing_paths_are_cross_platform(self):
        repo_root = Path(__file__).resolve().parents[1]
        script = repo_root / "scripts/a800_smoke.sh"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            patch_root = root / "patch"
            fake_patch(patch_root)
            builder_path = patch_root / CORE / "megatron/core/datasets/indexed_dataset.py"
            builder_path.parent.mkdir(parents=True, exist_ok=True)
            builder_path.write_text(
                "from pathlib import Path\n"
                "class IndexedDatasetBuilder:\n"
                "    def __init__(self, bin_file, dtype=None):\n"
                "        self.bin_file = Path(bin_file)\n"
                "        self.items = []\n"
                "    def add_item(self, tokens):\n"
                "        self.items.append(tokens.tolist())\n"
                "    def end_document(self):\n"
                "        pass\n"
                "    def finalize(self, idx_file):\n"
                "        self.bin_file.write_bytes(b'bin')\n"
                "        Path(idx_file).write_bytes(b'idx')\n",
                encoding="utf-8",
            )
            env = {**os.environ, "PYTHON_BIN": sys.executable, "PYTHONDONTWRITEBYTECODE": "1"}
            output = root / "nested" / "prepare-out"
            completed = subprocess.run(
                ["bash", str(script), str(patch_root), str(output), "prepare"],
                cwd=repo_root, env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(completed.returncode, 0, msg=completed.stderr)
            for processes in (1, 2):
                for stage in ("pretrain", "sft"):
                    sub = output / f"prepare-dp{processes}-{stage}"
                    self.assertEqual(
                        json.loads((sub / "summary.json").read_text(encoding="utf-8")),
                        {"status": "prepared"},
                    )
                    self.assertTrue((sub / "launch.json").is_file())

            missing_out = root / "should-not-exist"
            missing_patch = subprocess.run(
                ["bash", str(script), str(root / "no-such-patch"), str(missing_out), "prepare"],
                cwd=repo_root, env=env, capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(missing_patch.returncode, 0)
            self.assertFalse(missing_out.exists())

            missing_ckpt = subprocess.run(
                ["bash", str(script), str(patch_root), str(missing_out), "rollout", str(root / "no-ckpt"), "1"],
                cwd=repo_root, env=env, capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(missing_ckpt.returncode, 0)
            self.assertFalse(missing_out.exists())

    def test_check_warmstart_handles_rank_prefix_ansi_and_blocks_prefix_collision(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            ckpt = root / "ckpt"
            ckpt_v2 = root / "ckpt_v2"
            log = root / "megatron.log"

            # Prefixed with timestamp, [rank0]:, ANSI color codes, and no-space [rank0]:loading -> must pass.
            log.write_text(
                f"2026-01-01 00:00:00 [rank0]: \x1b[32mloading distributed checkpoint from {ckpt} at iteration 4\x1b[0m\n"
                f"2026-01-01 00:00:01 [rank0]: \x1b[32msuccessfully loaded checkpoint from {ckpt} [ t 1/1, p 1/1 ] at iteration 0\x1b[0m\n",
                encoding="utf-8",
            )
            check_warmstart(log, ckpt, 4)

            log.write_text(
                f"[rank0]:loading distributed checkpoint from {ckpt} at iteration 4\n"
                f"[rank0]:successfully loaded checkpoint from {ckpt} [ t 1/1, p 1/1 ] at iteration 0\n",
                encoding="utf-8",
            )
            check_warmstart(log, ckpt, 4)

            # Prefix collision (/ckpt_v2 vs /ckpt) must NOT pass!
            log.write_text(
                f" loading distributed checkpoint from {ckpt_v2} at iteration 4\n"
                f" successfully loaded checkpoint from {ckpt_v2} [ t 1/1, p 1/1 ] at iteration 0\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "could not confirm warm start"):
                check_warmstart(log, ckpt, 4)

    def test_run_managed_process_kills_grandchild_on_timeout_and_interrupt(self):
        import time

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            pid_file = root / "grandchild.pid"
            # Child spawns a grandchild that ignores SIGTERM and sleeps, proving SIGKILL cleans the PGID.
            child_script = root / "spawn_stubborn.py"
            child_script.write_text(
                "import pathlib, signal, subprocess, sys, time\n"
                "gc = subprocess.Popen([\n"
                "    sys.executable, '-c',\n"
                "    'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'\n"
                "])\n"
                "pathlib.Path(sys.argv[1]).write_text(str(gc.pid), encoding='utf-8')\n"
                "print('ready', flush=True)\n"
                "time.sleep(60)\n",
                encoding="utf-8",
            )
            log_path = root / "timeout.log"
            with self.assertRaises(subprocess.TimeoutExpired):
                run_managed_process(
                    [sys.executable, str(child_script), str(pid_file)],
                    log_path=log_path,
                    timeout=0.5,
                    grace_seconds=0.25,
                )
            self.assertTrue(pid_file.is_file())
            gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
            # Wait briefly for kernel reap, then verify grandchild is completely gone.
            alive = True
            for _ in range(20):
                try:
                    os.kill(gc_pid, 0)
                    time.sleep(0.05)
                except ProcessLookupError:
                    alive = False
                    break
            self.assertFalse(alive, f"grandchild {gc_pid} survived process-group kill")

            # Also verify on_line exception cleans up the entire process group.
            pid_file_2 = root / "grandchild2.pid"
            with self.assertRaisesRegex(RuntimeError, "abort-from-callback"):
                def abort_on_ready(line):
                    if "ready" in line:
                        raise RuntimeError("abort-from-callback")

                run_managed_process(
                    [sys.executable, str(child_script), str(pid_file_2)],
                    log_path=root / "abort.log",
                    on_line=abort_on_ready,
                    grace_seconds=0.25,
                )
            gc_pid_2 = int(pid_file_2.read_text(encoding="utf-8").strip())
            alive_2 = True
            for _ in range(20):
                try:
                    os.kill(gc_pid_2, 0)
                    time.sleep(0.05)
                except ProcessLookupError:
                    alive_2 = False
                    break
            self.assertFalse(alive_2, f"grandchild {gc_pid_2} survived interrupt kill")

    def test_patch_metrics_collection_custom_model_and_sys_path_hygiene(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            patch_root, output = root / "patch", root / "sft-custom"
            fake_patch(patch_root)
            good_lines = (
                "[rank0]: number of parameters on (tensor, pipeline) model parallel rank (0, 0): 42,000\n"
                "using world size: 1, data-parallel size: 1, context-parallel size: 1, "
                "tensor-model-parallel size: 1, pipeline-model-parallel size: 1\n"
                "validation loss at iteration 0 on validation set | lm loss value: 6.5 |\n"
                " iteration 1 / 1 | lm loss: 5.0 | number of skipped iterations: 0 | number of nan iterations: 0 |\n"
                " validation loss at iteration 1 on validation set | lm loss value: 4.0 |\n"
            )

            def fake_child(argv, **kwargs):
                self.assertTrue(kwargs.get("start_new_session"))
                checkpoint = Path(argv[argv.index("--save") + 1])
                write_checkpoint_files(checkpoint, 1)
                child = MagicMock()
                child.pid = None
                child.__enter__.return_value = child
                child.stdout = io.StringIO(good_lines)
                child.wait.return_value = 0
                return child

            with patch("src.megatron_patch_backend.check_gpus"), patch(
                "src.megatron_patch_backend.subprocess.Popen", side_effect=fake_child
            ):
                rc = train([
                    "--backend", "megatron-patch", "--patch-root", str(patch_root), "--stage", "sft",
                    "--steps", "1", "--num-layers", "4", "--hidden-size", "64",
                    "--intermediate-size", "128", "--num-heads", "4",
                    "--attention-backend", "flash", "--enable-fusion", "--timeout", "60",
                    "--output", str(output),
                ], stdout=io.StringIO(), stderr=io.StringIO())
            self.assertEqual(rc, 0)
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["parameters"], 42000)
            self.assertEqual(summary["initial_valid_loss"], 6.5)
            self.assertEqual(summary["valid_loss"], 4.0)
            self.assertEqual(summary["train_token_slots"], 1 * 4 * 64)
            self.assertGreater(summary["supervised_tokens"], 0)
            self.assertEqual(summary["supervised_tokens_source"], "estimated_cyclic_sft")

            launch_doc = json.loads((output / "launch.json").read_text(encoding="utf-8"))
            self.assertEqual(launch_doc["env"]["NVTE_FLASH_ATTN"], "1")
            self.assertEqual(launch_doc["env"]["NVTE_UNFUSED_ATTN"], "0")
            self.assertNotIn("--no-rope-fusion", launch_doc["argv"])
            self.assertEqual(launch_doc["argv"][launch_doc["argv"].index("--num-layers") + 1], "4")

            ckpt = PatchCheckpoint.read(output / "checkpoint", 64)
            self.assertEqual(ckpt.model_options["num_layers"], 4)
            self.assertEqual(ckpt.model_options["attention_backend"], "flash")
            self.assertTrue(ckpt.model_options["enable_fusion"])

            # Verify write_indexed_data does not leave sys.path polluted.
            builder_path = patch_root / CORE / "megatron/core/datasets/indexed_dataset.py"
            builder_path.parent.mkdir(parents=True, exist_ok=True)
            builder_path.write_text(
                "from pathlib import Path\n"
                "class IndexedDatasetBuilder:\n"
                "    def __init__(self, bin_file, dtype=None):\n"
                "        self.bin_file = Path(bin_file)\n"
                "    def add_item(self, tokens): pass\n"
                "    def end_document(self): pass\n"
                "    def finalize(self, idx_file):\n"
                "        self.bin_file.write_bytes(b'b'); Path(idx_file).write_bytes(b'i')\n",
                encoding="utf-8",
            )
            before_path = list(sys.path)
            idx_out = root / "idx-out"
            idx_out.mkdir()
            write_indexed_data(SimpleNamespace(patch_root=patch_root, output=idx_out), {"train": ["hello"]})
            self.assertEqual(sys.path, before_path)

    def test_sample_patch_batch_and_generator_cache_and_greedy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            parent = fake_checkpoint(root / "seed", 4)
            checkpoint = PatchCheckpoint.read(parent, 64)
            q1 = [{"id": "q1", "prompt": "1+0", "answer": 1}]
            q2 = [{"id": "q2", "prompt": "2+0", "answer": 2}]
            args = SimpleNamespace(patch_root=root, max_new_tokens=4, top_k=8, temperature=1.0, seed=42)
            batch_response = {
                "dev": [{"id": "q1", "sample": 0, "response": "1", "result": "correct"}],
                "blind": [{"id": "q2", "sample": 0, "response": "2", "result": "correct"}],
            }

            def worker(argv, *, log_path, **kwargs):
                req = json.loads(Path(argv[argv.index("--rsi-request") + 1]).read_text(encoding="utf-8"))
                self.assertEqual([b["name"] for b in req["batches"]], ["dev", "blind"])
                write_json(Path(argv[argv.index("--rsi-response") + 1]), batch_response)
                Path(log_path).write_text(warmstart_log(parent, 4), encoding="utf-8")
                return 0

            with patch("src.rsi.megatron_rollout.run_managed_process", side_effect=worker) as launch:
                out = sample_patch_batch(
                    checkpoint,
                    [
                        {"name": "dev", "questions": q1, "count": 1, "seed": 100},
                        {"name": "blind", "questions": q2, "count": 1, "seed": 101},
                    ],
                    args,
                    root / "batch.jsonl",
                )
                launch.assert_called_once()
            self.assertEqual(out, batch_response)

        # MegatronGenerator with InferenceParams attribute & dict-compatible cache support & greedy temperature=0.
        seen_steps = []
        seen_attrs = []

        def cached_model(tokens, positions, mask, runtime_gather_output, inference_params=None):
            seen_steps.append((tokens.size(1), inference_params["seq_len_offset"] if inference_params else None))
            seen_attrs.append((
                inference_params.max_batch_size,
                inference_params.max_sequence_length,
                inference_params.sequence_len_offset,
                isinstance(inference_params.key_value_memory_dict, dict),
            ))
            logits = torch.full((*tokens.shape, PADDED_VOCAB_SIZE), -100.0)
            logits[:, -1, ord("7") if len(seen_steps) == 1 else EOS] = 10.0
            return logits

        gen = MegatronGenerator(cached_model, torch.device("cpu"), 16)
        tokens = gen.generate(torch.tensor([[65, 66]]), 4, temperature=0.0, top_k=1, use_cache=True)
        self.assertEqual(tokens.tolist(), [[65, 66, ord("7"), EOS]])
        self.assertEqual(seen_steps, [(2, 0), (1, 2)])
        self.assertEqual(seen_attrs, [(1, 16, 0, True), (1, 16, 2, True)])

        # Verify native megatron.core.InferenceParams class is instantiated when available.
        class FakeMegatronInferenceParams:
            def __init__(self, max_batch_size, max_sequence_length):
                self.max_batch_size = max_batch_size
                self.max_sequence_length = max_sequence_length
                self.sequence_len_offset = 0
                self.key_value_memory_dict = {}

        native_seen = []

        def native_cached_model(tokens, positions, mask, runtime_gather_output, inference_params=None):
            self.assertIsInstance(inference_params, FakeMegatronInferenceParams)
            native_seen.append((tokens.size(1), inference_params.sequence_len_offset))
            logits = torch.full((*tokens.shape, PADDED_VOCAB_SIZE), -100.0)
            logits[:, -1, EOS] = 10.0
            return logits

        fake_mod = SimpleNamespace(InferenceParams=FakeMegatronInferenceParams)
        with patch.dict(sys.modules, {"megatron.core.inference_params": fake_mod}):
            native_gen = MegatronGenerator(native_cached_model, torch.device("cpu"), 16)
            out_tokens = native_gen.generate(torch.tensor([[65, 66]]), 2, temperature=0.0, top_k=1, use_cache=True)
        self.assertEqual(out_tokens.tolist(), [[65, 66, EOS]])
        self.assertEqual(native_seen, [(2, 0)])


if __name__ == "__main__":
    unittest.main()
