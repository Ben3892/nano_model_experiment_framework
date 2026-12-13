import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from scripts.external_train import (
    check_hf_model,
    is_local_model_spec,
    launch_plan,
    main,
    parse_args,
    parse_bridge_metrics,
    parse_verl_metrics,
    run_external_process,
)


def _write_hf_dir(directory, tokenizer_payload="{}"):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text("{}", encoding="utf-8")
    (directory / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (directory / "tokenizer.json").write_text(tokenizer_payload, encoding="utf-8")
    (directory / "model.safetensors").write_bytes(b"fixture-weights")


class ExternalTrainTest(unittest.TestCase):
    def test_bridge_indexed_input_and_parallel_budget(self):
        args = parse_args(["bridge-pretrain", "--bridge-root", "bridge", "--data-prefix", "my corpus.v1",
                           "--gpus", "2", "--batch-size", "4", "--steps", "7", "--output", "out"])
        plan = launch_plan(args)
        cmd = plan["argv"]
        self.assertIn("--nproc-per-node=2", cmd)
        self.assertIn("megatron-indexed", cmd)
        self.assertIn(f"dataset.data_path=[{json.dumps(str(args.data_prefix))}]", cmd)
        self.assertTrue(plan["artifact"].endswith("checkpoints/iter_0000007"))
        self.assertIn("checkpoint.load=null", cmd)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["bridge-pretrain", "--bridge-root", "bridge", "--mock", "--gpus", "3", "--output", "out"])

    def test_dry_run_needs_no_dependencies_or_files(self):
        with tempfile.TemporaryDirectory() as tmp, patch("scripts.external_train.run_external_process") as launch:
            out = Path(tmp).resolve() / "out"
            for flags in (
                ["bridge-pretrain", "--mock", "--bridge-root", "bridge"],
                ["bridge-export", "--checkpoint", "iter_0000004", "--bridge-root", "bridge"],
                ["verl-grpo", "--model", "hf", "--train-data", "t", "--valid-data", "v"],
                ["verl-opd", "--teacher-model", "t_hf", "--student-model", "s_hf", "--train-data", "t", "--valid-data", "v"],
            ):
                with contextlib.redirect_stdout(io.StringIO()) as log:
                    self.assertEqual(main([*flags, "--output", str(out), "--dry-run"]), 0)
                self.assertEqual(json.loads(log.getvalue())["stage"], flags[0])
            self.assertFalse(out.exists())
            launch.assert_not_called()

    def test_decoupled_hyperparams_seed_and_local_hf_model_validation(self):
        # Verify CLI overrides propagate cleanly to argv in --dry-run mode.
        pt_args = parse_args([
            "bridge-pretrain", "--bridge-root", "bridge", "--mock",
            "--model-recipe", "qwen3_1_7b", "--micro-batch-size", "2",
            "--warmup-iters", "3", "--split", "90,5,5", "--seed", "123", "--output", "out-pt",
        ])
        pt_cmd = launch_plan(pt_args)["argv"]
        self.assertEqual(pt_cmd[pt_cmd.index("--model") + 1], "qwen3_1_7b")
        self.assertEqual(pt_cmd[pt_cmd.index("--micro_batch_size") + 1], "2")
        self.assertEqual(pt_cmd[pt_cmd.index("--warmup_iters") + 1], "3")
        self.assertIn("rng.seed=123", pt_cmd)

        grpo_args = parse_args([
            "verl-grpo", "--model", "hf", "--train-data", "t", "--valid-data", "v",
            "--gpus", "2", "--batch-size", "8", "--lr", "5e-7", "--kl-coef", "0.01",
            "--micro-batch-size", "2", "--rollout-tp", "2", "--val-before-train",
            "--seed", "77", "--output", "out-grpo",
        ])
        grpo_cmd = launch_plan(grpo_args)["argv"]
        self.assertIn("data.seed=77", grpo_cmd)
        self.assertIn("actor_rollout_ref.actor.optim.lr=5e-07", grpo_cmd)
        self.assertIn("actor_rollout_ref.actor.kl_loss_coef=0.01", grpo_cmd)
        self.assertIn("actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2", grpo_cmd)
        self.assertIn("actor_rollout_ref.rollout.tensor_model_parallel_size=2", grpo_cmd)
        self.assertIn("trainer.val_before_train=True", grpo_cmd)

        # Missing obvious local paths for --hf-model must fail with ValueError (never treated as Hub ID).
        self.assertTrue(is_local_model_spec("/nonexistent/local/qwen3"))
        self.assertTrue(is_local_model_spec("./missing_dir"))
        self.assertTrue(is_local_model_spec("../missing_dir"))
        self.assertTrue(is_local_model_spec("~/missing_hf_dir"))
        self.assertTrue(is_local_model_spec("C:\\models\\qwen3"))
        self.assertTrue(is_local_model_spec("models/local/missing-qwen3"))
        self.assertFalse(is_local_model_spec("Qwen/Qwen3-0.6B"))

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp).resolve()
            conv = root / "scripts/conversion/run_conversion.py"
            conv.parent.mkdir(parents=True)
            conv.write_text("# script", encoding="utf-8")
            ck = root / "iter_0000004"
            ck.mkdir()
            for name in (".metadata", "run_config.yaml", "__0_0.distcp"):
                (ck / name).write_bytes(b"fixture")

            for bad_local in ("/definitely/missing/local/hf", "./no_such_local_hf", "../no_such_hf", "~/no_such_hf_123"):
                out = root / ("exp_" + str(abs(hash(bad_local))))
                with self.subTest(bad_local=bad_local), contextlib.redirect_stderr(io.StringIO()) as err:
                    rc = main([
                        "bridge-export", "--bridge-root", str(root), "--checkpoint", str(ck),
                        "--hf-model", bad_local, "--output", str(out),
                    ])
                self.assertEqual(rc, 1)
                self.assertIn("missing local --hf-model directory", err.getvalue())
                self.assertFalse(out.exists())

            # Valid local HF directory passes preflight and is passed resolved to worker.
            local_ref = root / "local_qwen3"
            _write_hf_dir(local_ref)
            out_ok = root / "exp_local_ok"

            def worker(cmd, *, cwd, log_path, **kwargs):
                self.assertEqual(cmd[cmd.index("--hf-model") + 1], str(local_ref))
                _write_hf_dir(cwd / "hf")
                Path(log_path).write_text("exported\n", encoding="utf-8")

            with patch("scripts.external_train.run_external_process", side_effect=worker):
                rc_ok = main([
                    "bridge-export", "--bridge-root", str(root), "--checkpoint", str(ck),
                    "--hf-model", str(local_ref), "--output", str(out_ok),
                ])
            self.assertEqual(rc_ok, 0)
            self.assertTrue((out_ok / "summary.json").is_file())

    def test_checkpoint_handoff_and_completed_run_contract(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp).resolve()
            for script in ("training/run_recipe.py", "conversion/run_conversion.py"):
                path = root / "scripts" / script
                path.parent.mkdir(parents=True)
                path.write_text("# script", encoding="utf-8")
            pt, convert, rl = (root / stage for stage in ("pt", "convert", "rl"))
            ck = pt / "checkpoints/iter_0000004"
            hf = convert / "hf"
            train, valid = root / "train.parquet", root / "valid.parquet"
            train.write_bytes(b"fixture")
            valid.write_bytes(b"fixture")

            def worker(cmd, *, cwd, log_path, **kwargs):
                if cwd == pt:
                    self.assertIn("mock", cmd)
                    ck.mkdir(parents=True)
                    for name in (".metadata", "run_config.yaml", "__0_0.distcp"):
                        (ck / name).write_bytes(b"fixture")
                    Path(log_path).write_text(
                        "\x1b[32miteration 1/4 | lm loss: 4.5 | \x1b[0m\n"
                        "\x1b[32miteration 4/4 | lm loss: 2.1 | \x1b[0m\n"
                        "validation loss at iteration 4 | lm loss value: 2.0 |\n",
                        encoding="utf-8",
                    )
                elif cwd == convert:
                    self.assertEqual(cmd[cmd.index("--megatron-path") + 1], str(ck))
                    self.assertEqual(cmd[cmd.index("--hf-path") + 1], str(hf))
                    _write_hf_dir(hf)
                    Path(log_path).write_text("export done\n", encoding="utf-8")
                else:
                    self.assertEqual(cwd, rl)
                    self.assertIn(f'actor_rollout_ref.model.path="{hf}"', cmd)
                    self.assertIn("algorithm.adv_estimator=grpo", cmd)
                    self.assertIn("actor_rollout_ref.rollout.n=4", cmd)
                    actor = rl / "checkpoints/global_step_4/actor"
                    actor.mkdir(parents=True)
                    (actor / "model_world_size_1_rank_0.pt").write_bytes(b"fixture")
                    for subdir in ("rollouts", "validation"):
                        (rl / subdir).mkdir(parents=True)
                        (rl / subdir / "step_4.jsonl").write_text('{"score": 1}\n', encoding="utf-8")
                    Path(log_path).write_text(
                        "\x1b[36mstep:4 - critic/rewards/mean:0.250 - val-core/openai/gsm8k/reward/mean@1:0.500\x1b[0m\n",
                        encoding="utf-8",
                    )

            with patch("scripts.external_train.run_external_process", side_effect=worker) as launch:
                self.assertEqual(main(["bridge-pretrain", "--bridge-root", str(root), "--mock", "--output", str(pt)]), 0)
                self.assertEqual(main(["bridge-export", "--bridge-root", str(root), "--checkpoint", str(ck),
                                       "--output", str(convert)]), 0)
                grpo = ["verl-grpo", "--model", str(hf), "--train-data", str(train),
                        "--valid-data", str(valid), "--output", str(rl)]
                self.assertEqual(main(grpo), 0)
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(main(grpo), 1)
                self.assertEqual(launch.call_count, 3)

            pt_summary = json.loads((pt / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(pt_summary["metrics"]["final_train_loss"], 2.1)
            self.assertEqual(pt_summary["metrics"]["final_valid_loss"], 2.0)
            self.assertIn("elapsed_seconds", pt_summary)

            rl_summary = json.loads((rl / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(rl_summary["metrics"]["critic/rewards/mean"], 0.25)
            self.assertEqual(rl_summary["metrics"]["val-core/openai/gsm8k/reward/mean@1"], 0.5)

            for directory in (pt, convert, rl):
                summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
                self.assertTrue(Path(summary["artifact"]).is_dir())
                self.assertTrue((directory / "launch.json").is_file())
                self.assertFalse((directory / "error.json").exists())

    def test_failed_or_empty_worker_writes_error_json_not_summary(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            root = Path(tmp).resolve()
            script = root / "scripts/training/run_recipe.py"
            script.parent.mkdir(parents=True)
            script.write_text("# fixture", encoding="utf-8")

            def empty_worker(cmd, *, cwd, log_path, **kwargs):
                Path(log_path).write_text("", encoding="utf-8")

            for name, effect in (("empty", empty_worker), ("failed", subprocess.CalledProcessError(17, "worker"))):
                out = root / name
                with patch("scripts.external_train.run_external_process", side_effect=effect):
                    self.assertEqual(main(["bridge-pretrain", "--bridge-root", str(root), "--mock", "--output", str(out)]), 1)
                self.assertFalse((out / "summary.json").exists())
                self.assertTrue((out / "error.json").is_file())
                err_doc = json.loads((out / "error.json").read_text(encoding="utf-8"))
                self.assertEqual(err_doc["status"], "failed")
                if name == "failed":
                    self.assertEqual(err_doc["returncode"], 17)

    def test_ansi_metric_parsing_helpers(self):
        bridge_log = "\x1b[33mstep 1 | lm loss: 3.25\x1b[0m\n\x1b[32mvalidation loss at step 1 | lm loss value: 2.75\x1b[0m\n"
        self.assertEqual(parse_bridge_metrics(bridge_log)["final_train_loss"], 3.25)
        self.assertEqual(parse_bridge_metrics(bridge_log)["final_valid_loss"], 2.75)

        verl_log = "\x1b[1;34mstep:2 - critic/rewards/mean:0.40 - distill/kl_loss:0.12\x1b[0m\n"
        parsed = parse_verl_metrics(verl_log)
        self.assertEqual(parsed["critic/rewards/mean"], 0.4)
        self.assertEqual(parsed["distill/kl_loss"], 0.12)

    def test_verl_opd_contract_alignment_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp).resolve()
            teacher = root / "teacher_hf"
            student = root / "student_hf"
            student_bad = root / "student_bad_hf"
            _write_hf_dir(teacher, '{"vocab": {"a": 1}}')
            _write_hf_dir(student, '{"vocab": {"a": 1}}')
            _write_hf_dir(student_bad, '{"vocab": {"a": 2}}')
            train, valid = root / "train.parquet", root / "valid.parquet"
            train.write_bytes(b"fixture")
            valid.write_bytes(b"fixture")

            # Misaligned tokenizer must be rejected before creating output directory.
            out_bad = root / "opd-bad"
            with contextlib.redirect_stderr(io.StringIO()) as err:
                rc_bad = main([
                    "verl-opd", "--teacher-model", str(teacher), "--student-model", str(student_bad),
                    "--train-data", str(train), "--valid-data", str(valid), "--output", str(out_bad),
                ])
            self.assertEqual(rc_bad, 1)
            self.assertIn("misaligned", err.getvalue())
            self.assertFalse(out_bad.exists())

            # Aligned models pass and emit full OPD contract fields in summary.json.
            out_ok = root / "opd-ok"

            def worker(cmd, *, cwd, log_path, **kwargs):
                self.assertIn("algorithm.adv_estimator=opd", cmd)
                self.assertIn("+opd.objective=jsd", cmd)
                self.assertIn("+opd.temperature=1.5", cmd)
                self.assertIn("+opd.sft_alpha=0.2", cmd)
                actor = cwd / "checkpoints/global_step_4/actor"
                actor.mkdir(parents=True)
                (actor / "model_world_size_1_rank_0.pt").write_bytes(b"fixture")
                for subdir in ("rollouts", "validation"):
                    (cwd / subdir).mkdir(parents=True)
                    (cwd / subdir / "step_4.jsonl").write_text('{"kl": 0.1}\n', encoding="utf-8")
                Path(log_path).write_text("step:4 - distill/kl_loss:0.15 - val-core/gsm8k/acc:0.42\n", encoding="utf-8")

            with patch("scripts.external_train.run_external_process", side_effect=worker):
                rc_ok = main([
                    "verl-opd", "--teacher-model", str(teacher), "--student-model", str(student),
                    "--train-data", str(train), "--valid-data", str(valid),
                    "--objective", "jsd", "--temperature", "1.5", "--sft-alpha", "0.2",
                    "--output", str(out_ok),
                ])
            self.assertEqual(rc_ok, 0)
            summary = json.loads((out_ok / "summary.json").read_text(encoding="utf-8"))
            for key in ("teacher", "student", "trajectory_source", "tokenizer_alignment", "distillation_loss"):
                self.assertIn(key, summary)
            self.assertEqual(summary["distillation_loss"]["objective"], "jsd")
            self.assertEqual(summary["metrics"]["distill/kl_loss"], 0.15)

    def test_run_external_process_timeout_kills_grandchild(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pid_file = root / "gc.pid"
            script = root / "spawn.py"
            script.write_text(
                "import pathlib, signal, subprocess, sys, time\n"
                "gc = subprocess.Popen([sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'])\n"
                "pathlib.Path(sys.argv[1]).write_text(str(gc.pid), encoding='utf-8')\n"
                "time.sleep(60)\n",
                encoding="utf-8",
            )
            with self.assertRaises(subprocess.TimeoutExpired):
                run_external_process(
                    [sys.executable, str(script), str(pid_file)],
                    cwd=root,
                    log_path=root / "timeout.log",
                    timeout=0.5,
                    grace_seconds=0.25,
                )
            gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
            alive = True
            for _ in range(20):
                try:
                    os.kill(gc_pid, 0)
                    time.sleep(0.05)
                except ProcessLookupError:
                    alive = False
                    break
            self.assertFalse(alive, f"grandchild {gc_pid} survived external_train timeout kill")

    def test_rejects_incomplete_hf_export_and_invalid_grpo_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
                (root / name).write_text("{}", encoding="utf-8")
            (root / "model.safetensors.index.json").write_text(
                '{"weight_map":{"a":"missing.safetensors"}}', encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "missing.safetensors"):
                check_hf_model(root)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["verl-grpo", "--rollouts", "1", "--model", "hf", "--train-data", "t",
                        "--valid-data", "v", "--output", "out"])

    def test_hf_model_rejects_empty_tokenizer_and_malformed_or_escaping_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            outside = base / "escape.safetensors"
            outside.write_bytes(b"secret")

            def make_model(name):
                model_dir = base / name
                model_dir.mkdir()
                (model_dir / "config.json").write_text("{}", encoding="utf-8")
                (model_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
                (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
                return model_dir

            # 0-byte tokenizer.json must fail even when vocab.json + merges.txt exist.
            empty_tok = make_model("empty_tok")
            (empty_tok / "tokenizer.json").write_bytes(b"")
            (empty_tok / "vocab.json").write_text("{}", encoding="utf-8")
            (empty_tok / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
            (empty_tok / "model.safetensors").write_bytes(b"weights")
            with self.assertRaisesRegex(ValueError, "missing or empty"):
                check_hf_model(empty_tok)

            # Removing the broken tokenizer.json allows the vocab.json + merges.txt fallback to pass.
            (empty_tok / "tokenizer.json").unlink()
            check_hf_model(empty_tok)

            # Malformed, non-string, empty, and escaping index payloads must raise ValueError.
            bad_payloads = [
                "{",
                "null",
                "[]",
                '{"weight_map": []}',
                '{"weight_map": {}}',
                '{"weight_map": {"a": 123}}',
                '{"weight_map": {"a": ""}}',
                '{"weight_map": {"a": "../escape.safetensors"}}',
                json.dumps({"weight_map": {"a": str(outside)}}),
            ]
            for idx, payload in enumerate(bad_payloads):
                model_dir = make_model(f"bad_index_{idx}")
                (model_dir / "model.safetensors.index.json").write_text(payload, encoding="utf-8")
                with self.subTest(payload=payload), self.assertRaises(ValueError):
                    check_hf_model(model_dir)

            # Symlink escaping the model directory must also be rejected.
            symlink_dir = make_model("symlink_escape")
            (symlink_dir / "linked.safetensors").symlink_to(outside)
            (symlink_dir / "model.safetensors.index.json").write_text(
                '{"weight_map": {"a": "linked.safetensors"}}', encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "escapes model directory"):
                check_hf_model(symlink_dir)

    def test_verl_grpo_requires_rollouts_validation_and_reward_metrics(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            root = Path(tmp).resolve()
            hf = root / "hf"
            _write_hf_dir(hf)
            train, valid = root / "train.parquet", root / "valid.parquet"
            train.write_bytes(b"fixture")
            valid.write_bytes(b"fixture")

            scenarios = [
                ("missing_rollouts", False, True, "step:4 - critic/rewards/mean:0.25\n"),
                ("empty_rollouts", "empty", True, "step:4 - critic/rewards/mean:0.25\n"),
                ("missing_validation", True, False, "step:4 - critic/rewards/mean:0.25\n"),
                ("missing_reward_log", True, True, "step:4 - training finished without reward metrics\n"),
                ("nan_reward_log", True, True, "step:4 - critic/rewards/mean:nan\n"),
            ]
            for name, rollouts_mode, has_validation, log_line in scenarios:
                out = root / name

                def worker(cmd, *, cwd, log_path, _rm=rollouts_mode, _hv=has_validation, _log=log_line, **kwargs):
                    actor = cwd / "checkpoints/global_step_4/actor"
                    actor.mkdir(parents=True)
                    (actor / "model_world_size_1_rank_0.pt").write_bytes(b"fixture")
                    if _rm is True:
                        (cwd / "rollouts").mkdir()
                        (cwd / "rollouts/step_4.jsonl").write_text('{"r": 1}\n', encoding="utf-8")
                    elif _rm == "empty":
                        (cwd / "rollouts").mkdir()
                        (cwd / "rollouts/empty.jsonl").write_bytes(b"")
                    if _hv:
                        (cwd / "validation").mkdir()
                        (cwd / "validation/step_4.jsonl").write_text('{"v": 1}\n', encoding="utf-8")
                    Path(log_path).write_text(_log, encoding="utf-8")

                with self.subTest(scenario=name), patch("scripts.external_train.run_external_process", side_effect=worker):
                    rc = main([
                        "verl-grpo", "--model", str(hf), "--train-data", str(train),
                        "--valid-data", str(valid), "--output", str(out),
                    ])
                    self.assertEqual(rc, 1)
                    self.assertFalse((out / "summary.json").exists())
                    self.assertTrue((out / "error.json").is_file())

    def test_ci_workflow_defines_dual_os_gates(self):
        workflow = Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml"
        self.assertTrue(workflow.is_file())
        text = workflow.read_text(encoding="utf-8")
        self.assertIn("ubuntu-latest", text)
        self.assertIn("macos-latest", text)
        self.assertIn("bash -n scripts/a800_smoke.sh", text)
        self.assertIn("bash -n scripts/gpu_smoke.sh", text)
        self.assertIn("unittest discover -s tests -v", text)

    def test_gpu_smoke_dry_run_emits_all_four_plans_and_parses_opd_metrics(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp).resolve() / "gpu-smoke"
            completed = subprocess.run(
                ["bash", str(repo / "scripts/gpu_smoke.sh"), str(out), "dry-run"],
                cwd=repo,
                env={**os.environ, "PYTHON_BIN": sys.executable},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, msg=completed.stderr)
            self.assertFalse(out.exists())
            decoder = json.JSONDecoder()
            idx, plans = 0, []
            text = completed.stdout.strip()
            while idx < len(text):
                obj, end = decoder.raw_decode(text, idx)
                plans.append(obj)
                idx = end
                while idx < len(text) and text[idx].isspace():
                    idx += 1
            self.assertEqual(
                [p["stage"] for p in plans],
                ["bridge-pretrain", "bridge-export", "verl-grpo", "verl-opd"],
            )
        parsed = parse_verl_metrics("step:4 - opd/kl_loss:0.125 | actor/kl_loss=0.04 | val/loss:1.2\n")
        self.assertAlmostEqual(parsed["opd/kl_loss"], 0.125)
        self.assertAlmostEqual(parsed["actor/kl_loss"], 0.04)
        self.assertAlmostEqual(parsed["val/loss"], 1.2)


if __name__ == "__main__":
    unittest.main()
