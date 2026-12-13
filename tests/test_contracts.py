"""Unit tests for src/contracts.py schemas and managed subprocess runner."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest

from src.contracts import (
    SCHEMA_VERSION,
    VALID_RUN_STATUSES,
    CheckpointRef,
    RunSummary,
    _process_group_alive,
    file_sha256,
    run_managed_process,
    strip_ansi,
    validate_checkpoint_ref,
    validate_run_summary,
    validate_track_summary,
)


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def _wait_pid_gone(pid: int, timeout: float = 1.5) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_exists(pid):
            return True
        time.sleep(0.02)
    return not _pid_exists(pid)


class ContractsSchemaTest(unittest.TestCase):
    def test_file_sha256_streaming_and_chunk_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp).resolve() / "payload.bin"
            data = b"nano-model-experiment-framework\n" * 1024
            target.write_bytes(data)
            expected = hashlib.sha256(data).hexdigest()
            self.assertEqual(file_sha256(target, chunk_size=17), expected)
            self.assertEqual(file_sha256(str(target)), expected)
            with self.assertRaises(ValueError):
                file_sha256(target, chunk_size=0)
            with self.assertRaises(ValueError):
                file_sha256(target, chunk_size=True)  # type: ignore[arg-type]

    def test_strip_ansi_removes_escape_sequences(self) -> None:
        raw = "\x1b[32m[rank0]:\x1b[0m \x1b[1;34mloading checkpoint\x1b[0m \x1b]0;title\x07ok"
        self.assertEqual(strip_ansi(raw), "[rank0]: loading checkpoint ok")
        with self.assertRaises(TypeError):
            strip_ansi(123)  # type: ignore[arg-type]

    def test_checkpoint_ref_roundtrip_and_rejection(self) -> None:
        digest = "a" * 64
        ref = CheckpointRef(
            backend="torch",
            format="pt",
            path="/tmp/run/checkpoint.pt",
            step=40,
            sha256=digest.upper(),
            manifest={"files": ["checkpoint.pt"]},
            metadata={"arch": "dense", "parameters": 12345},
        )
        as_dict = ref.to_dict()
        self.assertEqual(as_dict["sha256"], digest)
        restored = validate_checkpoint_ref(json.loads(json.dumps(as_dict)))
        self.assertEqual(restored, ref)

        # Invalid cases
        bad_cases = [
            {**as_dict, "backend": ""},
            {**as_dict, "format": "   "},
            {**as_dict, "path": 123},
            {**as_dict, "step": -1},
            {**as_dict, "step": True},
            {**as_dict, "sha256": "not-a-sha"},
            {**as_dict, "manifest": ["bad"]},
            {**as_dict, "metadata": {"nan": float("nan")}},
            {**as_dict, "metadata": {"inf": float("inf")}},
            {**as_dict, "unexpected": 1},
        ]
        for bad in bad_cases:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_checkpoint_ref(bad)

        missing = dict(as_dict)
        missing.pop("step")
        with self.assertRaises(ValueError):
            validate_checkpoint_ref(missing)

    def test_run_summary_roundtrip_and_strict_validation(self) -> None:
        ckpt = CheckpointRef(
            backend="torch",
            format="pt",
            path="/tmp/run/checkpoint.pt",
            step=10,
            sha256="b" * 64,
        )
        summary = RunSummary(
            schema_version=SCHEMA_VERSION,
            backend="torch",
            stage="pretrain",
            status="completed",
            steps=10,
            metrics={"initial_valid_loss": 5.5, "valid_loss": 2.1, "optional": None},
            tokens={"train_token_slots": 2560, "supervised_tokens": 2560},
            checkpoint=ckpt,
            elapsed_seconds=1.25,
            extra={"seed": 42},
        )
        payload = summary.to_dict()
        validated = validate_run_summary(json.loads(json.dumps(payload)))
        self.assertEqual(validated, summary)

        # Prepared run with None checkpoint is allowed.
        prepared = RunSummary(
            schema_version=SCHEMA_VERSION,
            backend="megatron-patch",
            stage="sft",
            status="prepared",
            steps=0,
            metrics={},
            tokens={},
            checkpoint=None,
            elapsed_seconds=0.0,
        )
        self.assertEqual(validate_run_summary(prepared.to_dict()), prepared)

        # Additive top-level keys accepted when allow_extra_keys=True, rejected when False.
        with_additive = {**payload, "teacher": {"path": "/tmp/t.pt"}}
        parsed_additive = validate_run_summary(with_additive)
        self.assertEqual(parsed_additive.extra["teacher"], {"path": "/tmp/t.pt"})  # type: ignore[index]
        with self.assertRaises(ValueError):
            validate_run_summary(with_additive, allow_extra_keys=False)

        # Invalid summaries (NaN, inf, bad status, bad schema_version, bool ints, etc.)
        bad_summaries = [
            {**payload, "schema_version": 2},
            {**payload, "schema_version": True},
            {**payload, "status": "unknown_status"},
            {**payload, "steps": -5},
            {**payload, "steps": False},
            {**payload, "metrics": {"valid_loss": float("nan")}},
            {**payload, "metrics": {"valid_loss": float("inf")}},
            {**payload, "metrics": {"valid_loss": float("-inf")}},
            {**payload, "metrics": {"valid_loss": True}},
            {**payload, "metrics": {"valid_loss": "2.1"}},
            {**payload, "tokens": {"supervised_tokens": -1}},
            {**payload, "tokens": {"supervised_tokens": 1.5}},
            {**payload, "tokens": {"supervised_tokens": True}},
            {**payload, "elapsed_seconds": float("nan")},
            {**payload, "elapsed_seconds": -0.1},
            {**payload, "checkpoint": {"backend": "torch"}},
            {**payload, "extra": {"nested": [float("inf")]}},
        ]
        for bad in bad_summaries:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_run_summary(bad)

        self.assertIn("completed", VALID_RUN_STATUSES)
        self.assertIn("failed", VALID_RUN_STATUSES)

    def test_run_summary_accepts_all_four_track_shapes(self) -> None:
        # Track 1: Torch pretrain/SFT
        torch_summary = {
            "schema_version": SCHEMA_VERSION,
            "backend": "torch",
            "stage": "sft",
            "status": "completed",
            "steps": 40,
            "metrics": {"initial_valid_loss": 4.2, "valid_loss": 0.8},
            "tokens": {"train_token_slots": 10240, "supervised_tokens": 2400},
            "checkpoint": {
                "backend": "torch",
                "format": "pt",
                "path": "/tmp/torch/checkpoint.pt",
                "step": 40,
                "sha256": "c" * 64,
            },
            "elapsed_seconds": 3.5,
        }
        self.assertEqual(validate_run_summary(torch_summary).backend, "torch")

        # Track 2: Megatron-Patch (both prepared and completed with supervised_tokens=None)
        patch_prepared = {
            "schema_version": SCHEMA_VERSION,
            "backend": "megatron-patch",
            "stage": "sft",
            "status": "prepared",
            "steps": 0,
            "metrics": {},
            "tokens": {"supervised_tokens": None},
            "checkpoint": None,
            "elapsed_seconds": 0.1,
        }
        self.assertEqual(validate_run_summary(patch_prepared).status, "prepared")

        patch_completed = {
            "schema_version": SCHEMA_VERSION,
            "backend": "megatron-patch",
            "stage": "sft",
            "status": "completed",
            "steps": 20,
            "metrics": {"initial_valid_loss": None, "valid_loss": 1.9},
            "tokens": {"train_token_slots": 5120, "supervised_tokens": None},
            "checkpoint": {
                "backend": "megatron-patch",
                "format": "torch_dist",
                "path": "/tmp/patch/checkpoint/iter_0000020",
                "step": 20,
                "manifest": {"tracker": "latest_checkpointed_iteration.txt"},
            },
            "elapsed_seconds": 12.4,
        }
        validated_patch = validate_run_summary(patch_completed)
        self.assertIsNone(validated_patch.tokens["supervised_tokens"])
        self.assertIsNone(validated_patch.metrics["initial_valid_loss"])

        # Track 3: RSI / AutoResearch
        rsi_summary = {
            "schema_version": SCHEMA_VERSION,
            "backend": "torch",
            "stage": "rsi",
            "status": "evaluated",
            "steps": 20,
            "metrics": {"pass@1": 0.75, "delta": 0.05},
            "tokens": {"generated_tokens": 1200, "supervised_tokens": 400},
            "checkpoint": {
                "backend": "torch",
                "format": "pt",
                "path": "/tmp/rsi/best.pt",
                "step": 20,
            },
            "elapsed_seconds": 8.0,
        }
        self.assertEqual(validate_run_summary(rsi_summary).status, "evaluated")

        # Track 4: Megatron-Bridge / verl external launchers
        verl_summary = {
            "schema_version": SCHEMA_VERSION,
            "backend": "verl",
            "stage": "verl-grpo",
            "status": "completed",
            "steps": 4,
            "metrics": {"reward_mean": 0.62},
            "tokens": {"train_token_slots": None},
            "checkpoint": {
                "backend": "verl",
                "format": "fsdp_actor",
                "path": "/tmp/verl/checkpoints/global_step_4/actor",
                "step": 4,
                "manifest": {"world_size": 1},
            },
            "elapsed_seconds": 42.0,
        }
        self.assertEqual(validate_run_summary(verl_summary).stage, "verl-grpo")


class ManagedProcessTest(unittest.TestCase):
    def test_normal_output_logging_echo_and_callback(self) -> None:
        script = textwrap.dedent(
            """\
            import sys
            print("line-1", flush=True)
            print("err-2", file=sys.stderr, flush=True)
            sys.stdout.write("partial-3")
            sys.stdout.flush()
            """
        )
        seen: list[str] = []
        echo = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp).resolve() / "logs" / "run.log"
            result = run_managed_process(
                [sys.executable, "-c", script],
                log_path=log_file,
                timeout=10.0,
                on_line=seen.append,
                echo_stream=echo,
                check=True,
            )
            self.assertEqual(result.returncode, 0)
            self.assertEqual(result.lines_read, 3)
            self.assertGreaterEqual(result.elapsed_seconds, 0.0)
            self.assertEqual(seen, ["line-1\n", "err-2\n", "partial-3"])
            self.assertEqual(log_file.read_text(encoding="utf-8"), "line-1\nerr-2\npartial-3")
            self.assertEqual(echo.getvalue(), "line-1\nerr-2\npartial-3")

    def test_timeout_kills_parent_and_sigterm_ignoring_grandchild(self) -> None:
        # Parent spawns a grandchild that ignores SIGTERM (so SIGKILL fallback is exercised).
        script = textwrap.dedent(
            """\
            import os, signal, subprocess, sys, time
            grandchild_code = (
                "import signal, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "time.sleep(60)"
            )
            child = subprocess.Popen([sys.executable, "-c", grandchild_code])
            print(f"PARENT_PID={os.getpid()}", flush=True)
            print(f"GRANDCHILD_PID={child.pid}", flush=True)
            time.sleep(60)
            """
        )
        pids: dict[str, int] = {}

        def capture(line: str) -> None:
            text = line.strip()
            if "=" in text:
                key, value = text.split("=", 1)
                if key in ("PARENT_PID", "GRANDCHILD_PID"):
                    pids[key] = int(value)

        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp).resolve() / "timeout.log"
            t0 = time.monotonic()
            with self.assertRaises(subprocess.TimeoutExpired):
                run_managed_process(
                    [sys.executable, "-c", script],
                    log_path=log_file,
                    timeout=0.6,
                    grace_seconds=0.3,
                    on_line=capture,
                )
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 5.0)
            self.assertIn("PARENT_PID", pids)
            self.assertIn("GRANDCHILD_PID", pids)
            self.assertTrue(_wait_pid_gone(pids["PARENT_PID"]), f"parent {pids['PARENT_PID']} still alive")
            self.assertTrue(_wait_pid_gone(pids["GRANDCHILD_PID"]), f"grandchild {pids['GRANDCHILD_PID']} still alive")

    def test_on_line_exception_kills_parent_and_grandchild(self) -> None:
        script = textwrap.dedent(
            """\
            import os, subprocess, sys, time
            grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
            print(f"PARENT_PID={os.getpid()}", flush=True)
            print(f"GRANDCHILD_PID={grandchild.pid}", flush=True)
            print("TRIGGER_ABORT", flush=True)
            time.sleep(60)
            """
        )
        pids: dict[str, int] = {}

        class CallbackAbortError(RuntimeError):
            pass

        def on_line(line: str) -> None:
            text = line.strip()
            if text.startswith("PARENT_PID="):
                pids["PARENT_PID"] = int(text.split("=", 1)[1])
            elif text.startswith("GRANDCHILD_PID="):
                pids["GRANDCHILD_PID"] = int(text.split("=", 1)[1])
            elif text == "TRIGGER_ABORT":
                raise CallbackAbortError("abort requested by callback")

        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp).resolve() / "abort.log"
            t0 = time.monotonic()
            with self.assertRaisesRegex(CallbackAbortError, "abort requested"):
                run_managed_process(
                    [sys.executable, "-c", script],
                    log_path=log_file,
                    timeout=10.0,
                    grace_seconds=0.3,
                    on_line=on_line,
                )
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 5.0)
            self.assertIn("PARENT_PID", pids)
            self.assertIn("GRANDCHILD_PID", pids)
            self.assertTrue(_wait_pid_gone(pids["PARENT_PID"]), f"parent {pids['PARENT_PID']} still alive")
            self.assertTrue(_wait_pid_gone(pids["GRANDCHILD_PID"]), f"grandchild {pids['GRANDCHILD_PID']} still alive")
            # Trigger line was flushed to log before callback raised.
            self.assertIn("TRIGGER_ABORT", log_file.read_text(encoding="utf-8"))

    def test_process_group_alive_treats_eperm_as_alive(self) -> None:
        from unittest.mock import patch

        with patch("src.contracts.os.killpg", side_effect=PermissionError("operation not permitted")):
            self.assertTrue(_process_group_alive(99999))

    def test_real_track_summaries_validate_end_to_end(self) -> None:
        import contextlib
        from unittest.mock import patch

        from scripts.external_train import main as ext_main
        from src.opd.run_opd import main as opd_main
        from src.rsi.run_round import main as rsi_main
        from src.train import main as train_main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            # Track 1: Torch dense & MoE
            torch_dense = root / "torch-dense"
            self.assertEqual(train_main(["--steps", "2", "--output", str(torch_dense)], stdout=io.StringIO()), 0)
            dense_doc = json.loads((torch_dense / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(validate_track_summary(dense_doc).backend, "torch")

            torch_moe = root / "torch-moe"
            self.assertEqual(
                train_main([
                    "--arch", "moe", "--num-experts", "4", "--top-k-experts", "2",
                    "--steps", "2", "--output", str(torch_moe),
                ], stdout=io.StringIO()),
                0,
            )
            moe_doc = json.loads((torch_moe / "summary.json").read_text(encoding="utf-8"))
            validated_moe = validate_track_summary(moe_doc)
            self.assertEqual(validated_moe.backend, "torch")
            self.assertIn("aux_loss", validated_moe.metrics)

            # Track 2: Megatron-Patch (mock completed run)
            from unittest.mock import MagicMock

            from src.megatron_patch_backend import CORE, ENTRYPOINT, TRACKER

            patch_root = root / "patch-root"
            for rel in (ENTRYPOINT, CORE / "megatron/training/training.py"):
                target = patch_root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.touch()
            patch_out = root / "patch-sft"
            patch_lines = (
                "using world size: 1, data-parallel size: 1, context-parallel size: 1, "
                "tensor-model-parallel size: 1, pipeline-model-parallel size: 1\n"
                " iteration 1 / 1 | lm loss: 5.0 | number of skipped iterations: 0 | number of nan iterations: 0 |\n"
                " validation loss at iteration 1 on validation set | lm loss value: 4.0 |\n"
            )

            def fake_patch_popen(argv, **kwargs):
                ckpt_dir = Path(argv[argv.index("--save") + 1])
                step_dir = ckpt_dir / "iter_0000001"
                step_dir.mkdir(parents=True)
                for fname in ("common.pt", ".metadata", "__0_0.distcp"):
                    (step_dir / fname).write_bytes(b"ckpt")
                (step_dir / "metadata.json").write_text('{"sharded_backend": "torch_dist"}', encoding="utf-8")
                (ckpt_dir / TRACKER).write_text("1\n", encoding="utf-8")
                child = MagicMock()
                child.pid = None
                child.__enter__.return_value = child
                child.stdout = io.StringIO(patch_lines)
                child.wait.return_value = 0
                return child

            with patch("src.megatron_patch_backend.check_gpus"), patch(
                "src.megatron_patch_backend.subprocess.Popen", side_effect=fake_patch_popen
            ):
                self.assertEqual(
                    train_main([
                        "--backend", "megatron-patch", "--patch-root", str(patch_root),
                        "--stage", "sft", "--steps", "1", "--output", str(patch_out),
                    ], stdout=io.StringIO(), stderr=io.StringIO()),
                    0,
                )
            patch_doc = json.loads((patch_out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(validate_track_summary(patch_doc).backend, "megatron-patch")

            # Track 3: RSI demo
            rsi_out = root / "rsi"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    rsi_main([
                        "--demo", "--rounds", "1", "--steps", "2", "--samples", "2",
                        "--eval-samples", "2", "--skip-blind", "--output", str(rsi_out),
                    ]),
                    0,
                )
            rsi_doc = json.loads((rsi_out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(validate_run_summary(rsi_doc).stage, "rsi")
            self.assertEqual(validate_track_summary(rsi_doc).stage, "rsi")

            # Track 4: external_train (mock bridge-pretrain)
            bridge_root = root / "bridge"
            script = bridge_root / "scripts/training/run_recipe.py"
            script.parent.mkdir(parents=True)
            script.write_text("# mock", encoding="utf-8")
            ext_out = root / "ext-pt"

            def ext_worker(cmd, *, cwd, log_path, **kwargs):
                ck = cwd / "checkpoints/iter_0000004"
                ck.mkdir(parents=True)
                for name in (".metadata", "run_config.yaml", "__0_0.distcp"):
                    (ck / name).write_bytes(b"fixture")
                Path(log_path).write_text("iteration 4/4 | lm loss: 2.5 |\n", encoding="utf-8")

            with patch("scripts.external_train.run_external_process", side_effect=ext_worker), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    ext_main(["bridge-pretrain", "--bridge-root", str(bridge_root), "--mock", "--output", str(ext_out)]),
                    0,
                )
            ext_doc = json.loads((ext_out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(validate_run_summary(ext_doc).backend, "megatron-bridge")
            self.assertEqual(validate_track_summary(ext_doc).backend, "megatron-bridge")

            # Track 5: OPD (teacher = torch_dense, student = torch_dense)
            opd_out = root / "opd"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    opd_main([
                        "--teacher-checkpoint", str(torch_dense / "checkpoint.pt"),
                        "--student-checkpoint", str(torch_dense / "checkpoint.pt"),
                        "--steps", "2", "--batch-size", "2", "--max-new-tokens", "4",
                        "--output", str(opd_out),
                    ]),
                    0,
                )
            opd_doc = json.loads((opd_out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(validate_track_summary(opd_doc).stage, "opd")

    def test_timeout_during_continuous_stdout_spam(self) -> None:
        script = "import sys\nwhile True:\n    print('spam', flush=True)\n"
        t0 = time.monotonic()
        with self.assertRaises(subprocess.TimeoutExpired):
            run_managed_process(
                [sys.executable, "-c", script],
                timeout=0.4,
                grace_seconds=0.2,
            )
        self.assertLess(time.monotonic() - t0, 4.0)


if __name__ == "__main__":
    unittest.main()
