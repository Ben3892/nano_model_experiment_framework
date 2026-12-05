import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts.external_train import check_hf_model, launch_plan, main, parse_args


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
        with tempfile.TemporaryDirectory() as tmp, patch("scripts.external_train.subprocess.run") as launch:
            out = Path(tmp) / "out"
            for flags in (["bridge-pretrain", "--mock", "--bridge-root", "bridge"],
                          ["bridge-export", "--checkpoint", "iter_0000004", "--bridge-root", "bridge"],
                          ["verl-grpo", "--model", "hf", "--train-data", "t", "--valid-data", "v"]):
                with contextlib.redirect_stdout(io.StringIO()) as log:
                    self.assertEqual(main([*flags, "--output", str(out), "--dry-run"]), 0)
                self.assertEqual(json.loads(log.getvalue())["stage"], flags[0])
            self.assertFalse(out.exists())
            launch.assert_not_called()

    def test_checkpoint_handoff_and_completed_run_contract(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            for script in ("training/run_recipe.py", "conversion/run_conversion.py"):
                path = root / "scripts" / script
                path.parent.mkdir(parents=True)
                path.write_text("# script")
            pt, convert, rl = (root / stage for stage in ("pt", "convert", "rl"))
            ck = pt / "checkpoints/iter_0000004"
            hf = convert / "hf"
            train, valid = root / "train.parquet", root / "valid.parquet"
            train.write_bytes(b"fixture")
            valid.write_bytes(b"fixture")

            def worker(cmd, *, cwd, **kwargs):
                if cwd == pt:
                    self.assertIn("mock", cmd)
                    ck.mkdir(parents=True)
                    for name in (".metadata", "run_config.yaml", "__0_0.distcp"):
                        (ck / name).write_bytes(b"fixture")
                elif cwd == convert:
                    self.assertEqual(cmd[cmd.index("--megatron-path")+1], str(ck))
                    self.assertEqual(cmd[cmd.index("--hf-path")+1], str(hf))
                    hf.mkdir()
                    for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors"):
                        (hf / name).write_bytes(b"fixture")
                else:
                    self.assertEqual(cwd, rl)
                    self.assertIn(f'actor_rollout_ref.model.path="{hf}"', cmd)
                    self.assertIn("algorithm.adv_estimator=grpo", cmd)
                    self.assertIn("actor_rollout_ref.rollout.n=4", cmd)
                    actor = rl / "checkpoints/global_step_4/actor"
                    actor.mkdir(parents=True)
                    (actor / "model_world_size_1_rank_0.pt").write_bytes(b"fixture")

            with patch("scripts.external_train.subprocess.run", side_effect=worker) as launch:
                self.assertEqual(main(["bridge-pretrain", "--bridge-root", tmp, "--mock", "--output", str(pt)]), 0)
                self.assertEqual(main(["bridge-export", "--bridge-root", tmp, "--checkpoint", str(ck),
                                       "--output", str(convert)]), 0)
                grpo = ["verl-grpo", "--model", str(hf), "--train-data", str(train),
                        "--valid-data", str(valid), "--output", str(rl)]
                self.assertEqual(main(grpo), 0)
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(main(grpo), 1)
                self.assertEqual(launch.call_count, 3)
            for directory in (pt, convert, rl):
                summary = json.loads((directory / "summary.json").read_text())
                self.assertTrue(Path(summary["artifact"]).is_dir())
                self.assertTrue((directory / "launch.json").is_file())

    def test_failed_or_empty_worker_cannot_report_completion(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            root = Path(tmp)
            script = root / "scripts/training/run_recipe.py"
            script.parent.mkdir(parents=True)
            script.write_text("# fixture")
            for name, error in (("empty", None), ("failed", subprocess.CalledProcessError(17, "worker"))):
                out = root / name
                with patch("scripts.external_train.subprocess.run", side_effect=error):
                    self.assertEqual(main(["bridge-pretrain", "--bridge-root", tmp, "--mock", "--output", str(out)]), 1)
                self.assertFalse((out / "summary.json").exists())
                self.assertTrue((out / "training.log").is_file())

    def test_rejects_incomplete_hf_export_and_invalid_grpo_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
                (root / name).write_text("{}")
            (root / "model.safetensors.index.json").write_text('{"weight_map":{"a":"missing.safetensors"}}')
            with self.assertRaisesRegex(ValueError, "missing.safetensors"):
                check_hf_model(root)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["verl-grpo", "--rollouts", "1", "--model", "hf", "--train-data", "t",
                        "--valid-data", "v", "--output", "out"])
