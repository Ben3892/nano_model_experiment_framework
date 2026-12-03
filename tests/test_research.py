import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.research.memory import Memory, comparisons, fingerprint, next_trial
from src.research.run import main, parse_args, run

PROTOCOL = {"schema": 1, "dataset": "unit"}


def evidence(score, replay, family=0.0):
    return {
        "cost": [1000, 100], "initial": {"pass@1": 0.25}, "data_sha256": {"dev": "fixture"},
        "initial_model_sha256": "init", "rollout_sha256": "rollout", "actual_replay": replay,
        "family_gains": {"fam": family}, "metrics": {"pass@1": score},
    }


class ResearchTest(unittest.TestCase):
    def test_old_running_trial_without_evidence_is_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = Memory(Path(tmp) / "memory.sqlite3")
            memory.initialize()
            memory.claim(PROTOCOL, 42, 0.2, "interrupted")
            rows = memory.records(fingerprint(PROTOCOL))
            self.assertEqual(rows[0]["status"], "running")
            self.assertEqual(rows[0]["evidence"], {})

    def test_transfer_ranks_candidates_but_requires_fresh_target_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = ["--demo", "--workspace", tmp, "--ratios", "0.1", "0.5", "--seeds", "42", "43"]

            def trial(opts, protocol, plan, directory):
                score = 0.5
                if plan["ratio"] == 0.5:
                    score += 0.1 if opts.steps == 20 else -0.1
                return "evaluated", evidence(score, plan["ratio"])

            with patch("src.research.run.run_trial", side_effect=trial):
                source = run(parse_args(args + ["--max-trials", "6"]))
                target = args + ["--steps", "19"]
                cold = run(parse_args(target))
                self.assertEqual(cold["next_trial"]["hypothesis"]["candidate_ratio"], 0.1)
                target += ["--recall-scope", source["scope"]]
                warm = run(parse_args(target))
                self.assertEqual(warm["trials"], [])
                self.assertTrue(all(f["pairs"] == [] for f in warm["findings"]))
                plan = warm["next_trial"]
                self.assertEqual(plan["reason"], "matched_control_first")
                hypothesis = plan["hypothesis"]
                self.assertEqual(hypothesis["candidate_ratio"], 0.5)
                self.assertTrue(hypothesis["predicted_gate"])
                self.assertEqual(hypothesis["source_evidence"]["changed_fields"], ["config.steps"])
                self.assertEqual(hypothesis["source_evidence"]["finding"], "replicated_dev_signal")
                done = run(parse_args(target + ["--max-trials", "2"]))
                finding = next(f for f in done["findings"] if f["ratio"] == 0.5)
                self.assertEqual(finding["finding"], "did_not_clear_gate")
                self.assertFalse(finding["pairs"][0]["prediction_matched"])
                saved = run(parse_args(["--workspace", tmp, "--inspect-scope", done["scope"]]))
                self.assertEqual(saved["trials"][1]["evidence"]["plan"]["hypothesis"], hypothesis)
                self.assertEqual(saved["findings"][0], finding)
                with self.assertRaisesRegex(ValueError, "baseline"):
                    run(parse_args(target + ["--baseline", "0.3"]))
                with self.assertRaisesRegex(ValueError, "unknown recall scope"):
                    run(parse_args(args + ["--recall-scope", "missing"]))

    def test_claim_persists_and_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.sqlite3"
            memory = Memory(path)
            memory.initialize()
            first = memory.claim(PROTOCOL, 42, 0.2, Path("trial"))
            self.assertIsNotNone(first)
            memory.finish(first, "failed", {"error": "transient"})
            reopened = Memory(path)
            self.assertIsNone(reopened.claim(PROTOCOL, 42, 0.2, Path("other")))
            rows = reopened.records(fingerprint(PROTOCOL))
            self.assertEqual(rows[0]["status"], "failed")
            self.assertEqual(rows[0]["artifact"], "trial")
            self.assertEqual(reopened.records(fingerprint({"dataset": "other"})), [])
            self.assertNotEqual(
                reopened.claim({"dataset": "other"}, 42, 0.2, Path("other")), first,
            )

    def test_matched_replication_and_history_sensitive_plan(self):
        seeds, ratios = [42, 43], [0.4]
        rows = []

        def add(seed, ratio, report):
            rows.append(dict(seed=seed, ratio=ratio, evidence=report, status="evaluated",
                             id=f"{seed}/{ratio}"))

        def findings():
            return comparisons(rows, 0.2, ratios, seeds, 0.02, 0.02)

        self.assertEqual(next_trial(rows, 0.2, ratios, seeds, findings())["ratio"], 0.2)
        add(42, 0.2, evidence(0.5, 0.2))
        add(42, 0.4, evidence(0.6, 0.4))
        self.assertEqual(findings()[0]["finding"], "needs_replication")
        plan = next_trial(rows, 0.2, ratios, seeds, findings())
        self.assertEqual((plan["seed"], plan["ratio"]), (43, 0.2))
        self.assertEqual(len(plan["supporting_trial_ids"]), 2)
        add(43, 0.2, evidence(0.5, 0.2))
        self.assertEqual(next_trial(rows, 0.2, ratios, seeds, findings())["reason"], "replicate_dev_signal")
        add(43, 0.4, evidence(0.53, 0.4))
        self.assertEqual(findings()[0]["finding"], "replicated_dev_signal")
        rows[-1]["evidence"]["family_gains"]["fam"] = -0.08
        self.assertEqual(findings()[0]["finding"], "mixed_evidence")
        rows[-1]["evidence"]["actual_replay"] = 0.2
        self.assertEqual(findings()[0]["pairs"][-1]["excluded"], "same_actual_replay")
        rows[-1]["evidence"]["cost"][0] += 1
        self.assertEqual(findings()[0]["pairs"][-1]["excluded"], "unmatched_controls")

    def test_cli_resume_and_plan_without_running(self):
        def invoke(args):
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main(args), 0)
            return json.loads(stdout.getvalue())

        def trial(args, protocol, plan, directory):
            return "evaluated", evidence(0.5 + plan["ratio"], plan["ratio"])

        with tempfile.TemporaryDirectory() as tmp, patch("src.research.run.run_trial", side_effect=trial) as run:
            workspace = Path(tmp) / "memory"
            prefix = ["--demo", "--workspace", str(workspace), "--ratios", "0.4", "--seeds", "42"]
            self.assertEqual(invoke(prefix)["next_trial"]["ratio"], 0.2)
            self.assertFalse(workspace.exists())
            self.assertEqual(len(invoke(prefix + ["--max-trials", "1"])["trials"]), 1)
            resumed = invoke(prefix + ["--max-trials", "1"])
            self.assertEqual(len(resumed["trials"]), 2)
            self.assertIsNone(resumed["next_trial"])
            self.assertEqual(invoke(prefix + ["--max-trials", "3"])["this_invocation"], [])
            self.assertEqual(run.call_count, 2)
            inspected = invoke(["--workspace", str(workspace), "--inspect-scope", resumed["scope"]])
            self.assertEqual(len(inspected["trials"]), 2)
