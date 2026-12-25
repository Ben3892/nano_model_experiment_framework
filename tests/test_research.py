import contextlib
import io
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from src.research.memory import Memory, comparisons, fingerprint, next_trial, scope_findings
from src.research.run import (
    PROTOCOL_SCHEMA,
    STUDY_SOURCE_FILES,
    main,
    parse_args,
    protocol_for,
    run,
    run_trial,
    study_source_hashes,
)

PROTOCOL = {"schema": PROTOCOL_SCHEMA, "dataset": "unit"}


def evidence(score, replay, family=0.0):
    return {
        "cost": [1000, 100], "initial": {"pass@1": 0.25}, "data_sha256": {"dev": "fixture"},
        "initial_model_sha256": "init", "rollout_sha256": "rollout", "actual_replay": replay,
        "family_gains": {"fam": family}, "metrics": {"pass@1": score},
    }


class ResearchTest(unittest.TestCase):
    def test_old_running_trial_without_evidence_is_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = Memory(Path(tmp).resolve() / "memory.sqlite3")
            memory.initialize()
            memory.claim(PROTOCOL, 42, 0.2, "interrupted")
            rows = memory.records(fingerprint(PROTOCOL))
            self.assertEqual(rows[0]["status"], "running")
            self.assertEqual(rows[0]["evidence"], {})

    def test_protocol_fingerprint_ignores_non_whitelist_files_and_runtime_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            args_a = parse_args([
                "--demo", "--workspace", str(root),
                "--timeout-per-trial", "180", "--min-gain", "0.02", "--max-regression", "0.02",
            ])
            args_b = parse_args([
                "--demo", "--workspace", str(root),
                "--timeout-per-trial", "900", "--min-gain", "0.05", "--max-regression", "0.10",
            ])
            proto_a = protocol_for(args_a)
            proto_b = protocol_for(args_b)
            self.assertEqual(proto_a["schema"], 2)
            for excluded_key in ("timeout_per_trial", "min_gain", "max_regression"):
                self.assertNotIn(excluded_key, proto_a["config"])
            self.assertEqual(fingerprint(proto_a), fingerprint(proto_b))

            fake_src = root / "src"
            for rel in STUDY_SOURCE_FILES:
                target = fake_src / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(f"# {rel}\n", encoding="utf-8")
            before = fingerprint(study_source_hashes(fake_src))
            unrelated = fake_src / "models/mamba.py"
            unrelated.write_text("# unrelated stub\n", encoding="utf-8")
            self.assertEqual(fingerprint(study_source_hashes(fake_src)), before)
            (fake_src / "rsi/evaluate.py").write_text("# changed\n", encoding="utf-8")
            self.assertNotEqual(fingerprint(study_source_hashes(fake_src)), before)

    def test_schema_v1_records_remain_inspectable_and_block_cross_schema_recall(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp).resolve()
            memory = Memory(workspace / "memory.sqlite3")
            memory.initialize()
            v1_protocol = {
                "schema": 1,
                "study": "rsi_torch_replay_fraction_one_round_dev_only",
                "source_sha256": "legacy-hash",
                "runtime": {"python": "3.11.0", "torch": "2.7.1"},
                "demo": True,
                "data": None,
                "init": None,
                "baseline": 0.2,
                "config": {
                    "steps": 20, "seq_len": 64, "samples": 8, "eval_samples": 8,
                    "max_new_tokens": 4, "train_token_cap_per_trial": 20_000,
                    "generation_token_cap_per_trial": 8_000, "timeout_per_trial": 180,
                    "min_gain": 0.08, "max_regression": 0.02,
                },
            }
            v1_scope = fingerprint(v1_protocol)
            t_ctrl = memory.claim(v1_protocol, 42, 0.2, workspace / "t0")
            memory.finish(t_ctrl, "evaluated", evidence(0.50, 0.2))
            t_cand = memory.claim(v1_protocol, 42, 0.5, workspace / "t1")
            memory.finish(t_cand, "evaluated", evidence(0.55, 0.5))

            listed = run(parse_args(["--workspace", str(workspace), "--list-scopes"]))
            self.assertEqual([s["id"] for s in listed["scopes"]], [v1_scope])

            # Default inspect uses legacy schema=1 min_gain (0.08) -> 0.05 delta does not clear gate.
            inspected = run(parse_args(["--workspace", str(workspace), "--inspect-scope", v1_scope]))
            self.assertEqual(inspected["findings"][0]["finding"], "did_not_clear_gate")
            self.assertEqual(
                scope_findings(v1_protocol, inspected["trials"])[0]["finding"],
                "did_not_clear_gate",
            )

            # Explicit threshold override recomputes findings on schema=1 records.
            recomputed = run(parse_args([
                "--workspace", str(workspace), "--inspect-scope", v1_scope, "--min-gain", "0.03",
            ]))
            self.assertEqual(recomputed["findings"][0]["finding"], "needs_replication")

            # Cross-schema recall fails with an explicit schema mismatch error.
            with self.assertRaisesRegex(ValueError, "protocol schema"):
                run(parse_args([
                    "--demo", "--workspace", str(workspace), "--recall-scope", v1_scope,
                ]))

    def test_min_gain_zero_and_run_trial_threshold_forwarding(self):
        rows = [
            {"seed": 42, "ratio": 0.2, "status": "evaluated", "id": "c", "evidence": evidence(0.5, 0.2)},
            {"seed": 42, "ratio": 0.4, "status": "evaluated", "id": "t", "evidence": evidence(0.5, 0.4)},
        ]
        zero_gate = comparisons(rows, 0.2, [0.4], [42], min_gain=0.0, max_regression=0.02)
        self.assertTrue(zero_gate[0]["pairs"][0]["clears_gate"])
        self.assertEqual(zero_gate[0]["finding"], "needs_replication")

        rows[1]["evidence"] = evidence(0.5, 0.4, family=-0.05)
        regressed = comparisons(rows, 0.2, [0.4], [42], min_gain=0.0, max_regression=0.02)
        self.assertFalse(regressed[0]["pairs"][0]["clears_gate"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            args = parse_args([
                "--demo", "--workspace", str(root),
                "--min-gain", "0.0", "--max-regression", "0.05", "--timeout-per-trial", "321",
            ])
            protocol = protocol_for(args)
            plan = {"seed": 42, "ratio": 0.4}
            trial_dir = root / "trial"
            trial_dir.mkdir()
            captured = {}

            def fake_subproc(command, *, log_path, timeout, **kwargs):
                captured["argv"] = command
                captured["timeout"] = timeout
                Path(log_path).write_text("", encoding="utf-8")
                rsi = trial_dir / "rsi"
                rsi.mkdir()
                (rsi / "summary.json").write_text(json.dumps({
                    "train_token_slots": 100, "generation_token_slots": 50,
                    "stop_reason": "round_limit", "initial_dev": {"pass@1": 0.2}, "rounds": [],
                }), encoding="utf-8")
                (rsi / "run.json").write_text(json.dumps({"question_split_sha256": {}}), encoding="utf-8")
                (rsi / "initial_checkpoint.json").write_text(json.dumps({"sha256": "abc"}), encoding="utf-8")
                return 0

            with patch("src.research.run.run_managed_process", side_effect=fake_subproc):
                status, _ = run_trial(args, protocol, plan, trial_dir)
            self.assertEqual(status, "infeasible")
            argv = captured["argv"]
            self.assertEqual(argv[argv.index("--min-gain") + 1], "0.0")
            self.assertEqual(argv[argv.index("--max-regression") + 1], "0.05")
            self.assertEqual(captured["timeout"], 321)
            plan_json = json.loads((trial_dir / "plan.json").read_text(encoding="utf-8"))
            self.assertEqual(plan_json["timeout_per_trial"], 321)
            self.assertEqual(plan_json["thresholds"], {"min_gain": 0.0, "max_regression": 0.05})

    def test_transfer_ranks_candidates_but_requires_fresh_target_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = str(Path(tmp).resolve())
            args = ["--demo", "--workspace", workspace, "--ratios", "0.1", "0.5", "--seeds", "42", "43"]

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
                saved = run(parse_args(["--workspace", workspace, "--inspect-scope", done["scope"]]))
                self.assertEqual(saved["trials"][1]["evidence"]["plan"]["hypothesis"], hypothesis)
                self.assertEqual(saved["findings"][0], finding)
                with self.assertRaisesRegex(ValueError, "baseline"):
                    run(parse_args(target + ["--baseline", "0.3"]))
                with self.assertRaisesRegex(ValueError, "unknown recall scope"):
                    run(parse_args(args + ["--recall-scope", "missing"]))

    def test_claim_persists_and_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "memory.sqlite3"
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

        with tempfile.TemporaryDirectory() as tmp, patch("src.research.run.run_trial", side_effect=trial) as run_mock:
            workspace = Path(tmp).resolve() / "memory"
            prefix = ["--demo", "--workspace", str(workspace), "--ratios", "0.4", "--seeds", "42"]
            self.assertEqual(invoke(prefix)["next_trial"]["ratio"], 0.2)
            self.assertFalse(workspace.exists())
            self.assertEqual(len(invoke(prefix + ["--max-trials", "1"])["trials"]), 1)
            resumed = invoke(prefix + ["--max-trials", "1"])
            self.assertEqual(len(resumed["trials"]), 2)
            self.assertIsNone(resumed["next_trial"])
            self.assertEqual(invoke(prefix + ["--max-trials", "3"])["this_invocation"], [])
            self.assertEqual(run_mock.call_count, 2)
            inspected = invoke(["--workspace", str(workspace), "--inspect-scope", resumed["scope"]])
            self.assertEqual(len(inspected["trials"]), 2)

    def test_legacy_db_migration_reclaim_stale_retry_failed_and_blocked_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp).resolve()
            db_path = workspace / "memory.sqlite3"
            args = parse_args(["--demo", "--workspace", str(workspace), "--ratios", "0.5", "--seeds", "42"])
            proto = protocol_for(args)
            scope = fingerprint(proto)
            stale_id = fingerprint([scope, 42, 0.2])

            # Create a legacy 7-column trials table without started_at/finished_at/worker_pid/attempts.
            with sqlite3.connect(db_path) as conn:
                conn.executescript("""
                    CREATE TABLE scopes (id TEXT PRIMARY KEY, protocol TEXT NOT NULL);
                    CREATE TABLE trials (
                        id TEXT PRIMARY KEY, scope TEXT NOT NULL, seed INTEGER NOT NULL,
                        ratio REAL NOT NULL, status TEXT NOT NULL, artifact TEXT NOT NULL,
                        evidence TEXT, UNIQUE(scope, seed, ratio)
                    );
                """)
                conn.execute(
                    "INSERT INTO scopes VALUES (?, ?)",
                    (scope, json.dumps(proto, sort_keys=True, separators=(",", ":"))),
                )
                conn.execute(
                    "INSERT INTO trials VALUES (?, ?, 42, 0.2, 'running', ?, NULL)",
                    (stale_id, scope, str(workspace / "trials/old-dead")),
                )

            memory = Memory(db_path)
            memory.initialize()
            # Verify WAL enabled and new columns added without losing legacy rows.
            with sqlite3.connect(db_path) as conn:
                mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
                cols = {row[1] for row in conn.execute("PRAGMA table_info(trials)").fetchall()}
            self.assertEqual(mode.lower(), "wal")
            self.assertTrue({"started_at", "finished_at", "worker_pid", "attempts"}.issubset(cols))

            # Before reclaiming, seed 42 is reported in blocked_seeds and no trial is scheduled.
            blocked_report = run(args)
            self.assertEqual(len(blocked_report["blocked_seeds"]), 1)
            self.assertEqual(blocked_report["blocked_seeds"][0]["baseline_status"], "running")
            self.assertIsNone(blocked_report["next_trial"])

            # A live PID running row must NOT be reclaimed.
            live_id = memory.claim({"schema": 2, "dataset": "live"}, 99, 0.2, workspace / "live")
            self.assertEqual(memory.reclaim_stale(0, scope=fingerprint({"schema": 2, "dataset": "live"})), [])
            self.assertIsNotNone(live_id)

            # Reclaim dead legacy running trial and retry with --retry-failed.
            def trial(opts, protocol, plan, directory):
                score = 0.5 if plan["ratio"] == 0.2 else 0.6
                return "evaluated", evidence(score, plan["ratio"])

            with patch("src.research.run.run_trial", side_effect=trial):
                recovered = run(parse_args([
                    "--demo", "--workspace", str(workspace), "--ratios", "0.5", "--seeds", "42",
                    "--reclaim-stale", "0", "--retry-failed", "--max-trials", "2",
                ]))
            self.assertEqual(recovered["reclaimed_trials"], [stale_id])
            self.assertEqual(recovered["blocked_seeds"], [])
            baseline_rec = next(r for r in recovered["trials"] if r["ratio"] == 0.2)
            self.assertEqual(baseline_rec["status"], "evaluated")
            self.assertEqual(baseline_rec["attempts"], 2)
            prev = baseline_rec["evidence"]["previous_attempts"]
            self.assertEqual(len(prev), 1)
            self.assertEqual(prev[0]["artifact"], str(workspace / "trials/old-dead"))
            self.assertEqual(prev[0]["evidence"]["error"], "reclaimed_stale_running")
            self.assertEqual(recovered["findings"][0]["finding"], "needs_replication")

    def test_sigterm_marks_running_trial_failed_and_cleans_subprocess(self):
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp).resolve()
            child_pid_file = workspace / "child.pid"
            driver = workspace / "driver.py"
            driver.write_text(
                "import pathlib, subprocess, sys, time\n"
                "from unittest.mock import patch\n"
                "import src.research.run as rr\n"
                "pid_file = pathlib.Path(sys.argv[1])\n"
                "ws = sys.argv[2]\n"
                "orig = rr.run_managed_process\n"
                "def slow_run(argv, **kwargs):\n"
                "    cmd = [sys.executable, '-c', 'import os, pathlib, sys, time; pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(60)', str(pid_file)]\n"
                "    return orig(cmd, log_path=kwargs.get('log_path'), timeout=kwargs.get('timeout'), grace_seconds=0.2)\n"
                "with patch('src.research.run.run_managed_process', side_effect=slow_run):\n"
                "    raise SystemExit(rr.main(['--demo', '--workspace', ws, '--ratios', '0.5', '--seeds', '42', '--max-trials', '1']))\n",
                encoding="utf-8",
            )
            env = {**os.environ, "PYTHONPATH": str(repo_root), "PYTHONDONTWRITEBYTECODE": "1"}
            with subprocess.Popen(
                [sys.executable, "-B", str(driver), str(child_pid_file), str(workspace)],
                cwd=repo_root, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            ) as proc:
                deadline = time.monotonic() + 10.0
                while not child_pid_file.is_file() and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertTrue(child_pid_file.is_file(), "child trial never started")
                child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
                proc.send_signal(signal.SIGTERM)
                rc = proc.wait(timeout=10.0)
            self.assertEqual(rc, 128 + int(signal.SIGTERM))

            # Verify child process is terminated and SQLite trial is marked failed, not running.
            alive = True
            for _ in range(20):
                try:
                    os.kill(child_pid, 0)
                    time.sleep(0.05)
                except ProcessLookupError:
                    alive = False
                    break
            self.assertFalse(alive, f"child {child_pid} survived SIGTERM cleanup")

            memory = Memory(workspace / "memory.sqlite3")
            scopes = memory.scopes()
            self.assertEqual(len(scopes), 1)
            records = memory.records(scopes[0]["id"])
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["status"], "failed")
            self.assertEqual(records[0]["evidence"]["error"], "terminated_by_sigterm")

    def test_paired_bootstrap_ci_and_require_positive_ci(self):
        # High-variance per-question deltas: slight positive mean (+0.05) but CI crosses 0.
        ctrl_scores = [{"id": f"q{i}", "family": "fam", "correct": 4, "samples": 8} for i in range(10)]
        noisy_scores = [
            {"id": f"q{i}", "family": "fam", "correct": 8 if i < 3 else (1 if i < 5 else 4), "samples": 8}
            for i in range(10)
        ]
        # mean delta = (3*4 - 2*3) / 80 = +6/80 = +0.075
        ctrl_ev = {**evidence(0.5, 0.2), "dev_scores": ctrl_scores}
        noisy_ev = {**evidence(0.575, 0.5), "dev_scores": noisy_scores}
        rows = [
            {"seed": 42, "ratio": 0.2, "status": "evaluated", "id": "c", "evidence": ctrl_ev},
            {"seed": 42, "ratio": 0.5, "status": "evaluated", "id": "n", "evidence": noisy_ev},
        ]
        relaxed = comparisons(rows, 0.2, [0.5], [42], 0.02, 0.02, require_positive_ci=False)[0]["pairs"][0]
        strict = comparisons(rows, 0.2, [0.5], [42], 0.02, 0.02, require_positive_ci=True)[0]["pairs"][0]
        self.assertIn("paired_ci95", relaxed)
        self.assertLessEqual(relaxed["paired_ci95"][0], 0.0)
        self.assertFalse(relaxed["positive_ci"])
        self.assertTrue(relaxed["clears_gate"])
        self.assertFalse(strict["clears_gate"])
        self.assertEqual(strict["stable_questions_regressed"], 0)

        # Consistent positive gain across all questions -> positive_ci=True.
        clean_scores = [{"id": f"q{i}", "family": "fam", "correct": 6, "samples": 8} for i in range(10)]
        rows[1]["evidence"] = {**evidence(0.75, 0.5), "dev_scores": clean_scores}
        clean_strict = comparisons(rows, 0.2, [0.5], [42], 0.02, 0.02, require_positive_ci=True)[0]["pairs"][0]
        self.assertTrue(clean_strict["positive_ci"])
        self.assertGreater(clean_strict["paired_ci95"][0], 0.0)
        self.assertTrue(clean_strict["clears_gate"])

    def test_end_to_end_same_seed_prefix_cache_matches_uncached_and_keeps_logical_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cached_ws = root / "cached"
            uncached_ws = root / "uncached"
            common = [
                "--demo", "--ratios", "0.1", "0.5", "--seeds", "42",
                "--steps", "2", "--samples", "6", "--eval-samples", "2", "--max-trials", "3",
            ]
            cached_report = run(parse_args([*common, "--workspace", str(cached_ws)]))
            uncached_report = run(parse_args([*common, "--workspace", str(uncached_ws), "--no-prefix-cache"]))

            by_ratio_c = {r["ratio"]: r for r in cached_report["trials"]}
            by_ratio_u = {r["ratio"]: r for r in uncached_report["trials"]}
            self.assertEqual(set(by_ratio_c), {0.1, 0.2, 0.5})
            # Baseline ran cold and populated prefix cache; both candidates reused it.
            self.assertFalse(by_ratio_c[0.2]["evidence"]["reused_prefix"])
            for ratio in (0.1, 0.5):
                ev_c = by_ratio_c[ratio]["evidence"]
                ev_u = by_ratio_u[ratio]["evidence"]
                self.assertTrue(ev_c["reused_prefix"])
                self.assertGreater(ev_c["cached_cost"][0], 0)
                self.assertGreater(ev_c["cached_cost"][1], 0)
                # Logical cost stays identical to baseline so comparisons never report unmatched_controls.
                self.assertEqual(ev_c["cost"], by_ratio_c[0.2]["evidence"]["cost"])
                self.assertEqual(ev_c["initial_model_sha256"], ev_u["initial_model_sha256"])
                self.assertEqual(ev_c["rollout_sha256"], ev_u["rollout_sha256"])
                self.assertEqual(ev_c["metrics"], ev_u["metrics"])
                self.assertEqual(ev_c["dev_scores"], ev_u["dev_scores"])
            for finding in cached_report["findings"]:
                self.assertNotEqual(finding["pairs"][0].get("excluded"), "unmatched_controls")

    def test_multi_scope_recall_prioritizes_closer_replicated_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = str(Path(tmp).resolve())
            base = ["--demo", "--workspace", ws, "--ratios", "0.1", "0.5", "--seeds", "42", "43"]

            def trial(opts, protocol, plan, directory):
                # Scope A (steps=19, close to target steps=18): 0.5 is replicated positive.
                # Scope B (steps=10, samples=4, eval_samples=4, far from target): 0.1 is positive.
                score = 0.5
                if opts.steps == 19 and plan["ratio"] == 0.5:
                    score = 0.6
                if opts.steps == 10 and plan["ratio"] == 0.1:
                    score = 0.6
                return "evaluated", evidence(score, plan["ratio"])

            with patch("src.research.run.run_trial", side_effect=trial):
                close_scope = run(parse_args(base + ["--steps", "19", "--max-trials", "6"]))["scope"]
                far_scope = run(parse_args(
                    base + ["--steps", "10", "--samples", "4", "--eval-samples", "4", "--max-trials", "6"]
                ))["scope"]
                planned = run(parse_args(
                    base + ["--steps", "18", "--recall-scope", far_scope, close_scope]
                ))
            hyp = planned["next_trial"]["hypothesis"]
            self.assertEqual(hyp["candidate_ratio"], 0.5)
            self.assertEqual(len(hyp["source_evidence"]["all_sources"]), 2)
            self.assertEqual(planned["recall_scope"], [far_scope, close_scope])

    def test_joint_ratio_temperature_search_cache_isolation_and_leaderboard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ws = root / "joint_ws"
            argv = [
                "--demo", "--workspace", str(ws),
                "--baseline", "0.2", "--ratios", "0.2", "0.4",
                "--temperatures", "0.5", "0.9", "--eval-temperature", "0.6",
                "--lr-schedule", "cosine", "--warmup-steps", "1",
                "--max-correct-per-prompt", "1",
                "--seeds", "42", "--steps", "2", "--samples", "6", "--eval-samples", "2",
                "--max-trials", "4",
            ]
            parsed = parse_args(argv)
            proto = protocol_for(parsed)
            self.assertEqual(proto["baseline_temperature"], 0.5)
            self.assertEqual(proto["config"]["eval_temperature"], 0.6)
            self.assertEqual(proto["config"]["lr_schedule"], "cosine")
            self.assertEqual(proto["config"]["warmup_steps"], 1)
            self.assertEqual(proto["config"]["max_correct_per_prompt"], 1)
            self.assertNotIn("temperature", proto["config"])

            report = run(parsed)
            self.assertIsNone(report["next_trial"])
            self.assertEqual(len(report["trials"]), 4)
            by_arm = {(t["ratio"], t["temperature"]): t for t in report["trials"]}
            self.assertEqual(set(by_arm), {(0.2, 0.5), (0.4, 0.5), (0.2, 0.9), (0.4, 0.9)})
            for t in report["trials"]:
                self.assertEqual(t["status"], "evaluated")

            # Same (seed, temperature) arms share prefix cache; distinct temperatures stay isolated!
            self.assertFalse(by_arm[(0.2, 0.5)]["evidence"]["reused_prefix"])
            self.assertTrue(by_arm[(0.4, 0.5)]["evidence"]["reused_prefix"])
            self.assertEqual(
                by_arm[(0.2, 0.5)]["evidence"]["rollout_sha256"],
                by_arm[(0.4, 0.5)]["evidence"]["rollout_sha256"],
            )
            self.assertFalse(by_arm[(0.2, 0.9)]["evidence"]["reused_prefix"])
            self.assertTrue(by_arm[(0.4, 0.9)]["evidence"]["reused_prefix"])
            self.assertEqual(
                by_arm[(0.2, 0.9)]["evidence"]["rollout_sha256"],
                by_arm[(0.4, 0.9)]["evidence"]["rollout_sha256"],
            )
            self.assertNotEqual(
                by_arm[(0.2, 0.5)]["evidence"]["rollout_sha256"],
                by_arm[(0.2, 0.9)]["evidence"]["rollout_sha256"],
            )
            # Shared eval_temperature ensures identical initial dev baseline across all 4 arms.
            initials = [t["evidence"]["initial"] for t in report["trials"]]
            self.assertTrue(all(init == initials[0] for init in initials))
            # All 3 candidate arms have matched comparisons without unmatched_controls!
            self.assertEqual(len(report["findings"]), 3)
            for finding in report["findings"]:
                self.assertIn("temperature", finding)
                self.assertNotIn("excluded", finding["pairs"][0])

            # Leaderboard ranks all 4 arms (including baseline) descending by mean_pass_at_1.
            lb = report["leaderboard"]
            self.assertEqual(len(lb), 4)
            self.assertEqual([e["rank"] for e in lb], [1, 2, 3, 4])
            self.assertEqual(report["best_arm"], lb[0])
            self.assertEqual(sum(1 for e in lb if e["is_baseline"]), 1)
            for a, b in zip(lb, lb[1:]):
                self.assertGreaterEqual(a["mean_pass_at_1"], b["mean_pass_at_1"])

            # --inspect-scope and --status reload 2D findings and leaderboard cleanly from SQLite.
            inspected = run(parse_args(["--workspace", str(ws), "--inspect-scope", report["scope"]]))
            self.assertEqual(len(inspected["trials"]), 4)
            self.assertEqual(len(inspected["leaderboard"]), 4)
            self.assertEqual(inspected["findings"], report["findings"])

            # Single-value --temperatures degrades cleanly to legacy 1D protocol.
            single_a = protocol_for(parse_args([
                "--demo", "--workspace", str(ws), "--ratios", "0.4", "--temperature", "0.7",
            ]))
            single_b = protocol_for(parse_args([
                "--demo", "--workspace", str(ws), "--ratios", "0.4", "--temperatures", "0.7",
            ]))
            self.assertEqual(single_a, single_b)
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parse_args(["--demo", "--workspace", str(ws), "--temperature", "0.5", "--temperatures", "0.5", "0.8"])

            # Migrating a legacy DB with UNIQUE(scope, seed, ratio) still allows 2D trials afterwards.
            legacy_db = root / "legacy_migrated.sqlite3"
            with sqlite3.connect(legacy_db) as conn:
                conn.executescript("""
                    CREATE TABLE scopes (id TEXT PRIMARY KEY, protocol TEXT NOT NULL);
                    CREATE TABLE trials (
                        id TEXT PRIMARY KEY, scope TEXT NOT NULL, seed INTEGER NOT NULL,
                        ratio REAL NOT NULL, status TEXT NOT NULL, artifact TEXT NOT NULL,
                        evidence TEXT, UNIQUE(scope, seed, ratio)
                    );
                """)
            mem = Memory(legacy_db)
            mem.initialize()
            t1 = mem.claim(proto, 42, 0.2, root / "a", temperature=0.5)
            t2 = mem.claim(proto, 42, 0.2, root / "b", temperature=0.9)
            self.assertIsNotNone(t1)
            self.assertIsNotNone(t2)
            self.assertNotEqual(t1, t2)
