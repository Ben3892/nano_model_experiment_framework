"""Transactional experiment memory, paired bootstrap checks, and matched-seed recommendations."""

from contextlib import closing
import hashlib
import json
import os
import sqlite3
from statistics import fmean
import time

from ..rsi.evaluate import promotion as paired_promotion

DEFAULT_MIN_GAIN = 0.02
DEFAULT_MAX_REGRESSION = 0.02


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def fingerprint(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def _pid_alive(pid):
    if pid is None or not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class Memory:
    def __init__(self, path):
        self.path = path

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=30000")
        db.execute("PRAGMA journal_mode=WAL")
        return db

    def initialize(self):
        with closing(self._connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS scopes (
                    id TEXT PRIMARY KEY, protocol TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS trials (
                    id TEXT PRIMARY KEY, scope TEXT NOT NULL, seed INTEGER NOT NULL,
                    ratio REAL NOT NULL, status TEXT NOT NULL, artifact TEXT NOT NULL,
                    evidence TEXT, started_at REAL, finished_at REAL, worker_pid INTEGER,
                    attempts INTEGER NOT NULL DEFAULT 1,
                    UNIQUE(scope, seed, ratio)
                );
            """)
            existing = {row["name"] for row in db.execute("PRAGMA table_info(trials)").fetchall()}
            migrations = [
                ("started_at", "ALTER TABLE trials ADD COLUMN started_at REAL"),
                ("finished_at", "ALTER TABLE trials ADD COLUMN finished_at REAL"),
                ("worker_pid", "ALTER TABLE trials ADD COLUMN worker_pid INTEGER"),
                ("attempts", "ALTER TABLE trials ADD COLUMN attempts INTEGER NOT NULL DEFAULT 1"),
            ]
            for column, ddl in migrations:
                if column not in existing:
                    db.execute(ddl)

    def claim(self, protocol, seed, ratio, artifact, plan=None, retry_failed=False):
        scope = fingerprint(protocol)
        trial_id = fingerprint([scope, seed, ratio])
        now = time.time()
        pid = os.getpid()
        initial_evidence = encode({"plan": plan}) if plan else None
        with closing(self._connect()) as db, db:
            db.execute("INSERT OR IGNORE INTO scopes VALUES (?, ?)", (scope, encode(protocol)))
            inserted = db.execute(
                "INSERT OR IGNORE INTO trials "
                "(id, scope, seed, ratio, status, artifact, evidence, started_at, finished_at, worker_pid, attempts) "
                "VALUES (?, ?, ?, ?, 'running', ?, ?, ?, NULL, ?, 1)",
                (trial_id, scope, seed, ratio, str(artifact), initial_evidence, now, pid),
            ).rowcount
            if inserted:
                return trial_id
            if not retry_failed:
                return None
            existing = db.execute(
                "SELECT id, status, artifact, evidence, started_at, finished_at, worker_pid, attempts "
                "FROM trials WHERE scope=? AND seed=? AND ratio=?",
                (scope, seed, ratio),
            ).fetchone()
            if not existing or existing["status"] != "failed":
                return None
            prev_evidence = json.loads(existing["evidence"]) if existing["evidence"] else {}
            history = list(prev_evidence.get("previous_attempts", []))
            archived = {k: v for k, v in prev_evidence.items() if k != "previous_attempts"}
            history.append({
                "attempt": existing["attempts"] or 1,
                "status": existing["status"],
                "artifact": existing["artifact"],
                "started_at": existing["started_at"],
                "finished_at": existing["finished_at"],
                "worker_pid": existing["worker_pid"],
                "evidence": archived,
            })
            merged_initial = {"previous_attempts": history}
            if plan is not None:
                merged_initial["plan"] = plan
            updated = db.execute(
                "UPDATE trials SET status='running', artifact=?, evidence=?, "
                "started_at=?, finished_at=NULL, worker_pid=?, attempts=COALESCE(attempts, 1) + 1 "
                "WHERE id=? AND status='failed'",
                (str(artifact), encode(merged_initial), now, pid, existing["id"]),
            ).rowcount
            return existing["id"] if updated == 1 else None

    def finish(self, trial_id, status, evidence):
        if status not in ("evaluated", "infeasible", "failed"):
            raise ValueError("invalid terminal trial status")
        now = time.time()
        with closing(self._connect()) as db, db:
            row = db.execute(
                "SELECT evidence FROM trials WHERE id=? AND status='running'",
                (trial_id,),
            ).fetchone()
            if row and row["evidence"]:
                prior = json.loads(row["evidence"])
                preserved = {k: prior[k] for k in ("plan", "previous_attempts") if k in prior}
                evidence = {**evidence, **preserved}
            updated = db.execute(
                "UPDATE trials SET status=?, evidence=?, finished_at=? WHERE id=? AND status='running'",
                (status, encode(evidence), now, trial_id),
            ).rowcount
            if updated != 1:
                raise ValueError("trial was not running")

    def reclaim_stale(self, stale_seconds, scope=None, pid_alive_fn=None):
        if stale_seconds < 0:
            raise ValueError("stale_seconds must be non-negative")
        check_alive = _pid_alive if pid_alive_fn is None else pid_alive_fn
        now = time.time()
        reclaimed = []
        with closing(self._connect()) as db, db:
            columns = {row["name"] for row in db.execute("PRAGMA table_info(trials)").fetchall()}
            has_meta = "started_at" in columns and "worker_pid" in columns
            if scope is None:
                rows = db.execute("SELECT * FROM trials WHERE status='running'").fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM trials WHERE status='running' AND scope=?", (scope,),
                ).fetchall()
            for row in rows:
                started_at = row["started_at"] if has_meta else None
                worker_pid = row["worker_pid"] if has_meta else None
                age = (now - started_at) if started_at is not None else float("inf")
                if age < stale_seconds:
                    continue
                if worker_pid is not None and check_alive(worker_pid):
                    continue
                prior = json.loads(row["evidence"]) if row["evidence"] else {}
                updated_evidence = {
                    **prior,
                    "error": "reclaimed_stale_running",
                    "reclaimed_at": now,
                }
                if "finished_at" in columns:
                    changed = db.execute(
                        "UPDATE trials SET status='failed', evidence=?, finished_at=? "
                        "WHERE id=? AND status='running'",
                        (encode(updated_evidence), now, row["id"]),
                    ).rowcount
                else:
                    changed = db.execute(
                        "UPDATE trials SET status='failed', evidence=? "
                        "WHERE id=? AND status='running'",
                        (encode(updated_evidence), row["id"]),
                    ).rowcount
                if changed == 1:
                    reclaimed.append(row["id"])
        return reclaimed

    def scopes(self):
        with closing(self._connect()) as db:
            rows = db.execute("SELECT * FROM scopes ORDER BY id").fetchall()
            return [{"id": row["id"], "protocol": json.loads(row["protocol"])} for row in rows]

    def records(self, scope):
        with closing(self._connect()) as db:
            rows = db.execute("SELECT * FROM trials WHERE scope=? ORDER BY seed, ratio", (scope,))
            return [dict(row, evidence=json.loads(row["evidence"]) if row["evidence"] else {})
                    for row in rows]


def blocked_seeds(records, baseline, seeds):
    trials = {(r["seed"], r["ratio"]): r for r in records}
    blocked = []
    for seed in seeds:
        control = trials.get((seed, baseline))
        if control and control["status"] != "evaluated":
            blocked.append({
                "seed": seed,
                "baseline_status": control["status"],
                "trial_id": control["id"],
            })
    return blocked


def comparisons(records, baseline, ratios, seeds, min_gain, max_regression, require_positive_ci=False):
    trials = {(r["seed"], r["ratio"]): r for r in records}
    result = []
    for ratio in ratios:
        if ratio == baseline:
            continue
        pairs = []
        for seed in seeds:
            control, candidate = trials.get((seed, baseline)), trials.get((seed, ratio))
            if not control or not candidate:
                continue
            pair = {"seed": seed, "control": control["id"], "candidate": candidate["id"]}
            if control["status"] != "evaluated" or candidate["status"] != "evaluated":
                pair["excluded"] = "arm_not_evaluated"
            else:
                a, b = control["evidence"], candidate["evidence"]
                if (a["cost"] != b["cost"] or a["initial"] != b["initial"]
                        or a["data_sha256"] != b["data_sha256"]
                        or a["rollout_sha256"] != b["rollout_sha256"]
                        or a["initial_model_sha256"] != b["initial_model_sha256"]
                        or a["family_gains"].keys() != b["family_gains"].keys()):
                    pair["excluded"] = "unmatched_controls"
                elif a["actual_replay"] == b["actual_replay"]:
                    pair["excluded"] = "same_actual_replay"
                else:
                    pair["delta"] = b["metrics"]["pass@1"] - a["metrics"]["pass@1"]
                    pair["family_deltas"] = {
                        name: b["family_gains"][name] - value for name, value in a["family_gains"].items()
                    }
                    has_dev_scores = (
                        isinstance(a.get("dev_scores"), list)
                        and isinstance(b.get("dev_scores"), list)
                        and len(a["dev_scores"]) == len(b["dev_scores"])
                        and bool(a["dev_scores"])
                    )
                    if has_dev_scores:
                        try:
                            promo = paired_promotion(
                                a["dev_scores"], b["dev_scores"], min_gain, max_regression, seed + 10_000,
                            )
                        except ValueError:
                            promo = None
                        if promo is not None:
                            pair["paired_ci95"] = promo["paired_ci95"]
                            pair["positive_ci"] = promo["checks"]["positive_ci"]
                            pair["stable_questions_regressed"] = promo["stable_questions_regressed"]
                            pair["lost_solvable_questions"] = promo["lost_solvable_questions"]
                            pair["newly_solvable_questions"] = promo["newly_solvable_questions"]
                    clears = (
                        pair["delta"] >= min_gain
                        and min(pair["family_deltas"].values()) >= -max_regression
                    )
                    if require_positive_ci:
                        clears = clears and bool(pair.get("positive_ci", False))
                    pair["clears_gate"] = clears
                    prediction = b.get("plan", {}).get("hypothesis", {}).get("predicted_gate")
                    if prediction is not None:
                        pair["predicted_gate"] = prediction
                        pair["prediction_matched"] = prediction == pair["clears_gate"]
            pairs.append(pair)
        matched = [p for p in pairs if "delta" in p]
        if len(matched) >= 2 and all(p["clears_gate"] for p in matched):
            finding = "replicated_dev_signal"
        elif matched and all(p["clears_gate"] for p in matched):
            finding = "needs_replication"
        elif matched and any(p["clears_gate"] for p in matched):
            finding = "mixed_evidence"
        elif matched:
            finding = "did_not_clear_gate"
        else:
            finding = "no_matched_evidence"
        result.append({
            "ratio": ratio, "finding": finding, "pairs": pairs,
            "mean_delta": fmean(p["delta"] for p in matched) if matched else None,
        })
    return result


def scope_thresholds(protocol, min_gain=None, max_regression=None):
    config = protocol.get("config") or {}
    resolved_min_gain = (
        min_gain if min_gain is not None else config.get("min_gain", DEFAULT_MIN_GAIN)
    )
    resolved_max_regression = (
        max_regression
        if max_regression is not None
        else config.get("max_regression", DEFAULT_MAX_REGRESSION)
    )
    return resolved_min_gain, resolved_max_regression


def scope_findings(protocol, records, min_gain=None, max_regression=None, require_positive_ci=False):
    """Summarize all arms under explicit thresholds or protocol defaults."""
    resolved_min_gain, resolved_max_regression = scope_thresholds(
        protocol, min_gain=min_gain, max_regression=max_regression,
    )
    return comparisons(
        records,
        protocol["baseline"],
        sorted({r["ratio"] for r in records}),
        sorted({r["seed"] for r in records}),
        resolved_min_gain,
        resolved_max_regression,
        require_positive_ci=require_positive_ci,
    )


# Prefer replication-backed leads. Screen unknown arms before retrying a negative result.
SOURCE_RANK = {"replicated_dev_signal": 0, "needs_replication": 1, "did_not_clear_gate": 3}
SOURCE_WEIGHT = {
    "replicated_dev_signal": 3.0,
    "needs_replication": 1.5,
    "mixed_evidence": 0.0,
    "no_matched_evidence": 0.0,
    "did_not_clear_gate": -1.5,
}


def next_trial(records, baseline, ratios, seeds, findings, recalled=None, retry_failed=False):
    """Screen each arm, then prioritize replication of promising arms."""
    trials = {(r["seed"], r["ratio"]): r for r in records}
    missing = []
    for finding in findings:
        ratio = finding["ratio"]
        checked = sum(
            (seed, ratio) in trials and not (retry_failed and trials[(seed, ratio)]["status"] == "failed")
            for seed in seeds
        )
        priority = 0 if checked == 0 else 1 if finding["finding"] == "needs_replication" else 2
        source = (recalled or {}).get(ratio)
        if source and checked == 0:
            if "all_sources" in source:
                recall_score = float(source["recall_score"])
                source_rank = 0 if recall_score > 0 else (2 if recall_score == 0 else 3)
                source_score = -recall_score
            else:
                source_rank = SOURCE_RANK.get(source["finding"], 2)
                source_score = -float(SOURCE_WEIGHT.get(source["finding"], 0.0))
        else:
            source_rank = 2
            source_score = 0.0
        for index, seed in enumerate(seeds):
            existing = trials.get((seed, ratio))
            if existing is not None and not (retry_failed and existing["status"] == "failed"):
                continue
            control = trials.get((seed, baseline))
            if control is not None and control["status"] != "evaluated":
                if not (retry_failed and control["status"] == "failed"):
                    continue
                need_control = True
            else:
                need_control = control is None
            missing.append((
                priority, source_rank, source_score, checked, index, ratio, seed, need_control, finding,
            ))
    if not missing:
        return None
    _, _, _, _, _, ratio, seed, need_control, evidence = min(missing, key=lambda row: row[:6])
    source = (recalled or {}).get(ratio)
    local_signal = evidence["finding"]
    basis = local_signal if local_signal != "no_matched_evidence" else (source or {}).get("finding")
    predicted_gate = None
    if basis in ("needs_replication", "replicated_dev_signal", "did_not_clear_gate"):
        predicted_gate = basis != "did_not_clear_gate"
    return {
        "ratio": baseline if need_control else ratio, "seed": seed,
        "hypothesis": {
            "question": "Does changing replay_fraction improve dev pass@1 within the family regression limit?",
            "candidate_ratio": ratio, "baseline_ratio": baseline, "predicted_gate": predicted_gate,
            "basis": basis or "untested", "source_evidence": source,
        },
        "reason": "matched_control_first" if need_control else (
            "replicate_dev_signal" if evidence["finding"] == "needs_replication" else "screen_untried_pair"
        ),
        "supporting_trial_ids": [
            pair[key] for pair in evidence["pairs"] for key in ("control", "candidate")
        ] + ([] if need_control else [trials[(seed, baseline)]["id"]]),
    }
