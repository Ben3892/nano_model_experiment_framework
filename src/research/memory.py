"""Transactional experiment memory and matched-seed recommendations."""

from contextlib import closing
import hashlib
import json
import sqlite3
from statistics import fmean


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def fingerprint(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


class Memory:
    def __init__(self, path):
        self.path = path

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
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
                    evidence TEXT, UNIQUE(scope, seed, ratio)
                );
            """)

    def claim(self, protocol, seed, ratio, artifact):
        scope = fingerprint(protocol)
        trial_id = fingerprint([scope, seed, ratio])
        with closing(self._connect()) as db, db:
            db.execute("INSERT OR IGNORE INTO scopes VALUES (?, ?)", (scope, encode(protocol)))
            inserted = db.execute(
                "INSERT OR IGNORE INTO trials VALUES (?, ?, ?, ?, 'running', ?, NULL)",
                (trial_id, scope, seed, ratio, str(artifact)),
            ).rowcount
        return trial_id if inserted else None

    def finish(self, trial_id, status, evidence):
        if status not in ("evaluated", "infeasible", "failed"):
            raise ValueError("invalid terminal trial status")
        with closing(self._connect()) as db, db:
            updated = db.execute(
                "UPDATE trials SET status=?, evidence=? WHERE id=? AND status='running'",
                (status, encode(evidence), trial_id),
            ).rowcount
            if updated != 1:
                raise ValueError("trial was not running")

    def scopes(self):
        with closing(self._connect()) as db:
            rows = db.execute("SELECT * FROM scopes ORDER BY id").fetchall()
            return [{"id": row["id"], "protocol": json.loads(row["protocol"])} for row in rows]

    def records(self, scope):
        with closing(self._connect()) as db:
            rows = db.execute("SELECT * FROM trials WHERE scope=? ORDER BY seed, ratio", (scope,))
            return [dict(row, evidence=json.loads(row["evidence"])) for row in rows]


def comparisons(records, baseline, ratios, seeds, min_gain, max_regression):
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
                    pair["clears_gate"] = (
                        pair["delta"] >= min_gain and pair["delta"] > 0
                        and min(pair["family_deltas"].values()) >= -max_regression
                    )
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


def next_trial(records, baseline, ratios, seeds, findings):
    """Screen each arm, then prioritize replication of promising arms."""
    trials = {(r["seed"], r["ratio"]): r for r in records}
    missing = []
    for finding in findings:
        ratio = finding["ratio"]
        checked = sum((seed, ratio) in trials for seed in seeds)
        priority = 0 if checked == 0 else 1 if finding["finding"] == "needs_replication" else 2
        for index, seed in enumerate(seeds):
            if (seed, ratio) in trials:
                continue
            control = trials.get((seed, baseline))
            if control and control["status"] != "evaluated":
                continue
            missing.append((priority, checked, index, ratio, seed, control is None, finding))
    if not missing:
        return None
    _, _, _, ratio, seed, need_control, evidence = min(missing, key=lambda row: row[:4])
    return {
        "ratio": baseline if need_control else ratio, "seed": seed,
        "reason": "matched_control_first" if need_control else (
            "replicate_dev_signal" if evidence["finding"] == "needs_replication" else "screen_untried_pair"
        ),
        "supporting_trial_ids": [
            pair[key] for pair in evidence["pairs"] for key in ("control", "candidate")
        ] + ([] if need_control else [trials[(seed, baseline)]["id"]]),
    }
