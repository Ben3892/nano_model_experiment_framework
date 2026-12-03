"""Plan or run a bounded, matched replay-ratio study and remember the evidence."""

import argparse
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import sqlite3
import subprocess
import sys
import uuid

from .memory import Memory, comparisons, fingerprint, next_trial, scope_findings

SPLITS = ("rollout", "replay", "monitor", "dev", "blind")


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--demo", action="store_true")
    source.add_argument("--data-dir", type=Path)
    source.add_argument("--list-scopes", action="store_true", help="list saved experiment protocols")
    source.add_argument("--inspect-scope", help="show a saved protocol and its raw experiment records")
    parser.add_argument("--recall-scope", help="use a previous scope to prioritize fresh target trials")
    parser.add_argument("--init-from", type=Path)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--baseline", type=float, default=0.2)
    parser.add_argument("--ratios", type=float, nargs="+", default=[0.1, 0.35, 0.5])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--eval-samples", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--max-trials", type=int, default=0, help="zero plans without writing or training")
    parser.add_argument("--train-token-cap-per-trial", type=int, default=20_000)
    parser.add_argument("--generation-token-cap-per-trial", type=int, default=8_000)
    parser.add_argument("--timeout-per-trial", type=int, default=180)
    parser.add_argument("--min-gain", type=float, default=0.02)
    parser.add_argument("--max-regression", type=float, default=0.02)
    args = parser.parse_args(argv)
    if args.list_scopes or args.inspect_scope:
        if args.init_from or args.max_trials or args.recall_scope:
            parser.error("memory inspection does not take trial or recall options")
        return args
    if not args.demo and not args.data_dir:
        parser.error("provide --demo or --data-dir, or inspect existing memory")
    if bool(args.data_dir) != bool(args.init_from):
        parser.error("--data-dir and --init-from must be provided together")
    if not all(0.1 <= x <= 0.5 for x in [args.baseline, *args.ratios]):
        parser.error("replay ratios must be between 0.1 and 0.5")
    args.ratios = sorted(set(args.ratios) - {args.baseline})
    args.seeds = list(dict.fromkeys(args.seeds))
    if not args.ratios or min(args.seeds) < 1 or max(args.seeds) >= 2**32 - 10002:
        parser.error("provide at least one non-baseline ratio and valid positive seeds")
    if args.max_trials < 0 or any(getattr(args, key) < 1 for key in (
        "steps", "seq_len", "samples", "eval_samples", "max_new_tokens",
        "train_token_cap_per_trial", "generation_token_cap_per_trial", "timeout_per_trial",
    )):
        parser.error("budgets and dimensions must be positive; max-trials may be zero")
    if not 0 <= args.min_gain <= 1 or not 0 <= args.max_regression <= 1:
        parser.error("comparison thresholds must be in [0, 1]")
    return args


def protocol_for(args):
    src = Path(__file__).resolve().parents[1]
    return {
        "schema": 1,
        "study": "rsi_torch_replay_fraction_one_round_dev_only",
        "source_sha256": fingerprint({
            str(p.relative_to(src)): sha256(p) for p in src.rglob("*.py")
        }),
        "runtime": {"python": sys.version.split()[0], "torch": version("torch")},
        "demo": args.demo,
        "data": {split: sha256(args.data_dir / f"{split}.jsonl") for split in SPLITS}
        if args.data_dir else None,
        "init": sha256(args.init_from) if args.init_from else None,
        "baseline": args.baseline,
        "config": {
            key: getattr(args, key) for key in (
                "steps", "seq_len", "samples", "eval_samples", "max_new_tokens",
                "train_token_cap_per_trial", "generation_token_cap_per_trial", "timeout_per_trial",
                "min_gain", "max_regression",
            )
        },
    }


def run_trial(args, protocol, plan, directory):
    command = [
        sys.executable, "-m", "src.rsi.run_round", "--backend", "torch", "--planner", "fixed",
        "--output", str(directory / "rsi"), "--rounds", "1", "--skip-blind",
        "--seed", str(plan["seed"]), "--replay-fraction", str(plan["ratio"]),
        "--steps", str(args.steps), "--seq-len", str(args.seq_len), "--samples", str(args.samples),
        "--eval-samples", str(args.eval_samples), "--max-new-tokens", str(args.max_new_tokens),
        "--max-train-tokens", str(args.train_token_cap_per_trial),
        "--max-generated-tokens", str(args.generation_token_cap_per_trial),
    ]
    if args.demo:
        command += ["--demo"]
    else:
        command += ["--data-dir", str(args.data_dir.resolve()), "--init-from", str(args.init_from.resolve())]
    write_json(directory / "plan.json", {"protocol": protocol, "plan": plan, "argv": command})
    with (directory / "runner.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                timeout=args.timeout_per_trial, check=False)
    if result.returncode:
        raise RuntimeError(f"RSI exited with code {result.returncode}; see runner.log")
    root = directory / "rsi"
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "run.json").read_text(encoding="utf-8"))
    initial = json.loads((root / "initial_checkpoint.json").read_text(encoding="utf-8"))
    if not args.demo and (manifest["question_split_sha256"] != protocol["data"]
                          or initial["sha256"] != protocol["init"]):
        raise ValueError("inputs changed since the experiment was planned")
    proof = {
        "cost": [summary["train_token_slots"], summary["generation_token_slots"]],
        "stop_reason": summary["stop_reason"],
        "initial": summary["initial_dev"],
        "initial_model_sha256": initial["sha256"],
        "data_sha256": manifest["question_split_sha256"],
        "summary_sha256": sha256(root / "summary.json"),
    }
    if not summary["rounds"]:
        return "infeasible", proof
    decision = summary["rounds"][0]
    round_dir = root / "round_001"
    proof.update(actual_replay=decision["data"]["actual_replay_fraction"],
                 decision_sha256=sha256(round_dir / "decision.json"),
                 rollout_sha256=sha256(round_dir / "rollouts.jsonl"))
    if decision["status"] != "evaluated":
        return "infeasible", proof
    proof.update(metrics=decision["candidate"], family_gains=decision["family_gains"],
                 dev_sha256=sha256(round_dir / "dev.jsonl"), promoted=decision["promoted"],
                 supervised_tokens=decision["supervised_tokens"])
    if not all(math.isfinite(n) for n in [*proof["metrics"].values(), *proof["family_gains"].values()]):
        raise ValueError("nonfinite evaluation metrics")
    return "evaluated", proof


def recall(memory, source_id, target):
    if not source_id:
        return {}
    scopes = memory.scopes() if memory.path.is_file() else []
    source = next((s["protocol"] for s in scopes if s["id"] == source_id), None)
    if source is None:
        raise ValueError("unknown recall scope; see --list-scopes")
    if source_id == fingerprint(target):
        raise ValueError("source equals target; omit --recall-scope to resume")
    if any(source.get(k) != target[k] for k in ("schema", "study", "baseline")):
        raise ValueError("recall requires the same study, protocol schema and baseline ratio")
    # Keep the reference to the original protocol so its inputs and thresholds remain inspectable.
    changed = [k for k in target if k != "config" and source.get(k) != target[k]]
    changed.extend("config." + k for k, v in target["config"].items() if source["config"].get(k) != v)
    return {f["ratio"]: {"scope": source_id, "changed_fields": changed, **f}
            for f in scope_findings(source, memory.records(source_id))}


def run(args):
    root = args.workspace.resolve()
    memory = Memory(root / "memory.sqlite3")
    if args.list_scopes or args.inspect_scope:
        scopes = memory.scopes() if memory.path.is_file() else []
        if args.list_scopes:
            return {"scopes": scopes, "this_invocation": []}
        for scope in scopes:
            if scope["id"] == args.inspect_scope:
                records = memory.records(scope["id"])
                return {**scope, "trials": records, "findings": scope_findings(scope["protocol"], records),
                        "this_invocation": []}
        raise ValueError("unknown experiment scope")
    protocol = protocol_for(args)
    recalled = recall(memory, args.recall_scope, protocol)
    if args.max_trials:
        root.mkdir(parents=True, exist_ok=True)
        memory.initialize()

    def state():
        records = memory.records(fingerprint(protocol)) if memory.path.is_file() else []
        findings = comparisons(records, args.baseline, args.ratios, args.seeds,
                               args.min_gain, args.max_regression)
        return records, findings, next_trial(records, args.baseline, args.ratios, args.seeds, findings, recalled)

    completed = []
    while len(completed) < args.max_trials:
        _, _, plan = state()
        if plan is None:
            break
        directory = root / "trials" / uuid.uuid4().hex
        trial = memory.claim(protocol, plan["seed"], plan["ratio"], directory, plan=plan)
        if trial is None:  # Another worker claimed this key; reload its state.
            continue
        try:
            directory.mkdir(parents=True)
            status, evidence = run_trial(args, protocol, plan, directory)
        except (OSError, ValueError, RuntimeError, KeyError, subprocess.TimeoutExpired) as error:
            status, evidence = "failed", {"error": str(error)}
        except KeyboardInterrupt:
            memory.finish(trial, "failed", {"error": "interrupted"})
            raise
        memory.finish(trial, status, evidence)
        completed.append({"id": trial, "status": status, "artifact": str(directory)})
    records, findings, plan = state()
    return {
        "scope": fingerprint(protocol),
        "protocol": protocol,
        "recall_scope": args.recall_scope,
        "this_invocation": completed,
        "next_trial": plan,
        "findings": findings,
        "trials": records,
    }


def main(argv=None):
    args = parse_args(argv)
    try:
        report = run(args)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        print(f"Research error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return int(any(trial["status"] == "failed" for trial in report["this_invocation"]))


if __name__ == "__main__":
    raise SystemExit(main())
