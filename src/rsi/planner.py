"""Optional DeepSeek Harness planner for bounded RSI hyperparameter tuning."""

import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from ..train import write_json

MIN_REPLAY, MAX_REPLAY = 0.1, 0.5
PARAM_BOUNDS = {
    "replay_fraction": (MIN_REPLAY, MAX_REPLAY),
    "lr": (1e-5, 1e-1),
    "temperature": (0.1, 2.0),
}
FENCED_JSON = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)


def _decode_stream(data):
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return str(data)


def _extract_json_object(stdout):
    text = stdout.strip()
    if not text:
        raise ValueError("empty planner stdout")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        blocks = FENCED_JSON.findall(text)
        if len(blocks) != 1:
            raise ValueError("expected plain JSON or a single ```json``` block")
        try:
            value = json.loads(blocks[0].strip())
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON inside fenced block: {error}") from error
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _validate_param_value(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite")
    low, high = PARAM_BOUNDS[name]
    if not low <= numeric <= high:
        raise ValueError(f"{name}={numeric} outside allowed range [{low}, {high}]")
    return numeric


def dsh_plan_params(executable, timeout, report, directory, current_params, allowed_params=None):
    """Run DSH planner over a bounded whitelist of numeric hyperparameters."""
    allowed = tuple(allowed_params) if allowed_params is not None else tuple(current_params.keys())
    unknown_allowed = [name for name in allowed if name not in PARAM_BOUNDS]
    if unknown_allowed:
        raise ValueError(f"unsupported planner parameter(s): {unknown_allowed}")
    bounds_desc = ", ".join(f"{k} in [{PARAM_BOUNDS[k][0]}, {PARAM_BOUNDS[k][1]}]" for k in allowed)
    task = (
        "You are tuning a supervised self-training experiment. Review the aggregate report below. "
        f"Return exactly one JSON object containing only keys from {{{', '.join(allowed)}}} "
        f"with numeric values ({bounds_desc}). "
        "Keep the current values if the report does not justify changing them. "
        "Do not use tools.\n" + json.dumps(report)
    )
    (directory / "planner_prompt.txt").write_text(task, encoding="utf-8")
    fallback = {k: current_params[k] for k in allowed if k in current_params}
    proposal = {"status": "fallback", "params": dict(fallback), **fallback}
    try:
        command = [executable, "--profile", "headless"]
        env = {**os.environ, "DSH_PERMISSION_MODE": "read-only"}
        with TemporaryDirectory(prefix="nano-rsi-dsh-") as workspace:
            try:
                result = subprocess.run(
                    command, input=task, text=True, encoding="utf-8", errors="replace",
                    capture_output=True, cwd=workspace, env=env, timeout=timeout, check=False,
                )
            except subprocess.TimeoutExpired as error:
                (directory / "dsh.stdout").write_text(_decode_stream(error.stdout), encoding="utf-8")
                (directory / "dsh.stderr").write_text(_decode_stream(error.stderr), encoding="utf-8")
                raise
        (directory / "dsh.stdout").write_text(_decode_stream(result.stdout), encoding="utf-8")
        (directory / "dsh.stderr").write_text(_decode_stream(result.stderr), encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"dsh exited with code {result.returncode}")
        value = _extract_json_object(result.stdout)
        if not value:
            raise ValueError("planner returned empty JSON object")
        extra_keys = set(value) - set(allowed)
        if extra_keys:
            raise ValueError(f"unexpected planner key(s): {sorted(extra_keys)}")
        updated = dict(fallback)
        for key, raw_val in value.items():
            updated[key] = _validate_param_value(key, raw_val)
        proposal = {"status": "accepted", "params": dict(updated), **updated}
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        proposal["reason"] = str(error)
    write_json(directory / "proposal.json", proposal)
    return dict(proposal["params"])


def dsh_plan(executable, timeout, report, directory, current):
    """Backward-compatible single-parameter planner returning replay_fraction."""
    params = dsh_plan_params(
        executable,
        timeout,
        report,
        directory,
        {"replay_fraction": current},
        allowed_params=("replay_fraction",),
    )
    return params["replay_fraction"]


def resolve_dsh(executable):
    path = shutil.which(executable)
    if path is None:
        raise ValueError(f"DSH executable not found: {executable}")
    return str(Path(path).resolve())
