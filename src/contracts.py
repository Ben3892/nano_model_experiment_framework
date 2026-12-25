"""Unified metadata contracts and managed subprocess runner across training tracks.

This module defines versioned schemas (`CheckpointRef`, `RunSummary`) shared by
Torch, Pai-Megatron-Patch, RSI/AutoResearch, Megatron-Bridge/verl, and OPD
pipelines, together with Python 3.10+ compatible helpers (`file_sha256`,
`strip_ansi`, and process-group-safe `run_managed_process`).
"""

from __future__ import annotations

import codecs
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import time
from typing import Any, Callable, Mapping, Optional, Sequence, TextIO

SCHEMA_VERSION = 1

VALID_RUN_STATUSES = frozenset(
    {
        "completed",
        "failed",
        "prepared",
        "running",
        "infeasible",
        "evaluated",
    }
)

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_ANSI_ESCAPE_RE = re.compile(
    r"\x1b(?:"
    r"\[[0-?]*[ -/]*[@-~]"  # CSI sequences
    r"|\][^\x07\x1b]*(?:\x07|\x1b\\)"  # OSC sequences
    r"|[@-Z\\-_]"  # 2-byte Fe sequences
    r")"
)

_CHECKPOINT_REF_KEYS = frozenset(
    {"backend", "format", "path", "step", "sha256", "manifest", "metadata"}
)
_RUN_SUMMARY_REQUIRED_KEYS = frozenset(
    {
        "schema_version",
        "backend",
        "stage",
        "status",
        "steps",
        "metrics",
        "tokens",
        "checkpoint",
        "elapsed_seconds",
    }
)
_RUN_SUMMARY_ALL_KEYS = _RUN_SUMMARY_REQUIRED_KEYS | {"extra"}


def file_sha256(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Compute a streaming SHA-256 hex digest (Python 3.10+ compatible)."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def manifest_sha256(manifest: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest for a JSON-safe manifest mapping."""
    validated = _validate_json_value(manifest, "manifest")
    encoded = json.dumps(
        validated, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def strip_ansi(text: str) -> str:
    """Remove ANSI terminal escape sequences from text."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    return _ANSI_ESCAPE_RE.sub("", text)


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string, got {value!r}")
    return value


def _require_non_negative_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer, got {value!r}")
    return value


def _require_finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return number


def _validate_json_value(value: Any, field_name: str) -> Any:
    """Recursively verify a value is JSON-safe with finite floats only."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{field_name} contains non-finite float: {value!r}")
        return value
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise ValueError(f"{field_name} keys must be non-empty strings, got {key!r}")
            result[key] = _validate_json_value(item, f"{field_name}.{key}")
        return result
    if isinstance(value, (list, tuple)):
        return [
            _validate_json_value(item, f"{field_name}[{idx}]")
            for idx, item in enumerate(value)
        ]
    raise ValueError(
        f"{field_name} contains unsupported type {type(value).__name__}: {value!r}"
    )


def _validate_optional_mapping(
    value: Any, field_name: str
) -> Optional[dict[str, Any]]:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping or None, got {type(value).__name__}")
    return _validate_json_value(value, field_name)


@dataclass
class CheckpointRef:
    """Canonical reference to a model checkpoint produced by any backend."""

    backend: str
    format: str
    path: str
    step: int
    sha256: Optional[str] = None
    manifest: Optional[dict[str, Any]] = None
    metadata: Optional[dict[str, Any]] = None

    def __post_init__(self) -> None:
        self.backend = _require_non_empty_str(self.backend, "backend")
        self.format = _require_non_empty_str(self.format, "format")
        if isinstance(self.path, Path):
            self.path = str(self.path)
        self.path = _require_non_empty_str(self.path, "path")
        self.step = _require_non_negative_int(self.step, "step")
        if self.sha256 is not None:
            if not isinstance(self.sha256, str) or not _SHA256_RE.fullmatch(self.sha256):
                raise ValueError(
                    f"sha256 must be a 64-character hex string or None, got {self.sha256!r}"
                )
            self.sha256 = self.sha256.lower()
        self.manifest = _validate_optional_mapping(self.manifest, "manifest")
        self.metadata = _validate_optional_mapping(self.metadata, "metadata")

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "format": self.format,
            "path": self.path,
            "step": self.step,
            "sha256": self.sha256,
            "manifest": self.manifest,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CheckpointRef:
        return validate_checkpoint_ref(data)


def validate_checkpoint_ref(data: Any) -> CheckpointRef:
    """Validate a `CheckpointRef` instance or mapping and return a `CheckpointRef`."""
    if isinstance(data, CheckpointRef):
        return CheckpointRef(
            backend=data.backend,
            format=data.format,
            path=data.path,
            step=data.step,
            sha256=data.sha256,
            manifest=data.manifest,
            metadata=data.metadata,
        )
    if not isinstance(data, Mapping):
        raise ValueError(f"checkpoint ref must be a mapping, got {type(data).__name__}")

    required = ("backend", "format", "path", "step")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"checkpoint ref missing required keys: {missing}")

    unknown = sorted(set(data.keys()) - _CHECKPOINT_REF_KEYS)
    if unknown:
        raise ValueError(f"checkpoint ref has unexpected keys: {unknown}")

    return CheckpointRef(
        backend=data["backend"],
        format=data["format"],
        path=data["path"],
        step=data["step"],
        sha256=data.get("sha256"),
        manifest=data.get("manifest"),
        metadata=data.get("metadata"),
    )


def _validate_metrics(metrics: Any) -> dict[str, Optional[float]]:
    if not isinstance(metrics, Mapping):
        raise ValueError(f"metrics must be a mapping, got {type(metrics).__name__}")
    validated: dict[str, Optional[float]] = {}
    for key, value in metrics.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"metrics keys must be non-empty strings, got {key!r}")
        if value is None:
            validated[key] = None
        else:
            validated[key] = _require_finite_number(value, f"metrics.{key}")
    return validated


def _validate_tokens(tokens: Any) -> dict[str, Optional[int]]:
    if not isinstance(tokens, Mapping):
        raise ValueError(f"tokens must be a mapping, got {type(tokens).__name__}")
    validated: dict[str, Optional[int]] = {}
    for key, value in tokens.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"tokens keys must be non-empty strings, got {key!r}")
        if value is None:
            validated[key] = None
        else:
            validated[key] = _require_non_negative_int(value, f"tokens.{key}")
    return validated


@dataclass
class RunSummary:
    """Canonical versioned summary emitted by training and evaluation tracks."""

    schema_version: int
    backend: str
    stage: str
    status: str
    steps: int
    metrics: dict[str, Optional[float]]
    tokens: dict[str, Optional[int]]
    checkpoint: Optional[CheckpointRef]
    elapsed_seconds: float
    extra: Optional[dict[str, Any]] = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != SCHEMA_VERSION
        ):
            raise ValueError(
                f"schema_version must be {SCHEMA_VERSION}, got {self.schema_version!r}"
            )
        self.backend = _require_non_empty_str(self.backend, "backend")
        self.stage = _require_non_empty_str(self.stage, "stage")
        if not isinstance(self.status, str) or self.status not in VALID_RUN_STATUSES:
            raise ValueError(
                f"status must be one of {sorted(VALID_RUN_STATUSES)}, got {self.status!r}"
            )
        self.steps = _require_non_negative_int(self.steps, "steps")
        self.metrics = _validate_metrics(self.metrics)
        self.tokens = _validate_tokens(self.tokens)
        if self.checkpoint is not None:
            self.checkpoint = validate_checkpoint_ref(self.checkpoint)
        self.elapsed_seconds = _require_finite_number(
            self.elapsed_seconds, "elapsed_seconds"
        )
        if self.elapsed_seconds < 0.0:
            raise ValueError(
                f"elapsed_seconds must be non-negative, got {self.elapsed_seconds!r}"
            )
        self.extra = _validate_optional_mapping(self.extra, "extra")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "backend": self.backend,
            "stage": self.stage,
            "status": self.status,
            "steps": self.steps,
            "metrics": dict(self.metrics),
            "tokens": dict(self.tokens),
            "checkpoint": self.checkpoint.to_dict() if self.checkpoint is not None else None,
            "elapsed_seconds": self.elapsed_seconds,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunSummary:
        return validate_run_summary(data)


def validate_run_summary(
    data: Any, *, allow_extra_keys: bool = True
) -> RunSummary:
    """Validate a `RunSummary` instance or mapping and return a `RunSummary`.

    When `allow_extra_keys=True`, additive track-specific top-level fields (for
    example OPD contract sections or legacy summary fields) are recursively
    checked for finite JSON-safe values while keeping strict validation on all
    canonical fields.
    """
    if isinstance(data, RunSummary):
        return RunSummary(
            schema_version=data.schema_version,
            backend=data.backend,
            stage=data.stage,
            status=data.status,
            steps=data.steps,
            metrics=data.metrics,
            tokens=data.tokens,
            checkpoint=data.checkpoint,
            elapsed_seconds=data.elapsed_seconds,
            extra=data.extra,
        )
    if not isinstance(data, Mapping):
        raise ValueError(f"run summary must be a mapping, got {type(data).__name__}")

    missing = sorted(_RUN_SUMMARY_REQUIRED_KEYS - set(data.keys()))
    if missing:
        raise ValueError(f"run summary missing required keys: {missing}")

    unknown = sorted(set(data.keys()) - _RUN_SUMMARY_ALL_KEYS)
    if unknown and not allow_extra_keys:
        raise ValueError(f"run summary has unexpected keys: {unknown}")

    extra = _validate_optional_mapping(data.get("extra"), "extra")
    if unknown:
        additive = {
            key: _validate_json_value(data[key], key) for key in unknown
        }
        extra = {**(extra or {}), **additive} if extra is not None else additive

    return RunSummary(
        schema_version=data["schema_version"],
        backend=data["backend"],
        stage=data["stage"],
        status=data["status"],
        steps=data["steps"],
        metrics=data["metrics"],
        tokens=data["tokens"],
        checkpoint=data["checkpoint"],
        elapsed_seconds=data["elapsed_seconds"],
        extra=extra,
    )


@dataclass
class ManagedProcessResult:
    """Outcome metadata returned by `run_managed_process`."""

    returncode: int
    elapsed_seconds: float
    log_path: Optional[str] = None
    lines_read: int = 0


def _process_group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # EPERM means the process group still exists (cannot signal it, but it is alive).
        return True


def _terminate_process_group(
    process: subprocess.Popen[bytes], pgid: int, grace_seconds: float
) -> None:
    """Send SIGTERM then SIGKILL to an entire process group and reap the child."""
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    except PermissionError:
        try:
            process.terminate()
        except ProcessLookupError:
            pass

    deadline = time.monotonic() + grace_seconds
    while True:
        child_done = process.poll() is not None
        group_alive = _process_group_alive(pgid)
        if child_done and not group_alive:
            return
        if time.monotonic() >= deadline:
            break
        time.sleep(0.02)

    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        try:
            process.kill()
        except ProcessLookupError:
            pass

    # Reap direct child and wait briefly for OS teardown of SIGKILLed descendants.
    try:
        process.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass

    reap_deadline = time.monotonic() + 2.0
    while _process_group_alive(pgid) and time.monotonic() < reap_deadline:
        process.poll()
        time.sleep(0.01)


def run_managed_process(
    argv: Sequence[str | os.PathLike[str]],
    *,
    env: Optional[Mapping[str, str]] = None,
    cwd: Optional[Path | str] = None,
    log_path: Optional[Path | str] = None,
    timeout: Optional[float] = None,
    on_line: Optional[Callable[[str], None]] = None,
    grace_seconds: float = 5.0,
    echo_stream: Optional[TextIO] = None,
    check: bool = False,
) -> ManagedProcessResult:
    """Run a subprocess in its own session with line streaming and safe teardown.

    Stdout and stderr are merged and streamed line-by-line in UTF-8 (replacing
    invalid byte sequences) to `log_path`, `echo_stream`, and `on_line`.
    On timeout, `on_line` exception, or `KeyboardInterrupt`/`BaseException`, the
    entire process group receives SIGTERM, waits up to `grace_seconds`, and then
    receives SIGKILL so no orphan grandchildren remain.
    """
    if not argv:
        raise ValueError("argv must be a non-empty sequence")
    argv_list = [os.fspath(item) for item in argv]

    if timeout is not None:
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise ValueError(f"timeout must be a positive finite number, got {timeout!r}")
        timeout = float(timeout)
        if not math.isfinite(timeout) or timeout <= 0.0:
            raise ValueError(f"timeout must be a positive finite number, got {timeout!r}")

    if isinstance(grace_seconds, bool) or not isinstance(grace_seconds, (int, float)):
        raise ValueError(f"grace_seconds must be a non-negative finite number, got {grace_seconds!r}")
    grace_seconds = float(grace_seconds)
    if not math.isfinite(grace_seconds) or grace_seconds < 0.0:
        raise ValueError(f"grace_seconds must be a non-negative finite number, got {grace_seconds!r}")

    resolved_log_path: Optional[Path] = Path(log_path) if log_path is not None else None
    if resolved_log_path is not None:
        resolved_log_path.parent.mkdir(parents=True, exist_ok=True)

    log_handle: Optional[TextIO] = None
    selector: Optional[selectors.BaseSelector] = None
    start_time = time.monotonic()
    deadline = start_time + timeout if timeout is not None else None
    lines_read = 0

    def _emit_line(line: str) -> None:
        nonlocal lines_read
        lines_read += 1
        if log_handle is not None:
            log_handle.write(line)
            log_handle.flush()
        if echo_stream is not None:
            echo_stream.write(line)
            if hasattr(echo_stream, "flush"):
                echo_stream.flush()
        if on_line is not None:
            on_line(line)

    def _check_deadline() -> Optional[float]:
        if deadline is None:
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise subprocess.TimeoutExpired(argv_list, timeout)  # type: ignore[arg-type]
        return remaining

    process = subprocess.Popen(
        argv_list,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=dict(env) if env is not None else None,
        cwd=os.fspath(cwd) if cwd is not None else None,
        start_new_session=True,
    )
    pgid = process.pid

    try:
        if resolved_log_path is not None:
            log_handle = resolved_log_path.open("w", encoding="utf-8")

        assert process.stdout is not None
        stdout_fd = process.stdout.fileno()
        os.set_blocking(stdout_fd, False)

        selector = selectors.DefaultSelector()
        selector.register(stdout_fd, selectors.EVENT_READ)
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        buffer = ""

        eof = False
        while not eof:
            remaining = _check_deadline()
            select_timeout = min(remaining, 0.2) if remaining is not None else 0.2
            events = selector.select(timeout=select_timeout)
            if not events:
                _check_deadline()
                continue

            while True:
                try:
                    chunk = os.read(stdout_fd, 8192)
                except BlockingIOError:
                    break

                if not chunk:
                    eof = True
                    break

                buffer += decoder.decode(chunk, final=False)
                while "\n" in buffer:
                    _check_deadline()
                    line, buffer = buffer.split("\n", 1)
                    _emit_line(line + "\n")

        buffer += decoder.decode(b"", final=True)
        if buffer:
            _check_deadline()
            _emit_line(buffer)

        remaining = _check_deadline()
        returncode = process.wait(timeout=remaining)
    except BaseException:
        _terminate_process_group(process, pgid, grace_seconds=grace_seconds)
        raise
    finally:
        if selector is not None:
            try:
                selector.close()
            except Exception:
                pass
        if process.stdout is not None:
            try:
                process.stdout.close()
            except Exception:
                pass
        if log_handle is not None:
            log_handle.close()

    elapsed = time.monotonic() - start_time
    if check and returncode != 0:
        raise subprocess.CalledProcessError(returncode, argv_list)
    return ManagedProcessResult(
        returncode=returncode,
        elapsed_seconds=elapsed,
        log_path=str(resolved_log_path) if resolved_log_path is not None else None,
        lines_read=lines_read,
    )


def validate_track_summary(data: Mapping[str, Any]) -> RunSummary:
    """Validate a real summary.json emitted by any repository track against `RunSummary`.

    Bridges backward-compatible legacy string `checkpoint` fields by preferring
    structured `checkpoint_ref` when present.
    """
    if not isinstance(data, Mapping):
        raise ValueError(f"track summary must be a mapping, got {type(data).__name__}")
    normalized = dict(data)
    if "checkpoint_ref" in normalized and not isinstance(normalized.get("checkpoint"), Mapping):
        if "checkpoint" in normalized:
            normalized["checkpoint_path"] = normalized.pop("checkpoint")
        normalized["checkpoint"] = normalized.pop("checkpoint_ref")
    return validate_run_summary(normalized, allow_extra_keys=True)


__all__ = [
    "SCHEMA_VERSION",
    "VALID_RUN_STATUSES",
    "file_sha256",
    "manifest_sha256",
    "strip_ansi",
    "CheckpointRef",
    "validate_checkpoint_ref",
    "RunSummary",
    "validate_run_summary",
    "validate_track_summary",
    "ManagedProcessResult",
    "run_managed_process",
]
