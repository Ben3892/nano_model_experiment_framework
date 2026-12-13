"""Shared lightweight utilities delegating canonical implementations to `src.contracts`."""

from __future__ import annotations

from pathlib import Path
import subprocess

from .contracts import (
    _terminate_process_group,
    file_sha256,
    run_managed_process as _contracts_run_managed_process,
    strip_ansi,
)

_REAL_POPEN = subprocess.Popen


def run_managed_process(
    argv,
    *,
    env=None,
    cwd=None,
    log_path: Path | None = None,
    timeout: float | None = None,
    on_line=None,
    grace_seconds: float = 10.0,
    popen_factory=None,
) -> int:
    """Run a managed subprocess and return its exit code.

    Delegates directly to `src.contracts.run_managed_process` for real subprocess
    execution, with a thin compatibility shim when tests patch `subprocess.Popen`
    or inject a custom mock `popen_factory`.
    """
    factory = subprocess.Popen if popen_factory is None else popen_factory
    if factory is _REAL_POPEN and subprocess.Popen is _REAL_POPEN:
        result = _contracts_run_managed_process(
            argv,
            env=env,
            cwd=cwd,
            log_path=log_path,
            timeout=timeout,
            on_line=on_line,
            grace_seconds=grace_seconds,
        )
        return result.returncode

    log_file = Path(log_path).open("w", encoding="utf-8") if log_path is not None else None
    try:
        with factory(
            argv,
            env=env,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        ) as process:
            pid = getattr(process, "pid", None)
            pgid = pid if isinstance(pid, int) and pid > 0 else None
            try:
                if process.stdout is not None:
                    for line in process.stdout:
                        if log_file is not None:
                            log_file.write(line)
                            log_file.flush()
                        if on_line is not None:
                            on_line(line)
            except BaseException:
                if pgid is not None:
                    _terminate_process_group(process, pgid, grace_seconds=grace_seconds)
                else:
                    try:
                        process.terminate()
                    except OSError:
                        pass
                raise
            return process.wait()
    finally:
        if log_file is not None:
            log_file.close()


__all__ = ["file_sha256", "strip_ansi", "run_managed_process"]
