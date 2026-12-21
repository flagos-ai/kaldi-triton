"""Subprocess helpers for ASR test runners."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Mapping, Sequence


def run_command(
    command: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    stdout_path: Path,
    stderr_path: Path,
    timeout: int | None,
) -> dict:
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with stdout_path.open("w", encoding="utf-8") as stdout_file, stderr_path.open("w", encoding="utf-8") as stderr_file:
        proc = subprocess.run(
            list(command),
            cwd=str(cwd),
            env=dict(env),
            stdout=stdout_file,
            stderr=stderr_file,
            timeout=timeout,
            check=False,
        )
    duration = time.monotonic() - started
    return {
        "command": " ".join(command),
        "returncode": proc.returncode,
        "duration": duration,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
    }
