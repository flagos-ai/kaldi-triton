#!/usr/bin/env python3
"""Stable CLI entrypoint for the migrated official Kaldi unit-test suite."""

from __future__ import annotations

import os
import sys
from pathlib import Path


SCRIPT_ROOT = Path(__file__).resolve().parent / "unit-test-framework"
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from core.bootstrap import bootstrap_platform  # noqa: E402


def _extract_platform(argv: list[str]) -> str | None:
    for index, token in enumerate(argv):
        if token == "--platform" and index + 1 < len(argv):
            return argv[index + 1]
        if token.startswith("--platform="):
            return token.split("=", 1)[1]
    return None


def _extract_python_executable(argv: list[str]) -> Path | None:
    for index, token in enumerate(argv):
        if token == "--python-executable" and index + 1 < len(argv):
            return Path(argv[index + 1])
        if token.startswith("--python-executable="):
            return Path(token.split("=", 1)[1])
    return None


def _bootstrap_python(argv: list[str]) -> None:
    preferred_python = _extract_python_executable(argv)
    if preferred_python is None:
        return

    preferred_python = preferred_python.expanduser().absolute()
    venv_root = _venv_root_for_python(preferred_python)
    if venv_root is not None:
        os.environ["VIRTUAL_ENV"] = str(venv_root)
    current_python = Path(sys.executable).absolute()
    if preferred_python == current_python:
        return
    if not preferred_python.exists():
        raise FileNotFoundError(f"Python executable not found: {preferred_python}")

    os.execv(str(preferred_python), [str(preferred_python), sys.argv[0], *argv])


def _venv_root_for_python(python_executable: Path) -> Path | None:
    if python_executable.parent.name != "bin":
        return None
    candidate = python_executable.parent.parent
    if (candidate / "pyvenv.cfg").exists():
        return candidate
    return None


if __name__ == "__main__":
    cli_argv = sys.argv[1:]
    _bootstrap_python(cli_argv)
    platform_name = _extract_platform(cli_argv)
    if platform_name is not None:
        bootstrap_platform(platform_name, sys.argv)
    from core.runner import main  # noqa: E402
    raise SystemExit(main())
