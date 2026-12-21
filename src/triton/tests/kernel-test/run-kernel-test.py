#!/usr/bin/env python3
"""Stable CLI entrypoint for the migrated kernel-test suite."""

from __future__ import annotations

import os
import sys
from pathlib import Path


SCRIPT_ROOT = Path(__file__).resolve().parent / "kernel-test-script"
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from core.platform_bootstrap import bootstrap_platform  # noqa: E402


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
    platform_name = _extract_platform(argv)
    if preferred_python is None:
        env_key = None
        if platform_name in {"nvidia", "cuda"}:
            env_key = "KERNEL_TEST_NVIDIA_PYTHON"
        elif platform_name in {"cambricon", "mlu", "cambricon_mlu"}:
            env_key = "KERNEL_TEST_CAMBRICON_PYTHON"
        elif platform_name in {"t-head", "thead"}:
            env_key = "KERNEL_TEST_THEAD_PYTHON"
        elif platform_name in {"hygon", "dcu"}:
            env_key = "KERNEL_TEST_HYGON_PYTHON"
        elif platform_name in {"mtt", "musa-s5000"}:
            env_key = "KERNEL_TEST_MTT_PYTHON"
        if env_key:
            configured = os.environ.get(env_key)
            if not configured and platform_name in {"mtt", "musa-s5000"}:
                configured = os.environ.get("KERNEL_TEST_MUSA_S5000_PYTHON")
            if configured:
                preferred_python = Path(configured)
    if preferred_python is None:
        return

    preferred_python = preferred_python.expanduser().absolute()
    current_python = Path(sys.executable).absolute()
    if preferred_python == current_python:
        return
    if not preferred_python.exists():
        raise FileNotFoundError(f"Python executable not found: {preferred_python}")

    if platform_name in {"cambricon", "mlu", "cambricon_mlu"}:
        bootstrap_platform("cambricon", [sys.argv[0], *argv])
    os.execv(str(preferred_python), [str(preferred_python), sys.argv[0], *argv])


if __name__ == "__main__":
    cli_argv = sys.argv[1:]
    _bootstrap_python(cli_argv)
    platform_name = _extract_platform(cli_argv)
    if platform_name is not None:
        bootstrap_platform(platform_name, sys.argv)
    from runners.kernel_runner import main  # noqa: E402
    raise SystemExit(main())
