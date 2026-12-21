#!/usr/bin/env python3
"""Stable CLI entrypoint for the migrated official Kaldi integration-test suite."""

from __future__ import annotations

import sys
from pathlib import Path


SCRIPT_ROOT = Path(__file__).resolve().parent / "integration-test-framework"
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from core.bootstrap import bootstrap_platform  # noqa: E402
from core.runner import main  # noqa: E402


def _extract_platform(argv: list[str]) -> str | None:
    for index, token in enumerate(argv):
        if token == "--platform" and index + 1 < len(argv):
            return argv[index + 1]
        if token.startswith("--platform="):
            return token.split("=", 1)[1]
    return None


if __name__ == "__main__":
    platform_name = _extract_platform(sys.argv[1:])
    if platform_name is not None:
        bootstrap_platform(platform_name, sys.argv)
    raise SystemExit(main())
