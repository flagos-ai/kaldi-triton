#!/usr/bin/env python3
"""Stable CLI entrypoint for migrated Kaldi ASR validation."""

from __future__ import annotations

import sys
from pathlib import Path


SCRIPT_ROOT = Path(__file__).resolve().parent / "asr-test-framework"
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from core.runner import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
