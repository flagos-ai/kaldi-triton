"""Artifact manifest helpers for kernel-test build stage."""

from __future__ import annotations

import json
from pathlib import Path


def save_artifact_manifest(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def load_artifact_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))

