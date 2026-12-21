"""Global runtime context backed by artifacts.json."""

from __future__ import annotations

import os


_ARTIFACT_MANIFEST: dict | None = None


def initialize_runtime_context(payload: dict | None) -> None:
    global _ARTIFACT_MANIFEST
    _ARTIFACT_MANIFEST = payload or None


def current_artifact_manifest() -> dict:
    return _ARTIFACT_MANIFEST or {}


def apply_runtime_env() -> None:
    """Apply platform env vars from the current artifact manifest to os.environ.

    Existing env vars are never overwritten, so caller-controlled values
    (e.g. T_HEAD_CUDA_PATH overrides) take precedence.
    """
    manifest = current_artifact_manifest()
    env_section = manifest.get("env", {})
    if not isinstance(env_section, dict):
        return
    for key, value in env_section.items():
        if key in os.environ:
            continue
        if isinstance(value, list):
            os.environ[key] = ":".join(str(v) for v in value)
        else:
            os.environ[key] = str(value)

