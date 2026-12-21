"""Whitelist loader helpers for official Kaldi unit tests."""

from __future__ import annotations

import ast
import json
from pathlib import Path


def load_whitelist(path: Path, platform: str | None = None) -> dict:
    if not path.exists():
        return {"path": str(path), "version": 1, "skip_cases": [], "known_failures": []}
    payload = _parse_text(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        payload = {}

    if platform is not None:
        platforms = payload.get("platforms", {})
        scoped = platforms.get(platform, {}) if isinstance(platforms, dict) else {}
        merged = {
            "version": payload.get("version", 1),
            "skip_cases": list(payload.get("skip_cases", []) or []),
            "known_failures": list(payload.get("known_failures", []) or []),
        }
        if isinstance(scoped, dict):
            merged["skip_cases"].extend(scoped.get("skip_cases", []) or [])
            merged["known_failures"].extend(scoped.get("known_failures", []) or [])
        payload = merged

    payload.setdefault("version", 1)
    payload.setdefault("skip_cases", [])
    payload.setdefault("known_failures", [])
    payload["path"] = str(path)
    return payload


def _parse_text(text: str):
    text = text.strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    try:
        import yaml  # type: ignore

        return yaml.safe_load(text)
    except Exception:
        pass
    return ast.literal_eval(text)
