"""Manifest datatypes and loader."""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ManifestCase:
    case_id: str
    name: str
    entry: str | None
    enabled: bool
    timeout_seconds: int | None
    metadata: dict


@dataclass(frozen=True)
class TestManifest:
    schema_version: str
    kind: str
    name: str
    description: str
    platforms: tuple[str, ...]
    tags: tuple[str, ...]
    metadata: dict
    cases: tuple[ManifestCase, ...]
    source_path: Path


def load_manifest(path: Path) -> TestManifest:
    source_path = path.resolve()
    payload = _parse_text(source_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Manifest must be a mapping: {source_path}")

    cases_payload = payload.get("cases", [])
    cases: list[ManifestCase] = []
    for item in cases_payload:
        if not isinstance(item, dict):
            continue
        case_id = str(item.get("id", item.get("case_id", ""))).strip()
        if not case_id:
            continue
        cases.append(
            ManifestCase(
                case_id=case_id,
                name=str(item.get("name", case_id)),
                entry=(str(item.get("entry")) if item.get("entry") is not None else None),
                enabled=bool(item.get("enabled", True)),
                timeout_seconds=(
                    int(item["timeout_seconds"])
                    if item.get("timeout_seconds") is not None
                    else None
                ),
                metadata=dict(item.get("metadata", {}) or {}),
            )
        )

    return TestManifest(
        schema_version=str(payload.get("schema_version", "1.0")),
        kind=str(payload.get("kind", "")),
        name=str(payload.get("name", source_path.stem)),
        description=str(payload.get("description", "")),
        platforms=tuple(str(x) for x in payload.get("platforms", []) or []),
        tags=tuple(str(x) for x in payload.get("tags", []) or []),
        metadata=dict(payload.get("metadata", {}) or {}),
        cases=tuple(cases),
        source_path=source_path,
    )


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

