"""Signature helpers for kernel-test build planning."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from builders.build_plan import BuildPlan


def compute_plan_signature(plan: BuildPlan) -> dict:
    tracked_files = _collect_tracked_files(plan)
    file_entries = []
    digest = hashlib.sha256()
    for path in tracked_files:
        rel = path.as_posix()
        digest.update(rel.encode("utf-8"))
        if path.exists() and path.is_file():
            content = path.read_bytes()
            file_digest = hashlib.sha256(content).hexdigest()
            digest.update(file_digest.encode("utf-8"))
            file_entries.append(
                {
                    "path": rel,
                    "exists": True,
                    "sha256": file_digest,
                    "size": len(content),
                }
            )
        else:
            digest.update(b"MISSING")
            file_entries.append({"path": rel, "exists": False})
    return {
        "schema_version": "1.0",
        "platform": plan.platform,
        "backend": plan.backend,
        "runtime_device": plan.runtime_device,
        "selected_cases": list(plan.selected_cases),
        "targets": [target.id for target in plan.targets],
        "files": file_entries,
        "digest": digest.hexdigest(),
    }


def save_signature(path: Path, signature: dict) -> None:
    path.write_text(json.dumps(signature, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _collect_tracked_files(plan: BuildPlan) -> list[Path]:
    tracked: dict[str, Path] = {}
    for target in plan.targets:
        for item in target.inputs:
            path = Path(item)
            tracked[path.as_posix()] = path
        if target.script:
            path = Path(target.script)
            tracked[path.as_posix()] = path
    return [tracked[key] for key in sorted(tracked)]

