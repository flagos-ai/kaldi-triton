"""Artifact helpers for unified test runners."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class ArtifactBundle:
    root: Path
    report_path: Path
    summary_path: Path


def sanitize_name(value: str) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._-")
    return text or "unnamed"


def prepare_artifact_bundle(
    *,
    kind: str,
    platform_name: str,
    manifest_name: str,
    out_dir: Path | None,
    run_id: str | None,
    report_name: str | None,
    summary_name: str | None,
) -> ArtifactBundle:
    output_root = (out_dir or Path("src/triton/tests/output")).resolve()
    run_label = sanitize_name(run_id or datetime.now().strftime("%Y%m%d_%H%M%S"))
    root = output_root / platform_name / kind / run_label
    root.mkdir(parents=True, exist_ok=True)

    report_path = root / (report_name or f"{kind}-report.md")
    summary_path = root / (summary_name or f"{kind}-summary.json")
    return ArtifactBundle(root=root, report_path=report_path, summary_path=summary_path)
