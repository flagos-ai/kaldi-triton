#!/usr/bin/env python3
"""
Module-level ICV runner for NPU batched_nnet3.

This is a convenience wrapper around the shared ICV engine so the batched
nnet3 contract can be validated and archived without running the full
agent-isolation pipeline.
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from file_resolver import resolve_module  # noqa: E402
from icv_engine import run_icv  # noqa: E402
from icv_renderer import render_icv_report  # noqa: E402

MODULE_ID = "batched_nnet3"
PROJECT = "kaldi"


def main() -> int:
    print(f"[icv] Running static ICV for module: {MODULE_ID}")
    resolved = resolve_module(MODULE_ID)
    for warning in resolved.get("warnings", []):
        print(f"[icv] WARNING: {warning}")

    icv_result = run_icv(resolved)
    report = render_icv_report(icv_result, project=PROJECT)

    archive_dir = Path(__file__).parent / "icv-archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive_name = f"{date.today().isoformat()}-{PROJECT}-{MODULE_ID}-npu-icv"

    md_path = archive_dir / f"{archive_name}.md"
    json_path = archive_dir / f"{archive_name}.json"
    md_path.write_text(report, encoding="utf-8")
    json_path.write_text(json.dumps(icv_result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(report)
    print(f"[icv] archived: {md_path}")
    print(f"[icv] archived: {json_path}")
    return 0 if icv_result["overall_verdict"] != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
