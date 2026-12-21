#!/usr/bin/env python3
"""Cambricon dispatch-test module for cudamatrix/mat_copy_ext."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch_mlu  # noqa: F401


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
DEFAULT_PYTHON = Path("python")


def _env() -> dict[str, str]:
    env = os.environ.copy()
    neuware_home = env.get("NEUWARE_HOME", "/usr/local/neuware")
    env["NEUWARE_HOME"] = neuware_home
    env["PYTHONNOUSERSITE"] = "1"
    env["LD_LIBRARY_PATH"] = f"{neuware_home}/lib64:" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{neuware_home}/bin:" + env.get("PATH", "")
    return env


def _kernel_result_summary(summary_path: Path) -> dict[str, object]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    run = summary.get("run", {})
    cases = summary.get("cases", [])
    direct_cases = []
    for case in cases:
        if case.get("status") == "passed":
            direct_cases.append(
                {
                    "name": case.get("case_id", "mat_copy_ext"),
                    "passed": True,
                    "note": "shared CUDA baseline replay on MLU runtime",
                }
            )
    return {
        "status": "passed" if run.get("overall_status") in {"passed", "passed_with_known_failures"} else "failed",
        "passed": len(direct_cases),
        "failed": 0 if direct_cases else 1,
        "cases": direct_cases,
        "source_summary": str(summary_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--python-executable", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args(argv)

    command = [
        str(args.python_executable),
        str(TRITON_ROOT / "tests" / "kernel-test" / "run-kernel-test.py"),
        "--platform",
        "cambricon",
        "--manifest",
        str(TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-case" / "kernel-test.yaml"),
        "--module",
        "mat_copy_ext",
        "--out-dir",
        str(args.out_dir),
        "--python-executable",
        str(args.python_executable),
    ]
    if args.force_rebuild:
        command.append("--force-rebuild")

    completed = subprocess.run(command, cwd=REPO_ROOT, env=_env(), text=True, capture_output=True, check=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "stdout.log").write_text(completed.stdout, encoding="utf-8")
    (args.out_dir / "stderr.log").write_text(completed.stderr, encoding="utf-8")
    print(completed.stdout, end="")
    print(completed.stderr, end="", file=sys.stderr)

    summary_path = args.out_dir / "kernel-summary.json"
    if not summary_path.exists():
        matches = sorted(args.out_dir.rglob("kernel-summary.json"))
        if matches:
            summary_path = matches[-1]

    direct_summary = (
        _kernel_result_summary(summary_path)
        if completed.returncode == 0 and summary_path.exists()
        else {
            "status": "skipped",
            "passed": 0,
            "failed": 1,
            "cases": [],
            "reason": "kernel-test failed or summary missing",
        }
    )
    (args.out_dir / "direct-mlu-summary.json").write_text(
        json.dumps(direct_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    status = "failed"
    passed = 0
    failed = 1
    reason = f"kernel-test exited {completed.returncode}"
    if completed.returncode == 0 and summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        run = summary.get("run", {})
        totals = run.get("totals", {})
        status = run.get("overall_status", "unknown")
        passed = int(totals.get("passed_count", 0) or totals.get("case_passed", 0) or (1 if status == "passed" else 0))
        failed = int(totals.get("failed_count", 0) or totals.get("case_failed", 0) or 0)
        reason = "kernel-test summary available"
    if status in {"passed", "passed_with_known_failures"} and direct_summary["status"] != "passed":
        status = "failed"
        reason = "direct MLU mat_copy_ext summary failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "cambricon",
        "module": "mat_copy_ext",
        "status": status,
        "reason": reason,
        "returncode": completed.returncode,
        "passed": passed,
        "failed": failed,
        "summary": str(summary_path) if summary_path.exists() else "",
        "direct_mlu_summary": str(args.out_dir / "direct-mlu-summary.json"),
        "direct_mlu": direct_summary,
        "command": " ".join(command),
        "stdout": str(args.out_dir / "stdout.log"),
        "stderr": str(args.out_dir / "stderr.log"),
    }
    (args.out_dir / "dispatch-module-summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0 if status in {"passed", "passed_with_known_failures"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
