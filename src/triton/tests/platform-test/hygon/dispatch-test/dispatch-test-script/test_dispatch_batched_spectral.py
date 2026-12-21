#!/usr/bin/env python3
"""Hygon dispatch-test module for cudafeat/batched_spectral."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
KERNEL_TEST_SCRIPT = TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-script"
if str(KERNEL_TEST_SCRIPT) not in sys.path:
    sys.path.insert(0, str(KERNEL_TEST_SCRIPT))

from baseline_compare.batched_spectral import _build_operator_kwargs  # noqa: E402
from core.platform_env_record import apply_platform_env, load_platform_env  # noqa: E402
from operators.batched_spectral import DEFAULT_CASE_SPECS, make_case_tensors, run_operator  # noqa: E402


_HYGON_ENV = load_platform_env("hygon", "runtime")
DEFAULT_PYTHON = Path(
    os.environ.get("KERNEL_TEST_HYGON_PYTHON")
    or dict(_HYGON_ENV.get("python", {})).get("interpreter")
    or "/opt/python/3.10.16/bin/python"
)


def _prepend_env_path(env: dict[str, str], key: str, paths: list[Path]) -> None:
    existing = [item for item in env.get(key, "").split(":") if item]
    parts: list[str] = []
    seen: set[str] = set()
    for path in [str(item) for item in paths] + existing:
        if path in seen:
            continue
        seen.add(path)
        parts.append(path)
    if parts:
        env[key] = ":".join(parts)


def _env() -> dict[str, str]:
    env = os.environ.copy()
    payload = apply_platform_env(env, "hygon", "runtime")
    _prepend_env_path(env, "PATH", [Path(item) for item in payload.get("path_entries", [])])
    _prepend_env_path(env, "LD_LIBRARY_PATH", [Path(item) for item in payload.get("library_paths", [])])
    env["PYTHONPATH"] = str(KERNEL_TEST_SCRIPT) + ":" + str(TRITON_ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def _run_direct_hygon_cases() -> dict[str, object]:
    if not torch.cuda.is_available():
        return {
            "status": "skipped",
            "passed": 0,
            "failed": 1,
            "cases": [],
            "failures": ["Hygon DTK torch.cuda device not available"],
        }

    results: list[dict[str, object]] = []
    for spec in DEFAULT_CASE_SPECS:
        ref_kwargs = _build_operator_kwargs(spec, make_case_tensors(spec))
        got_kwargs = _build_operator_kwargs(spec, make_case_tensors(spec))
        expected = run_operator("triton", **ref_kwargs).detach().cpu().float()
        got = run_operator("cuda", **got_kwargs).detach().cpu().float()
        diff = (expected - got).abs()
        passed = torch.allclose(got, expected, atol=float(spec.atol), rtol=float(spec.rtol))
        results.append(
            {
                "id": spec.case_id,
                "kind": spec.kind,
                "passed": bool(passed),
                "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
                "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
                "atol": float(spec.atol),
                "rtol": float(spec.rtol),
            }
        )

    failed = [item for item in results if not item["passed"]]
    return {
        "status": "passed" if not failed else "failed",
        "passed": len(results) - len(failed),
        "failed": len(failed),
        "cases": results,
        "failures": [str(item["id"]) for item in failed],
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
        "hygon",
        "--manifest",
        str(TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-case" / "kernel-test.yaml"),
        "--module",
        "batched_spectral",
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

    direct_summary = _run_direct_hygon_cases() if completed.returncode == 0 else {
        "status": "skipped",
        "passed": 0,
        "failed": 1,
        "cases": [],
        "failures": [f"kernel-test exited {completed.returncode}"],
    }
    direct_path = args.out_dir / "direct-hygon-summary.json"
    direct_path.write_text(json.dumps(direct_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    kernel_summaries = sorted(args.out_dir.rglob("kernel-summary.json"))
    summary_path = kernel_summaries[-1] if kernel_summaries else (args.out_dir / "kernel-summary.json")
    status = "failed"
    passed = 0
    failed = 1
    reason = f"kernel-test exited {completed.returncode}"
    if completed.returncode == 0 and summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        run = summary.get("run", {})
        totals = run.get("totals", {})
        status = run.get("overall_status", "unknown")
        passed = int(totals.get("passed", 0) or totals.get("case_passed", 0) or (1 if status == "passed" else 0))
        failed = int(totals.get("failed", 0) or totals.get("case_failed", 0) or 0)
        reason = "kernel-test summary available"
    if status in {"passed", "passed_with_known_failures"} and direct_summary["status"] != "passed":
        status = "failed"
        reason = "direct Hygon batched_spectral cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "batched_spectral",
        "status": status,
        "reason": reason,
        "returncode": completed.returncode,
        "passed": passed,
        "failed": failed,
        "summary": str(summary_path) if summary_path.exists() else "",
        "direct_hygon_summary": str(direct_path),
        "direct_hygon": direct_summary,
        "command": " ".join(command),
        "stdout": str(args.out_dir / "stdout.log"),
        "stderr": str(args.out_dir / "stderr.log"),
    }
    (args.out_dir / "dispatch-module-summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0 if completed.returncode == 0 and status in {"passed", "passed_with_known_failures"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
