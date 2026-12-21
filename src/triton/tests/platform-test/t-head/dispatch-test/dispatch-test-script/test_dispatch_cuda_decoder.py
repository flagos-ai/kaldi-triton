#!/usr/bin/env python3
"""T-HEAD dispatch-test module for cudadecoder/cuda_decoder."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
DEFAULT_PYTHON = Path(sys.executable)
NVIDIA_DIRECT_SCRIPT = (
    TRITON_ROOT
    / "tests"
    / "platform-test"
    / "nvidia"
    / "dispatch-test"
    / "dispatch-test-script"
    / "test_dispatch_cuda_decoder.py"
)


def _env() -> dict[str, str]:
    env = os.environ.copy()
    thead_cuda = env.get("T_HEAD_CUDA_PATH", "/usr/local/PPU_SDK/CUDA_SDK")
    env["CUDA_HOME"] = thead_cuda
    env["CUDA_PATH"] = thead_cuda
    if "PPU_SDK" not in env:
        env["PPU_SDK"] = str(Path(thead_cuda).parent)
    ld_path = f"{thead_cuda}/lib64:{thead_cuda}/lib"
    env["LD_LIBRARY_PATH"] = ld_path + ":" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{thead_cuda}/bin:" + env.get("PATH", "")
    return env


def _parse_direct_counts(stdout: str, returncode: int) -> tuple[int, int, str]:
    match = re.search(r"Results:\s+(\d+)/(\d+)\s+passed,\s+(\d+)/(\d+)\s+failed", stdout)
    if match:
        return int(match.group(1)), int(match.group(3)), "direct AOT summary available"
    match = re.search(r"Results:\s+(\d+)\s+passed,\s+(\d+)\s+failed", stdout)
    if match:
        return int(match.group(1)), int(match.group(2)), "direct AOT summary available"
    if returncode == 0:
        return 1, 0, "direct AOT script exited successfully"
    return 0, 1, f"direct AOT script exited {returncode}"


def _kernel_summary(out_dir: Path, completed: subprocess.CompletedProcess[str]) -> tuple[str, int, int, str, Path]:
    summaries = sorted(out_dir.rglob("kernel-summary.json"))
    summary_path = summaries[-1] if summaries else out_dir / "kernel-summary.json"
    status = "failed"
    passed = 0
    failed = 1
    reason = f"kernel-test exited {completed.returncode}"
    if completed.returncode == 0 and summaries:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        run = summary.get("run", {})
        totals = run.get("totals", {})
        status = run.get("overall_status", "unknown")
        passed = int(totals.get("passed", 0) or totals.get("case_passed", 0) or (1 if status == "passed" else 0))
        failed = int(totals.get("failed", 0) or totals.get("case_failed", 0) or 0)
        reason = "kernel-test summary available"
    return status, passed, failed, reason, summary_path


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
        "t-head",
        "--manifest",
        str(TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-case" / "kernel-test.yaml"),
        "--module",
        "cuda_decoder",
        "--out-dir",
        str(args.out_dir),
        "--python-executable",
        str(args.python_executable),
    ]
    if args.force_rebuild:
        command.append("--force-rebuild")

    env = _env()
    completed = subprocess.run(command, cwd=REPO_ROOT, env=env, text=True, capture_output=True, check=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "stdout.log").write_text(completed.stdout, encoding="utf-8")
    (args.out_dir / "stderr.log").write_text(completed.stderr, encoding="utf-8")
    print(completed.stdout, end="")
    print(completed.stderr, end="", file=sys.stderr)

    direct_completed = subprocess.run(
        [str(args.python_executable), str(NVIDIA_DIRECT_SCRIPT)],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    direct_stdout = args.out_dir / "direct-aot-stdout.log"
    direct_stderr = args.out_dir / "direct-aot-stderr.log"
    direct_stdout.write_text(direct_completed.stdout, encoding="utf-8")
    direct_stderr.write_text(direct_completed.stderr, encoding="utf-8")
    print(direct_completed.stdout, end="")
    print(direct_completed.stderr, end="", file=sys.stderr)

    direct_passed, direct_failed, direct_reason = _parse_direct_counts(
        direct_completed.stdout,
        direct_completed.returncode,
    )
    direct_summary = {
        "status": "passed" if direct_completed.returncode == 0 and direct_failed == 0 else "failed",
        "passed": direct_passed,
        "failed": direct_failed,
        "reason": direct_reason,
        "returncode": direct_completed.returncode,
        "stdout": str(direct_stdout),
        "stderr": str(direct_stderr),
    }
    direct_path = args.out_dir / "direct-thead-summary.json"
    direct_path.write_text(json.dumps(direct_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    status, passed, failed, reason, summary_path = _kernel_summary(args.out_dir, completed)
    if status in {"passed", "passed_with_known_failures"} and direct_summary["status"] != "passed":
        status = "failed"
        reason = "direct T-HEAD cuda_decoder AOT cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "t-head",
        "module": "cuda_decoder",
        "status": status,
        "reason": reason,
        "returncode": completed.returncode,
        "passed": passed,
        "failed": failed,
        "summary": str(summary_path) if summary_path.exists() else "",
        "direct_thead_summary": str(direct_path),
        "direct_thead": direct_summary,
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
