#!/usr/bin/env python3
"""T-HEAD dispatch-test module for cudamatrix/softmax_norm."""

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
DEFAULT_PYTHON = Path(sys.executable)
ATOL = 5e-4
RTOL = 1e-3

sys.path.insert(0, str(TRITON_ROOT))
from kernels.cudamatrix.softmax_norm import (  # noqa: E402
    diff_log_softmax_triton,
    diff_softmax_triton,
    log_softmax_triton,
    normalize_per_row_triton,
    softmax_triton,
)


def _env() -> dict[str, str]:
    env = os.environ.copy()
    thead_cuda = env.get("T_HEAD_CUDA_PATH", "/usr/local/PPU_SDK/CUDA_SDK")
    env["CUDA_PATH"] = thead_cuda
    if "PPU_SDK" not in env:
        env["PPU_SDK"] = str(Path(thead_cuda).parent)
    ld_path = f"{thead_cuda}/lib64:{thead_cuda}/lib"
    env["LD_LIBRARY_PATH"] = ld_path + ":" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{thead_cuda}/bin:" + env.get("PATH", "")
    return env


def _check(name: str, ref: torch.Tensor, got: torch.Tensor, *, atol: float = ATOL, rtol: float = RTOL) -> dict[str, object]:
    ref_cpu = ref.detach().cpu().float()
    got_cpu = got.detach().cpu().float()
    diff = (ref_cpu - got_cpu).abs()
    passed = bool(torch.allclose(ref_cpu, got_cpu, atol=atol, rtol=rtol))
    return {
        "name": name,
        "passed": passed,
        "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
    }


def _make_matrix(rows: int, cols: int, stride: int | None = None, *, scale: float = 1.0) -> torch.Tensor:
    stride = stride or cols
    storage = torch.randn(rows * stride, device="cuda", dtype=torch.float32) * scale
    return torch.as_strided(storage, (rows, cols), (stride, 1))


def _case_softmax(rows: int, cols: int, stride: int | None = None) -> dict[str, object]:
    x = _make_matrix(rows, cols, stride, scale=3.0)
    out = torch.empty_strided((rows, cols), (stride or cols, 1), device="cuda", dtype=torch.float32)
    softmax_triton(x, out=out)
    torch.cuda.synchronize()
    return _check(f"softmax_{rows}x{cols}", torch.softmax(x, dim=1), out)


def _case_log_softmax(rows: int, cols: int, stride: int | None = None) -> dict[str, object]:
    x = _make_matrix(rows, cols, stride, scale=3.0)
    out = torch.empty_strided((rows, cols), (stride or cols, 1), device="cuda", dtype=torch.float32)
    log_softmax_triton(x, out=out)
    torch.cuda.synchronize()
    return _check(f"log_softmax_{rows}x{cols}", torch.log_softmax(x, dim=1), out)


def _case_diff_softmax(rows: int, cols: int) -> dict[str, object]:
    value = torch.softmax(torch.randn(rows, cols, device="cuda", dtype=torch.float32) * 3.0, dim=1)
    diff = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
    ref = value * (diff - (value * diff).sum(dim=1, keepdim=True))
    got = diff_softmax_triton(value, diff)
    torch.cuda.synchronize()
    return _check(f"diff_softmax_{rows}x{cols}", ref, got)


def _case_diff_log_softmax(rows: int, cols: int) -> dict[str, object]:
    out_value = torch.log_softmax(torch.randn(rows, cols, device="cuda", dtype=torch.float32) * 3.0, dim=1)
    out_deriv = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
    ref = out_deriv - torch.exp(out_value) * out_deriv.sum(dim=1, keepdim=True)
    got = diff_log_softmax_triton(out_value, out_deriv)
    torch.cuda.synchronize()
    return _check(f"diff_log_softmax_{rows}x{cols}", ref, got)


def _normalize_ref(x: torch.Tensor, target_rms: float, add_log_stddev: bool) -> torch.Tensor:
    rms = (x.pow(2).mean(dim=1, keepdim=True)).sqrt()
    scale = target_rms / rms.clamp(min=1e-6)
    body = x * scale
    if not add_log_stddev:
        return body
    return torch.cat([body, torch.log(rms.clamp(min=1e-6))], dim=1)


def _case_normalize(rows: int, cols: int, target_rms: float, add_log_stddev: bool, *, relu_like: bool = False) -> dict[str, object]:
    x = torch.randn(rows, cols, device="cuda", dtype=torch.float32) * 5.0
    if relu_like:
        x = x.clamp(min=0.0)
    got = normalize_per_row_triton(x, target_rms=target_rms, add_log_stddev=add_log_stddev)
    torch.cuda.synchronize()
    return _check(
        f"normalize_{rows}x{cols}_rms{target_rms}_log{int(add_log_stddev)}",
        _normalize_ref(x, target_rms, add_log_stddev),
        got,
    )


def _run_direct_thead_cases() -> dict[str, object]:
    cases = [
        _case_softmax(4, 8),
        _case_softmax(33, 100, stride=128),
        _case_log_softmax(64, 128),
        _case_log_softmax(33, 100, stride=128),
        _case_diff_softmax(4, 8),
        _case_diff_softmax(64, 128),
        _case_diff_softmax(1, 64),
        _case_diff_log_softmax(4, 8),
        _case_diff_log_softmax(64, 128),
        _case_diff_log_softmax(1, 64),
        _case_normalize(64, 128, 1.0, False),
        _case_normalize(20, 30, 0.3456, True),
        _case_normalize(128, 1024, 0.3456, False, relu_like=True),
        _case_normalize(64, 64, 2.0, False),
    ]
    failed = [item for item in cases if not item["passed"]]
    return {
        "status": "passed" if not failed else "failed",
        "passed": len(cases) - len(failed),
        "failed": len(failed),
        "cases": cases,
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
        "t-head",
        "--manifest",
        str(TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-case" / "kernel-test.yaml"),
        "--module",
        "softmax_norm",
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

    direct_summary = _run_direct_thead_cases() if torch.cuda.is_available() else {
        "status": "skipped",
        "passed": 0,
        "failed": 1,
        "cases": [],
        "reason": "T-HEAD CUDA device not available",
    }
    (args.out_dir / "direct-thead-summary.json").write_text(
        json.dumps(direct_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    kernel_summaries = sorted(args.out_dir.rglob("kernel-summary.json"))
    summary_path = kernel_summaries[-1] if kernel_summaries else (args.out_dir / "kernel-summary.json")
    status = "failed"
    passed = 0
    failed = 1
    reason = f"kernel-test exited {completed.returncode}"
    if completed.returncode == 0 and kernel_summaries:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        run = summary.get("run", {})
        totals = run.get("totals", {})
        status = run.get("overall_status", "unknown")
        passed = int(totals.get("passed", 0) or totals.get("case_passed", 0) or (1 if status == "passed" else 0))
        failed = int(totals.get("failed", 0) or totals.get("case_failed", 0) or 0)
        reason = "kernel-test summary available"
    if status in {"passed", "passed_with_known_failures"} and direct_summary["status"] != "passed":
        status = "failed"
        reason = "direct T-HEAD softmax_norm cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "t-head",
        "module": "softmax_norm",
        "status": status,
        "reason": reason,
        "returncode": completed.returncode,
        "passed": passed,
        "failed": failed,
        "summary": str(summary_path) if summary_path.exists() else "",
        "direct_thead_summary": str(args.out_dir / "direct-thead-summary.json"),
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
