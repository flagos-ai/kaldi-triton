#!/usr/bin/env python3
"""T-HEAD dispatch-test module for cudamatrix/reduction."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
DEFAULT_PYTHON = Path(sys.executable)
ATOL = 1e-4
RTOL = 1e-3

sys.path.insert(0, str(TRITON_ROOT))
from kernels.cudamatrix.reduction import (  # noqa: E402
    add_col_sum_mat_triton,
    add_row_sum_mat_triton,
    max_mat_cols_triton,
    min_mat_cols_triton,
    sum_mat_cols_triton,
    vec_max_triton,
    vec_min_triton,
    vec_sum_triton,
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


def _make_matrix(rows: int, cols: int, stride: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    stride = stride or cols
    storage = torch.randn(rows * stride, device="cuda", dtype=torch.float32)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    return storage, view


def _case_sum_mat_cols(rows: int, cols: int, stride: int | None = None) -> dict[str, object]:
    _, mat = _make_matrix(rows, cols, stride)
    result = torch.empty(rows, device="cuda", dtype=torch.float32)
    sum_mat_cols_triton(mat, result)
    torch.cuda.synchronize()
    return _check(f"sum_mat_cols_{rows}x{cols}", mat.sum(dim=1), result)


def _case_max_mat_cols(rows: int, cols: int, stride: int | None = None) -> dict[str, object]:
    _, mat = _make_matrix(rows, cols, stride)
    result = torch.empty(rows, device="cuda", dtype=torch.float32)
    max_mat_cols_triton(mat, result)
    torch.cuda.synchronize()
    return _check(f"max_mat_cols_{rows}x{cols}", mat.max(dim=1).values, result)


def _case_min_mat_cols(rows: int, cols: int, stride: int | None = None) -> dict[str, object]:
    _, mat = _make_matrix(rows, cols, stride)
    result = torch.empty(rows, device="cuda", dtype=torch.float32)
    min_mat_cols_triton(mat, result)
    torch.cuda.synchronize()
    return _check(f"min_mat_cols_{rows}x{cols}", mat.min(dim=1).values, result)


def _case_add_row_sum_mat(rows: int, cols: int, alpha: float, beta: float, stride: int | None = None) -> dict[str, object]:
    _, mat = _make_matrix(rows, cols, stride)
    result = torch.randn(cols, device="cuda", dtype=torch.float32)
    ref = alpha * mat.sum(dim=0) + beta * result
    got = result.clone()
    add_row_sum_mat_triton(mat, got, alpha=alpha, beta=beta)
    torch.cuda.synchronize()
    return _check(f"add_row_sum_mat_{rows}x{cols}_a{alpha}_b{beta}", ref, got, rtol=2e-3)


def _case_add_col_sum_mat(rows: int, cols: int, alpha: float, beta: float, stride: int | None = None) -> dict[str, object]:
    _, mat = _make_matrix(rows, cols, stride)
    result = torch.randn(rows, device="cuda", dtype=torch.float32)
    ref = alpha * mat.sum(dim=1) + beta * result
    got = result.clone()
    add_col_sum_mat_triton(mat, got, alpha=alpha, beta=beta)
    torch.cuda.synchronize()
    return _check(f"add_col_sum_mat_{rows}x{cols}_a{alpha}_b{beta}", ref, got, rtol=2e-3)


def _case_vec_sum(n: int) -> dict[str, object]:
    vec = torch.randn(n, device="cuda", dtype=torch.float32)
    got = vec_sum_triton(vec)
    torch.cuda.synchronize()
    return _check(f"vec_sum_n{n}", vec.sum().reshape(1), got, atol=ATOL * math.sqrt(n), rtol=RTOL)


def _case_vec_sum_ones(n: int) -> dict[str, object]:
    vec = torch.ones(n, device="cuda", dtype=torch.float32)
    got = vec_sum_triton(vec)
    torch.cuda.synchronize()
    return _check(f"vec_sum_ones_n{n}", torch.tensor([float(n)], device="cuda"), got, atol=float(n) * 1e-5, rtol=0.0)


def _case_vec_min(n: int) -> dict[str, object]:
    vec = torch.randn(n, device="cuda", dtype=torch.float32)
    got = vec_min_triton(vec)
    torch.cuda.synchronize()
    return _check(f"vec_min_n{n}", vec.min().reshape(1), got)


def _case_vec_max(n: int) -> dict[str, object]:
    vec = torch.randn(n, device="cuda", dtype=torch.float32)
    got = vec_max_triton(vec)
    torch.cuda.synchronize()
    return _check(f"vec_max_n{n}", vec.max().reshape(1), got)


def _run_direct_thead_cases() -> dict[str, object]:
    cases = [
        _case_sum_mat_cols(8, 16),
        _case_sum_mat_cols(73, 41, stride=48),
        _case_max_mat_cols(64, 128),
        _case_min_mat_cols(33, 33),
        _case_add_row_sum_mat(4321, 19, 10.0143432, 43.4321),
        _case_add_row_sum_mat(73, 41, -0.5, 0.25, stride=48),
        _case_add_col_sum_mat(4321, 19, 10.0143432, 43.4321),
        _case_add_col_sum_mat(64, 1, 1.0, 0.0),
        _case_vec_sum(1009),
        _case_vec_sum_ones(12000),
        _case_vec_min(16384),
        _case_vec_max(16384),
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
        "reduction",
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
        reason = "direct T-HEAD reduction cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "t-head",
        "module": "reduction",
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
