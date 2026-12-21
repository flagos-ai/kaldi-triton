#!/usr/bin/env python3
"""Cambricon dispatch-test module for cudamatrix/reduction_ext."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch_mlu  # noqa: F401


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
DEFAULT_PYTHON = Path("python")
ATOL = 4e-4
RTOL = 4e-4

sys.path.insert(0, str(TRITON_ROOT))
from kernels.cudamatrix.reduction_ext import (  # noqa: E402
    frobenius_norm_triton,
    group_transform_reduce_triton,
    transform_reduce_mat_cols_triton,
    transform_reduce_mat_rows_triton,
    vec_transform_reduce_triton,
)


def _env() -> dict[str, str]:
    env = os.environ.copy()
    neuware_home = env.get("NEUWARE_HOME", "/usr/local/neuware")
    env["NEUWARE_HOME"] = neuware_home
    env["PYTHONNOUSERSITE"] = "1"
    env["LD_LIBRARY_PATH"] = f"{neuware_home}/lib64:" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{neuware_home}/bin:" + env.get("PATH", "")
    return env


def _make_matrix(rows: int, cols: int, stride: int | None = None) -> torch.Tensor:
    stride = stride or cols
    storage = torch.empty(rows * stride, dtype=torch.float32, device="mlu")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(torch.randn(rows, cols, dtype=torch.float32, device="mlu"))
    return view


def _mode_from_power(power: float) -> int:
    if power == 0.0:
        return 0
    if power == 1.0:
        return 1
    if power == 2.0:
        return 2
    if math.isinf(power):
        return 3
    return 4


def _norm_ref(tensor: torch.Tensor, *, dim: int, power: float) -> torch.Tensor:
    values = tensor.detach().cpu().float()
    if power == 0.0:
        return (values != 0).float().sum(dim=dim)
    if power == 1.0:
        return values.abs().sum(dim=dim)
    if power == 2.0:
        return torch.norm(values, p=2, dim=dim)
    if math.isinf(power):
        return values.abs().amax(dim=dim)
    return torch.norm(values, p=power, dim=dim)


def _check(name: str, ref: torch.Tensor, got: torch.Tensor, *, atol: float = ATOL, rtol: float = RTOL) -> dict[str, object]:
    ref_cpu = ref.detach().cpu().float()
    got_cpu = got.detach().cpu().float()
    diff = (ref_cpu - got_cpu).abs()
    passed = torch.allclose(ref_cpu, got_cpu, atol=atol, rtol=rtol)
    return {
        "name": name,
        "passed": bool(passed),
        "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
    }


def _run_direct_mlu_cases() -> dict[str, object]:
    results: list[dict[str, object]] = []

    for rows, cols, stride in ((8, 16, 16), (64, 40, 48), (17, 33, 40)):
        torch.manual_seed(rows + cols)
        mat = _make_matrix(rows, cols, stride)
        ref = mat.detach().cpu().float().pow(2).sum().reshape(1)
        got = frobenius_norm_triton(mat)
        torch.mlu.synchronize()
        results.append(_check(f"frobenius_rows{rows}_cols{cols}", ref, got))

    for power in (0.0, 1.0, 2.0, float("inf"), 3.0):
        rows, cols, stride = 19, 23, 32
        torch.manual_seed(100 + _mode_from_power(power))
        mat = _make_matrix(rows, cols, stride)
        if power == 0.0:
            mat[mat.abs() < 0.25] = 0.0
        got_cols = transform_reduce_mat_cols_triton(mat, power=power, mode=_mode_from_power(power))
        got_rows = transform_reduce_mat_rows_triton(mat, power=power, mode=_mode_from_power(power))
        torch.mlu.synchronize()
        tol = 8e-4 if power == 3.0 else ATOL
        results.append(_check(f"mat_cols_power{power}", _norm_ref(mat, dim=1, power=power), got_cols, atol=tol, rtol=tol))
        results.append(_check(f"mat_rows_power{power}", _norm_ref(mat, dim=0, power=power), got_rows, atol=tol, rtol=tol))

    for rows, cols, group_size, power, stride in (
        (8, 24, 3, 2.0, 32),
        (17, 24, 3, 3.0, 32),
        (16, 32, 4, float("inf"), 40),
    ):
        torch.manual_seed(rows + cols + int(group_size))
        x = _make_matrix(rows, cols, stride)
        grouped = x.detach().cpu().float().reshape(rows, cols // group_size, group_size)
        ref = _norm_ref(grouped, dim=2, power=power)
        got = group_transform_reduce_triton(x, group_size=group_size, power=power, mode=_mode_from_power(power))
        torch.mlu.synchronize()
        tol = 8e-4 if power == 3.0 else ATOL
        results.append(_check(f"group_rows{rows}_cols{cols}_power{power}", ref, got, atol=tol, rtol=tol))

    for dim, power in ((4096, 0.0), (4096, 1.0), (4096, 2.0), (4096, float("inf")), (4096, 3.0)):
        torch.manual_seed(200 + _mode_from_power(power))
        vec = torch.randn(dim, dtype=torch.float32, device="mlu")
        if power == 0.0:
            vec[vec.abs() < 0.25] = 0.0
        ref = _norm_ref(vec, dim=0, power=power).reshape(1)
        got = vec_transform_reduce_triton(vec, power=power, mode=_mode_from_power(power))
        torch.mlu.synchronize()
        tol = 8e-4 if power == 3.0 else ATOL
        results.append(_check(f"vec_dim{dim}_power{power}", ref, got, atol=tol, rtol=tol))

    failed = [item for item in results if not item["passed"]]
    return {
        "status": "passed" if not failed else "failed",
        "passed": len(results) - len(failed),
        "failed": len(failed),
        "cases": results,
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
        "reduction_ext",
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

    direct_summary = _run_direct_mlu_cases() if completed.returncode == 0 else {
        "status": "skipped",
        "passed": 0,
        "failed": 1,
        "cases": [],
        "reason": "kernel-test failed",
    }
    (args.out_dir / "direct-mlu-summary.json").write_text(
        json.dumps(direct_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary_path = args.out_dir / "kernel-summary.json"
    if not summary_path.exists():
        matches = sorted(args.out_dir.rglob("kernel-summary.json"))
        if matches:
            summary_path = matches[-1]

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
        reason = "direct MLU reduction_ext cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "cambricon",
        "module": "reduction_ext",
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
    return 0 if completed.returncode == 0 and status in {"passed", "passed_with_known_failures"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
