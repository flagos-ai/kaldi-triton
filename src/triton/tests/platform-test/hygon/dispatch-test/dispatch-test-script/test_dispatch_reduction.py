#!/usr/bin/env python3
"""Hygon dispatch-test module for cudamatrix/reduction."""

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
DEFAULT_PYTHON = Path(os.environ.get("KERNEL_TEST_HYGON_PYTHON", sys.executable))
ATOL = 1e-4
RTOL = 1e-4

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
    dtk_root = Path(env.get("DTKROOT", "/opt/dtk-25.04.2"))
    hyhal_path = Path(env.get("HYHAL_PATH", "/opt/dtk-25.04.2/.hyhal"))
    env["DTKROOT"] = str(dtk_root)
    env["ROCM_PATH"] = str(dtk_root)
    env["HIP_PATH"] = str(dtk_root / "hip")
    env["HYHAL_PATH"] = str(hyhal_path)
    env["AMDGPU_TARGETS"] = env.get("AMDGPU_TARGETS", "gfx906;gfx926;gfx928;gfx936")
    env["PATH"] = ":".join(
        str(path)
        for path in [
            dtk_root / "bin",
            dtk_root / "llvm" / "bin",
            dtk_root / "hip" / "bin",
            dtk_root / "hip" / "bin" / "hipify",
            hyhal_path / "bin",
            dtk_root / "opencl" / "bin",
        ]
    ) + ":" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(
        str(path)
        for path in [
            dtk_root / "dcc" / "gcvm" / "lib",
            dtk_root / "hip" / "lib",
            dtk_root / "llvm" / "lib",
            dtk_root / "lib",
            dtk_root / "lib64",
            hyhal_path / "lib",
            hyhal_path / "lib64",
            dtk_root / "opencl" / "lib",
        ]
    ) + ":" + env.get("LD_LIBRARY_PATH", "")
    return env


def _make_mat(rows: int, cols: int, stride: int | None = None) -> tuple[torch.Tensor, int]:
    stride = stride or cols
    storage = torch.empty(rows * stride, dtype=torch.float32, device="cuda")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(torch.randn(rows, cols, dtype=torch.float32, device="cuda"))
    return view, stride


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
        "atol": atol,
        "rtol": rtol,
    }


def _run_direct_hygon_cases() -> dict[str, object]:
    results: list[dict[str, object]] = []
    rows, cols = 64, 80

    mat, _ = _make_mat(rows, cols, 96)
    got = torch.empty(rows, dtype=torch.float32, device="cuda")
    sum_mat_cols_triton(mat, got)
    torch.cuda.synchronize()
    results.append(_check("sum_mat_cols", mat.sum(dim=1), got, atol=2e-4, rtol=2e-4))

    got = torch.empty(rows, dtype=torch.float32, device="cuda")
    max_mat_cols_triton(mat, got)
    torch.cuda.synchronize()
    results.append(_check("max_mat_cols", mat.max(dim=1).values, got))

    got = torch.empty(rows, dtype=torch.float32, device="cuda")
    min_mat_cols_triton(mat, got)
    torch.cuda.synchronize()
    results.append(_check("min_mat_cols", mat.min(dim=1).values, got))

    out = torch.randn(cols, dtype=torch.float32, device="cuda")
    initial = out.clone()
    alpha, beta = 0.5, 0.7
    add_row_sum_mat_triton(mat, out, alpha=alpha, beta=beta)
    torch.cuda.synchronize()
    results.append(_check("add_row_sum_mat", alpha * mat.sum(dim=0) + beta * initial, out, atol=2e-4, rtol=2e-4))

    out = torch.randn(rows, dtype=torch.float32, device="cuda")
    initial = out.clone()
    alpha, beta = -0.5, 0.25
    add_col_sum_mat_triton(mat, out, alpha=alpha, beta=beta)
    torch.cuda.synchronize()
    results.append(_check("add_col_sum_mat", alpha * mat.sum(dim=1) + beta * initial, out, atol=2e-4, rtol=2e-4))

    vec = torch.randn(4096, dtype=torch.float32, device="cuda")
    results.append(_check("vec_sum", vec.sum().reshape(1), vec_sum_triton(vec), atol=4e-4, rtol=4e-4))
    results.append(_check("vec_min", vec.min().reshape(1), vec_min_triton(vec)))
    results.append(_check("vec_max", vec.max().reshape(1), vec_max_triton(vec)))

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
        "hygon",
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

    direct_summary = _run_direct_hygon_cases() if completed.returncode == 0 and torch.cuda.is_available() else {
        "status": "skipped",
        "passed": 0,
        "failed": 1,
        "cases": [],
        "reason": "kernel-test failed or Hygon DTK torch.cuda device not available",
    }
    direct_path = args.out_dir / "direct-hygon-summary.json"
    direct_path.write_text(json.dumps(direct_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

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
        reason = "direct Hygon reduction cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "reduction",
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
