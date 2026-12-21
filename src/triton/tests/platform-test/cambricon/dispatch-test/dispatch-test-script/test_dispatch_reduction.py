#!/usr/bin/env python3
"""Cambricon dispatch-test module for cudamatrix/reduction."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch_mlu  # noqa: F401


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
DEFAULT_PYTHON = Path("python")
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
    neuware_home = env.get("NEUWARE_HOME", "/usr/local/neuware")
    env["NEUWARE_HOME"] = neuware_home
    env["PYTHONNOUSERSITE"] = "1"
    env["LD_LIBRARY_PATH"] = f"{neuware_home}/lib64:" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{neuware_home}/bin:" + env.get("PATH", "")
    return env


def _make_mat(rows: int, cols: int, stride: int | None = None) -> tuple[torch.Tensor, torch.Tensor, int]:
    stride = stride or cols
    storage = torch.randn(rows * stride, dtype=torch.float32, device="mlu")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    return storage, view, stride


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
    rows, cols = 64, 80

    _, mat, _ = _make_mat(rows, cols, 96)
    got = torch.empty(rows, dtype=torch.float32, device="mlu")
    sum_mat_cols_triton(mat, got)
    torch.mlu.synchronize()
    results.append(_check("sum_mat_cols", mat.sum(dim=1), got))

    got = torch.empty(rows, dtype=torch.float32, device="mlu")
    max_mat_cols_triton(mat, got)
    torch.mlu.synchronize()
    results.append(_check("max_mat_cols", mat.max(dim=1).values, got))

    got = torch.empty(rows, dtype=torch.float32, device="mlu")
    min_mat_cols_triton(mat, got)
    torch.mlu.synchronize()
    results.append(_check("min_mat_cols", mat.min(dim=1).values, got))

    out = torch.randn(cols, dtype=torch.float32, device="mlu")
    initial = out.clone()
    alpha, beta = 0.5, 0.7
    add_row_sum_mat_triton(mat, out, alpha=alpha, beta=beta)
    torch.mlu.synchronize()
    results.append(_check("add_row_sum_mat", alpha * mat.sum(dim=0) + beta * initial, out, atol=2e-4, rtol=2e-4))

    out = torch.randn(rows, dtype=torch.float32, device="mlu")
    initial = out.clone()
    alpha, beta = -0.5, 0.25
    add_col_sum_mat_triton(mat, out, alpha=alpha, beta=beta)
    torch.mlu.synchronize()
    results.append(_check("add_col_sum_mat", alpha * mat.sum(dim=1) + beta * initial, out, atol=2e-4, rtol=2e-4))

    vec = torch.randn(4096, dtype=torch.float32, device="mlu")
    results.append(_check("vec_sum", vec.sum().reshape(1), vec_sum_triton(vec), atol=3e-4, rtol=3e-4))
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
        "cambricon",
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
        passed = int(totals.get("passed", 0) or totals.get("case_passed", 0) or (1 if status == "passed" else 0))
        failed = int(totals.get("failed", 0) or totals.get("case_failed", 0) or 0)
        reason = "kernel-test summary available"
    if status in {"passed", "passed_with_known_failures"} and direct_summary["status"] != "passed":
        status = "failed"
        reason = "direct MLU reduction cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "cambricon",
        "module": "reduction",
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
