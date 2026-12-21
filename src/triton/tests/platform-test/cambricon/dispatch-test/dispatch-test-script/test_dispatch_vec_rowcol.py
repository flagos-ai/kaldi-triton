#!/usr/bin/env python3
"""Cambricon dispatch-test module for cudamatrix/vec_rowcol."""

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
from kernels.cudamatrix.vec_rowcol import (  # noqa: E402
    add_mat_diag_vec_triton,
    add_vec_to_cols_triton,
    add_vec_to_rows_triton,
    add_vec_vec_triton,
    div_rows_vec_triton,
    mul_cols_vec_triton,
    mul_rows_group_mat_triton,
    mul_rows_vec_triton,
    replace_value_triton,
    vec_mul_elements_triton,
)


def _env() -> dict[str, str]:
    env = os.environ.copy()
    neuware_home = env.get("NEUWARE_HOME", "/usr/local/neuware")
    env["NEUWARE_HOME"] = neuware_home
    env["PYTHONNOUSERSITE"] = "1"
    env["LD_LIBRARY_PATH"] = f"{neuware_home}/lib64:" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{neuware_home}/bin:" + env.get("PATH", "")
    return env


def _make_mat(rows: int, cols: int, stride: int | None = None) -> tuple[torch.Tensor, int]:
    stride = stride or cols
    storage = torch.randn(rows * stride, dtype=torch.float32, device="mlu")
    return storage, stride


def _view_mat(storage: torch.Tensor, rows: int, cols: int, stride: int) -> torch.Tensor:
    return torch.as_strided(storage, (rows, cols), (stride, 1))


def _check(name: str, ref: torch.Tensor, got: torch.Tensor) -> dict[str, object]:
    ref_cpu = ref.detach().cpu().float()
    got_cpu = got.detach().cpu().float()
    diff = (ref_cpu - got_cpu).abs()
    passed = torch.allclose(ref_cpu, got_cpu, atol=ATOL, rtol=RTOL)
    return {
        "name": name,
        "passed": bool(passed),
        "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
    }


def _run_direct_mlu_cases() -> dict[str, object]:
    rows, cols, stride = 64, 64, 64
    results: list[dict[str, object]] = []

    mat, stride = _make_mat(rows, cols, stride)
    scale = torch.randn(cols, dtype=torch.float32, device="mlu")
    ref = _view_mat(mat, rows, cols, stride).clone() * scale.unsqueeze(0)
    got = mat.clone()
    mul_cols_vec_triton(got, scale, rows, cols, stride)
    torch.mlu.synchronize()
    results.append(_check("mul_cols_vec", ref, _view_mat(got, rows, cols, stride)))

    mat, stride = _make_mat(rows, cols, stride)
    scale = torch.randn(rows, dtype=torch.float32, device="mlu")
    ref = _view_mat(mat, rows, cols, stride).clone() * scale.unsqueeze(1)
    got = mat.clone()
    mul_rows_vec_triton(got, scale, rows, cols, stride)
    torch.mlu.synchronize()
    results.append(_check("mul_rows_vec", ref, _view_mat(got, rows, cols, stride)))

    mat, stride = _make_mat(rows, cols, stride)
    vec_div = torch.rand(rows, dtype=torch.float32, device="mlu") * 2.9 + 0.1
    ref = _view_mat(mat, rows, cols, stride).clone() / vec_div.unsqueeze(1)
    got = mat.clone()
    div_rows_vec_triton(got, vec_div, rows, cols, stride)
    torch.mlu.synchronize()
    results.append(_check("div_rows_vec", ref, _view_mat(got, rows, cols, stride)))

    mat, stride = _make_mat(rows, cols, stride)
    col = torch.randn(rows, dtype=torch.float32, device="mlu")
    alpha, beta = 2.5, 0.5
    ref = alpha * col.unsqueeze(1) + beta * _view_mat(mat, rows, cols, stride).clone()
    got = mat.clone()
    add_vec_to_cols_triton(got, col, rows, cols, stride, alpha, beta)
    torch.mlu.synchronize()
    results.append(_check("add_vec_to_cols", ref, _view_mat(got, rows, cols, stride)))

    mat, stride = _make_mat(rows, cols, stride)
    row = torch.randn(cols, dtype=torch.float32, device="mlu")
    alpha, beta = 1.5, 0.0
    ref = alpha * row.unsqueeze(0) + beta * _view_mat(mat, rows, cols, stride).clone()
    got = mat.clone()
    add_vec_to_rows_triton(got, row, rows, cols, stride, alpha, beta)
    torch.mlu.synchronize()
    results.append(_check("add_vec_to_rows", ref, _view_mat(got, rows, cols, stride)))

    mat, stride = _make_mat(rows, cols, stride)
    mat2, mat2_stride = _make_mat(rows, cols, stride)
    vec = torch.randn(cols, dtype=torch.float32, device="mlu")
    alpha, beta = 1.5, 0.5
    ref = alpha * _view_mat(mat2, rows, cols, mat2_stride).clone() * vec.unsqueeze(0) + beta * _view_mat(mat, rows, cols, stride).clone()
    got = mat.clone()
    add_mat_diag_vec_triton(got, mat2, vec, rows, cols, stride, mat2_stride, alpha, beta)
    torch.mlu.synchronize()
    results.append(_check("add_mat_diag_vec", ref, _view_mat(got, rows, cols, stride)))

    group_size = 4
    x_cols = cols // group_size
    y, y_stride = _make_mat(rows, cols, stride)
    x, x_stride = _make_mat(rows, x_cols, x_cols)
    ref = _view_mat(y, rows, cols, y_stride).clone() * _view_mat(x, rows, x_cols, x_stride).repeat_interleave(group_size, dim=1)
    got = y.clone()
    mul_rows_group_mat_triton(got, x, rows, cols, y_stride, x_stride, group_size)
    torch.mlu.synchronize()
    results.append(_check("mul_rows_group_mat", ref, _view_mat(got, rows, cols, y_stride)))

    n = rows * cols
    v = torch.randn(n, dtype=torch.float32, device="mlu")
    a = torch.randn(n, dtype=torch.float32, device="mlu")
    ref = v.clone() * a
    got = v.clone()
    vec_mul_elements_triton(got, a, n)
    torch.mlu.synchronize()
    results.append(_check("vec_mul_elements", ref, got))

    v = torch.randn(n, dtype=torch.float32, device="mlu")
    x = torch.randn(n, dtype=torch.float32, device="mlu")
    y_vec = torch.randn(n, dtype=torch.float32, device="mlu")
    alpha, beta = 0.75, 0.25
    ref = alpha * x * y_vec + beta * v
    got = v.clone()
    add_vec_vec_triton(got, x, y_vec, n, alpha, beta)
    torch.mlu.synchronize()
    results.append(_check("add_vec_vec", ref, got))

    v = torch.randn(n, dtype=torch.float32, device="mlu")
    v[0:16] = 2.0
    orig, changed = 2.0, -3.0
    ref = torch.where(v == orig, torch.full_like(v, changed), v)
    got = v.clone()
    replace_value_triton(got, n, orig, changed)
    torch.mlu.synchronize()
    results.append(_check("replace_value", ref, got))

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
        "vec_rowcol",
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
        reason = "direct MLU vec_rowcol cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "cambricon",
        "module": "vec_rowcol",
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
