#!/usr/bin/env python3
"""T-HEAD dispatch-test module for cudamatrix/vec_rowcol."""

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


def _make_storage(rows: int, cols: int, stride: int) -> torch.Tensor:
    return torch.randn(rows * stride, device="cuda", dtype=torch.float32)


def _view(storage: torch.Tensor, rows: int, cols: int, stride: int) -> torch.Tensor:
    return torch.as_strided(storage, (rows, cols), (stride, 1))


def _case_mul_cols_vec(rows: int, cols: int, stride: int) -> dict[str, object]:
    mat = _make_storage(rows, cols, stride)
    scale = torch.randn(cols, device="cuda", dtype=torch.float32)
    ref = _view(mat, rows, cols, stride).clone() * scale.unsqueeze(0)
    got = mat.clone()
    mul_cols_vec_triton(got, scale, rows, cols, stride)
    torch.cuda.synchronize()
    return _check(f"mul_cols_vec_{rows}x{cols}_s{stride}", ref, _view(got, rows, cols, stride))


def _case_mul_rows_vec(rows: int, cols: int, stride: int) -> dict[str, object]:
    mat = _make_storage(rows, cols, stride)
    scale = torch.randn(rows, device="cuda", dtype=torch.float32)
    ref = _view(mat, rows, cols, stride).clone() * scale.unsqueeze(1)
    got = mat.clone()
    mul_rows_vec_triton(got, scale, rows, cols, stride)
    torch.cuda.synchronize()
    return _check(f"mul_rows_vec_{rows}x{cols}_s{stride}", ref, _view(got, rows, cols, stride))


def _case_div_rows_vec(rows: int, cols: int, stride: int) -> dict[str, object]:
    mat = _make_storage(rows, cols, stride)
    vec = torch.rand(rows, device="cuda", dtype=torch.float32) + 0.1
    ref = _view(mat, rows, cols, stride).clone() / vec.unsqueeze(1)
    got = mat.clone()
    div_rows_vec_triton(got, vec, rows, cols, stride)
    torch.cuda.synchronize()
    return _check(f"div_rows_vec_{rows}x{cols}_s{stride}", ref, _view(got, rows, cols, stride))


def _case_add_vec_to_cols(rows: int, cols: int, stride: int, alpha: float, beta: float) -> dict[str, object]:
    mat = _make_storage(rows, cols, stride)
    col = torch.randn(rows, device="cuda", dtype=torch.float32)
    ref = alpha * col.unsqueeze(1) + beta * _view(mat, rows, cols, stride).clone()
    got = mat.clone()
    add_vec_to_cols_triton(got, col, rows, cols, stride, alpha=alpha, beta=beta)
    torch.cuda.synchronize()
    return _check(f"add_vec_to_cols_a{alpha}_b{beta}", ref, _view(got, rows, cols, stride))


def _case_add_vec_to_rows(rows: int, cols: int, stride: int, alpha: float, beta: float) -> dict[str, object]:
    mat = _make_storage(rows, cols, stride)
    row = torch.randn(cols, device="cuda", dtype=torch.float32)
    ref = alpha * row.unsqueeze(0) + beta * _view(mat, rows, cols, stride).clone()
    got = mat.clone()
    add_vec_to_rows_triton(got, row, rows, cols, stride, alpha=alpha, beta=beta)
    torch.cuda.synchronize()
    return _check(f"add_vec_to_rows_a{alpha}_b{beta}", ref, _view(got, rows, cols, stride))


def _case_add_mat_diag_vec(rows: int, cols: int, stride: int, alpha: float, beta: float) -> dict[str, object]:
    mat = _make_storage(rows, cols, stride)
    mat2 = _make_storage(rows, cols, stride)
    vec = torch.randn(cols, device="cuda", dtype=torch.float32)
    ref = alpha * _view(mat2, rows, cols, stride).clone() * vec.unsqueeze(0) + beta * _view(mat, rows, cols, stride).clone()
    got = mat.clone()
    add_mat_diag_vec_triton(got, mat2, vec, rows, cols, stride, stride, alpha, beta)
    torch.cuda.synchronize()
    return _check("add_mat_diag_vec_padded", ref, _view(got, rows, cols, stride))


def _case_mul_rows_group_mat(rows: int, cols: int, stride: int, group_size: int) -> dict[str, object]:
    x_cols = cols // group_size
    y = _make_storage(rows, cols, stride)
    x = torch.randn(rows * x_cols, device="cuda", dtype=torch.float32)
    ref = _view(y, rows, cols, stride).clone() * _view(x, rows, x_cols, x_cols).repeat_interleave(group_size, dim=1)
    got = y.clone()
    mul_rows_group_mat_triton(got, x, rows, cols, stride, x_cols, group_size)
    torch.cuda.synchronize()
    return _check(f"mul_rows_group_mat_g{group_size}", ref, _view(got, rows, cols, stride))


def _case_vec_mul_elements(n: int) -> dict[str, object]:
    v = torch.randn(n, device="cuda", dtype=torch.float32)
    a = torch.randn(n, device="cuda", dtype=torch.float32)
    ref = v.clone() * a
    got = v.clone()
    vec_mul_elements_triton(got, a, n)
    torch.cuda.synchronize()
    return _check(f"vec_mul_elements_n{n}", ref, got)


def _case_add_vec_vec(n: int, alpha: float, beta: float) -> dict[str, object]:
    v = torch.randn(n, device="cuda", dtype=torch.float32)
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    y = torch.randn(n, device="cuda", dtype=torch.float32)
    ref = alpha * x * y + beta * v.clone()
    got = v.clone()
    add_vec_vec_triton(got, x, y, n, alpha, beta)
    torch.cuda.synchronize()
    return _check(f"add_vec_vec_n{n}_a{alpha}_b{beta}", ref, got)


def _case_replace_value(n: int, match: bool) -> dict[str, object]:
    v = torch.randn(n, device="cuda", dtype=torch.float32)
    if match:
        v[: n // 2] = 0.0
    else:
        v = v.abs() + 1.0
    ref = torch.where(v == 0.0, v.new_full((), 1.0), v)
    got = v.clone()
    replace_value_triton(got, n, 0.0, 1.0)
    torch.cuda.synchronize()
    return _check(f"replace_value_n{n}_{'match' if match else 'nomatch'}", ref, got, atol=0.0, rtol=0.0)


def _run_direct_thead_cases() -> dict[str, object]:
    cases = [
        _case_mul_cols_vec(64, 64, 64),
        _case_mul_cols_vec(63, 65, 80),
        _case_mul_rows_vec(200, 200, 200),
        _case_div_rows_vec(1000, 5, 5),
        _case_add_vec_to_cols(73, 41, 48, -0.5, 0.25),
        _case_add_vec_to_rows(57, 91, 96, 1.75, 0.25),
        _case_add_mat_diag_vec(48, 80, 96, 1.25, 0.5),
        _case_mul_rows_group_mat(64, 96, 112, 3),
        _case_vec_mul_elements(3073),
        _case_add_vec_vec(4096, 0.43243, 1.4321),
        _case_replace_value(300, True),
        _case_replace_value(300, False),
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
        reason = "direct T-HEAD vec_rowcol cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "t-head",
        "module": "vec_rowcol",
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
