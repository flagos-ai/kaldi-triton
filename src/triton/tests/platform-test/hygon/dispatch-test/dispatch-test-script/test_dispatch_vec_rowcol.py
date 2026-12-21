#!/usr/bin/env python3
"""Hygon dispatch-test module for cudamatrix/vec_rowcol."""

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

sys.path.insert(0, str(TRITON_ROOT))
sys.path.insert(0, str(TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-script"))
from operators.vec_rowcol import DEFAULT_CASE_SPECS, make_case_tensors  # noqa: E402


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


def _clone_strided(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 1:
        return tensor.clone()
    rows, cols = tensor.shape
    stride = int(tensor.stride(0))
    storage = torch.empty(rows * stride, device=tensor.device, dtype=tensor.dtype)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(tensor)
    return view


def _reference(spec, tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    mat = tensors["mat"]
    vec = tensors["vec"]
    if spec.op == "mul_cols_vec":
        return (mat * vec[None, :]).contiguous()
    if spec.op == "mul_rows_vec":
        return (mat * vec[:, None]).contiguous()
    if spec.op == "div_rows_vec":
        return (mat / vec[:, None]).contiguous()
    if spec.op == "add_vec_to_cols":
        return (float(spec.alpha) * vec[:, None] + float(spec.beta) * mat).contiguous()
    if spec.op == "add_vec_to_rows":
        return (float(spec.alpha) * vec[None, :] + float(spec.beta) * mat).contiguous()
    if spec.op == "add_mat_diag_vec":
        return (float(spec.alpha) * tensors["mat2"] * vec[None, :] + float(spec.beta) * mat).contiguous()
    if spec.op == "vec_mul_elements":
        return (mat * vec).contiguous()
    if spec.op == "add_vec_vec":
        return (float(spec.alpha) * vec * tensors["mat2"] + float(spec.beta) * mat).contiguous()
    if spec.op == "replace_value":
        return torch.where(mat == float(spec.orig), torch.full_like(mat, float(spec.changed)), mat).contiguous()
    raise ValueError(f"Unsupported direct reference op: {spec.op}")


def _candidate(spec, tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    from kernels.cudamatrix.vec_rowcol import (
        add_mat_diag_vec_triton,
        add_vec_to_cols_triton,
        add_vec_to_rows_triton,
        div_rows_vec_triton,
        mul_cols_vec_triton,
        mul_rows_vec_triton,
    )

    mat = _clone_strided(tensors["mat"])
    vec = tensors["vec"].clone()
    mat_stride = int(mat.stride(0))
    if spec.op == "mul_cols_vec":
        mul_cols_vec_triton(mat, vec, spec.rows, spec.cols, mat_stride)
    elif spec.op == "mul_rows_vec":
        mul_rows_vec_triton(mat, vec, spec.rows, spec.cols, mat_stride)
    elif spec.op == "div_rows_vec":
        div_rows_vec_triton(mat, vec, spec.rows, spec.cols, mat_stride)
    elif spec.op == "add_vec_to_cols":
        add_vec_to_cols_triton(mat, vec, spec.rows, spec.cols, mat_stride, float(spec.alpha), float(spec.beta))
    elif spec.op == "add_vec_to_rows":
        add_vec_to_rows_triton(mat, vec, spec.rows, spec.cols, mat_stride, float(spec.alpha), float(spec.beta))
    elif spec.op == "add_mat_diag_vec":
        mat2 = _clone_strided(tensors["mat2"])
        add_mat_diag_vec_triton(
            mat,
            mat2,
            vec,
            spec.rows,
            spec.cols,
            mat_stride,
            int(mat2.stride(0)),
            float(spec.alpha),
            float(spec.beta),
        )
    elif spec.op == "vec_mul_elements":
        from kernels.cudamatrix.vec_rowcol import vec_mul_elements_triton
        vec_mul_elements_triton(mat, vec, spec.cols)
    elif spec.op == "add_vec_vec":
        from kernels.cudamatrix.vec_rowcol import add_vec_vec_triton
        add_vec_vec_triton(mat, vec, tensors["mat2"], spec.cols, float(spec.alpha), float(spec.beta))
    elif spec.op == "replace_value":
        from kernels.cudamatrix.vec_rowcol import replace_value_triton
        replace_value_triton(mat, spec.cols, float(spec.orig), float(spec.changed))
    else:
        raise ValueError(f"Unsupported direct candidate op: {spec.op}")
    torch.cuda.synchronize()
    return mat.contiguous()


def _run_default_cases() -> list[dict[str, object]]:
    cases = []
    for spec in DEFAULT_CASE_SPECS:
        tensors = make_case_tensors(spec)
        expected = _reference(spec, tensors).detach().cpu().float()
        got = _candidate(spec, tensors).detach().cpu().float()
        diff = (expected - got).abs()
        passed = torch.allclose(expected, got, atol=spec.atol, rtol=spec.rtol)
        cases.append(
            {
                "name": spec.case_id,
                "op": spec.op,
                "passed": bool(passed),
                "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
                "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
                "atol": spec.atol,
                "rtol": spec.rtol,
            }
        )
    return cases


def _run_extra_cases() -> list[dict[str, object]]:
    from kernels.cudamatrix.vec_rowcol import (
        add_vec_vec_triton,
        mul_rows_group_mat_triton,
        replace_value_triton,
        vec_mul_elements_triton,
    )

    cases: list[dict[str, object]] = []

    def record(name: str, expected: torch.Tensor, got: torch.Tensor, atol: float = 1e-4, rtol: float = 1e-4) -> None:
        expected_cpu = expected.detach().cpu().float()
        got_cpu = got.detach().cpu().float()
        diff = (expected_cpu - got_cpu).abs()
        cases.append(
            {
                "name": name,
                "op": name.split("_case", 1)[0],
                "passed": bool(torch.allclose(expected_cpu, got_cpu, atol=atol, rtol=rtol)),
                "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
                "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
                "atol": atol,
                "rtol": rtol,
            }
        )

    rows, cols, group_size = 37, 40, 4
    y_stride = 48
    x_stride = (cols + group_size - 1) // group_size
    y_storage = torch.empty(rows * y_stride, device="cuda", dtype=torch.float32)
    y = torch.as_strided(y_storage, (rows, cols), (y_stride, 1))
    y.copy_(torch.randn(rows, cols, device="cuda", dtype=torch.float32))
    x = torch.randn(rows, x_stride, device="cuda", dtype=torch.float32)
    expected = y * x[:, torch.arange(cols, device="cuda") // group_size]
    got = _clone_strided(y)
    mul_rows_group_mat_triton(got, x, rows, cols, int(got.stride(0)), int(x.stride(0)), group_size)
    torch.cuda.synchronize()
    record("mul_rows_group_mat_case", expected.contiguous(), got.contiguous())

    n = 513
    v = torch.randn(n, device="cuda", dtype=torch.float32)
    a = torch.randn(n, device="cuda", dtype=torch.float32)
    got_v = v.clone()
    vec_mul_elements_triton(got_v, a, n)
    torch.cuda.synchronize()
    record("vec_mul_elements_case", v * a, got_v)

    x_vec = torch.randn(n, device="cuda", dtype=torch.float32)
    y_vec = torch.randn(n, device="cuda", dtype=torch.float32)
    alpha, beta = 0.75, -0.25
    got_add = v.clone()
    add_vec_vec_triton(got_add, x_vec, y_vec, n, alpha, beta)
    torch.cuda.synchronize()
    record("add_vec_vec_case", alpha * x_vec * y_vec + beta * v, got_add)

    base = torch.tensor([0.0, 1.0, -1.0, 0.0, 2.5, 0.0], device="cuda", dtype=torch.float32).repeat(96)
    got_replace = base.clone()
    replace_value_triton(got_replace, got_replace.numel(), 0.0, 7.0)
    torch.cuda.synchronize()
    record("replace_value_case", torch.where(base == 0.0, 7.0, base), got_replace, atol=0.0, rtol=0.0)
    return cases


def _run_direct_hygon_cases() -> dict[str, object]:
    cases = _run_default_cases() + _run_extra_cases()
    failed = [item for item in cases if not item["passed"]]
    return {"status": "passed" if not failed else "failed", "passed": len(cases) - len(failed), "failed": len(failed), "cases": cases}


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

    direct_summary = _run_direct_hygon_cases() if torch.cuda.is_available() else {
        "status": "skipped",
        "passed": 0,
        "failed": 1,
        "cases": [],
        "reason": "Hygon DTK torch.cuda device not available",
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
        reason = "direct Hygon vec_rowcol cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "vec_rowcol",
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
