#!/usr/bin/env python3
"""Hygon dispatch-test module for cudamatrix/reduction_ext."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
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

from core.platform_env_record import apply_platform_env, load_platform_env  # noqa: E402

GENERATED = TRITON_ROOT / "generated" / "cudamatrix"
_HYGON_ENV = load_platform_env("hygon", "runtime")
DEFAULT_PYTHON = Path(
    os.environ.get("KERNEL_TEST_HYGON_PYTHON")
    or dict(_HYGON_ENV.get("python", {})).get("interpreter")
    or "/opt/python/3.10.16/bin/python"
)
ATOL = 4e-4
RTOL = 4e-4


def _env() -> dict[str, str]:
    env = os.environ.copy()
    payload = apply_platform_env(env, "hygon", "runtime")
    path_entries = [str(item) for item in payload.get("path_entries", [])]
    library_paths = [str(item) for item in payload.get("library_paths", [])]
    env["PATH"] = ":".join(path_entries) + ":" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(library_paths) + ":" + env.get("LD_LIBRARY_PATH", "")
    return env


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def _make_matrix(rows: int, cols: int, stride: int | None = None) -> torch.Tensor:
    stride = stride or cols
    if stride < cols:
        raise ValueError(f"stride {stride} < cols {cols}")
    storage = torch.empty(rows * stride, device="cuda", dtype=torch.float32)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(torch.randn(rows, cols, device="cuda", dtype=torch.float32))
    return view


def _check(name: str, ref: torch.Tensor, got: torch.Tensor, *, atol: float = ATOL, rtol: float = RTOL) -> dict[str, object]:
    ref_cpu = ref.detach().cpu().float().reshape(-1)
    got_cpu = got.detach().cpu().float().reshape(-1)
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


def _bind_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(GENERATED / "triton_reduction_ext.so"), mode=ctypes.RTLD_GLOBAL)
    vp = ctypes.c_void_p
    i32 = ctypes.c_int
    f32 = ctypes.c_float
    lib.triton_frobenius_norm_f32.argtypes = [vp, vp, i32, i32, i32, vp]
    lib.triton_frobenius_norm_f32.restype = None
    lib.triton_transform_reduce_mat_cols_f32.argtypes = [vp, vp, i32, i32, i32, f32, vp]
    lib.triton_transform_reduce_mat_cols_f32.restype = None
    lib.triton_transform_reduce_mat_rows_f32.argtypes = [vp, vp, i32, i32, i32, f32, vp]
    lib.triton_transform_reduce_mat_rows_f32.restype = None
    lib.triton_group_transform_reduce_f32.argtypes = [vp, vp, i32, i32, i32, i32, i32, f32, vp]
    lib.triton_group_transform_reduce_f32.restype = None
    lib.triton_vec_transform_reduce_f32.argtypes = [vp, vp, i32, f32, vp]
    lib.triton_vec_transform_reduce_f32.restype = None
    return lib


def _run_direct_hygon_cases() -> dict[str, object]:
    if not torch.cuda.is_available():
        return {"status": "skipped", "passed": 0, "failed": 1, "cases": [], "reason": "Hygon DTK torch.cuda device not available"}

    lib = _bind_lib()
    cases: list[dict[str, object]] = []

    torch.manual_seed(2201)
    mat = _make_matrix(64, 80, 96)
    frob = torch.zeros(1, device="cuda", dtype=torch.float32)
    lib.triton_frobenius_norm_f32(_ptr(frob), _ptr(mat), mat.shape[0], mat.shape[1], mat.stride(0), None)
    torch.cuda.synchronize()
    cases.append(_check("frobenius_norm_sq", mat.detach().cpu().pow(2).sum().reshape(1), frob, atol=8e-4, rtol=8e-4))

    for power in (0.0, 1.0, 2.0, float("inf"), 3.0):
        torch.manual_seed(2210 + int(0 if math.isinf(power) else power * 10))
        mat = _make_matrix(33, 65, 80)
        if power == 0.0:
            mat[mat.abs() < 0.25] = 0.0
        out = torch.empty(mat.shape[0], device="cuda", dtype=torch.float32)
        lib.triton_transform_reduce_mat_cols_f32(_ptr(out), _ptr(mat), mat.shape[0], mat.shape[1], mat.stride(0), ctypes.c_float(power), None)
        torch.cuda.synchronize()
        cases.append(_check(f"transform_reduce_mat_cols_p{power}", _norm_ref(mat, dim=1, power=power), out, atol=8e-4, rtol=8e-4))

    for power in (0.0, 1.0, 2.0, float("inf"), 3.0):
        torch.manual_seed(2220 + int(0 if math.isinf(power) else power * 10))
        mat = _make_matrix(70, 31, 40)
        if power == 0.0:
            mat[mat.abs() < 0.25] = 0.0
        out = torch.empty(mat.shape[1], device="cuda", dtype=torch.float32)
        lib.triton_transform_reduce_mat_rows_f32(_ptr(out), _ptr(mat), mat.shape[0], mat.shape[1], mat.stride(0), ctypes.c_float(power), None)
        torch.cuda.synchronize()
        cases.append(_check(f"transform_reduce_mat_rows_p{power}", _norm_ref(mat, dim=0, power=power), out, atol=8e-4, rtol=8e-4))

    for power in (0.0, 1.0, 2.0, float("inf"), 3.0):
        torch.manual_seed(2230 + int(0 if math.isinf(power) else power * 10))
        rows, cols, group_size, src_stride = 17, 24, 3, 32
        x = _make_matrix(rows, cols, src_stride)
        if power == 0.0:
            x[x.abs() < 0.25] = 0.0
        y_cols = cols // group_size
        y_stride = 10
        y_storage = torch.empty(rows * y_stride, device="cuda", dtype=torch.float32)
        y = torch.as_strided(y_storage, (rows, y_cols), (y_stride, 1))
        lib.triton_group_transform_reduce_f32(_ptr(y), _ptr(x), rows, y_cols, x.stride(0), y.stride(0), group_size, ctypes.c_float(power), None)
        torch.cuda.synchronize()
        grouped = x.detach().cpu().reshape(rows, cols // group_size, group_size)
        cases.append(_check(f"group_transform_reduce_p{power}", _norm_ref(grouped, dim=2, power=power), y, atol=8e-4, rtol=8e-4))

    for power in (0.0, 1.0, 2.0, float("inf"), 3.0):
        torch.manual_seed(2240 + int(0 if math.isinf(power) else power * 10))
        vec = torch.randn(4096, device="cuda", dtype=torch.float32)
        if power == 0.0:
            vec[vec.abs() < 0.5] = 0.0
        out = torch.zeros(1, device="cuda", dtype=torch.float32)
        lib.triton_vec_transform_reduce_f32(_ptr(out), _ptr(vec), vec.numel(), ctypes.c_float(power), None)
        torch.cuda.synchronize()
        if power == 2.0:
            ref = vec.detach().cpu().pow(2).sum().reshape(1)
        elif power == 3.0:
            ref = vec.detach().cpu().abs().pow(3).sum().reshape(1)
        else:
            ref = _norm_ref(vec, dim=0, power=power).reshape(1)
        cases.append(_check(f"vec_transform_reduce_p{power}", ref, out, atol=8e-4, rtol=8e-4))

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
        "hygon",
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

    direct_summary = _run_direct_hygon_cases() if completed.returncode == 0 else {
        "status": "skipped",
        "passed": 0,
        "failed": 1,
        "cases": [],
        "reason": "kernel-test failed",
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
        reason = "direct Hygon reduction_ext cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "reduction_ext",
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
