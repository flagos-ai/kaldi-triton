#!/usr/bin/env python3
"""Hygon dispatch-test module for cudamatrix/mat_copy_ext."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
KERNEL_TEST_SCRIPT = TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-script"
GENERATED = TRITON_ROOT / "generated" / "cudamatrix"
DEFAULT_PYTHON = Path(os.environ.get("KERNEL_TEST_HYGON_PYTHON", sys.executable))
ATOL = 2e-3
RTOL = 2e-3

sys.path.insert(0, str(TRITON_ROOT))
sys.path.insert(0, str(KERNEL_TEST_SCRIPT))
from operators.mat_copy_ext import DEFAULT_CASE_SPECS, make_case_tensors, run_operator  # noqa: E402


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


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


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


def _make_matrix(rows: int, cols: int, stride: int | None = None, *, fill_zero: bool = False) -> torch.Tensor:
    stride = stride or cols
    storage = torch.zeros(rows * stride, dtype=torch.float32, device="cuda")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    if not fill_zero:
        view.copy_(torch.randn(rows, cols, dtype=torch.float32, device="cuda"))
    return view


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(GENERATED / "triton_mat_copy_ext.so"), mode=ctypes.RTLD_GLOBAL)
    vp = ctypes.c_void_p
    i32 = ctypes.c_int
    f32 = ctypes.c_float
    lib.triton_copy_from_mat_f32.argtypes = [vp, vp, i32, i32, i32, i32, vp]
    lib.triton_copy_from_mat_trans_f32.argtypes = [vp, vp, i32, i32, i32, i32, vp]
    lib.triton_add_mat_trans_f32.argtypes = [vp, vp, i32, i32, i32, i32, f32, vp]
    lib.triton_add_mat_blocks_f32.argtypes = [vp, vp, i32, i32, i32, i32, i32, i32, f32, vp]
    lib.triton_add_mat_blocks_trans_f32.argtypes = [vp, vp, i32, i32, i32, i32, i32, i32, f32, vp]
    lib.triton_add_mat_repeated_f32.argtypes = [vp, vp, i32, i32, i32, i32, i32, i32, f32, vp]
    lib.triton_mat_copy_range_clamped_f32.argtypes = [vp, vp, i32, i32, i32, i32, i32, i32, i32, vp]
    lib.triton_add_mat_blockmat_f32.argtypes = [vp, vp, vp, i32, i32, i32, i32, i32, i32, i32, i32, f32, f32, vp]
    lib.triton_add_mat_blockmat_trans_f32.argtypes = [vp, vp, vp, i32, i32, i32, i32, i32, i32, i32, i32, f32, f32, vp]
    lib.triton_block_add_mat_mat_f32.argtypes = [vp, vp, vp, i32, i32, i32, i32, i32, i32, i32, i32, f32, f32, vp]
    for name in [
        "triton_copy_from_mat_f32",
        "triton_copy_from_mat_trans_f32",
        "triton_add_mat_trans_f32",
        "triton_add_mat_blocks_f32",
        "triton_add_mat_blocks_trans_f32",
        "triton_add_mat_repeated_f32",
        "triton_mat_copy_range_clamped_f32",
        "triton_add_mat_blockmat_f32",
        "triton_add_mat_blockmat_trans_f32",
        "triton_block_add_mat_mat_f32",
    ]:
        getattr(lib, name).restype = None
    return lib


def _run_operator_cases() -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for spec in DEFAULT_CASE_SPECS:
        tensors = make_case_tensors(spec)
        got = run_operator("triton", op=spec.op, **dict(spec.params), **tensors)
        ref = run_operator("cuda", op=spec.op, **dict(spec.params), **tensors)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        results.append(_check(spec.case_id, ref, got, atol=spec.atol, rtol=spec.rtol))
    return results


def _run_blockmat_cases(lib: ctypes.CDLL) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []

    for rows, b_rows, b_cols, alpha, beta, seed in [
        (8, 5, 6, 1.0, 0.5, 42),
        (6, 4, 3, -0.75, 1.25, 43),
    ]:
        torch.manual_seed(seed)
        a = _make_matrix(rows, b_rows, b_rows)
        b = _make_matrix(b_rows, b_cols, b_cols)
        c = _make_matrix(rows, b_cols, b_cols)
        ref = alpha * (a[:, :b_rows] @ b[:b_rows, :b_cols]) + beta * c.clone()
        got = c.clone()
        lib.triton_add_mat_blockmat_f32(
            _ptr(got), _ptr(a), _ptr(b),
            rows, b_cols, got.stride(0),
            a.stride(0), 1,
            b_rows, b_cols, b.stride(0),
            ctypes.c_float(alpha), ctypes.c_float(beta), None,
        )
        torch.cuda.synchronize()
        results.append(_check(f"add_mat_blockmat/{rows}x{b_rows}x{b_cols}", ref, got, atol=5e-3, rtol=2e-3))

    for rows, b_rows, b_cols, alpha, beta, seed in [
        (8, 4, 5, 1.0, 0.5, 44),
        (5, 3, 4, 0.5, -0.25, 45),
    ]:
        torch.manual_seed(seed)
        a = _make_matrix(rows, b_cols, b_cols)
        b = _make_matrix(b_rows, b_cols, b_cols)
        c = _make_matrix(rows, b_rows, b_rows)
        ref = alpha * (a[:, :b_cols] @ b[:b_rows, :b_cols].transpose(0, 1)) + beta * c.clone()
        got = c.clone()
        lib.triton_add_mat_blockmat_trans_f32(
            _ptr(got), _ptr(a), _ptr(b),
            rows, b_rows, got.stride(0),
            a.stride(0), 1,
            b_rows, b_cols, b.stride(0),
            ctypes.c_float(alpha), ctypes.c_float(beta), None,
        )
        torch.cuda.synchronize()
        results.append(_check(f"add_mat_blockmat_trans/{rows}x{b_rows}x{b_cols}", ref, got, atol=5e-3, rtol=2e-3))

    torch.manual_seed(46)
    k = 6
    c = _make_matrix(7, k, k)
    d = _make_matrix(k, 9, 9)
    b0 = _make_matrix(4, 5, 5)
    b1 = _make_matrix(3, 4, 4)
    alpha, beta = 1.3, 0.7
    ref0 = alpha * (c[0:4, :k] @ d[:k, 0:5]) + beta * b0.clone()
    ref1 = alpha * (c[4:7, :k] @ d[:k, 5:9]) + beta * b1.clone()
    got0 = b0.clone()
    got1 = b1.clone()
    lib.triton_block_add_mat_mat_f32(
        _ptr(got0), _ptr(c), _ptr(d),
        4, 5, got0.stride(0),
        c.stride(0), 1,
        d.stride(0), 1,
        k, ctypes.c_float(alpha), ctypes.c_float(beta), None,
    )
    lib.triton_block_add_mat_mat_f32(
        _ptr(got1), ctypes.c_void_p(c[4:, :].data_ptr()), ctypes.c_void_p(d[:, 5:].data_ptr()),
        3, 4, got1.stride(0),
        c.stride(0), 1,
        d.stride(0), 1,
        k, ctypes.c_float(alpha), ctypes.c_float(beta), None,
    )
    torch.cuda.synchronize()
    results.append(_check("block_add_mat_mat/block0", ref0, got0, atol=5e-3, rtol=2e-3))
    results.append(_check("block_add_mat_mat/block1", ref1, got1, atol=5e-3, rtol=2e-3))

    return results


def _run_batched_copy_case(lib: ctypes.CDLL) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    torch.manual_seed(47)
    shapes = [(4, 8), (3, 5), (7, 3), (2, 16)]
    srcs = [_make_matrix(r, c, c) for r, c in shapes]
    dsts = [_make_matrix(r, c, c, fill_zero=True) for r, c in shapes]
    for idx, ((rows, cols), src, dst) in enumerate(zip(shapes, srcs, dsts)):
        lib.triton_copy_from_mat_f32(_ptr(dst), _ptr(src), rows, cols, dst.stride(0), src.stride(0), None)
        torch.cuda.synchronize()
        results.append(_check(f"batched_copy_mats/{idx}/{rows}x{cols}", src, dst))
    return results


def _run_direct_hygon_cases() -> dict[str, object]:
    if not torch.cuda.is_available():
        return {"status": "skipped", "passed": 0, "failed": 1, "cases": [], "reason": "Hygon DTK torch.cuda device not available"}
    lib = _load_lib()
    cases = []
    cases.extend(_run_operator_cases())
    cases.extend(_run_blockmat_cases(lib))
    cases.extend(_run_batched_copy_case(lib))
    failed = [case for case in cases if not case["passed"]]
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
        "mat_copy_ext",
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
        "reason": f"kernel-test exited {completed.returncode}",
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
        reason = "direct Hygon mat_copy_ext cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "mat_copy_ext",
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
    (args.out_dir / "dispatch-module-summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if completed.returncode == 0 and status in {"passed", "passed_with_known_failures"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
