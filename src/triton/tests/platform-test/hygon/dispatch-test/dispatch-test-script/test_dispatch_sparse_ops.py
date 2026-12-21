#!/usr/bin/env python3
"""Hygon dispatch-test module for cudamatrix/sparse_ops."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
GENERATED = TRITON_ROOT / "generated" / "cudamatrix"
DEFAULT_PYTHON = Path(os.environ.get("KERNEL_TEST_HYGON_PYTHON", sys.executable))
ATOL = 2e-3
RTOL = 2e-3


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


def _dense_to_csr_gpu(mat_np, device: str = "cuda"):
    rows, cols = mat_np.shape
    row_ptr = [0]
    col_idx = []
    vals = []
    for r in range(rows):
        for c in range(cols):
            if mat_np[r, c] != 0.0:
                col_idx.append(c)
                vals.append(mat_np[r, c])
        row_ptr.append(len(col_idx))
    rp = torch.tensor(row_ptr, dtype=torch.int32, device=device)
    ci = torch.tensor(col_idx, dtype=torch.int32, device=device)
    sv = torch.tensor(vals, dtype=torch.float32, device=device)
    return rp, ci, sv


def _make_sparse_gpu(rows: int, cols: int, density: float, seed: int, device: str = "cuda"):
    np.random.seed(seed)
    mask = (np.random.rand(rows, cols) < density).astype(np.float32)
    vals = np.random.randn(rows, cols).astype(np.float32) * mask
    rp, ci, sv = _dense_to_csr_gpu(vals, device)
    dense = torch.tensor(vals, dtype=torch.float32, device=device)
    return dense, rp, ci, sv


def _compute_out_row_ptr(row_indexes, in_rp_cpu, device: str = "cuda"):
    out_ptr = [0]
    for idx in row_indexes:
        length = int(in_rp_cpu[idx + 1]) - int(in_rp_cpu[idx])
        out_ptr.append(out_ptr[-1] + length)
    return torch.tensor(out_ptr, dtype=torch.int32, device=device)


def _csr_to_dense_np(row_ptr_cpu, col_idx_cpu, val_cpu, num_rows, num_cols):
    mat = np.zeros((num_rows, num_cols), dtype=np.float32)
    for i in range(num_rows):
        for k in range(int(row_ptr_cpu[i]), int(row_ptr_cpu[i + 1])):
            mat[i, int(col_idx_cpu[k])] = float(val_cpu[k])
    return mat


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(GENERATED / "triton_sparse_ops.so"), mode=ctypes.RTLD_GLOBAL)
    vp = ctypes.c_void_p
    i32 = ctypes.c_int
    f32 = ctypes.c_float
    lib.triton_copy_from_smat_f32.argtypes = [vp, i32, i32, i32, vp, vp, vp, vp]
    lib.triton_copy_from_smat_trans_f32.argtypes = [vp, i32, i32, i32, vp, vp, vp, vp]
    lib.triton_add_smat_f32.argtypes = [vp, i32, i32, i32, f32, vp, vp, vp, vp]
    lib.triton_add_smat_trans_f32.argtypes = [vp, i32, i32, i32, f32, vp, vp, vp, vp]
    lib.triton_trace_mat_smat_f32.argtypes = [vp, i32, i32, i32, vp, vp, vp, vp, vp]
    lib.triton_trace_mat_smat_trans_f32.argtypes = [vp, i32, i32, i32, vp, vp, vp, vp, vp]
    lib.triton_select_rows_f32.argtypes = [vp, vp, vp, vp, i32, vp, vp, vp, vp]
    for name in [
        "triton_copy_from_smat_f32",
        "triton_copy_from_smat_trans_f32",
        "triton_add_smat_f32",
        "triton_add_smat_trans_f32",
        "triton_trace_mat_smat_f32",
        "triton_trace_mat_smat_trans_f32",
        "triton_select_rows_f32",
    ]:
        getattr(lib, name).restype = None
    return lib


def _check(name: str, got: torch.Tensor, ref: torch.Tensor) -> dict[str, object]:
    got_cpu = got.detach().cpu().float()
    ref_cpu = ref.detach().cpu().float()
    diff = (got_cpu - ref_cpu).abs()
    passed = torch.allclose(got_cpu, ref_cpu, atol=ATOL, rtol=RTOL)
    return {
        "name": name,
        "passed": bool(passed),
        "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
        "atol": ATOL,
        "rtol": RTOL,
    }


def _run_direct_hygon_cases() -> dict[str, object]:
    if not torch.cuda.is_available():
        return {"status": "skipped", "passed": 0, "failed": 1, "cases": [], "reason": "Hygon DTK torch.cuda device not available"}

    lib = _load_lib()
    cases: list[dict[str, object]] = []

    for rows, cols, density, seed in [
        (8, 8, 0.4, 1),
        (16, 6, 0.3, 2),
        (4, 32, 0.2, 3),
        (1, 12, 0.5, 4),
        (32, 32, 0.25, 5),
        (8, 8, 0.5, 6),
    ]:
        smat_ref, rp, ci, sv = _make_sparse_gpu(rows, cols, density, seed)
        mat = torch.zeros(rows, cols, dtype=torch.float32, device="cuda")
        lib.triton_copy_from_smat_f32(_ptr(mat), rows, cols, cols, _ptr(rp), _ptr(ci), _ptr(sv), None)
        torch.cuda.synchronize()
        cases.append(_check(f"copy_from_smat/{rows}x{cols}/d={density}", mat, smat_ref))

    for smat_rows, smat_cols, density, seed in [
        (8, 8, 0.4, 10),
        (4, 10, 0.3, 11),
        (16, 6, 0.2, 12),
        (1, 8, 0.5, 13),
        (6, 12, 0.3, 14),
        (12, 4, 0.4, 15),
    ]:
        smat_ref, rp, ci, sv = _make_sparse_gpu(smat_rows, smat_cols, density, seed)
        mat = torch.zeros(smat_cols, smat_rows, dtype=torch.float32, device="cuda")
        lib.triton_copy_from_smat_trans_f32(_ptr(mat), smat_rows, smat_cols, smat_rows, _ptr(rp), _ptr(ci), _ptr(sv), None)
        torch.cuda.synchronize()
        cases.append(_check(f"copy_from_smat_trans/{smat_rows}x{smat_cols}", mat, smat_ref.T.contiguous()))

    for rows, cols, density, alpha, seed in [
        (8, 8, 0.4, 1.0, 20),
        (8, 8, 0.3, 2.5, 21),
        (10, 6, 0.4, -1.0, 22),
        (6, 10, 0.5, 0.0, 23),
        (4, 4, 0.5, 0.75, 24),
        (16, 8, 0.2, 3.0, 25),
    ]:
        smat_ref, rp, ci, sv = _make_sparse_gpu(rows, cols, density, seed)
        base = torch.randn(rows, cols, dtype=torch.float32, device="cuda")
        mat = base.clone()
        lib.triton_add_smat_f32(_ptr(mat), rows, cols, cols, ctypes.c_float(alpha), _ptr(rp), _ptr(ci), _ptr(sv), None)
        torch.cuda.synchronize()
        cases.append(_check(f"add_smat/{rows}x{cols}/alpha={alpha}", mat, base + alpha * smat_ref))

    for smat_rows, smat_cols, density, alpha, seed in [
        (8, 8, 0.4, 1.0, 30),
        (4, 10, 0.3, 0.5, 31),
        (16, 6, 0.2, -2.0, 32),
        (4, 4, 0.0, 1.0, 33),
        (6, 8, 0.4, 1.0, 34),
        (8, 4, 0.3, -0.5, 35),
    ]:
        smat_ref, rp, ci, sv = _make_sparse_gpu(smat_rows, smat_cols, density, seed)
        base = torch.randn(smat_cols, smat_rows, dtype=torch.float32, device="cuda")
        mat = base.clone()
        lib.triton_add_smat_trans_f32(_ptr(mat), smat_rows, smat_cols, smat_rows, ctypes.c_float(alpha), _ptr(rp), _ptr(ci), _ptr(sv), None)
        torch.cuda.synchronize()
        cases.append(_check(f"add_smat_trans/{smat_rows}x{smat_cols}/alpha={alpha}", mat, base + alpha * smat_ref.T.contiguous()))

    for smat_rows, smat_cols, density, seed in [
        (8, 8, 0.4, 40),
        (4, 10, 0.3, 41),
        (10, 4, 0.3, 42),
        (1, 6, 0.5, 43),
        (6, 6, 0.3, 44),
        (12, 8, 0.2, 45),
    ]:
        smat_ref, rp, ci, sv = _make_sparse_gpu(smat_rows, smat_cols, density, seed)
        nnz = int(sv.shape[0])
        mat = torch.randn(smat_cols, smat_rows, dtype=torch.float32, device="cuda")
        tvec = torch.zeros(max(nnz, 1), dtype=torch.float32, device="cuda")
        lib.triton_trace_mat_smat_f32(_ptr(mat), smat_rows, smat_cols, smat_rows, _ptr(rp), _ptr(ci), _ptr(sv), _ptr(tvec), None)
        torch.cuda.synchronize()
        got = tvec[:nnz].sum().reshape(1) if nnz else torch.zeros(1, dtype=torch.float32)
        ref = (mat * smat_ref.T).sum().reshape(1).detach().cpu()
        cases.append(_check(f"trace_mat_smat/{smat_rows}x{smat_cols}", got, ref))

    for smat_rows, smat_cols, density, seed in [
        (8, 8, 0.4, 50),
        (10, 4, 0.3, 51),
        (4, 12, 0.3, 52),
        (1, 8, 0.5, 53),
        (6, 6, 0.3, 54),
        (8, 16, 0.2, 55),
    ]:
        smat_ref, rp, ci, sv = _make_sparse_gpu(smat_rows, smat_cols, density, seed)
        nnz = int(sv.shape[0])
        mat = torch.randn(smat_rows, smat_cols, dtype=torch.float32, device="cuda")
        tvec = torch.zeros(max(nnz, 1), dtype=torch.float32, device="cuda")
        lib.triton_trace_mat_smat_trans_f32(_ptr(mat), smat_rows, smat_cols, smat_cols, _ptr(rp), _ptr(ci), _ptr(sv), _ptr(tvec), None)
        torch.cuda.synchronize()
        got = tvec[:nnz].sum().reshape(1) if nnz else torch.zeros(1, dtype=torch.float32)
        ref = (mat * smat_ref).sum().reshape(1).detach().cpu()
        cases.append(_check(f"trace_mat_smat_trans/{smat_rows}x{smat_cols}", got, ref))

    for in_rows, cols, density, row_indexes, seed in [
        (10, 8, 0.3, [1, 3, 5, 7], 60),
        (6, 6, 0.5, [4], 61),
        (5, 8, 0.3, [0, 1, 2, 3, 4], 62),
        (8, 10, 0.4, [0, 2, 6], 63),
        (4, 6, 0.0, [0, 2], 64),
        (12, 5, 0.3, [0, 4, 8, 11], 65),
    ]:
        np.random.seed(seed)
        in_mat = (np.random.rand(in_rows, cols) < density).astype(np.float32) * np.random.randn(in_rows, cols).astype(np.float32)
        in_rp, in_ci, in_sv = _dense_to_csr_gpu(in_mat)
        row_idx_t = torch.tensor(row_indexes, dtype=torch.int32, device="cuda")
        out_rp = _compute_out_row_ptr(row_indexes, in_rp.cpu().numpy())
        out_nnz = int(out_rp[-1].item())
        out_ci = torch.empty(max(out_nnz, 1), dtype=torch.int32, device="cuda")
        out_sv = torch.empty(max(out_nnz, 1), dtype=torch.float32, device="cuda")
        lib.triton_select_rows_f32(_ptr(out_rp), _ptr(out_ci), _ptr(out_sv), _ptr(row_idx_t), len(row_indexes), _ptr(in_rp), _ptr(in_ci), _ptr(in_sv), None)
        torch.cuda.synchronize()
        out_mat = _csr_to_dense_np(out_rp.cpu().numpy(), out_ci.cpu().numpy(), out_sv.cpu().numpy(), len(row_indexes), cols)
        ref_mat = torch.tensor(in_mat[row_indexes, :], dtype=torch.float32)
        cases.append(_check(f"select_rows/{in_rows}x{cols}/{row_indexes}", torch.tensor(out_mat, dtype=torch.float32), ref_mat))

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
        "sparse_ops",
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
        reason = "direct Hygon sparse_ops cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "sparse_ops",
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
