#!/usr/bin/env python3
"""Dispatch-test case for cudamatrix/copy_ops on Ascend NPU."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401


ROOT = Path(__file__).resolve().parents[7]
SRC_ROOT = ROOT / "src"
TRITON_ROOT = SRC_ROOT / "triton"
if str(TRITON_ROOT) not in sys.path:
    sys.path.insert(0, str(TRITON_ROOT))

from kernels.cudamatrix.copy_ops import (  # noqa: E402
    add_cols_npu,
    add_rows_npu,
    copy_col_from_mat_df_npu,
    copy_col_from_mat_fd_npu,
    copy_cols_npu,
    copy_from_sp_npu,
    copy_from_tp_npu,
    copy_from_tp_trans_npu,
    copy_low_upp_npu,
    copy_rows_from_vec_npu,
    copy_rows_npu,
    copy_upp_low_npu,
    set_zero_above_diag_npu,
    take_lower_npu,
    take_mean_npu,
    take_upper_npu,
)


MANIFEST_PATH = ROOT / "src" / "triton" / "generated" / "cudamatrix" / "triton_copy_ops_npu_rt.json"
COMPILE_SCRIPT = ROOT / "src" / "triton" / "aot" / "ascend" / "compile_npu_rt.py"
EXPECTED_KERNELS = [
    "copy_low_upp_kernel_f32",
    "copy_upp_low_kernel_f32",
    "copy_from_sp_kernel_f32",
    "copy_rows_from_vec_kernel_f32",
    "set_zero_above_diag_kernel_f32",
    "take_lower_kernel_f32",
    "take_upper_kernel_f32",
    "take_mean_kernel_f32",
    "copy_from_tp_kernel_f32",
    "copy_from_tp_trans_kernel_f32",
    "copy_col_from_mat_fd_kernel",
    "copy_col_from_mat_df_kernel",
    "copy_cols_kernel_f32",
    "copy_rows_kernel_f32",
    "add_cols_kernel_f32",
    "add_rows_kernel_f32",
]
ATOL = 1e-4
DEVICE = "npu"
PASS = 0
FAIL = 0
SHAPES = [(4, 8), (16, 32), (32, 64), (33, 33), (8, 16)]


def _check(name: str, ref_cpu: torch.Tensor, out_npu: torch.Tensor, atol: float = ATOL) -> None:
    global PASS, FAIL
    out_cpu = out_npu.cpu().float()
    ref = ref_cpu.float()
    ok = torch.allclose(ref, out_cpu, atol=atol, rtol=atol)
    diff = (out_cpu - ref).abs().max().item()
    if ok:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}: max_diff={diff:.2e}")


def _ensure_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        proc = subprocess.run(
            [sys.executable, str(COMPILE_SCRIPT), "--only", "copy_ops"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            env=os.environ.copy(),
        )
        if proc.returncode != 0:
            raise RuntimeError(
                "AOT compile failed: "
                + (proc.stderr or proc.stdout or f"exit={proc.returncode}")
            )
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"manifest missing after compile: {MANIFEST_PATH}")
    payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    kernels = payload.get("kernels", {})
    if isinstance(kernels, list):  # 3-layer npu_rt sidecar
        kernels = {k["entry_name"]: k for k in kernels}
    missing = [name for name in EXPECTED_KERNELS if name not in kernels]
    if missing:
        raise RuntimeError(f"manifest missing kernels: {missing}")
    module_so = MANIFEST_PATH.parent / "triton_copy_ops.so"
    if not module_so.exists():
        raise RuntimeError(f"3-layer npu_rt .so missing: {module_so}")
    return payload


def _run_case(rows: int, cols: int, name: str) -> None:
    torch.manual_seed(rows * cols)
    mat_cpu = torch.randn(rows, cols)
    ref = mat_cpu.clone()
    for i in range(rows):
        for j in range(i + 1, cols):
            ref[i, j] = mat_cpu[j, i]
    mat_npu = mat_cpu.clone().to(DEVICE)
    copy_low_upp_npu(mat_npu, rows, mat_npu.stride(0))
    _check(name, ref, mat_npu)


def main() -> int:
    try:
        if torch.npu.device_count() == 0:
            print("ERROR: NPU not available.")
            return 1
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1

    try:
        manifest = _ensure_manifest()
        print(f"  PASS  manifest_loaded kernels={list((manifest.get('kernels') if isinstance(manifest.get('kernels'), dict) else [k.get('entry_name') for k in manifest.get('kernels', [])]))}")
        global PASS
        PASS += 1
    except Exception as exc:
        print(f"  FAIL  manifest_check: {exc}")
        print("Results: 0/1 passed, 1 failed")
        return 1

    print("\n[shared dispatch smoke]")
    n = 8
    torch.manual_seed(n * n)
    mat_cpu = torch.randn(n, n)
    mat_npu = mat_cpu.clone().to(DEVICE)
    ref = mat_cpu.clone()
    for i in range(n):
        for j in range(i + 1, n):
            ref[i, j] = mat_cpu[j, i]
    copy_low_upp_npu(mat_npu, n, mat_npu.stride(0))
    _check("copy_low_upp 8x8", ref, mat_npu)

    mat_npu = mat_cpu.clone().to(DEVICE)
    ref = mat_cpu.clone()
    for i in range(n):
        for j in range(i):
            ref[i, j] = mat_cpu[j, i]
    copy_upp_low_npu(mat_npu, n, mat_npu.stride(0))
    _check("copy_upp_low 8x8", ref, mat_npu)

    size = n * (n + 1) // 2
    packed_cpu = torch.randn(size)
    ref = torch.zeros(n, n)
    idx = 0
    for i in range(n):
        for j in range(i + 1):
            ref[i, j] = packed_cpu[idx]
            ref[j, i] = packed_cpu[idx]
            idx += 1
    out_npu = torch.zeros(n, n, device=DEVICE)
    copy_from_sp_npu(packed_cpu.to(DEVICE), out_npu, n, n, out_npu.stride(0))
    _check("copy_from_sp 8x8", ref, out_npu)

    packed_cpu = torch.randn(size)
    ref = torch.zeros(n, n)
    idx = 0
    for i in range(n):
        for j in range(i + 1):
            ref[i, j] = packed_cpu[idx]
            idx += 1
    out_npu = torch.zeros(n, n, device=DEVICE)
    copy_from_tp_npu(out_npu, packed_cpu.to(DEVICE), n, n, out_npu.stride(0))
    _check("copy_from_tp 8x8", ref, out_npu)

    packed_cpu = torch.randn(size)
    ref = torch.zeros(n, n)
    idx = 0
    for i in range(n):
        for j in range(i + 1):
            ref[j, i] = packed_cpu[idx]
            idx += 1
    out_npu = torch.zeros(n, n, device=DEVICE)
    copy_from_tp_trans_npu(out_npu, packed_cpu.to(DEVICE), n, n, out_npu.stride(0))
    _check("copy_from_tp_trans 8x8", ref, out_npu)

    rows, cols = 8, 16
    vec_cpu = torch.randn(cols)
    ref = vec_cpu.unsqueeze(0).expand(rows, cols).clone()
    out_npu = torch.zeros(rows, cols, device=DEVICE)
    copy_rows_from_vec_npu(out_npu, vec_cpu.to(DEVICE), rows, cols, out_npu.stride(0))
    _check("copy_rows_from_vec 8x16", ref, out_npu)

    src_cpu = torch.randn(rows * 2, cols)
    indices = torch.randint(0, rows * 2, (rows,), dtype=torch.int32)
    ref = src_cpu[indices]
    out_npu = torch.zeros(rows, cols, device=DEVICE)
    copy_rows_npu(out_npu, src_cpu.to(DEVICE), indices.to(DEVICE), rows, cols,
                  out_npu.stride(0), src_cpu.stride(0))
    _check("copy_rows 8x16", ref, out_npu)

    src_cpu = torch.randn(rows, cols * 2)
    indices = torch.randint(0, cols * 2, (cols,), dtype=torch.int32)
    ref = src_cpu[:, indices]
    out_npu = torch.zeros(rows, cols, device=DEVICE)
    copy_cols_npu(out_npu, src_cpu.to(DEVICE), indices.to(DEVICE), rows, cols,
                  out_npu.stride(0), src_cpu.stride(0))
    _check("copy_cols 8x16", ref, out_npu)

    dst_cpu = torch.randn(rows, cols)
    src_cpu = torch.randn(rows * 2, cols)
    indices = torch.randint(0, rows * 2, (rows,), dtype=torch.int32)
    ref = dst_cpu.clone()
    for i in range(rows):
        ref[i] += src_cpu[indices[i]]
    dst_npu = dst_cpu.to(DEVICE)
    add_rows_npu(dst_npu, src_cpu.to(DEVICE), indices.to(DEVICE), 1.0, rows, cols,
                 dst_npu.stride(0), src_cpu.stride(0))
    _check("add_rows 8x16", ref, dst_npu)

    dst_cpu = torch.randn(rows, cols)
    src_cpu = torch.randn(rows, cols * 2)
    indices = torch.randint(0, cols * 2, (cols,), dtype=torch.int32)
    ref = dst_cpu.clone()
    for j in range(cols):
        ref[:, j] += src_cpu[:, indices[j]]
    dst_npu = dst_cpu.to(DEVICE)
    add_cols_npu(dst_npu, src_cpu.to(DEVICE), indices.to(DEVICE), rows, cols,
                 dst_npu.stride(0), src_cpu.stride(0))
    _check("add_cols 8x16", ref, dst_npu)

    mat_cpu = torch.randn(rows, cols, dtype=torch.float64)
    col = torch.randint(0, cols, ()).item()
    ref = mat_cpu[:, col].float()
    out_npu = torch.zeros(rows, dtype=torch.float32, device=DEVICE)
    copy_col_from_mat_fd_npu(out_npu, mat_cpu.to(DEVICE), col, mat_cpu.stride(0), rows)
    _check("copy_col_from_mat_fd 8x16", ref, out_npu)

    mat_cpu = torch.randn(rows, cols, dtype=torch.float32)
    col = torch.randint(0, cols, ()).item()
    ref = mat_cpu[:, col].double()
    out_npu = torch.zeros(rows, dtype=torch.float64, device=DEVICE)
    copy_col_from_mat_df_npu(out_npu, mat_cpu.to(DEVICE), col, mat_cpu.stride(0), rows)
    _check("copy_col_from_mat_df 8x16", ref, out_npu, atol=1e-3)

    mat_cpu = torch.randn(rows, rows)
    ref = torch.tril(mat_cpu)
    mat_npu = mat_cpu.clone().to(DEVICE)
    set_zero_above_diag_npu(mat_npu, rows, rows, mat_npu.stride(0))
    _check("set_zero_above_diag 8", ref, mat_npu)

    mat_cpu = torch.randn(rows, rows)
    size = rows * (rows + 1) // 2
    ref = torch.zeros(size)
    idx = 0
    for i in range(rows):
        for j in range(i + 1):
            ref[idx] = mat_cpu[i, j]
            idx += 1
    out_npu = torch.zeros(size, device=DEVICE)
    take_lower_npu(mat_cpu.to(DEVICE), out_npu, rows, mat_cpu.stride(0))
    _check("take_lower 8", ref, out_npu)

    mat_cpu = torch.randn(rows, rows)
    ref = torch.zeros(size)
    idx = 0
    for i in range(rows):
        for j in range(i, rows):
            ref[idx] = mat_cpu[i, j]
            idx += 1
    out_npu = torch.zeros(size, device=DEVICE)
    take_upper_npu(mat_cpu.to(DEVICE), out_npu, rows, mat_cpu.stride(0))
    _check("take_upper 8", ref, out_npu)

    mat_cpu = torch.randn(rows, rows)
    ref = torch.zeros(size)
    idx = 0
    for i in range(rows):
        for j in range(i + 1):
            if i == j:
                ref[idx] = mat_cpu[i, j]
            else:
                ref[idx] = (mat_cpu[i, j] + mat_cpu[j, i]) / 2.0
            idx += 1
    out_npu = torch.zeros(size, device=DEVICE)
    take_mean_npu(mat_cpu.to(DEVICE), out_npu, rows, mat_cpu.stride(0))
    _check("take_mean 8", ref, out_npu)

    print(f"\nResults: {PASS}/{PASS+FAIL} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
