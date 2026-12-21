#!/usr/bin/env python3
"""Dispatch-test case for cudamatrix/vec_rowcol on Ascend NPU.

The Ascend AOT path for this module emits a Triton manifest plus per-kernel
launcher cache `.so` files. This test validates those artifacts, then executes
the shared Python wrappers, which in turn dispatch through the compiled
launchers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401


ROOT = Path(__file__).resolve().parents[7]
SRC_ROOT = ROOT / "src"
TRITON_ROOT = SRC_ROOT / "triton"
if str(TRITON_ROOT) not in sys.path:
    sys.path.insert(0, str(TRITON_ROOT))

from kernels.cudamatrix.vec_rowcol import (  # noqa: E402
    add_mat_diag_vec_npu,
    add_vec_to_cols_npu,
    add_vec_to_rows_npu,
    add_vec_vec_npu,
    div_rows_vec_npu,
    mul_cols_vec_npu,
    mul_rows_group_mat_npu,
    mul_rows_vec_npu,
    replace_value_npu,
    vec_mul_elements_npu,
)


MANIFEST_PATH = ROOT / "src" / "triton" / "generated" / "cudamatrix" / "triton_vec_rowcol_npu_rt.json"
EXPECTED_KERNELS = [
    "mul_cols_vec_kernel_f32",
    "mul_rows_vec_kernel_f32",
    "div_rows_vec_kernel_f32",
    "add_vec_to_cols_kernel_f32",
    "add_vec_to_rows_kernel_f32",
    "add_mat_diag_vec_kernel_f32",
    "mul_rows_group_mat_kernel_f32",
    "vec_mul_elements_kernel_f32",
    "add_vec_vec_kernel_f32",
    "replace_value_kernel_f32",
]

ATOL = 1e-4
DEVICE = "npu"
PASS = 0
FAIL = 0
SHAPES = [(4, 8), (32, 64), (128, 256), (33, 33), (1, 16)]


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


def _check_manifest() -> None:
    global PASS, FAIL
    if not MANIFEST_PATH.exists():
        FAIL += 1
        print(f"  FAIL  manifest_missing: {MANIFEST_PATH}")
        return
    payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    kernels = payload.get("kernels", {})
    if isinstance(kernels, list):  # 3-layer npu_rt sidecar
        kernels = {k["entry_name"]: k for k in kernels}
    missing = [name for name in EXPECTED_KERNELS if name not in kernels]
    if missing:
        FAIL += 1
        print(f"  FAIL  manifest_missing_kernels: {missing}")
        return
    missing_so = []
    for name in EXPECTED_KERNELS:
        info = kernels[name]
        so_path = Path(str(info.get("so_path") or info.get("artifact") or ""))
        if not so_path.exists():
            missing_so.append((name, so_path))
    if missing_so:
        FAIL += 1
        print("  FAIL  manifest_missing_so: " + ", ".join(f"{name}->{path}" for name, path in missing_so))
        return
    PASS += 1
    print(f"  PASS  manifest_loaded kernels={len(EXPECTED_KERNELS)}")


def _test_smoke() -> None:
    print("\n[shared dispatch smoke]")
    rows, cols = 8, 16
    torch.manual_seed(rows * cols)
    mat_cpu = torch.randn(rows, cols)
    mat_npu = mat_cpu.clone().to(DEVICE)
    scale_cols_cpu = torch.randn(cols).abs() + 0.1
    scale_rows_cpu = torch.randn(rows).abs() + 0.1

    ref = mat_cpu * scale_cols_cpu.unsqueeze(0)
    mul_cols_vec_npu(mat_npu, scale_cols_cpu.to(DEVICE), rows, cols, cols)
    _check("mul_cols_vec 8x16", ref, mat_npu)

    mat_npu = mat_cpu.clone().to(DEVICE)
    ref = mat_cpu * scale_rows_cpu.unsqueeze(1)
    mul_rows_vec_npu(mat_npu, scale_rows_cpu.to(DEVICE), rows, cols, cols)
    _check("mul_rows_vec 8x16", ref, mat_npu)

    mat_npu = mat_cpu.clone().to(DEVICE)
    vec_cpu = torch.randn(rows).abs() + 1e-3
    ref = mat_cpu / vec_cpu.unsqueeze(1)
    div_rows_vec_npu(mat_npu, vec_cpu.to(DEVICE), rows, cols, cols)
    _check("div_rows_vec 8x16", ref, mat_npu)

    mat_npu = mat_cpu.clone().to(DEVICE)
    col_cpu = torch.randn(rows)
    ref = mat_cpu + 0.5 * col_cpu.unsqueeze(1)
    add_vec_to_cols_npu(mat_npu, col_cpu.to(DEVICE), rows, cols, cols, 0.5, 1.0)
    _check("add_vec_to_cols 8x16", ref, mat_npu)

    mat_npu = mat_cpu.clone().to(DEVICE)
    row_cpu = torch.randn(cols)
    ref = mat_cpu + 2.0 * row_cpu.unsqueeze(0)
    add_vec_to_rows_npu(mat_npu, row_cpu.to(DEVICE), rows, cols, cols, 2.0, 1.0)
    _check("add_vec_to_rows 8x16", ref, mat_npu)

    mat_npu = mat_cpu.clone().to(DEVICE)
    mat2_cpu = torch.randn(rows, cols)
    vec_cpu = torch.randn(cols)
    ref = 0.5 * vec_cpu.unsqueeze(0) * mat2_cpu + mat_cpu
    add_mat_diag_vec_npu(mat_npu, mat2_cpu.to(DEVICE), vec_cpu.to(DEVICE), rows, cols, cols, cols, 0.5, 1.0)
    _check("add_mat_diag_vec 8x16", ref, mat_npu)

    group_size = 4
    group_cols = (cols + group_size - 1) // group_size
    mat_npu = mat_cpu.clone().to(DEVICE)
    x_cpu = torch.randn(rows, group_cols)
    ref = mat_cpu.clone()
    for j in range(cols):
        ref[:, j] *= x_cpu[:, j // group_size]
    mul_rows_group_mat_npu(mat_npu, x_cpu.to(DEVICE), rows, cols, cols, group_cols, group_size)
    _check("mul_rows_group_mat 8x16", ref, mat_npu)

    a_cpu = torch.randn(33)
    b_cpu = torch.randn(33)
    a_npu = a_cpu.clone().to(DEVICE)
    vec_mul_elements_npu(a_npu, b_cpu.to(DEVICE), 33)
    _check("vec_mul_elements 33", a_cpu * b_cpu, a_npu)

    v_cpu = torch.randn(33)
    v_npu = v_cpu.clone().to(DEVICE)
    x_cpu = torch.randn(33)
    y_cpu = torch.randn(33)
    add_vec_vec_npu(v_npu, x_cpu.to(DEVICE), y_cpu.to(DEVICE), 33, 1.0, 1.0)
    _check("add_vec_vec 33", x_cpu * y_cpu + v_cpu, v_npu)

    x_cpu = torch.randn(33)
    x_cpu[0] = 2.0
    x_cpu[10] = 2.0
    x_npu = x_cpu.clone().to(DEVICE)
    replace_value_npu(x_npu, 33, 2.0, -2.0)
    _check("replace_value 33", torch.where(x_cpu == 2.0, torch.tensor(-2.0), x_cpu), x_npu)


def main() -> int:
    try:
        if torch.npu.device_count() == 0:
            print("ERROR: NPU not available.")
            return 1
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1

    _check_manifest()
    if FAIL:
        print(f"\nResults: {PASS}/{PASS+FAIL} passed, {FAIL} failed")
        return 1

    _test_smoke()

    print(f"\nResults: {PASS}/{PASS+FAIL} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
