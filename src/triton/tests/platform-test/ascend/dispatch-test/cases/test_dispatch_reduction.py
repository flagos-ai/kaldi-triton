#!/usr/bin/env python3
"""Dispatch-test case for cudamatrix/reduction on Ascend NPU.

This module now validates the Triton manifest and launcher cache `.so`
artifacts produced by the Ascend AOT flow, then executes the shared wrappers
that dispatch through those compiled launchers.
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

from kernels.cudamatrix.reduction import (  # noqa: E402
    add_col_sum_mat_npu,
    add_row_sum_mat_npu,
    max_mat_cols_npu,
    min_mat_cols_npu,
    sum_mat_cols_npu,
    vec_max_npu,
    vec_min_npu,
    vec_sum_npu,
)


MANIFEST_PATH = ROOT / "src" / "triton" / "generated" / "cudamatrix" / "triton_reduction_npu_rt.json"
EXPECTED_KERNELS = [
    # npu_rt sidecar entry names (JIT kernel function names).
    "sum_mat_cols_kernel_f32",
    "max_mat_cols_kernel_f32",
    "min_mat_cols_kernel_f32",
    "vec_min_kernel_f32",
    "vec_max_kernel_f32",
]

# Full ABI surface of triton_reduction.so.  add_row_sum_mat / add_col_sum_mat /
# vec_sum are host-CPU-backed ABI fns (D2H + double-precision accumulation +
# H2D, per the npu_rt specs): exported triton_* symbols with no npubin entry.
EXPECTED_ABI_SYMBOLS = [
    "triton_sum_mat_cols_f32",
    "triton_max_mat_cols_f32",
    "triton_min_mat_cols_f32",
    "triton_vec_min_f32",
    "triton_vec_max_f32",
    "triton_add_row_sum_mat_f32",
    "triton_add_col_sum_mat_f32",
    "triton_vec_sum_f32",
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
    if payload.get("module") != "reduction":
        FAIL += 1
        print(f"  FAIL  manifest_module_mismatch: {payload.get('module')!r}")
        return
    module_so = MANIFEST_PATH.parent / "triton_reduction.so"
    if not module_so.exists():
        FAIL += 1
        print(f"  FAIL  npu_rt_so_missing: {module_so}")
        return
    # ABI completeness: every expected triton_* entry point must be exported
    # by the 3-layer npu_rt .so (the sidecar lists npubin variants, and some
    # ABI functions share a kernel, so symbol presence is the real contract).
    kernels = payload.get("kernels", [])
    if isinstance(kernels, list):
        entry_names = {k["entry_name"] for k in kernels}
    else:
        entry_names = set(kernels)
    missing_entries = [k for k in EXPECTED_KERNELS if k not in entry_names]
    if missing_entries:
        FAIL += 1
        print(f"  FAIL  manifest_kernels_missing: {missing_entries}")
        return
    import ctypes
    lib = ctypes.CDLL(str(module_so))
    missing = [name for name in EXPECTED_ABI_SYMBOLS if not hasattr(lib, name)]
    if missing:
        FAIL += 1
        print(f"  FAIL  npu_rt_symbols_missing: {missing}")
        return
    PASS += 1
    print(f"  PASS  manifest_loaded kernels={len(EXPECTED_KERNELS)} abi={len(EXPECTED_ABI_SYMBOLS)}")


def _smoke_shared_dispatch() -> None:
    print("\n[shared dispatch smoke]")
    rows, cols = 8, 16
    torch.manual_seed(rows * cols)
    mat_cpu = torch.randn(rows, cols)
    mat_npu = mat_cpu.to(DEVICE)
    out_sum = torch.zeros(rows, device=DEVICE)
    sum_mat_cols_npu(out_sum, mat_npu, rows, cols)
    _check("shared_sum_mat_cols 8x16", mat_cpu.sum(dim=1), out_sum)
    out_max = torch.full((rows,), float("-inf"), device=DEVICE)
    max_mat_cols_npu(out_max, mat_npu, rows, cols)
    _check("shared_max_mat_cols 8x16", mat_cpu.max(dim=1).values, out_max)
    out_min = torch.full((rows,), float("inf"), device=DEVICE)
    min_mat_cols_npu(out_min, mat_npu, rows, cols)
    _check("shared_min_mat_cols 8x16", mat_cpu.min(dim=1).values, out_min)
    out_row = torch.randn(cols).to(DEVICE)
    ref_row = out_row.cpu().float() + mat_cpu.sum(dim=0)
    add_row_sum_mat_npu(out_row, mat_npu, 1.0, 1.0)
    _check("shared_add_row_sum_mat 8x16", ref_row, out_row)
    out_col = torch.randn(rows).to(DEVICE)
    ref_col = out_col.cpu().float() + mat_cpu.sum(dim=1) * 2.0
    add_col_sum_mat_npu(out_col, mat_npu, 2.0, 1.0)
    _check("shared_add_col_sum_mat 8x16", ref_col, out_col)
    vec_cpu = torch.randn(33)
    vec_npu = vec_cpu.to(DEVICE)
    _check("shared_vec_sum 33", vec_cpu.sum().view(1), vec_sum_npu(vec_npu).view(1))
    _check("shared_vec_min 33", vec_cpu.min().view(1), vec_min_npu(vec_npu).view(1))
    _check("shared_vec_max 33", vec_cpu.max().view(1), vec_max_npu(vec_npu).view(1))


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

    _smoke_shared_dispatch()

    print(f"\nResults: {PASS}/{PASS+FAIL} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
