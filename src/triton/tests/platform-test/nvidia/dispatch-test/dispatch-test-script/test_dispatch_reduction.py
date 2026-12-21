#!/usr/bin/env python3
"""
Dispatch layer unit tests for Triton reduction kernels.

Validates the EXACT calling convention used by the C++ dispatch code:
  - cu-kernels.h : cuda_sum/max/min_mat_cols, cuda_add_row/col_sum_mat
  - cu-vector.cc : CuVectorBase::Sum/Min/Max  (via TritonVecSum/Min/Max helpers)

Strategy:
  1. Compile triton_reduction.cc into a shared library
  2. Call each C function with the IDENTICAL pre-init logic as the dispatch code
  3. Compare against PyTorch CUDA reference

Pre-init conventions replicated from cu-vector.cc:
  vec_sum : cudaMemset(result, 0, 4)                    → t.zero_()
  vec_min : cudaMemcpy(result, &+INF, 4, H2D)           → t.fill_(+inf)
  vec_max : cudaMemcpy(result, &-INF, 4, H2D)           → t.fill_(-inf)

Matrix reductions (cu-kernels.h): NO pre-init required - kernel initialises
result internally. cuda_sum/max/min_mat_cols write one value per input row;
CuMatrixBase::{Sum,Max,Min} then reduces that row-vector on the caller side.
Tests use torch.empty() (uninitialised) to verify this.

Run:
  cd "$KALDI_ROOT"/src/triton
  python tests/dispatch-test/dispatch-test-script/test_dispatch_reduction.py
"""

import sys
import os
import math
import ctypes
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1]))
from aot_loader import compile_so, load_lib

ROOT     = Path(__file__).parents[5]
CC_PATH  = ROOT / "generated" / "cudamatrix" / "triton_reduction.cc"

ATOL = 1e-4
RTOL = 1e-3

PASS = 0
FAIL = 0
FAILURES = []


# ---------------------------------------------------------------------------
# Load shared library & declare signatures
# ---------------------------------------------------------------------------

def _bind_signatures(lib):
    """Attach argtypes/restype to each AOT C function."""

    VP = ctypes.c_void_p
    I  = ctypes.c_int
    F  = ctypes.c_float

    # triton_sum_mat_cols_f32(result, mat, rows, cols, mat_stride, stream)
    lib.triton_sum_mat_cols_f32.restype  = None
    lib.triton_sum_mat_cols_f32.argtypes = [VP, VP, I, I, I, VP]

    # triton_max_mat_cols_f32(result, mat, rows, cols, mat_stride, stream)
    lib.triton_max_mat_cols_f32.restype  = None
    lib.triton_max_mat_cols_f32.argtypes = [VP, VP, I, I, I, VP]

    # triton_min_mat_cols_f32(result, mat, rows, cols, mat_stride, stream)
    lib.triton_min_mat_cols_f32.restype  = None
    lib.triton_min_mat_cols_f32.argtypes = [VP, VP, I, I, I, VP]

    # triton_add_row_sum_mat_f32(result, mat, alpha, beta, rows, cols, stride, stream)
    lib.triton_add_row_sum_mat_f32.restype  = None
    lib.triton_add_row_sum_mat_f32.argtypes = [VP, VP, F, F, I, I, I, VP]

    # triton_add_col_sum_mat_f32(result, mat, alpha, beta, rows, cols, stride, stream)
    lib.triton_add_col_sum_mat_f32.restype  = None
    lib.triton_add_col_sum_mat_f32.argtypes = [VP, VP, F, F, I, I, I, VP]

    # triton_vec_sum_f32(result, vec, dim, stream)
    lib.triton_vec_sum_f32.restype  = None
    lib.triton_vec_sum_f32.argtypes = [VP, VP, I, VP]

    # triton_vec_min_f32(result, vec, dim, stream)
    lib.triton_vec_min_f32.restype  = None
    lib.triton_vec_min_f32.argtypes = [VP, VP, I, VP]

    # triton_vec_max_f32(result, vec, dim, stream)
    lib.triton_vec_max_f32.restype  = None
    lib.triton_vec_max_f32.argtypes = [VP, VP, I, VP]

    return lib

LIB = _bind_signatures(load_lib(compile_so(CC_PATH)))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def gptr(t):
    """GPU data pointer as ctypes void*."""
    return ctypes.c_void_p(t.data_ptr())


def check(name, ref, got, atol=ATOL, rtol=RTOL):
    global PASS, FAIL
    ok = torch.allclose(ref.cpu().float(), got.cpu().float(), atol=atol, rtol=rtol)
    if ok:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        d = (ref.cpu().float() - got.cpu().float()).abs()
        msg = f"max_diff={d.max():.4e}  mean_diff={d.mean():.4e}"
        FAIL += 1
        FAILURES.append(f"{name}: {msg}")
        print(f"  FAIL  {name}: {msg}")


# ---------------------------------------------------------------------------
# Matrix reduction tests  (dispatch in cu-kernels.h — no pre-init)
# ---------------------------------------------------------------------------

def test_sum_mat_cols():
    """
    cu-kernels.h dispatch:
        triton_sum_mat_cols_f32(result, mat, d.rows, d.cols, d.stride, nullptr)
    No pre-init: kernel writes result[i] = sum(mat[i,:]) unconditionally.
    result is torch.empty (uninitialised) to confirm kernel initialises.
    """
    print("\n[cuda_sum_mat_cols → triton_sum_mat_cols_f32]  (no pre-init)")
    cases = [(8,16), (64,128), (512,256), (33,33), (1,64), (64,1)]
    for r, c in cases:
        mat = torch.randn(r, c, device="cuda")
        ref = mat.cpu().sum(dim=1)                          # CPU reference
        res = torch.empty(r, device="cuda")                 # uninitialised
        LIB.triton_sum_mat_cols_f32(gptr(res), gptr(mat), r, c, mat.stride(0), None)
        torch.cuda.synchronize()
        check(f"sum_mat_cols({r}x{c})", ref, res)


def test_max_mat_cols():
    """
    cu-kernels.h dispatch:
        triton_max_mat_cols_f32(result, mat, d.rows, d.cols, d.stride, nullptr)
    No pre-init: kernel initialises result internally to -INF before reducing.
    """
    print("\n[cuda_max_mat_cols → triton_max_mat_cols_f32]  (no pre-init)")
    cases = [(8,16), (64,128), (512,256), (33,33), (1,64), (64,1)]
    for r, c in cases:
        mat = torch.randn(r, c, device="cuda")
        ref = mat.cpu().max(dim=1).values                   # CPU reference
        res = torch.empty(r, device="cuda")                 # uninitialised
        LIB.triton_max_mat_cols_f32(gptr(res), gptr(mat), r, c, mat.stride(0), None)
        torch.cuda.synchronize()
        check(f"max_mat_cols({r}x{c})", ref, res)


def test_min_mat_cols():
    """
    cu-kernels.h dispatch:
        triton_min_mat_cols_f32(result, mat, d.rows, d.cols, d.stride, nullptr)
    No pre-init: kernel initialises result internally to +INF before reducing.
    """
    print("\n[cuda_min_mat_cols → triton_min_mat_cols_f32]  (no pre-init)")
    cases = [(8,16), (64,128), (512,256), (33,33), (1,64), (64,1)]
    for r, c in cases:
        mat = torch.randn(r, c, device="cuda")
        ref = mat.cpu().min(dim=1).values                   # CPU reference
        res = torch.empty(r, device="cuda")                 # uninitialised
        LIB.triton_min_mat_cols_f32(gptr(res), gptr(mat), r, c, mat.stride(0), None)
        torch.cuda.synchronize()
        check(f"min_mat_cols({r}x{c})", ref, res)


def test_add_row_sum_mat():
    """
    cu-kernels.h dispatch:
        triton_add_row_sum_mat_f32(result, mat, alpha, beta, rows, cols, stride, nullptr)
    No pre-init: result[j] = alpha*sum(mat[:,j]) + beta*result[j].
    """
    print("\n[cuda_add_row_sum_mat → triton_add_row_sum_mat_f32]  (no pre-init)")
    cases = [
        (64, 64,  1.0, 0.0),
        (64, 64,  2.5, 0.7),
        (256,512, 1.0, 1.0),
        (33, 33, -1.0, 0.5),
        (1,  64,  1.0, 0.0),
    ]
    for r, c, alpha, beta in cases:
        mat    = torch.randn(r, c, device="cuda")
        result = torch.randn(c, device="cuda")
        ref    = alpha * mat.cpu().sum(dim=0) + beta * result.cpu()  # CPU reference
        res    = result.clone()
        LIB.triton_add_row_sum_mat_f32(
            gptr(res), gptr(mat), alpha, beta, r, c, mat.stride(0), None)
        torch.cuda.synchronize()
        check(f"add_row_sum_mat({r}x{c},a={alpha},b={beta})", ref, res)


def test_add_col_sum_mat():
    """
    cu-kernels.h dispatch:
        triton_add_col_sum_mat_f32(result, mat, alpha, beta, rows, cols, stride, nullptr)
    No pre-init: result[i] = alpha*sum(mat[i,:]) + beta*result[i].
    """
    print("\n[cuda_add_col_sum_mat → triton_add_col_sum_mat_f32]  (no pre-init)")
    cases = [
        (64, 64,  1.0, 0.0),
        (64, 64,  2.0, 0.5),
        (256,512, 1.0, 1.0),
        (33, 33, -1.0, 0.3),
        (64,  1,  1.0, 0.0),
    ]
    for r, c, alpha, beta in cases:
        mat    = torch.randn(r, c, device="cuda")
        result = torch.randn(r, device="cuda")
        ref    = alpha * mat.cpu().sum(dim=1) + beta * result.cpu()  # CPU reference
        res    = result.clone()
        LIB.triton_add_col_sum_mat_f32(
            gptr(res), gptr(mat), alpha, beta, r, c, mat.stride(0), None)
        torch.cuda.synchronize()
        check(f"add_col_sum_mat({r}x{c},a={alpha},b={beta})", ref, res)


# ---------------------------------------------------------------------------
# Vector reduction tests  (dispatch in cu-vector.cc — pre-init required)
# ---------------------------------------------------------------------------

def test_vec_sum():
    """
    cu-vector.cc TritonVecSum dispatch:
        cudaMemset(out, 0, sizeof(float))    → out.zero_()
        triton_vec_sum_f32(out, data, dim, nullptr)
    Kernel does result[0] += sum(vec), so pre-init to 0 is required.
    """
    print("\n[CuVectorBase::Sum → TritonVecSum → triton_vec_sum_f32]")
    print("  Pre-init: cudaMemset(result, 0, 4)  [replicated via t.zero_()]")
    cases = [4096, 10000, 1009, 1, 65536]
    for n in cases:
        v   = torch.randn(n, device="cuda")
        ref = v.cpu().sum()                      # CPU reference
        res = torch.empty(1, device="cuda")
        res.zero_()                              # cudaMemset(out, 0, sizeof(float))
        LIB.triton_vec_sum_f32(gptr(res), gptr(v), n, None)
        torch.cuda.synchronize()
        check(f"vec_sum(n={n})", ref.unsqueeze(0), res,
              atol=ATOL * math.sqrt(n), rtol=RTOL)


def test_vec_min():
    """
    cu-vector.cc TritonVecMin dispatch:
        cudaMemcpy(out, &pos_inf, sizeof(float), H2D)  → out.fill_(+inf)
        triton_vec_min_f32(out, data, dim, nullptr)
    Kernel does result[0] = min(result[0], vec[...]), so pre-init to +INF required.
    """
    print("\n[CuVectorBase::Min → TritonVecMin → triton_vec_min_f32]")
    print("  Pre-init: cudaMemcpy(result, &+INF, 4, H2D)  [replicated via t.fill_(inf)]")
    cases = [4096, 10000, 1009, 1, 65536]
    for n in cases:
        v   = torch.randn(n, device="cuda")
        ref = v.cpu().min()                      # CPU reference
        res = torch.empty(1, device="cuda")
        res.fill_(math.inf)                      # cudaMemcpy(out, &pos_inf, H2D)
        LIB.triton_vec_min_f32(gptr(res), gptr(v), n, None)
        torch.cuda.synchronize()
        check(f"vec_min(n={n})", ref.unsqueeze(0), res)


def test_vec_max():
    """
    cu-vector.cc TritonVecMax dispatch:
        cudaMemcpy(out, &neg_inf, sizeof(float), H2D)  → out.fill_(-inf)
        triton_vec_max_f32(out, data, dim, nullptr)
    Kernel does result[0] = max(result[0], vec[...]), so pre-init to -INF required.
    """
    print("\n[CuVectorBase::Max → TritonVecMax → triton_vec_max_f32]")
    print("  Pre-init: cudaMemcpy(result, &-INF, 4, H2D)  [replicated via t.fill_(-inf)]")
    cases = [4096, 10000, 1009, 1, 65536]
    for n in cases:
        v   = torch.randn(n, device="cuda")
        ref = v.cpu().max()                      # CPU reference
        res = torch.empty(1, device="cuda")
        res.fill_(-math.inf)                     # cudaMemcpy(out, &neg_inf, H2D)
        LIB.triton_vec_max_f32(gptr(res), gptr(v), n, None)
        torch.cuda.synchronize()
        check(f"vec_max(n={n})", ref.unsqueeze(0), res)


# ---------------------------------------------------------------------------
# kaldi_compat dispatch tests (from C++ cu-vector-test.cc)
# ---------------------------------------------------------------------------

def test_add_row_sum_mat_kaldi_compat():
    """
    UnitTestCuVectorAddRowSumMat: 4321x19 and 1000x990 shapes,
    alpha=10.0143432, beta=43.4321.
    """
    print("\n[add_row_sum_mat kaldi_compat: 4321x19 and 1000x990]")
    alpha, beta = 10.0143432, 43.4321
    for r, c in [(4321, 19), (1000, 990)]:
        mat    = torch.randn(r, c, device="cuda")
        result = torch.randn(c, device="cuda")
        ref    = alpha * mat.cpu().sum(dim=0) + beta * result.cpu()  # CPU reference
        res    = result.clone()
        LIB.triton_add_row_sum_mat_f32(
            gptr(res), gptr(mat), alpha, beta, r, c, mat.stride(0), None)
        torch.cuda.synchronize()
        check(f"add_row_sum_mat_kaldi_compat({r}x{c})", ref, res)


def test_add_col_sum_mat_kaldi_compat():
    """
    UnitTestCuVectorAddColSumMat: 4321x19 and 1000x990 shapes,
    alpha=10.0143432, beta=43.4321.
    """
    print("\n[add_col_sum_mat kaldi_compat: 4321x19 and 1000x990]")
    alpha, beta = 10.0143432, 43.4321
    for r, c in [(4321, 19), (1000, 990)]:
        mat    = torch.randn(r, c, device="cuda")
        result = torch.randn(r, device="cuda")
        ref    = alpha * mat.cpu().sum(dim=1) + beta * result.cpu()  # CPU reference
        res    = result.clone()
        LIB.triton_add_col_sum_mat_f32(
            gptr(res), gptr(mat), alpha, beta, r, c, mat.stride(0), None)
        torch.cuda.synchronize()
        check(f"add_col_sum_mat_kaldi_compat({r}x{c})", ref, res)


def test_vec_sum_kaldi_compat_fill_ones():
    """
    UnitTestCuVectorSum: fill with 1.0, verify sum == dim (accuracy test).
    """
    print("\n[vec_sum kaldi_compat: fill 1.0, sum==dim]")
    for n in [1000, 4096, 12000]:
        v   = torch.ones(n, device="cuda")
        ref = torch.tensor([float(n)])
        res = torch.empty(1, device="cuda")
        res.zero_()
        LIB.triton_vec_sum_f32(gptr(res), gptr(v), n, None)
        torch.cuda.synchronize()
        check(f"vec_sum_kaldi_compat_fill_ones(n={n})", ref, res,
              atol=float(n) * 1e-5, rtol=0.0)


def test_vec_min_kaldi_compat_large():
    """CuVectorUnitTestMin: power-of-2 dims up to 65536."""
    print("\n[vec_min kaldi_compat: large power-of-2 dims]")
    for n in [4096, 16384, 65536]:
        v   = torch.randn(n, device="cuda")
        ref = v.cpu().min()                      # CPU reference
        res = torch.empty(1, device="cuda")
        res.fill_(math.inf)
        LIB.triton_vec_min_f32(gptr(res), gptr(v), n, None)
        torch.cuda.synchronize()
        check(f"vec_min_kaldi_compat(n={n})", ref.unsqueeze(0), res)


def test_vec_max_kaldi_compat_large():
    """CuVectorUnitTestMax: power-of-2 dims up to 65536."""
    print("\n[vec_max kaldi_compat: large power-of-2 dims]")
    for n in [4096, 16384, 65536]:
        v   = torch.randn(n, device="cuda")
        ref = v.cpu().max()                      # CPU reference
        res = torch.empty(1, device="cuda")
        res.fill_(-math.inf)
        LIB.triton_vec_max_f32(gptr(res), gptr(v), n, None)
        torch.cuda.synchronize()
        check(f"vec_max_kaldi_compat(n={n})", ref.unsqueeze(0), res)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available.")
        sys.exit(1)

    print(f"Running dispatch tests on: {torch.cuda.get_device_name(0)}")
    print(f"Reference: PyTorch CPU operations (backend-independent math ground truth)")
    print(f"Dispatch convention: replicates cu-kernels.h and cu-vector.cc")

    print("\n" + "="*60)
    print("Matrix reductions  [cu-kernels.h dispatch, no pre-init]")
    print("="*60)
    test_sum_mat_cols()
    test_max_mat_cols()
    test_min_mat_cols()
    test_add_row_sum_mat()
    test_add_col_sum_mat()

    print("\n" + "="*60)
    print("Vector reductions  [cu-vector.cc dispatch, pre-init required]")
    print("="*60)
    test_vec_sum()
    test_vec_min()
    test_vec_max()

    print("\n" + "="*60)
    print("Kaldi-compat large-size tests  [cu-vector-test.cc patterns]")
    print("="*60)
    test_add_row_sum_mat_kaldi_compat()
    test_add_col_sum_mat_kaldi_compat()
    test_vec_sum_kaldi_compat_fill_ones()
    test_vec_min_kaldi_compat_large()
    test_vec_max_kaldi_compat_large()

    total = PASS + FAIL
    print("\n" + "="*60)
    print(f"Results: {PASS}/{total} passed,  {FAIL}/{total} failed")
    print("="*60)

    if FAIL:
        print("\nFailed tests:")
        for f in FAILURES:
            print(f"  {f}")
        sys.exit(1)
    else:
        print("All dispatch tests passed!")
        sys.exit(0)


if __name__ == "__main__":
    main()
