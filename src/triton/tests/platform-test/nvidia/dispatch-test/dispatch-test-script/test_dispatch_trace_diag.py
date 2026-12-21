#!/usr/bin/env python3
"""
Dispatch layer integration tests for Triton trace and diagonal kernels.

Validates the EXACT calling convention used by the C++ dispatch code:
  - cu-kernels.h : cuda_trace_mat_mat_trans, cuda_add_diag_mat_mat_MN/MNT/MTN,
                   cuda_set_diag, cuda_set_diag_packed, cuda_add_diag_packed,
                   cuda_scale_diag_packed, cuda_vec_copy_diag_from_packed
  - cu-matrix.cc : TraceMatMat (kNoTrans) via TritonTraceMat<float>

Strategy:
  1. Compile triton_trace_diag.cc into a shared library
  2. Call each C function with the IDENTICAL pre-init logic as the dispatch code
  3. Compare against PyTorch CUDA (proxy for original CUDA dispatch path)

Dispatch consistency: PyTorch CUDA serves as mathematical ground truth for both
  Triton dispatch path (triton_*_f32 via AOT) and original CUDA dispatch path
  (cudaF_* functions). If Triton ≈ PyTorch, dispatch consistency holds.
  Direct path comparison is validated by Kaldi's cu-matrix-test.cc compiled
  with -DHAVE_TRITON_TRACE_AND_DIAG.

Pre-init conventions:
  trace_mat_mat_trans : result[0] must be zeroed   → t.zero_()  (kSetZero in C++)
  trace_mat_mat       : result[0] must be zeroed   → t.zero_()
  Others              : no pre-init needed

Run:
  cd "$KALDI_ROOT"/src/triton
  python tests/dispatch-test/dispatch-test-script/test_dispatch_trace_diag.py
"""

import sys
import os
import ctypes
from pathlib import Path

import torch

ROOT        = Path(__file__).parents[5]
GENERATED    = ROOT / "generated" / "cudamatrix"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parents[1]))
from aot_loader import compile_so, load_lib

CC_PATH = ROOT / "generated/cudamatrix/triton_trace_diag.cc"

ATOL = 1e-4
RTOL = 1e-3

PASS = 0
FAIL = 0
FAILURES = []


def check(name, got, ref, atol=ATOL, rtol=RTOL):
    global PASS, FAIL
    got_t = got if isinstance(got, torch.Tensor) else torch.tensor(got)
    ref_t = ref if isinstance(ref, torch.Tensor) else torch.tensor(ref)
    if torch.allclose(got_t.float(), ref_t.float(), atol=atol, rtol=rtol):
        print(f"  PASS  {name}")
        PASS += 1
    else:
        diff = (got_t.float() - ref_t.float()).abs().max().item()
        print(f"  FAIL  {name}  max_diff={diff:.2e}")
        FAIL += 1
        FAILURES.append(name)


LIB = load_lib(compile_so(CC_PATH))


def ptr(t):
    """Return ctypes void pointer to tensor data."""
    return ctypes.c_void_p(t.data_ptr())


def setup_lib(lib):
    """Set argtypes for all functions."""
    F = ctypes.c_float
    P = ctypes.c_void_p
    I = ctypes.c_int

    # trace_mat_mat_trans_f32(result, A, B, rows, cols, A_stride, B_stride, stream)
    lib.triton_trace_mat_mat_trans_f32.argtypes = [P, P, P, I, I, I, I, P]
    lib.triton_trace_mat_mat_trans_f32.restype  = None
    # trace_mat_mat_f32(result, A, B, A_rows, A_cols, A_stride, B_stride, stream)
    lib.triton_trace_mat_mat_f32.argtypes = [P, P, P, I, I, I, I, P]
    lib.triton_trace_mat_mat_f32.restype  = None
    # add_diag_mat_mat_MNT_f32(v, M, N, alpha, beta, rows, cols, M_stride, N_stride, stream)
    lib.triton_add_diag_mat_mat_MNT_f32.argtypes = [P, P, P, F, F, I, I, I, I, P]
    lib.triton_add_diag_mat_mat_MNT_f32.restype  = None
    # add_diag_mat_mat_MTN_f32(v, M, N, alpha, beta, cols, rows, M_stride, N_stride, stream)
    lib.triton_add_diag_mat_mat_MTN_f32.argtypes = [P, P, P, F, F, I, I, I, I, P]
    lib.triton_add_diag_mat_mat_MTN_f32.restype  = None
    # add_diag_mat_mat_MN_f32(v, M, N, alpha, beta, cols, rows, M_stride, N_stride, stream)
    lib.triton_add_diag_mat_mat_MN_f32.argtypes  = [P, P, P, F, F, I, I, I, I, P]
    lib.triton_add_diag_mat_mat_MN_f32.restype   = None
    # set_diag_f32(mat, value, rows, cols, stride, stream)
    lib.triton_set_diag_f32.argtypes = [P, F, I, I, I, P]
    lib.triton_set_diag_f32.restype  = None
    # set_diag_packed_f32(mat, value, dim, stream)
    lib.triton_set_diag_packed_f32.argtypes = [P, F, I, P]
    lib.triton_set_diag_packed_f32.restype  = None
    # add_diag_packed_f32(mat, value, dim, stream)
    lib.triton_add_diag_packed_f32.argtypes = [P, F, I, P]
    lib.triton_add_diag_packed_f32.restype  = None
    # scale_diag_packed_f32(mat, value, dim, stream)
    lib.triton_scale_diag_packed_f32.argtypes = [P, F, I, P]
    lib.triton_scale_diag_packed_f32.restype  = None
    # vec_copy_diag_from_packed_f32(dst, src, dim, stream)
    lib.triton_vec_copy_diag_from_packed_f32.argtypes = [P, P, I, P]
    lib.triton_vec_copy_diag_from_packed_f32.restype  = None


def test_trace_mat_mat_trans(lib):
    print("=== [dispatch] trace_mat_mat_trans ===")
    for rows, cols in [(1, 1), (7, 13), (64, 64), (128, 256)]:
        A = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        B = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        ref = (A * B).sum().item()
        # Dispatch pre-init: result zeroed (kSetZero)
        result = torch.zeros(1, device="cuda", dtype=torch.float32)
        lib.triton_trace_mat_mat_trans_f32(
            ptr(result), ptr(A), ptr(B),
            rows, cols, cols, cols, None)
        torch.cuda.synchronize()
        check(f"rows={rows},cols={cols}", result[0].item(), ref)


def test_trace_mat_mat(lib):
    print("=== [dispatch] trace_mat_mat ===")
    for n in [1, 8, 32, 64]:
        A = torch.randn(n, n, device="cuda", dtype=torch.float32)
        B = torch.randn(n, n, device="cuda", dtype=torch.float32)
        ref = torch.trace(A @ B).item()
        # Dispatch pre-init: result zeroed (kSetZero)
        result = torch.zeros(1, device="cuda", dtype=torch.float32)
        lib.triton_trace_mat_mat_f32(
            ptr(result), ptr(A), ptr(B),
            n, n, n, n, None)
        torch.cuda.synchronize()
        check(f"n={n}", result[0].item(), ref)


def test_add_diag_mat_mat_MNT(lib):
    print("=== [dispatch] add_diag_mat_mat_MNT ===")
    for rows, cols in [(8, 16), (64, 128), (100, 50)]:
        M = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        N = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        v = torch.randn(rows, device="cuda", dtype=torch.float32)
        alpha, beta = 0.5, 2.0
        ref = alpha * (M * N).sum(dim=1) + beta * v
        v_out = v.clone()
        lib.triton_add_diag_mat_mat_MNT_f32(
            ptr(v_out), ptr(M), ptr(N),
            alpha, beta, rows, cols, cols, cols, None)
        torch.cuda.synchronize()
        check(f"rows={rows},cols={cols}", v_out, ref)


def test_add_diag_mat_mat_MTN(lib):
    print("=== [dispatch] add_diag_mat_mat_MTN ===")
    for rows, cols in [(8, 16), (64, 128), (100, 50)]:
        M = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        N = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        v = torch.randn(cols, device="cuda", dtype=torch.float32)
        alpha, beta = 1.5, 0.5
        ref = alpha * (M * N).sum(dim=0) + beta * v
        v_out = v.clone()
        lib.triton_add_diag_mat_mat_MTN_f32(
            ptr(v_out), ptr(M), ptr(N),
            alpha, beta, cols, rows, cols, cols, None)
        torch.cuda.synchronize()
        check(f"rows={rows},cols={cols}", v_out, ref)


def test_add_diag_mat_mat_MN(lib):
    print("=== [dispatch] add_diag_mat_mat_MN ===")
    for rows, cols in [(8, 16), (64, 128)]:
        # CUDA _add_diag_mat_mat_MN computes diag(M * N), where M is
        # [cols x rows], N is [rows x cols], and the output length is cols.
        M = torch.randn(cols, rows, device="cuda", dtype=torch.float32)
        N = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        v = torch.randn(cols, device="cuda", dtype=torch.float32)
        alpha, beta = 2.0, 1.0
        ref = alpha * (M.t() * N).sum(dim=0) + beta * v
        v_out = v.clone()
        lib.triton_add_diag_mat_mat_MN_f32(
            ptr(v_out), ptr(M), ptr(N),
            alpha, beta, cols, rows, rows, cols, None)
        torch.cuda.synchronize()
        check(f"rows={rows},cols={cols}", v_out, ref)


def test_set_diag(lib):
    print("=== [dispatch] set_diag ===")
    for rows, cols, val in [(4, 4, 1.0), (8, 5, -2.0), (5, 8, 3.0), (64, 64, 0.5)]:
        mat = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        ref = mat.clone()
        min_dim = min(rows, cols)
        ref[torch.arange(min_dim), torch.arange(min_dim)] = val
        mat_out = mat.clone()
        lib.triton_set_diag_f32(ptr(mat_out), val, rows, cols, cols, None)
        torch.cuda.synchronize()
        check(f"rows={rows},cols={cols}", mat_out, ref)


def test_set_diag_packed(lib):
    print("=== [dispatch] set_diag_packed ===")
    for dim, val in [(4, 1.0), (8, -0.5), (16, 2.0)]:
        n = dim * (dim + 1) // 2
        packed = torch.randn(n, device="cuda", dtype=torch.float32)
        ref = packed.clone()
        for i in range(dim):
            ref[(i + 1) * (i + 2) // 2 - 1] = val
        packed_out = packed.clone()
        lib.triton_set_diag_packed_f32(ptr(packed_out), val, dim, None)
        torch.cuda.synchronize()
        check(f"dim={dim}", packed_out, ref)


def test_add_diag_packed(lib):
    print("=== [dispatch] add_diag_packed ===")
    for dim, val in [(4, 0.1), (8, -1.0), (16, 0.5)]:
        n = dim * (dim + 1) // 2
        packed = torch.randn(n, device="cuda", dtype=torch.float32)
        ref = packed.clone()
        for i in range(dim):
            ref[(i + 1) * (i + 2) // 2 - 1] += val
        packed_out = packed.clone()
        lib.triton_add_diag_packed_f32(ptr(packed_out), val, dim, None)
        torch.cuda.synchronize()
        check(f"dim={dim}", packed_out, ref)


def test_scale_diag_packed(lib):
    print("=== [dispatch] scale_diag_packed ===")
    for dim, val in [(4, 2.0), (8, 0.5), (16, -1.0)]:
        n = dim * (dim + 1) // 2
        packed = torch.randn(n, device="cuda", dtype=torch.float32)
        ref = packed.clone()
        for i in range(dim):
            ref[(i + 1) * (i + 2) // 2 - 1] *= val
        packed_out = packed.clone()
        lib.triton_scale_diag_packed_f32(ptr(packed_out), val, dim, None)
        torch.cuda.synchronize()
        check(f"dim={dim}", packed_out, ref)


def test_vec_copy_diag_from_packed(lib):
    print("=== [dispatch] vec_copy_diag_from_packed ===")
    for dim in [4, 8, 16, 64]:
        n = dim * (dim + 1) // 2
        src = torch.randn(n, device="cuda", dtype=torch.float32)
        ref = torch.zeros(dim, device="cuda", dtype=torch.float32)
        for i in range(dim):
            ref[i] = src[(i + 1) * (i + 2) // 2 - 1]
        dst = torch.zeros(dim, device="cuda", dtype=torch.float32)
        lib.triton_vec_copy_diag_from_packed_f32(ptr(dst), ptr(src), dim, None)
        torch.cuda.synchronize()
        check(f"dim={dim}", dst, ref)


# ---------------------------------------------------------------------------
# kaldi_compat dispatch tests (from C++ cu-matrix-test.cc / cu-vector-test.cc)
# ---------------------------------------------------------------------------

def test_trace_mat_mat_kaldi_compat_large_bias(lib):
    """
    UnitTestCuMatrixTraceMatMat: n=100-300 range, A.Add(0.1) bias pattern.
    Verifies dispatch with biased matrices at large sizes.
    """
    print("=== [kaldi_compat dispatch] trace_mat_mat large+bias ===")
    for n in [150, 200, 250, 300]:
        A = torch.randn(n, n, device="cuda", dtype=torch.float32) + 0.1
        B = torch.randn(n, n, device="cuda", dtype=torch.float32) + 0.1
        ref = torch.trace(A @ B).item()
        result = torch.zeros(1, device="cuda", dtype=torch.float32)
        lib.triton_trace_mat_mat_f32(
            ptr(result), ptr(A), ptr(B),
            n, n, n, n, None)
        torch.cuda.synchronize()
        check(f"trace_mat_mat_kaldi_compat_n={n}", result[0].item(), ref, atol=1e-2, rtol=1e-2)


def test_trace_mat_mat_trans_kaldi_compat_large_bias(lib):
    """
    UnitTestCuMatrixTraceMatMat (trans mode): n=100-300 range, A.Add(0.1) bias.
    """
    print("=== [kaldi_compat dispatch] trace_mat_mat_trans large+bias ===")
    for n in [150, 200, 250, 300]:
        A = torch.randn(n, n, device="cuda", dtype=torch.float32) + 0.1
        B = torch.randn(n, n, device="cuda", dtype=torch.float32) + 0.1
        ref = (A * B).sum().item()
        result = torch.zeros(1, device="cuda", dtype=torch.float32)
        lib.triton_trace_mat_mat_trans_f32(
            ptr(result), ptr(A), ptr(B),
            n, n, n, n, None)
        torch.cuda.synchronize()
        check(f"trace_mat_mat_trans_kaldi_compat_n={n}", result[0].item(), ref, atol=1e-2, rtol=1e-2)


def test_vec_copy_diag_from_packed_kaldi_compat_large(lib):
    """
    CuVectorUnitTestCopyDiagFromPacked: N=100+Rand()%255 → 100-355 range.
    """
    print("=== [kaldi_compat dispatch] vec_copy_diag_from_packed large ===")
    for dim in [150, 200, 250, 300, 355]:
        n = dim * (dim + 1) // 2
        src = torch.randn(n, device="cuda", dtype=torch.float32)
        ref = torch.zeros(dim, device="cuda", dtype=torch.float32)
        for i in range(dim):
            ref[i] = src[(i + 1) * (i + 2) // 2 - 1]
        dst = torch.zeros(dim, device="cuda", dtype=torch.float32)
        lib.triton_vec_copy_diag_from_packed_f32(ptr(dst), ptr(src), dim, None)
        torch.cuda.synchronize()
        check(f"vec_copy_diag_from_packed_kaldi_compat_dim={dim}", dst, ref)


def main():
    if not torch.cuda.is_available():
        print("SKIP: no CUDA device")
        return

    lib = LIB
    setup_lib(lib)

    test_trace_mat_mat_trans(lib)
    test_trace_mat_mat(lib)
    test_add_diag_mat_mat_MNT(lib)
    test_add_diag_mat_mat_MTN(lib)
    test_add_diag_mat_mat_MN(lib)
    test_set_diag(lib)
    test_set_diag_packed(lib)
    test_add_diag_packed(lib)
    test_scale_diag_packed(lib)
    test_vec_copy_diag_from_packed(lib)

    print(f"\n{'='*40}")
    print("Kaldi-compat dispatch tests")
    print(f"{'='*40}")
    test_trace_mat_mat_kaldi_compat_large_bias(lib)
    test_trace_mat_mat_trans_kaldi_compat_large_bias(lib)
    test_vec_copy_diag_from_packed_kaldi_compat_large(lib)

    print(f"\n{'='*40}")
    print(f"Results: {PASS} passed, {FAIL} failed")
    if FAILURES:
        print("Failed tests:")
        for f in FAILURES:
            print(f"  {f}")
        sys.exit(1)
    else:
        print("All dispatch tests passed.")


if __name__ == "__main__":
    main()
