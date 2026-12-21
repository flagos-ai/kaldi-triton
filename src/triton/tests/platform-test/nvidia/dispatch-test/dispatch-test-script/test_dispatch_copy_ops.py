#!/usr/bin/env python3
"""
Dispatch layer integration tests for Triton copy/index operation kernels.

Validates the EXACT calling convention used by the C++ dispatch code:
  - cu-kernels.h: cuda_copy_low_upp, cuda_copy_upp_low, cuda_copy_from_sp,
                  cuda_copy_rows_from_vec, cuda_set_zero_above_diag,
                  cuda_take_lower, cuda_take_upper, cuda_take_mean,
                  cuda_copy_from_tp, cuda_copy_from_tp_trans,
                  cuda_copy_col_from_mat_fd, cuda_copy_col_from_mat_df (f64),
                  cuda_copy_cols, cuda_add_cols, cuda_copy_rows, cuda_add_rows

Strategy:
  1. Compile triton_copy_ops.cc into a shared library
  2. Call each C function with the IDENTICAL pre-init logic as the dispatch code
  3. Compare against PyTorch CUDA (proxy for original CUDA dispatch path)

Dispatch consistency: PyTorch CUDA serves as mathematical ground truth for both
  Triton dispatch path (triton_*_f32 via AOT) and original CUDA dispatch path
  (cudaF_* functions). If Triton ≈ PyTorch, dispatch consistency holds.
  Direct path comparison is validated by Kaldi's cu-matrix-test.cc compiled
  with -DHAVE_TRITON_COPY_OPS.

Run:
  cd "$KALDI_ROOT"/src/triton
  python tests/dispatch-test/dispatch-test-script/test_dispatch_copy_ops.py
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

CC_PATH = ROOT / "generated/cudamatrix/triton_copy_ops.cc"

ATOL = 1e-4
RTOL = 1e-3

PASS = 0
FAIL = 0
FAILURES = []


def check(name, got, ref, atol=ATOL, rtol=RTOL):
    global PASS, FAIL
    got_t = got if isinstance(got, torch.Tensor) else torch.tensor([got])
    ref_t = ref if isinstance(ref, torch.Tensor) else torch.tensor([ref])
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
    return ctypes.c_void_p(t.data_ptr())


def setup_lib(lib):
    F = ctypes.c_float
    P = ctypes.c_void_p
    I = ctypes.c_int

    # copy_low_upp_f32(A, rows, stride, stream)
    lib.triton_copy_low_upp_f32.argtypes = [P, I, I, P]
    lib.triton_copy_low_upp_f32.restype  = None
    # copy_upp_low_f32(A, rows, stride, stream)
    lib.triton_copy_upp_low_f32.argtypes = [P, I, I, P]
    lib.triton_copy_upp_low_f32.restype  = None
    # copy_from_sp_f32(x, y, rows, cols, stride, stream)
    lib.triton_copy_from_sp_f32.argtypes = [P, P, I, I, I, P]
    lib.triton_copy_from_sp_f32.restype  = None
    # copy_rows_from_vec_f32(mat, v, rows, cols, stride, stream)
    lib.triton_copy_rows_from_vec_f32.argtypes = [P, P, I, I, I, P]
    lib.triton_copy_rows_from_vec_f32.restype  = None
    # set_zero_above_diag_f32(mat, rows, cols, stride, stream)
    lib.triton_set_zero_above_diag_f32.argtypes = [P, I, I, I, P]
    lib.triton_set_zero_above_diag_f32.restype  = None
    # take_lower_f32(x, y, rows, stride, stream)
    lib.triton_take_lower_f32.argtypes = [P, P, I, I, P]
    lib.triton_take_lower_f32.restype  = None
    # take_upper_f32(x, y, rows, stride, stream)
    lib.triton_take_upper_f32.argtypes = [P, P, I, I, P]
    lib.triton_take_upper_f32.restype  = None
    # take_mean_f32(x, y, rows, stride, stream)
    lib.triton_take_mean_f32.argtypes  = [P, P, I, I, P]
    lib.triton_take_mean_f32.restype   = None
    # copy_from_tp_f32(A, B, rows, cols, stride, stream)
    lib.triton_copy_from_tp_f32.argtypes = [P, P, I, I, I, P]
    lib.triton_copy_from_tp_f32.restype  = None
    # copy_from_tp_trans_f32(A, B, rows, cols, stride, stream)
    lib.triton_copy_from_tp_trans_f32.argtypes = [P, P, I, I, I, P]
    lib.triton_copy_from_tp_trans_f32.restype  = None
    # copy_col_from_mat_fd_f32(v, mat, col, mat_stride, dim, stream)
    lib.triton_copy_col_from_mat_fd_f32.argtypes = [P, P, I, I, I, P]
    lib.triton_copy_col_from_mat_fd_f32.restype  = None
    # copy_col_from_mat_df_f64(v, mat, col, mat_stride, dim, stream)
    lib.triton_copy_col_from_mat_df_f64.argtypes = [P, P, I, I, I, P]
    lib.triton_copy_col_from_mat_df_f64.restype  = None
    # copy_cols_f32(dst, src, reorder, dst_rows, dst_cols, dst_stride, src_stride, stream)
    lib.triton_copy_cols_f32.argtypes = [P, P, P, I, I, I, I, P]
    lib.triton_copy_cols_f32.restype  = None
    # add_cols_f32(dst, src, reorder, dst_rows, dst_cols, dst_stride, src_stride, stream)
    lib.triton_add_cols_f32.argtypes  = [P, P, P, I, I, I, I, P]
    lib.triton_add_cols_f32.restype   = None
    # copy_rows_f32(dst, src, reorder, dst_rows, dst_cols, dst_stride, src_stride, stream)
    lib.triton_copy_rows_f32.argtypes = [P, P, P, I, I, I, I, P]
    lib.triton_copy_rows_f32.restype  = None
    # add_rows_f32(dst, src, reorder, alpha, dst_rows, dst_cols, dst_stride, src_stride, stream)
    lib.triton_add_rows_f32.argtypes  = [P, P, P, F, I, I, I, I, P]
    lib.triton_add_rows_f32.restype   = None


# ---------------------------------------------------------------------------

def test_copy_low_upp(lib):
    print("=== [dispatch] copy_low_upp ===")
    for n in [1, 8, 32, 64]:
        A = torch.randn(n, n, device="cuda", dtype=torch.float32)
        # Make A lower-triangular with known values
        A_lo = torch.tril(A)
        ref = A_lo + A_lo.T - torch.diag(torch.diag(A_lo))
        out = A_lo.clone()
        lib.triton_copy_low_upp_f32(ptr(out), n, n, None)
        torch.cuda.synchronize()
        check(f"n={n}", out, ref)


def test_copy_upp_low(lib):
    print("=== [dispatch] copy_upp_low ===")
    for n in [1, 8, 32, 64]:
        A = torch.randn(n, n, device="cuda", dtype=torch.float32)
        A_up = torch.triu(A)
        ref = A_up + A_up.T - torch.diag(torch.diag(A_up))
        out = A_up.clone()
        lib.triton_copy_upp_low_f32(ptr(out), n, n, None)
        torch.cuda.synchronize()
        check(f"n={n}", out, ref)


def test_copy_from_sp(lib):
    print("=== [dispatch] copy_from_sp ===")
    for n in [4, 8, 32]:
        # Build a packed symmetric matrix and expected full matrix
        packed_n = n * (n + 1) // 2
        x = torch.randn(packed_n, device="cuda", dtype=torch.float32)
        # Reference: unpack
        ref = torch.zeros(n, n, device="cuda", dtype=torch.float32)
        for i in range(n):
            for j in range(n):
                if j <= i:
                    ref[i, j] = x[i * (i + 1) // 2 + j]
                else:
                    ref[i, j] = x[j * (j + 1) // 2 + i]
        y = torch.zeros(n, n, device="cuda", dtype=torch.float32)
        lib.triton_copy_from_sp_f32(ptr(x), ptr(y), n, n, n, None)
        torch.cuda.synchronize()
        check(f"n={n}", y, ref)


def test_copy_rows_from_vec(lib):
    print("=== [dispatch] copy_rows_from_vec ===")
    for rows, cols in [(4, 8), (32, 64), (64, 32)]:
        v = torch.randn(cols, device="cuda", dtype=torch.float32)
        ref = v.unsqueeze(0).expand(rows, -1).contiguous()
        mat = torch.zeros(rows, cols, device="cuda", dtype=torch.float32)
        lib.triton_copy_rows_from_vec_f32(ptr(mat), ptr(v), rows, cols, cols, None)
        torch.cuda.synchronize()
        check(f"rows={rows},cols={cols}", mat, ref)


def test_set_zero_above_diag(lib):
    print("=== [dispatch] set_zero_above_diag ===")
    for rows, cols in [(4, 4), (8, 5), (5, 8), (32, 64)]:
        mat = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        ref = mat.clone()
        for i in range(rows):
            for j in range(i + 1, cols):
                ref[i, j] = 0.0
        out = mat.clone()
        lib.triton_set_zero_above_diag_f32(ptr(out), rows, cols, cols, None)
        torch.cuda.synchronize()
        check(f"rows={rows},cols={cols}", out, ref)


def test_take_lower(lib):
    print("=== [dispatch] take_lower ===")
    for n in [4, 8, 32]:
        packed_n = n * (n + 1) // 2
        A = torch.randn(n, n, device="cuda", dtype=torch.float32)
        ref = torch.zeros(packed_n, device="cuda", dtype=torch.float32)
        for i in range(n):
            for j in range(i + 1):
                ref[i * (i + 1) // 2 + j] = A[i, j]
        y = torch.zeros(packed_n, device="cuda", dtype=torch.float32)
        lib.triton_take_lower_f32(ptr(A), ptr(y), n, n, None)
        torch.cuda.synchronize()
        check(f"n={n}", y, ref)


def test_take_upper(lib):
    print("=== [dispatch] take_upper ===")
    for n in [4, 8, 32]:
        packed_n = n * (n + 1) // 2
        A = torch.randn(n, n, device="cuda", dtype=torch.float32)
        ref = torch.zeros(packed_n, device="cuda", dtype=torch.float32)
        for i in range(n):
            for j in range(i, n):
                ref[j * (j + 1) // 2 + i] = A[i, j]
        y = torch.zeros(packed_n, device="cuda", dtype=torch.float32)
        lib.triton_take_upper_f32(ptr(A), ptr(y), n, n, None)
        torch.cuda.synchronize()
        check(f"n={n}", y, ref)


def test_take_mean(lib):
    print("=== [dispatch] take_mean ===")
    for n in [4, 8, 32]:
        packed_n = n * (n + 1) // 2
        A = torch.randn(n, n, device="cuda", dtype=torch.float32)
        ref = torch.zeros(packed_n, device="cuda", dtype=torch.float32)
        for i in range(n):
            for j in range(i, n):
                ref[j * (j + 1) // 2 + i] = 0.5 * (A[i, j] + A[j, i])
        y = torch.zeros(packed_n, device="cuda", dtype=torch.float32)
        lib.triton_take_mean_f32(ptr(A), ptr(y), n, n, None)
        torch.cuda.synchronize()
        check(f"n={n}", y, ref)


def test_copy_from_tp(lib):
    print("=== [dispatch] copy_from_tp ===")
    for n in [4, 8, 32]:
        packed_n = n * (n + 1) // 2
        B = torch.randn(packed_n, device="cuda", dtype=torch.float32)
        ref = torch.zeros(n, n, device="cuda", dtype=torch.float32)
        for i in range(n):
            for j in range(i + 1):
                ref[i, j] = B[i * (i + 1) // 2 + j]
        A = torch.zeros(n, n, device="cuda", dtype=torch.float32)
        lib.triton_copy_from_tp_f32(ptr(A), ptr(B), n, n, n, None)
        torch.cuda.synchronize()
        check(f"n={n}", A, ref)


def test_copy_from_tp_trans(lib):
    print("=== [dispatch] copy_from_tp_trans ===")
    for n in [4, 8, 32]:
        packed_n = n * (n + 1) // 2
        B = torch.randn(packed_n, device="cuda", dtype=torch.float32)
        ref = torch.zeros(n, n, device="cuda", dtype=torch.float32)
        for i in range(n):
            for j in range(i, n):
                ref[i, j] = B[j * (j + 1) // 2 + i]
        A = torch.zeros(n, n, device="cuda", dtype=torch.float32)
        lib.triton_copy_from_tp_trans_f32(ptr(A), ptr(B), n, n, n, None)
        torch.cuda.synchronize()
        check(f"n={n}", A, ref)


def test_copy_col_from_mat_fd(lib):
    print("=== [dispatch] copy_col_from_mat_fd ===")
    for rows, cols in [(8, 4), (64, 32), (100, 50)]:
        mat = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        for col in [0, cols // 2, cols - 1]:
            ref = mat[:, col].contiguous()
            v = torch.zeros(rows, device="cuda", dtype=torch.float32)
            lib.triton_copy_col_from_mat_fd_f32(ptr(v), ptr(mat), col, cols, rows, None)
            torch.cuda.synchronize()
            check(f"rows={rows},col={col}", v, ref)


def test_copy_col_from_mat_df_f64(lib):
    print("=== [dispatch] copy_col_from_mat_df_f64 ===")
    for rows, cols in [(8, 4), (64, 32), (100, 50)]:
        torch.manual_seed(42)
        mat = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        for col in [0, cols // 2, cols - 1]:
            ref = mat[:, col].double().contiguous()
            v = torch.zeros(rows, device="cuda", dtype=torch.float64)
            lib.triton_copy_col_from_mat_df_f64(ptr(v), ptr(mat), col, cols, rows, None)
            torch.cuda.synchronize()
            check(f"rows={rows},col={col}", v, ref)


def test_copy_cols(lib):
    print("=== [dispatch] copy_cols ===")
    for rows, src_cols, dst_cols in [(8, 8, 5), (32, 64, 16), (64, 32, 20)]:
        src = torch.randn(rows, src_cols, device="cuda", dtype=torch.float32)
        reorder = torch.randint(0, src_cols, (dst_cols,), dtype=torch.int32, device="cuda")
        ref = src[:, reorder]
        dst = torch.zeros(rows, dst_cols, device="cuda", dtype=torch.float32)
        lib.triton_copy_cols_f32(ptr(dst), ptr(src), ptr(reorder),
                                  rows, dst_cols, dst_cols, src_cols, None)
        torch.cuda.synchronize()
        check(f"rows={rows},dst_cols={dst_cols}", dst, ref)


def test_add_cols(lib):
    print("=== [dispatch] add_cols ===")
    for rows, src_cols, dst_cols in [(8, 8, 5), (32, 64, 16)]:
        src = torch.randn(rows, src_cols, device="cuda", dtype=torch.float32)
        reorder = torch.randint(0, src_cols, (dst_cols,), dtype=torch.int32, device="cuda")
        dst_init = torch.randn(rows, dst_cols, device="cuda", dtype=torch.float32)
        ref = dst_init + src[:, reorder]
        dst = dst_init.clone()
        lib.triton_add_cols_f32(ptr(dst), ptr(src), ptr(reorder),
                                 rows, dst_cols, dst_cols, src_cols, None)
        torch.cuda.synchronize()
        check(f"rows={rows},dst_cols={dst_cols}", dst, ref)


def test_copy_rows(lib):
    print("=== [dispatch] copy_rows ===")
    for src_rows, cols, dst_rows in [(8, 8, 5), (32, 16, 64), (64, 32, 20)]:
        src = torch.randn(src_rows, cols, device="cuda", dtype=torch.float32)
        reorder = torch.randint(0, src_rows, (dst_rows,), dtype=torch.int32, device="cuda")
        ref = src[reorder.long()]
        dst = torch.zeros(dst_rows, cols, device="cuda", dtype=torch.float32)
        lib.triton_copy_rows_f32(ptr(dst), ptr(src), ptr(reorder),
                                  dst_rows, cols, cols, cols, None)
        torch.cuda.synchronize()
        check(f"dst_rows={dst_rows},cols={cols}", dst, ref)


def test_add_rows(lib):
    print("=== [dispatch] add_rows ===")
    for src_rows, cols, dst_rows, alpha in [(8, 8, 5, 1.0), (32, 16, 10, 0.5), (64, 32, 20, 2.0)]:
        src = torch.randn(src_rows, cols, device="cuda", dtype=torch.float32)
        reorder = torch.randint(0, src_rows, (dst_rows,), dtype=torch.int32, device="cuda")
        dst_init = torch.randn(dst_rows, cols, device="cuda", dtype=torch.float32)
        ref = dst_init + alpha * src[reorder.long()]
        dst = dst_init.clone()
        lib.triton_add_rows_f32(ptr(dst), ptr(src), ptr(reorder), alpha,
                                 dst_rows, cols, cols, cols, None)
        torch.cuda.synchronize()
        check(f"dst_rows={dst_rows},cols={cols},alpha={alpha}", dst, ref)


# ---------------------------------------------------------------------------
# kaldi_compat dispatch tests (from C++ UnitTestCuMatrixCopyRows* etc.)
# ---------------------------------------------------------------------------

def test_copy_rows_from_vec_kaldi_compat(lib):
    """
    UnitTestCuMatrixCopyRowsFromVec: num_rows=100-355, num_cols=128 or 256.
    """
    print("=== [dispatch] copy_rows_from_vec kaldi_compat_large ===")
    for rows, cols in [(150, 128), (255, 256), (200, 128), (300, 256)]:
        v = torch.randn(cols, device="cuda", dtype=torch.float32)
        ref = v.unsqueeze(0).expand(rows, -1).contiguous()
        mat = torch.zeros(rows, cols, device="cuda", dtype=torch.float32)
        lib.triton_copy_rows_from_vec_f32(ptr(mat), ptr(v), rows, cols, cols, None)
        torch.cuda.synchronize()
        check(f"kaldi_compat_rows={rows},cols={cols}", mat, ref)


def test_copy_rows_kaldi_compat_sentinel(lib):
    """
    UnitTestCuMatrixCopyRows: index -1 (sentinel) means zero-fill destination row.
    """
    print("=== [dispatch] copy_rows kaldi_compat sentinel ===")
    for src_rows, cols, dst_rows in [(20, 32, 15), (50, 64, 30), (100, 32, 50)]:
        src = torch.randn(src_rows, cols, device="cuda", dtype=torch.float32)
        reorder = torch.randint(0, src_rows, (dst_rows,), dtype=torch.int32, device="cuda")
        reorder[::3] = -1  # sentinel: zero-fill
        ref = torch.zeros(dst_rows, cols, device="cuda", dtype=torch.float32)
        for i in range(dst_rows):
            idx = reorder[i].item()
            if idx >= 0:
                ref[i] = src[idx]
        dst = torch.zeros(dst_rows, cols, device="cuda", dtype=torch.float32)
        lib.triton_copy_rows_f32(ptr(dst), ptr(src), ptr(reorder),
                                  dst_rows, cols, cols, cols, None)
        torch.cuda.synchronize()
        check(f"copy_rows_sentinel_src={src_rows},dst={dst_rows}", dst, ref)


def test_copy_cols_kaldi_compat_sentinel(lib):
    """
    UnitTestCuMatrixCopyCols: index -1 means zero-fill destination column.
    """
    print("=== [dispatch] copy_cols kaldi_compat sentinel ===")
    for rows, src_cols, dst_cols in [(30, 20, 15), (50, 40, 25), (100, 50, 30)]:
        src = torch.randn(rows, src_cols, device="cuda", dtype=torch.float32)
        reorder = torch.randint(0, src_cols, (dst_cols,), dtype=torch.int32, device="cuda")
        reorder[::3] = -1  # sentinel: zero-fill
        ref = torch.zeros(rows, dst_cols, device="cuda", dtype=torch.float32)
        for j in range(dst_cols):
            idx = reorder[j].item()
            if idx >= 0:
                ref[:, j] = src[:, idx]
        dst = torch.zeros(rows, dst_cols, device="cuda", dtype=torch.float32)
        lib.triton_copy_cols_f32(ptr(dst), ptr(src), ptr(reorder),
                                  rows, dst_cols, dst_cols, src_cols, None)
        torch.cuda.synchronize()
        check(f"copy_cols_sentinel_rows={rows},src={src_cols},dst={dst_cols}", dst, ref)


def test_add_rows_kaldi_compat_sentinel(lib):
    """
    UnitTestCuMatrixAddRows: index -1 means skip (add nothing to destination row).
    """
    print("=== [dispatch] add_rows kaldi_compat sentinel ===")
    alpha = 1.0
    for src_rows, cols, dst_rows in [(20, 32, 15), (50, 64, 30), (100, 32, 50)]:
        src = torch.randn(src_rows, cols, device="cuda", dtype=torch.float32)
        reorder = torch.randint(0, src_rows, (dst_rows,), dtype=torch.int32, device="cuda")
        reorder[::4] = -1  # sentinel: skip
        dst_init = torch.randn(dst_rows, cols, device="cuda", dtype=torch.float32)
        ref = dst_init.clone()
        for i in range(dst_rows):
            idx = reorder[i].item()
            if idx >= 0:
                ref[i] = ref[i] + alpha * src[idx]
        dst = dst_init.clone()
        lib.triton_add_rows_f32(ptr(dst), ptr(src), ptr(reorder), alpha,
                                 dst_rows, cols, cols, cols, None)
        torch.cuda.synchronize()
        check(f"add_rows_sentinel_src={src_rows},dst={dst_rows}", dst, ref)


def test_add_cols_kaldi_compat_sentinel(lib):
    """
    UnitTestCuMatrixAddCols: index -1 means skip (add nothing to destination column).
    """
    print("=== [dispatch] add_cols kaldi_compat sentinel ===")
    for rows, src_cols, dst_cols in [(30, 20, 15), (50, 40, 25), (100, 50, 30)]:
        src = torch.randn(rows, src_cols, device="cuda", dtype=torch.float32)
        reorder = torch.randint(0, src_cols, (dst_cols,), dtype=torch.int32, device="cuda")
        reorder[::4] = -1  # sentinel: skip
        dst_init = torch.randn(rows, dst_cols, device="cuda", dtype=torch.float32)
        ref = dst_init.clone()
        for j in range(dst_cols):
            idx = reorder[j].item()
            if idx >= 0:
                ref[:, j] = ref[:, j] + src[:, idx]
        dst = dst_init.clone()
        lib.triton_add_cols_f32(ptr(dst), ptr(src), ptr(reorder),
                                 rows, dst_cols, dst_cols, src_cols, None)
        torch.cuda.synchronize()
        check(f"add_cols_sentinel_rows={rows},src={src_cols},dst={dst_cols}", dst, ref)


def main():
    if not torch.cuda.is_available():
        print("SKIP: no CUDA device")
        return

    lib = LIB
    setup_lib(lib)

    test_copy_low_upp(lib)
    test_copy_upp_low(lib)
    test_copy_from_sp(lib)
    test_copy_rows_from_vec(lib)
    test_set_zero_above_diag(lib)
    test_take_lower(lib)
    test_take_upper(lib)
    test_take_mean(lib)
    test_copy_from_tp(lib)
    test_copy_from_tp_trans(lib)
    test_copy_col_from_mat_fd(lib)
    test_copy_col_from_mat_df_f64(lib)
    test_copy_cols(lib)
    test_add_cols(lib)
    test_copy_rows(lib)
    test_add_rows(lib)
    test_copy_rows_from_vec_kaldi_compat(lib)
    test_copy_rows_kaldi_compat_sentinel(lib)
    test_copy_cols_kaldi_compat_sentinel(lib)
    test_add_rows_kaldi_compat_sentinel(lib)
    test_add_cols_kaldi_compat_sentinel(lib)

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
