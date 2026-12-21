#!/usr/bin/env python3
"""
Dispatch layer integration tests for Triton BlockMat kernels.

Tests the 3 BlockMat kernels that use Dispatch-layer loop calling:
  - add_mat_blockmat (non-transposed)
  - add_mat_blockmat_trans (transposed)
  - block_add_mat_mat

Strategy:
  1. Compile triton_mat_copy_ext.cc into a shared library
  2. Simulate the Dispatch layer loop logic in Python
  3. Compare against PyTorch CUDA reference implementation

Run:
  cd "$KALDI_ROOT"/src/triton
  python tests/dispatch-test/dispatch-test-script/test_dispatch_blockmat.py
"""

import sys
import ctypes
from pathlib import Path

import torch

ROOT = Path(__file__).parents[5]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parents[1]))
from aot_loader import compile_so, load_lib

CC_PATH = ROOT / "generated/cudamatrix/triton_mat_copy_ext.cc"

ATOL = 5e-3  # Relaxed tolerance for GEMM operations (Triton may have slight numerical differences)
RTOL = 1e-3

PASS = 0
FAIL = 0
FAILURES = []


def check(name, got, ref, atol=ATOL):
    global PASS, FAIL
    got_t = got if isinstance(got, torch.Tensor) else torch.tensor([got])
    ref_t = ref if isinstance(ref, torch.Tensor) else torch.tensor([ref])
    if torch.allclose(got_t.float(), ref_t.float(), atol=atol, rtol=RTOL):
        print(f"  PASS  {name}")
        PASS += 1
    else:
        diff = (got_t.float() - ref_t.float()).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
        print(f"  FAIL  {name} (max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f})")
        FAIL += 1
        FAILURES.append(name)


def ptr(t):
    return ctypes.c_void_p(t.data_ptr())


def setup_lib(lib):
    """Call all _init() functions and bind signatures."""
    VP = ctypes.c_void_p
    I = ctypes.c_int
    F = ctypes.c_float

    # triton_add_mat_blockmat_f32(C, A, B, C_rows, C_cols, C_stride,
    #                             A_row_stride, A_col_stride,
    #                             B_rows, B_cols, B_stride,
    #                             alpha, beta, stream)
    lib.triton_add_mat_blockmat_f32.restype = None
    lib.triton_add_mat_blockmat_f32.argtypes = [VP, VP, VP, I, I, I, I, I, I, I, I, F, F, VP]

    # triton_add_mat_blockmat_trans_f32(C, A, B, C_rows, C_cols, C_stride,
    #                                   A_row_stride, A_col_stride,
    #                                   B_rows, B_cols, B_stride,
    #                                   alpha, beta, stream)
    lib.triton_add_mat_blockmat_trans_f32.restype = None
    lib.triton_add_mat_blockmat_trans_f32.argtypes = [VP, VP, VP, I, I, I, I, I, I, I, I, F, F, VP]

    # triton_block_add_mat_mat_f32(B, C, D, B_rows, B_cols, B_stride,
    #                              C_row_stride, C_col_stride,
    #                              D_row_stride, D_col_stride,
    #                              K, alpha, beta, stream)
    lib.triton_block_add_mat_mat_f32.restype = None
    lib.triton_block_add_mat_mat_f32.argtypes = [VP, VP, VP, I, I, I, I, I, I, I, I, F, F, VP]

    lib.triton_add_mat_blockmat_f32_init()
    lib.triton_add_mat_blockmat_trans_f32_init()
    lib.triton_block_add_mat_mat_f32_init()


# Compile and load library (but don't call init functions yet)
SO_PATH = compile_so(CC_PATH)
LIB = load_lib(SO_PATH)


# ---------------------------------------------------------------------------
# Test 1: add_mat_blockmat (non-transposed)
# ---------------------------------------------------------------------------

def test_add_mat_blockmat(lib):
    """
    Test add_mat_blockmat: C[i, :] = alpha * A[i, :] @ B + beta * C[i, :]

    Kernel signature: C: (C_rows x C_cols), A: (C_rows x B_rows), B: (B_rows x B_cols)
    """
    print("\n[test_add_mat_blockmat]")
    torch.manual_seed(42)  # Fixed seed for reproducibility

    # Simplified: single block test
    C_rows = 8
    B_rows = 5
    B_cols = 6

    A = torch.randn(C_rows, B_rows, device="cuda", dtype=torch.float32)
    B = torch.randn(B_rows, B_cols, device="cuda", dtype=torch.float32)
    C = torch.randn(C_rows, B_cols, device="cuda", dtype=torch.float32)

    alpha, beta = 1.0, 0.5

    # Reference: C = alpha * A @ B + beta * C
    C_ref = alpha * (A @ B) + beta * C.clone()

    # Triton
    C_triton = C.clone()
    lib.triton_add_mat_blockmat_f32(
        ptr(C_triton), ptr(A), ptr(B),
        C_rows, B_cols, B_cols,  # C_rows, C_cols, C_stride
        B_rows, 1,  # A_row_stride, A_col_stride
        B_rows, B_cols, B_cols,  # B_rows, B_cols, B_stride
        alpha, beta, None
    )
    torch.cuda.synchronize()

    check("add_mat_blockmat_single", C_triton, C_ref)


# ---------------------------------------------------------------------------
# Test 2: add_mat_blockmat_trans (transposed)
# ---------------------------------------------------------------------------

def test_add_mat_blockmat_trans(lib):
    """
    Test add_mat_blockmat_trans: C[i, :] = alpha * A[i, :] @ B^T + beta * C[i, :]

    Kernel signature: C: (C_rows x C_cols), A: (C_rows x B_cols), B: (B_cols x B_rows)
    B^T: (B_rows x B_cols)
    """
    print("\n[test_add_mat_blockmat_trans]")
    torch.manual_seed(43)  # Fixed seed for reproducibility

    # Simplified: single block test
    # Kernel: C[i, :] = alpha * A[i, :] @ B^T + beta * C[i, :]
    # Signature: C: (C_rows x C_cols), A: (C_rows x B_cols), B: (B_cols x B_rows)
    # B^T: (B_rows x B_cols)
    C_rows = 8
    B_cols = 5  # A's K dimension
    B_rows = 4  # C's output dimension

    A = torch.randn(C_rows, B_cols, device="cuda", dtype=torch.float32)  # (8, 5)
    B = torch.randn(B_rows, B_cols, device="cuda", dtype=torch.float32)  # (4, 5) - will be transposed
    C = torch.randn(C_rows, B_rows, device="cuda", dtype=torch.float32)  # (8, 4)

    alpha, beta = 1.0, 0.5

    # Reference: C = alpha * A @ B.T + beta * C
    # A: (8, 5), B: (4, 5), B.T: (5, 4) -> A @ B.T: (8, 5) @ (5, 4) = (8, 4) ✓
    C_ref = alpha * (A @ B.T) + beta * C.clone()

    # Triton
    C_triton = C.clone()
    lib.triton_add_mat_blockmat_trans_f32(
        ptr(C_triton), ptr(A), ptr(B),
        C_rows, B_rows, B_rows,  # C_rows, C_cols (B_rows), C_stride
        B_cols, 1,  # A_row_stride, A_col_stride
        B_rows, B_cols, B_cols,  # B_rows, B_cols, B_stride
        alpha, beta, None
    )
    torch.cuda.synchronize()

    check("add_mat_blockmat_trans_single", C_triton, C_ref)


# ---------------------------------------------------------------------------
# Test 3: block_add_mat_mat
# ---------------------------------------------------------------------------

def test_block_add_mat_mat(lib):
    """
    Test block_add_mat_mat: B[i, j] = alpha * C[B_row+i, :] @ D[:, B_col+j] + beta * B[i, j]

    Simulates Dispatch layer loop over blocks.
    """
    print("\n[test_block_add_mat_mat]")
    torch.manual_seed(44)  # Fixed seed for reproducibility

    # Setup: 2 blocks
    # Block 0: rows=4, cols=5, row_offset=0, col_offset=0
    # Block 1: rows=3, cols=4, row_offset=4, col_offset=5
    C_rows = 7  # max(row_offset + B_rows) = 4 + 3 = 7
    K = 6  # K dimension
    D_cols = 9  # max(col_offset + B_cols) = 5 + 4 = 9

    C = torch.randn(C_rows, K, device="cuda", dtype=torch.float32)
    D = torch.randn(K, D_cols, device="cuda", dtype=torch.float32)

    # Block 0
    B0 = torch.randn(4, 5, device="cuda", dtype=torch.float32)
    # Block 1
    B1 = torch.randn(3, 4, device="cuda", dtype=torch.float32)

    alpha, beta = 1.3, 0.7

    # Reference: manual GEMM per block
    B0_ref = alpha * (C[0:4, :] @ D[:, 0:5]) + beta * B0
    B1_ref = alpha * (C[4:7, :] @ D[:, 5:9]) + beta * B1

    # Triton: simulate Dispatch loop
    B0_triton = B0.clone()
    B1_triton = B1.clone()

    # Block 0: no offset
    lib.triton_block_add_mat_mat_f32(
        ptr(B0_triton), ptr(C), ptr(D),
        4, 5, 5,  # B_rows, B_cols, B_stride
        K, 1,  # C_row_stride, C_col_stride
        D_cols, 1,  # D_row_stride, D_col_stride
        K, alpha, beta, None
    )

    # Block 1: C offset to row 4, D offset to col 5
    C_ptr_offset = C[4:, :].data_ptr()
    D_ptr_offset = D[:, 5:].data_ptr()
    lib.triton_block_add_mat_mat_f32(
        ptr(B1_triton), ctypes.c_void_p(C_ptr_offset), ctypes.c_void_p(D_ptr_offset),
        3, 4, 4,  # B_rows, B_cols, B_stride
        K, 1,  # C_row_stride, C_col_stride
        D_cols, 1,  # D_row_stride, D_col_stride
        K, alpha, beta, None
    )
    torch.cuda.synchronize()

    check("block_add_mat_mat_block0", B0_triton, B0_ref)
    check("block_add_mat_mat_block1", B1_triton, B1_ref)


# ---------------------------------------------------------------------------

def main():
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available")
        sys.exit(1)

    # Warm up CUDA context BEFORE any Triton init calls
    _ = torch.zeros(1, device="cuda")
    torch.cuda.synchronize()

    lib = LIB
    setup_lib(lib)

    test_add_mat_blockmat(lib)
    test_add_mat_blockmat_trans(lib)
    test_block_add_mat_mat(lib)

    print("\n" + "=" * 60)
    print(f"Results: {PASS} PASS, {FAIL} FAIL")
    if FAILURES:
        print(f"Failed tests: {', '.join(FAILURES)}")
    print("=" * 60)

    sys.exit(0 if FAIL == 0 else 1)


if __name__ == "__main__":
    main()
