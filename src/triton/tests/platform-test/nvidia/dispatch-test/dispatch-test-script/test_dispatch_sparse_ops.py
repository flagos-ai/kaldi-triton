#!/usr/bin/env python3
"""
Dispatch layer integration tests for Triton sparse_ops kernels.

Validates the EXACT calling convention used by the C++ dispatch code:
  - cu-kernels.h: cuda_copy_from_smat (ff), cuda_copy_from_smat_trans (ff),
                  cuda_add_smat (float), cuda_add_smat_trans (float),
                  cuda_trace_mat_smat (float), cuda_trace_mat_smat_trans (float),
                  cuda_select_rows (float)

Strategy:
  1. Compile triton_sparse_ops.cc into a shared library
  2. Call each C function with the IDENTICAL pre-init logic as the dispatch code
  3. Compare against PyTorch CUDA (proxy for original CUDA dispatch path)

Run:
  cd "$KALDI_ROOT"/src/triton
  python tests/dispatch-test/dispatch-test-script/test_dispatch_sparse_ops.py
"""

import sys
import ctypes
import numpy as np
from pathlib import Path

import torch

ROOT = Path(__file__).parents[5]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parents[1]))
from aot_loader import compile_so, load_lib

CC_PATH = ROOT / "generated/cudamatrix/triton_sparse_ops.cc"

ATOL  = 1e-4
RTOL  = 1e-3

PASS     = 0
FAIL     = 0
FAILURES = []


def check(name, got, ref, atol=ATOL):
    global PASS, FAIL
    got_t = got if isinstance(got, torch.Tensor) else torch.tensor([got])
    ref_t = ref if isinstance(ref, torch.Tensor) else torch.tensor([ref])
    if torch.allclose(got_t.float(), ref_t.float(), atol=atol, rtol=RTOL):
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

    # copy_from_smat_f32(mat, rows, cols, stride, row_ptr, col_idx, val, stream)
    lib.triton_copy_from_smat_f32.argtypes = [P, I, I, I, P, P, P, P]
    lib.triton_copy_from_smat_f32.restype  = None

    # copy_from_smat_trans_f32(mat, smat_rows, mat_rows, stride, row_ptr, col_idx, val, stream)
    lib.triton_copy_from_smat_trans_f32.argtypes = [P, I, I, I, P, P, P, P]
    lib.triton_copy_from_smat_trans_f32.restype  = None

    # add_smat_f32(mat, rows, cols, stride, alpha, row_ptr, col_idx, val, stream)
    lib.triton_add_smat_f32.argtypes = [P, I, I, I, F, P, P, P, P]
    lib.triton_add_smat_f32.restype  = None

    # add_smat_trans_f32(mat, smat_rows, mat_rows, stride, alpha, row_ptr, col_idx, val, stream)
    lib.triton_add_smat_trans_f32.argtypes = [P, I, I, I, F, P, P, P, P]
    lib.triton_add_smat_trans_f32.restype  = None

    # trace_mat_smat_f32(mat, smat_rows, mat_rows, stride, row_ptr, col_idx, val, trace_vec, stream)
    lib.triton_trace_mat_smat_f32.argtypes = [P, I, I, I, P, P, P, P, P]
    lib.triton_trace_mat_smat_f32.restype  = None

    # trace_mat_smat_trans_f32(mat, smat_rows, mat_cols, stride, row_ptr, col_idx, val, trace_vec, stream)
    lib.triton_trace_mat_smat_trans_f32.argtypes = [P, I, I, I, P, P, P, P, P]
    lib.triton_trace_mat_smat_trans_f32.restype  = None

    # select_rows_f32(out_row_ptr, out_col_idx, out_val, row_indexes, num_selected_rows,
    #                 in_row_ptr, in_col_idx, in_val, stream)
    lib.triton_select_rows_f32.argtypes = [P, P, P, P, I, P, P, P, P]
    lib.triton_select_rows_f32.restype  = None


setup_lib(LIB)


# ---------------------------------------------------------------------------
# CSR helpers
# ---------------------------------------------------------------------------

def dense_to_csr_gpu(mat_np, device="cuda"):
    """Convert numpy dense matrix to CSR GPU tensors."""
    rows, cols = mat_np.shape
    row_ptr = [0]
    col_idx = []
    vals    = []
    for r in range(rows):
        for c in range(cols):
            if mat_np[r, c] != 0.0:
                col_idx.append(c)
                vals.append(mat_np[r, c])
        row_ptr.append(len(col_idx))
    rp = torch.tensor(row_ptr, dtype=torch.int32, device=device)
    ci = torch.tensor(col_idx, dtype=torch.int32, device=device)
    sv = torch.tensor(vals,    dtype=torch.float32, device=device)
    return rp, ci, sv


def make_sparse_gpu(rows, cols, density, seed, device="cuda"):
    """Random CSR sparse matrix on GPU, returns (dense_ref, rp, ci, sv)."""
    np.random.seed(seed)
    mask = (np.random.rand(rows, cols) < density).astype(np.float32)
    vals = np.random.randn(rows, cols).astype(np.float32) * mask
    rp, ci, sv = dense_to_csr_gpu(vals, device)
    dense = torch.tensor(vals, dtype=torch.float32, device=device)
    return dense, rp, ci, sv


def compute_out_row_ptr(row_indexes, in_rp_cpu, device="cuda"):
    """Pre-compute output CSR row_ptr from selected input rows."""
    out_ptr = [0]
    for idx in row_indexes:
        length = int(in_rp_cpu[idx + 1]) - int(in_rp_cpu[idx])
        out_ptr.append(out_ptr[-1] + length)
    return torch.tensor(out_ptr, dtype=torch.int32, device=device)


def csr_to_dense_np(row_ptr_cpu, col_idx_cpu, val_cpu, num_rows, num_cols):
    mat = np.zeros((num_rows, num_cols), dtype=np.float32)
    for i in range(num_rows):
        for k in range(int(row_ptr_cpu[i]), int(row_ptr_cpu[i + 1])):
            mat[i, int(col_idx_cpu[k])] = float(val_cpu[k])
    return mat


# ---------------------------------------------------------------------------
# Test functions
# ---------------------------------------------------------------------------

def test_copy_from_smat(lib):
    print("=== [dispatch] copy_from_smat ===")
    for (rows, cols, density, seed) in [
        (8,  8,  0.4, 1),
        (16, 6,  0.3, 2),
        (4,  32, 0.2, 3),
        (1,  12, 0.5, 4),
        (32, 32, 0.25, 5),
        (8,  8,  0.5, 6),
    ]:
        torch.manual_seed(seed)
        smat_ref, rp, ci, sv = make_sparse_gpu(rows, cols, density, seed)
        mat = torch.zeros(rows, cols, dtype=torch.float32, device="cuda")
        lib.triton_copy_from_smat_f32(
            ptr(mat), rows, cols, cols,
            ptr(rp), ptr(ci), ptr(sv), None)
        torch.cuda.synchronize()
        check(f"rows={rows},cols={cols},density={density}", mat, smat_ref)


def test_copy_from_smat_trans(lib):
    print("=== [dispatch] copy_from_smat_trans ===")
    # smat.rows == mat.cols; mat.rows == smat.cols
    for (smat_rows, smat_cols, density, seed) in [
        (8,  8,  0.4, 10),
        (4,  10, 0.3, 11),
        (16, 6,  0.2, 12),
        (1,  8,  0.5, 13),
        (6,  12, 0.3, 14),
        (12, 4,  0.4, 15),
    ]:
        torch.manual_seed(seed)
        smat_ref, rp, ci, sv = make_sparse_gpu(smat_rows, smat_cols, density, seed)
        # output mat: (smat_cols, smat_rows) -- mat[j,i] = smat[i,j]
        mat = torch.zeros(smat_cols, smat_rows, dtype=torch.float32, device="cuda")
        lib.triton_copy_from_smat_trans_f32(
            ptr(mat), smat_rows, smat_cols, smat_rows,
            ptr(rp), ptr(ci), ptr(sv), None)
        torch.cuda.synchronize()
        ref = smat_ref.T.contiguous()
        check(f"smat={smat_rows}x{smat_cols}", mat, ref)


def test_add_smat(lib):
    print("=== [dispatch] add_smat ===")
    for (rows, cols, density, alpha, seed) in [
        (8,  8,  0.4,  1.0,  20),
        (8,  8,  0.3,  2.5,  21),
        (10, 6,  0.4, -1.0,  22),
        (6,  10, 0.5,  0.0,  23),
        (4,  4,  0.5,  0.75, 24),
        (16, 8,  0.2,  3.0,  25),
    ]:
        torch.manual_seed(seed)
        smat_ref, rp, ci, sv = make_sparse_gpu(rows, cols, density, seed)
        base = torch.randn(rows, cols, dtype=torch.float32, device="cuda")
        mat  = base.clone()
        lib.triton_add_smat_f32(
            ptr(mat), rows, cols, cols, ctypes.c_float(alpha),
            ptr(rp), ptr(ci), ptr(sv), None)
        torch.cuda.synchronize()
        ref = base + alpha * smat_ref
        check(f"rows={rows},cols={cols},alpha={alpha}", mat, ref)


def test_add_smat_trans(lib):
    print("=== [dispatch] add_smat_trans ===")
    # smat.rows==smat_rows==mat.cols; mat.rows==smat.cols
    for (smat_rows, smat_cols, density, alpha, seed) in [
        (8,  8,  0.4,  1.0,  30),
        (4,  10, 0.3,  0.5,  31),
        (16, 6,  0.2, -2.0,  32),
        (4,  4,  0.0,  1.0,  33),  # zero smat
        (6,  8,  0.4,  1.0,  34),
        (8,  4,  0.3, -0.5,  35),
    ]:
        torch.manual_seed(seed)
        smat_ref, rp, ci, sv = make_sparse_gpu(smat_rows, smat_cols, density, seed)
        # output mat: (smat_cols, smat_rows)
        base = torch.randn(smat_cols, smat_rows, dtype=torch.float32, device="cuda")
        mat  = base.clone()
        lib.triton_add_smat_trans_f32(
            ptr(mat), smat_rows, smat_cols, smat_rows, ctypes.c_float(alpha),
            ptr(rp), ptr(ci), ptr(sv), None)
        torch.cuda.synchronize()
        ref = base + alpha * smat_ref.T.contiguous()
        check(f"smat={smat_rows}x{smat_cols},alpha={alpha}", mat, ref)


def test_trace_mat_smat(lib):
    print("=== [dispatch] trace_mat_smat ===")
    # Tr(mat * smat): smat.rows==mat.cols, mat.rows==smat.cols
    # trace_vec[nz] = mat[j,i]*smat[i,j]; result = trace_vec.sum()
    def ref_fn(mat, smat):
        return (mat * smat.T).sum().item()

    for (smat_rows, smat_cols, density, seed) in [
        (8,  8,  0.4, 40),
        (4,  10, 0.3, 41),
        (10, 4,  0.3, 42),
        (1,  6,  0.5, 43),
        (6,  6,  0.3, 44),
        (12, 8,  0.2, 45),
    ]:
        torch.manual_seed(seed)
        smat_ref, rp, ci, sv = make_sparse_gpu(smat_rows, smat_cols, density, seed)
        nnz = int(sv.shape[0])
        # mat is (smat_cols, smat_rows) -- mat.rows=smat.cols, mat.cols=smat.rows
        mat = torch.randn(smat_cols, smat_rows, dtype=torch.float32, device="cuda")
        if nnz == 0:
            tvec = torch.empty(1, dtype=torch.float32, device="cuda")
        else:
            tvec = torch.zeros(nnz, dtype=torch.float32, device="cuda")
        lib.triton_trace_mat_smat_f32(
            ptr(mat), smat_rows, smat_cols, smat_rows,
            ptr(rp), ptr(ci), ptr(sv), ptr(tvec), None)
        torch.cuda.synchronize()
        got = tvec[:nnz].sum().item() if nnz > 0 else 0.0
        ref = ref_fn(mat, smat_ref)
        check(f"smat={smat_rows}x{smat_cols}",
              torch.tensor([got]), torch.tensor([ref]))


def test_trace_mat_smat_trans(lib):
    print("=== [dispatch] trace_mat_smat_trans ===")
    # Tr(mat * smat^T): smat.rows==mat.rows
    # trace_vec[nz] = mat[i,j]*smat[i,j]; result = trace_vec.sum()
    def ref_fn(mat, smat):
        return (mat * smat).sum().item()

    for (smat_rows, smat_cols, density, seed) in [
        (8,  8,  0.4, 50),
        (10, 4,  0.3, 51),
        (4,  12, 0.3, 52),
        (1,  8,  0.5, 53),
        (6,  6,  0.3, 54),
        (8,  16, 0.2, 55),
    ]:
        torch.manual_seed(seed)
        smat_ref, rp, ci, sv = make_sparse_gpu(smat_rows, smat_cols, density, seed)
        nnz = int(sv.shape[0])
        # mat has same shape as smat: (smat_rows, smat_cols)
        mat = torch.randn(smat_rows, smat_cols, dtype=torch.float32, device="cuda")
        if nnz == 0:
            tvec = torch.empty(1, dtype=torch.float32, device="cuda")
        else:
            tvec = torch.zeros(nnz, dtype=torch.float32, device="cuda")
        lib.triton_trace_mat_smat_trans_f32(
            ptr(mat), smat_rows, smat_cols, smat_cols,
            ptr(rp), ptr(ci), ptr(sv), ptr(tvec), None)
        torch.cuda.synchronize()
        got = tvec[:nnz].sum().item() if nnz > 0 else 0.0
        ref = ref_fn(mat, smat_ref)
        check(f"smat={smat_rows}x{smat_cols}",
              torch.tensor([got]), torch.tensor([ref]))


def test_select_rows(lib):
    print("=== [dispatch] select_rows ===")
    configs = [
        # (in_rows, cols, density, row_indexes, seed)
        (10, 8,  0.3, [1, 3, 5, 7], 60),
        (6,  6,  0.5, [4],          61),
        (5,  8,  0.3, [0, 1, 2, 3, 4], 62),  # all rows
        (8,  10, 0.4, [0, 2, 6],    63),
        (4,  6,  0.0, [0, 2],       64),      # zero smat
        (12, 5,  0.3, [0, 4, 8, 11], 65),
    ]
    for (in_rows, cols, density, row_indexes, seed) in configs:
        np.random.seed(seed)
        torch.manual_seed(seed)
        in_mat = (np.random.rand(in_rows, cols) < density).astype(np.float32) * \
                  np.random.randn(in_rows, cols).astype(np.float32)
        in_rp, in_ci, in_sv = dense_to_csr_gpu(in_mat)

        row_idx_t = torch.tensor(row_indexes, dtype=torch.int32, device="cuda")
        out_rp    = compute_out_row_ptr(row_indexes, in_rp.cpu().numpy())
        out_nnz   = int(out_rp[-1].item())
        out_ci    = torch.empty(max(out_nnz, 1), dtype=torch.int32,   device="cuda")
        out_sv    = torch.empty(max(out_nnz, 1), dtype=torch.float32, device="cuda")

        lib.triton_select_rows_f32(
            ptr(out_rp), ptr(out_ci), ptr(out_sv),
            ptr(row_idx_t), len(row_indexes),
            ptr(in_rp), ptr(in_ci), ptr(in_sv), None)
        torch.cuda.synchronize()

        out_mat = csr_to_dense_np(out_rp.cpu().numpy(), out_ci.cpu().numpy(),
                                   out_sv.cpu().numpy(), len(row_indexes), cols)
        ref_mat = in_mat[row_indexes, :]
        check(f"in={in_rows}x{cols},sel={row_indexes}",
              torch.tensor(out_mat), torch.tensor(ref_mat))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available.")
        sys.exit(1)

    print("=" * 60)
    print("sparse_ops dispatch integration tests")
    print("=" * 60)

    test_copy_from_smat(LIB)
    test_copy_from_smat_trans(LIB)
    test_add_smat(LIB)
    test_add_smat_trans(LIB)
    test_trace_mat_smat(LIB)
    test_trace_mat_smat_trans(LIB)
    test_select_rows(LIB)

    print("\n" + "=" * 60)
    print(f"Results: {PASS} PASS  {FAIL} FAIL  (total {PASS + FAIL})")
    print("=" * 60)

    if FAIL > 0:
        print("\nFailed tests:")
        for name in FAILURES:
            print(f"  FAIL  {name}")
        sys.exit(1)
    else:
        print("All tests PASSED.")


if __name__ == "__main__":
    main()
