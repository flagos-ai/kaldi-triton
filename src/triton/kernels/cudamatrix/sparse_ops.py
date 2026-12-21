"""
Shared sparse matrix operations for Kaldi cudamatrix.

This module is the single source for both Triton CUDA and NPU backends.
It keeps the original 7 sparse kernels and exports both historical launcher
signatures:
  - `*_triton(...)` for Triton tests/AOT paths
  - `*_npu(...)` for NPU tests/C-ABI paths
"""

import triton
import triton.language as tl

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

_COMPAT_PATH = Path(__file__).resolve().parents[1] / "compat.py"
_SPEC = spec_from_file_location("kaldi_shared_compat_" + Path(__file__).stem, _COMPAT_PATH)
_COMPAT = module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_COMPAT)
kaldi_jit = _COMPAT.kaldi_jit


@kaldi_jit(do_not_specialize=["rows", "cols", "stride"])
def copy_from_smat_kernel_f32(mat_ptr, rows, cols, stride, row_ptr, col_idx, val):
    i = tl.program_id(0)
    row_start = tl.load(row_ptr + i)
    row_end = tl.load(row_ptr + i + 1)
    for nz in range(row_start, row_end):
        j = tl.load(col_idx + nz)
        v = tl.load(val + nz)
        tl.store(mat_ptr + i * stride + j, v)


def copy_from_smat_triton(mat, row_ptr, col_idx, val, rows: int, cols: int, stride: int):
    copy_from_smat_kernel_f32[(rows,)](mat, rows, cols, stride, row_ptr, col_idx, val)
    return mat


def copy_from_smat_npu(mat, rows: int, cols: int, stride: int, row_ptr, col_idx, val):
    return copy_from_smat_triton(mat, row_ptr, col_idx, val, rows, cols, stride)


@kaldi_jit(do_not_specialize=["smat_rows", "mat_rows", "stride"])
def copy_from_smat_trans_kernel_f32(mat_ptr, smat_rows, mat_rows, stride, row_ptr, col_idx, val):
    i = tl.program_id(0)
    row_start = tl.load(row_ptr + i)
    row_end = tl.load(row_ptr + i + 1)
    for nz in range(row_start, row_end):
        j = tl.load(col_idx + nz)
        v = tl.load(val + nz)
        tl.store(mat_ptr + j * stride + i, v)


def copy_from_smat_trans_triton(mat, row_ptr, col_idx, val, smat_rows: int, mat_rows: int, stride: int):
    copy_from_smat_trans_kernel_f32[(smat_rows,)](mat, smat_rows, mat_rows, stride, row_ptr, col_idx, val)
    return mat


def copy_from_smat_trans_npu(mat, smat_rows: int, mat_rows: int, stride: int, row_ptr, col_idx, val):
    return copy_from_smat_trans_triton(mat, row_ptr, col_idx, val, smat_rows, mat_rows, stride)


@kaldi_jit(do_not_specialize=["rows", "cols", "stride", "alpha"])
def add_smat_kernel_f32(mat_ptr, rows, cols, stride, alpha, row_ptr, col_idx, val):
    i = tl.program_id(0)
    row_start = tl.load(row_ptr + i)
    row_end = tl.load(row_ptr + i + 1)
    for nz in range(row_start, row_end):
        j = tl.load(col_idx + nz)
        v = tl.load(val + nz)
        addr = mat_ptr + i * stride + j
        old = tl.load(addr)
        tl.store(addr, old + alpha * v)


def add_smat_triton(mat, row_ptr, col_idx, val, alpha: float, rows: int, cols: int, stride: int):
    add_smat_kernel_f32[(rows,)](mat, rows, cols, stride, alpha, row_ptr, col_idx, val)
    return mat


def add_smat_npu(mat, rows: int, cols: int, stride: int, alpha: float, row_ptr, col_idx, val):
    return add_smat_triton(mat, row_ptr, col_idx, val, alpha, rows, cols, stride)


@kaldi_jit(do_not_specialize=["smat_rows", "mat_rows", "stride", "alpha"])
def add_smat_trans_kernel_f32(mat_ptr, smat_rows, mat_rows, stride, alpha, row_ptr, col_idx, val):
    i = tl.program_id(0)
    row_start = tl.load(row_ptr + i)
    row_end = tl.load(row_ptr + i + 1)
    for nz in range(row_start, row_end):
        j = tl.load(col_idx + nz)
        v = tl.load(val + nz)
        addr = mat_ptr + j * stride + i
        old = tl.load(addr)
        tl.store(addr, old + alpha * v)


def add_smat_trans_triton(mat, row_ptr, col_idx, val, alpha: float, smat_rows: int, mat_rows: int, stride: int):
    add_smat_trans_kernel_f32[(smat_rows,)](mat, smat_rows, mat_rows, stride, alpha, row_ptr, col_idx, val)
    return mat


def add_smat_trans_npu(mat, smat_rows: int, mat_rows: int, stride: int, alpha: float, row_ptr, col_idx, val):
    return add_smat_trans_triton(mat, row_ptr, col_idx, val, alpha, smat_rows, mat_rows, stride)


@kaldi_jit(do_not_specialize=["smat_rows", "mat_rows", "stride"])
def trace_mat_smat_kernel_f32(mat_ptr, smat_rows, mat_rows, stride, row_ptr, col_idx, val, trace_vec):
    i = tl.program_id(0)
    row_start = tl.load(row_ptr + i)
    row_end = tl.load(row_ptr + i + 1)
    for nz in range(row_start, row_end):
        j = tl.load(col_idx + nz)
        v = tl.load(val + nz)
        m = tl.load(mat_ptr + j * stride + i)
        tl.store(trace_vec + nz, m * v)


def trace_mat_smat_triton(mat, row_ptr, col_idx, val, trace_vec, smat_rows: int, mat_rows: int, stride: int):
    trace_mat_smat_kernel_f32[(smat_rows,)](mat, smat_rows, mat_rows, stride, row_ptr, col_idx, val, trace_vec)
    return trace_vec


def trace_mat_smat_npu(mat, smat_rows: int, mat_rows: int, stride: int, row_ptr, col_idx, val, trace_vec):
    return trace_mat_smat_triton(mat, row_ptr, col_idx, val, trace_vec, smat_rows, mat_rows, stride)


@kaldi_jit(do_not_specialize=["smat_rows", "mat_cols", "stride"])
def trace_mat_smat_trans_kernel_f32(mat_ptr, smat_rows, mat_cols, stride, row_ptr, col_idx, val, trace_vec):
    i = tl.program_id(0)
    row_start = tl.load(row_ptr + i)
    row_end = tl.load(row_ptr + i + 1)
    for nz in range(row_start, row_end):
        j = tl.load(col_idx + nz)
        v = tl.load(val + nz)
        m = tl.load(mat_ptr + i * stride + j)
        tl.store(trace_vec + nz, m * v)


def trace_mat_smat_trans_triton(mat, row_ptr, col_idx, val, trace_vec, smat_rows: int, mat_cols: int, stride: int):
    trace_mat_smat_trans_kernel_f32[(smat_rows,)](
        mat, smat_rows, mat_cols, stride, row_ptr, col_idx, val, trace_vec
    )
    return trace_vec


def trace_mat_smat_trans_npu(mat, smat_rows: int, mat_cols: int, stride: int, row_ptr, col_idx, val, trace_vec):
    return trace_mat_smat_trans_triton(mat, row_ptr, col_idx, val, trace_vec, smat_rows, mat_cols, stride)


@kaldi_jit(do_not_specialize=["num_selected_rows"])
def select_rows_kernel_f32(out_row_ptr, out_col_idx, out_val, row_indexes, num_selected_rows, in_row_ptr, in_col_idx, in_val):
    out_i = tl.program_id(0)
    in_i = tl.load(row_indexes + out_i)
    in_start = tl.load(in_row_ptr + in_i)
    in_end = tl.load(in_row_ptr + in_i + 1)
    out_start = tl.load(out_row_ptr + out_i)
    row_length = in_end - in_start
    for k in range(row_length):
        tl.store(out_col_idx + out_start + k, tl.load(in_col_idx + in_start + k))
        tl.store(out_val + out_start + k, tl.load(in_val + in_start + k))


def select_rows_triton(out_row_ptr, out_col_idx, out_val, row_indexes, num_selected_rows: int, in_row_ptr, in_col_idx, in_val):
    select_rows_kernel_f32[(num_selected_rows,)](
        out_row_ptr, out_col_idx, out_val, row_indexes, num_selected_rows, in_row_ptr, in_col_idx, in_val
    )
    return out_row_ptr, out_col_idx, out_val


def select_rows_npu(out_row_ptr, out_col_idx, out_val, row_indexes, num_selected_rows: int, in_row_ptr, in_col_idx, in_val):
    return select_rows_triton(
        out_row_ptr, out_col_idx, out_val, row_indexes, num_selected_rows, in_row_ptr, in_col_idx, in_val
    )
