"""Shared reduction kernel sources."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
import triton.language as tl


_COMPAT_PATH = Path(__file__).resolve().parents[1] / "compat.py"
_SPEC = spec_from_file_location("kaldi_shared_compat_reduction", _COMPAT_PATH)
_COMPAT = module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_COMPAT)
kaldi_jit = _COMPAT.kaldi_jit


@kaldi_jit(do_not_specialize=["rows", "cols", "mat_stride"])
def sum_mat_cols_kernel_f32(result_ptr, mat_ptr, rows, cols, mat_stride, BLOCK_COLS: tl.constexpr):
    row = tl.program_id(0)
    row_valid = row < rows

    row_sum = 0.0
    for col_start in range(0, cols, BLOCK_COLS):
        offs = col_start + tl.arange(0, BLOCK_COLS)
        mask = (offs < cols) & row_valid
        vals = tl.load(mat_ptr + row * mat_stride + offs, mask=mask, other=0.0)
        row_sum = row_sum + tl.sum(vals, axis=0)

    tl.store(result_ptr + row, row_sum, mask=row_valid)


@kaldi_jit(do_not_specialize=["rows", "cols", "mat_stride"])
def max_mat_cols_kernel_f32(result_ptr, mat_ptr, rows, cols, mat_stride, BLOCK_COLS: tl.constexpr):
    row = tl.program_id(0)
    row_valid = row < rows

    row_max = float("-inf")
    for col_start in range(0, cols, BLOCK_COLS):
        offs = col_start + tl.arange(0, BLOCK_COLS)
        mask = (offs < cols) & row_valid
        vals = tl.load(mat_ptr + row * mat_stride + offs, mask=mask, other=float("-inf"))
        row_max = tl.maximum(row_max, tl.max(vals, axis=0))

    tl.store(result_ptr + row, row_max, mask=row_valid)


@kaldi_jit(do_not_specialize=["rows", "cols", "mat_stride"])
def min_mat_cols_kernel_f32(result_ptr, mat_ptr, rows, cols, mat_stride, BLOCK_COLS: tl.constexpr):
    row = tl.program_id(0)
    row_valid = row < rows

    row_min = float("inf")
    for col_start in range(0, cols, BLOCK_COLS):
        offs = col_start + tl.arange(0, BLOCK_COLS)
        mask = (offs < cols) & row_valid
        vals = tl.load(mat_ptr + row * mat_stride + offs, mask=mask, other=float("inf"))
        row_min = tl.minimum(row_min, tl.min(vals, axis=0))

    tl.store(result_ptr + row, row_min, mask=row_valid)


@kaldi_jit(do_not_specialize=["rows", "cols", "mat_stride", "alpha", "beta"])
def add_row_sum_mat_kernel_f32(
    result_ptr, mat_ptr, alpha, beta, rows, cols, mat_stride, BLOCK_ROWS: tl.constexpr
):
    col = tl.program_id(0)
    col_valid = col < cols

    col_sum = 0.0
    for row_start in range(0, rows, BLOCK_ROWS):
        offs = row_start + tl.arange(0, BLOCK_ROWS)
        mask = (offs < rows) & col_valid
        vals = tl.load(mat_ptr + offs * mat_stride + col, mask=mask, other=0.0)
        col_sum = col_sum + tl.sum(vals, axis=0)

    old_val = tl.load(result_ptr + col, mask=col_valid, other=0.0)
    tl.store(result_ptr + col, alpha * col_sum + beta * old_val, mask=col_valid)


@kaldi_jit(do_not_specialize=["rows", "cols", "mat_stride"])
def add_row_sum_mat_partial_kernel_f32(
    result_ptr, mat_ptr, alpha, rows, cols, mat_stride,
    BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
):
    """Accumulate each 2-D tile's partial sum directly into ``result``.

    The original one-program-per-column implementation reads a column with a
    stride between adjacent lanes.  This public Triton kernel maps a program
    to a small 2-D tile instead, so each row load is contiguous; blocks
    atomically add their 32-row partial sums to the result vector.  This is
    intentionally a public, backend-neutral Triton implementation.
    """
    pid_cols = tl.program_id(0)
    pid_rows = tl.program_id(1)
    offs_cols = pid_cols * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    offs_rows = pid_rows * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    mask = (offs_rows[:, None] < rows) & (offs_cols[None, :] < cols)
    values = tl.load(mat_ptr + offs_rows[:, None] * mat_stride + offs_cols[None, :], mask=mask, other=0.0)
    tl.atomic_add(result_ptr + offs_cols, alpha * tl.sum(values, axis=0), mask=offs_cols < cols)


@kaldi_jit(do_not_specialize=["cols", "beta"])
def scale_vector_kernel_f32(result_ptr, beta, cols, BLOCK_COLS: tl.constexpr):
    offs_cols = tl.program_id(0) * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    mask = offs_cols < cols
    old_value = tl.load(result_ptr + offs_cols, mask=mask, other=0.0)
    tl.store(result_ptr + offs_cols, beta * old_value, mask=mask)


@kaldi_jit(do_not_specialize=["rows", "cols", "mat_stride", "alpha", "beta"])
def add_col_sum_mat_kernel_f32(
    result_ptr, mat_ptr, alpha, beta, rows, cols, mat_stride, BLOCK_COLS: tl.constexpr
):
    row = tl.program_id(0)
    row_valid = row < rows

    row_sum = 0.0
    for col_start in range(0, cols, BLOCK_COLS):
        offs = col_start + tl.arange(0, BLOCK_COLS)
        mask = (offs < cols) & row_valid
        vals = tl.load(mat_ptr + row * mat_stride + offs, mask=mask, other=0.0)
        row_sum = row_sum + tl.sum(vals, axis=0)

    old_val = tl.load(result_ptr + row, mask=row_valid, other=0.0)
    tl.store(result_ptr + row, alpha * row_sum + beta * old_val, mask=row_valid)


@kaldi_jit(do_not_specialize=["rows", "cols", "mat_stride", "alpha"])
def add_col_sum_mat_partial_kernel_f32(
    result_ptr, mat_ptr, alpha, rows, cols, mat_stride, BLOCK_COLS: tl.constexpr
):
    """Reduce one contiguous row tile and add it to its row accumulator.

    This is a backend-neutral work decomposition for very wide, shallow
    matrices.  It exposes independent contiguous row tiles to the scheduler;
    the preceding scale kernel applies ``beta`` exactly once per output.
    """
    row = tl.program_id(0)
    tile = tl.program_id(1)
    offs = tile * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    row_valid = row < rows
    mask = row_valid & (offs < cols)
    values = tl.load(mat_ptr + row * mat_stride + offs, mask=mask, other=0.0)
    tl.atomic_add(result_ptr + row, alpha * tl.sum(values, axis=0), mask=row_valid)


@kaldi_jit(do_not_specialize=["num_elem"])
def vec_sum_kernel_f32(result_ptr, vec_ptr, num_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_elem
    vals = tl.load(vec_ptr + offs, mask=mask, other=0.0)
    tl.atomic_add(result_ptr, tl.sum(vals, axis=0))


@kaldi_jit(do_not_specialize=["num_elem"])
def vec_sum_store_kernel_f32(result_ptr, vec_ptr, num_elem, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    vals = tl.load(vec_ptr + offs, mask=offs < num_elem, other=0.0)
    tl.store(result_ptr, tl.sum(vals, axis=0))


@kaldi_jit(do_not_specialize=["num_elem"])
def vec_min_kernel_f32(result_ptr, vec_ptr, num_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_elem
    vals = tl.load(vec_ptr + offs, mask=mask, other=float("inf"))
    tl.atomic_min(result_ptr, tl.min(vals, axis=0))


@kaldi_jit(do_not_specialize=["num_elem"])
def vec_min_store_kernel_f32(result_ptr, vec_ptr, num_elem, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    vals = tl.load(vec_ptr + offs, mask=offs < num_elem, other=float("inf"))
    tl.store(result_ptr, tl.min(vals, axis=0))


@kaldi_jit(do_not_specialize=["num_elem"])
def vec_max_kernel_f32(result_ptr, vec_ptr, num_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_elem
    vals = tl.load(vec_ptr + offs, mask=mask, other=float("-inf"))
    tl.atomic_max(result_ptr, tl.max(vals, axis=0))


@kaldi_jit(do_not_specialize=["num_elem"])
def vec_max_store_kernel_f32(result_ptr, vec_ptr, num_elem, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    vals = tl.load(vec_ptr + offs, mask=offs < num_elem, other=float("-inf"))
    tl.store(result_ptr, tl.max(vals, axis=0))


def _resolve_mat_shape(mat, rows=None, cols=None):
    if rows is None or cols is None:
        rows = mat.shape[0]
        cols = mat.shape[1]
    return rows, cols, mat.stride(0)


def sum_mat_cols(result, mat, rows=None, cols=None, BLOCK_COLS: int = 128):
    rows, cols, mat_stride = _resolve_mat_shape(mat, rows, cols)
    sum_mat_cols_kernel_f32[(rows,)](result, mat, rows, cols, mat_stride, BLOCK_COLS=BLOCK_COLS)
    return result


def max_mat_cols(result, mat, rows=None, cols=None, BLOCK_COLS: int = 128):
    rows, cols, mat_stride = _resolve_mat_shape(mat, rows, cols)
    max_mat_cols_kernel_f32[(rows,)](result, mat, rows, cols, mat_stride, BLOCK_COLS=BLOCK_COLS)
    return result


def min_mat_cols(result, mat, rows=None, cols=None, BLOCK_COLS: int = 128):
    rows, cols, mat_stride = _resolve_mat_shape(mat, rows, cols)
    min_mat_cols_kernel_f32[(rows,)](result, mat, rows, cols, mat_stride, BLOCK_COLS=BLOCK_COLS)
    return result


def add_row_sum_mat(result, mat, alpha: float = 1.0, beta: float = 0.0, rows=None, cols=None,
                    BLOCK_ROWS: int = 128):
    rows, cols, mat_stride = _resolve_mat_shape(mat, rows, cols)
    # For small matrices the single launch has lower fixed overhead than the
    # tiled partial-reduction pair; retain the same public Triton kernel.
    if rows <= 128 and cols <= 128:
        add_row_sum_mat_kernel_f32[(cols,)](
            result, mat, alpha, beta, rows, cols, mat_stride, BLOCK_ROWS=BLOCK_ROWS
        )
        return result
    # Common implementation for every Triton backend: scale the existing
    # result once (the same kernel clears it when beta=0), then atomically
    # add 2-D tiled partial sums.  No device-type branch is allowed here.
    scale_vector_kernel_f32[((cols + 255) // 256,)](
        result, beta, cols, BLOCK_COLS=256, num_warps=1
    )
    tile_rows, tile_cols = 32, 32
    add_row_sum_mat_partial_kernel_f32[
        ((cols + tile_cols - 1) // tile_cols, (rows + tile_rows - 1) // tile_rows)
    ](result, mat, alpha, rows, cols, mat_stride, BLOCK_ROWS=tile_rows, BLOCK_COLS=tile_cols, num_warps=1)
    return result


def add_col_sum_mat(result, mat, alpha: float = 1.0, beta: float = 0.0, rows=None, cols=None,
                    BLOCK_COLS: int = 256):
    rows, cols, mat_stride = _resolve_mat_shape(mat, rows, cols)
    # Wide, shallow matrices otherwise leave too few programs in flight while
    # each program performs a long serial tile loop.  This uses only public
    # Triton program ids, vector reductions and atomics, so every backend
    # executes the same source and algorithm.
    if rows <= 64 and cols >= 2048:
        add_col_sum_mat_kernel_f32[(rows,)](
            result, mat, alpha, beta, rows, cols, mat_stride,
            # A 4096-wide vector covers the 4321-column compatibility case
            # in two compiler-level chunks instead of the previous 2048-wide
            # launch's three chunks.  This is still the same public Triton
            # kernel and shape-based dispatch used by every backend.
            BLOCK_COLS=4096, num_warps=8,
        )
        return result
    add_col_sum_mat_kernel_f32[(rows,)](
        result, mat, alpha, beta, rows, cols, mat_stride, BLOCK_COLS=BLOCK_COLS,
    )
    return result


def vec_sum(vec, BLOCK: int = 512):
    dim = vec.numel()
    result = torch.zeros(1, device=vec.device, dtype=vec.dtype)
    vec_sum_kernel_f32[((dim + BLOCK - 1) // BLOCK,)](result, vec, dim, BLOCK=BLOCK)
    return result


def vec_min(vec, BLOCK: int = 512):
    dim = vec.numel()
    result = torch.full((1,), float("inf"), device=vec.device, dtype=vec.dtype)
    vec_min_kernel_f32[((dim + BLOCK - 1) // BLOCK,)](result, vec, dim, BLOCK=BLOCK)
    return result


def vec_max(vec, BLOCK: int = 512):
    dim = vec.numel()
    result = torch.full((1,), float("-inf"), device=vec.device, dtype=vec.dtype)
    vec_max_kernel_f32[((dim + BLOCK - 1) // BLOCK,)](result, vec, dim, BLOCK=BLOCK)
    return result


def sum_mat_cols_triton(mat, result, BLOCK_COLS: int = 128):
    return sum_mat_cols(result, mat, BLOCK_COLS=BLOCK_COLS)


def max_mat_cols_triton(mat, result, BLOCK_COLS: int = 128):
    return max_mat_cols(result, mat, BLOCK_COLS=BLOCK_COLS)


def min_mat_cols_triton(mat, result, BLOCK_COLS: int = 128):
    return min_mat_cols(result, mat, BLOCK_COLS=BLOCK_COLS)


def add_row_sum_mat_triton(mat, result, alpha: float = 1.0, beta: float = 0.0,
                           BLOCK_ROWS: int = 128):
    return add_row_sum_mat(result, mat, alpha=alpha, beta=beta, BLOCK_ROWS=BLOCK_ROWS)


def add_col_sum_mat_triton(mat, result, alpha: float = 1.0, beta: float = 0.0,
                           BLOCK_COLS: int = 256):
    return add_col_sum_mat(result, mat, alpha=alpha, beta=beta, BLOCK_COLS=BLOCK_COLS)


def vec_sum_triton(vec, BLOCK: int = 512):
    return vec_sum(vec, BLOCK=BLOCK)


def vec_min_triton(vec, BLOCK: int = 512):
    return vec_min(vec, BLOCK=BLOCK)


def vec_max_triton(vec, BLOCK: int = 512):
    return vec_max(vec, BLOCK=BLOCK)


def vec_sum_store(result, vec, BLOCK: int = 256):
    vec_sum_store_kernel_f32[(1,)](result, vec, vec.numel(), BLOCK=BLOCK)
    return result


def vec_min_store(result, vec, BLOCK: int = 256):
    vec_min_store_kernel_f32[(1,)](result, vec, vec.numel(), BLOCK=BLOCK)
    return result


def vec_max_store(result, vec, BLOCK: int = 256):
    vec_max_store_kernel_f32[(1,)](result, vec, vec.numel(), BLOCK=BLOCK)
    return result


def sum_mat_cols_npu(result, mat, rows=None, cols=None, BLOCK_COLS: int = 32):
    return sum_mat_cols(result, mat, rows=rows, cols=cols, BLOCK_COLS=BLOCK_COLS)


def max_mat_cols_npu(result, mat, rows=None, cols=None, BLOCK_COLS: int = 32):
    return max_mat_cols(result, mat, rows=rows, cols=cols, BLOCK_COLS=BLOCK_COLS)


def min_mat_cols_npu(result, mat, rows=None, cols=None, BLOCK_COLS: int = 32):
    return min_mat_cols(result, mat, rows=rows, cols=cols, BLOCK_COLS=BLOCK_COLS)


def add_row_sum_mat_npu(result, mat, alpha: float = 1.0, beta: float = 0.0,
                        rows=None, cols=None, BLOCK_ROWS: int = 32):
    return add_row_sum_mat(result, mat, alpha=alpha, beta=beta, rows=rows, cols=cols,
                           BLOCK_ROWS=BLOCK_ROWS)


def add_col_sum_mat_npu(result, mat, alpha: float = 1.0, beta: float = 0.0,
                        rows=None, cols=None, BLOCK_COLS: int = 32):
    return add_col_sum_mat(result, mat, alpha=alpha, beta=beta, rows=rows, cols=cols,
                           BLOCK_COLS=BLOCK_COLS)


def vec_sum_npu(vec, BLOCK: int = 32):
    return vec_sum(vec, BLOCK=BLOCK)


def vec_min_npu(vec, BLOCK: int = 32):
    return vec_min(vec, BLOCK=BLOCK)


def vec_max_npu(vec, BLOCK: int = 32):
    return vec_max(vec, BLOCK=BLOCK)
