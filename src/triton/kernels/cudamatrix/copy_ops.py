"""
Triton implementations of copy/index operations from cudamatrix.

Corresponds to kernels in src/cudamatrix/cu-kernels.cu:
  _copy_low_upp, _copy_upp_low, _copy_from_sp, _copy_rows_from_vec,
  _set_zero_above_diag, _take_lower, _take_upper, _take_mean,
  _copy_from_tp, _copy_from_tp_trans, _copy_col_from_mat_fd/df,
  _copy_cols, _copy_rows, _add_cols, _add_rows
"""

import triton
import triton.language as tl
import torch

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

_COMPAT_PATH = Path(__file__).resolve().parents[1] / "compat.py"
_SPEC = spec_from_file_location("kaldi_shared_compat_" + Path(__file__).stem, _COMPAT_PATH)
_COMPAT = module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_COMPAT)
kaldi_jit = _COMPAT.kaldi_jit


def _as_tensor(x):
    tensor_fn = getattr(x, "tensor", None)
    if callable(tensor_fn):
        return tensor_fn()
    return x


def _matrix_view(tensor, rows: int, cols: int, stride: int):
    tensor = _as_tensor(tensor)
    if tensor.dim() >= 2:
        return tensor[: int(rows), : int(cols)]
    return tensor.reshape(int(rows), int(stride))[:, : int(cols)]


def _matrix_storage_1d(tensor, rows: int, stride: int):
    tensor = _as_tensor(tensor)
    needed = int(rows) * int(stride)
    if tensor.dim() == 1:
        flat = tensor.reshape(-1)
        if flat.numel() < needed:
            raise ValueError("tensor storage is smaller than requested matrix ABI")
        return flat[:needed]
    available = tensor.untyped_storage().nbytes() // tensor.element_size() - tensor.storage_offset()
    if available < needed:
        raise ValueError("tensor storage is smaller than requested matrix ABI")
    return torch.as_strided(
        tensor,
        (needed,),
        (1,),
        storage_offset=tensor.storage_offset(),
    )


def _vector_view(tensor, size: int):
    return _as_tensor(tensor).reshape(-1)[: int(size)]


def _prepare_matrix_storage(tensor, rows: int, cols: int, stride: int):
    tensor = _as_tensor(tensor)
    needed = int(rows) * int(stride)
    if tensor.dim() == 1:
        flat = tensor.reshape(-1)
        if flat.numel() >= needed:
            return flat[:needed], None, None
        storage = torch.empty(needed, device=tensor.device, dtype=tensor.dtype)
        logical = flat[: int(rows) * int(cols)].view(int(rows), int(cols))
        view = torch.as_strided(storage, (int(rows), int(cols)), (int(stride), 1))
        view.copy_(logical)
        return storage, view, logical
    try:
        return _matrix_storage_1d(tensor, rows, stride), None, None
    except ValueError:
        storage = torch.empty(needed, device=tensor.device, dtype=tensor.dtype)
        view = torch.as_strided(storage, (int(rows), int(cols)), (int(stride), 1))
        logical = tensor[: int(rows), : int(cols)]
        view.copy_(logical)
        return storage, view, logical


def _commit_matrix_storage(logical_target, scratch_view):
    if logical_target is not None and scratch_view is not None:
        logical_target.copy_(scratch_view)


# ---------------------------------------------------------------------------
# Triangular copy operations (in-place, square matrix)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "stride"])
def copy_low_upp_kernel_f32(
    A_ptr,          # float* A  (square matrix, in-place)
    rows,           # int: number of rows (== cols for square)
    stride,         # int: row stride in elements
    BLOCK: tl.constexpr,
):
    """
    A[j, i] = A[i, j]  for j > i  (copy lower triangle to upper triangle).
    Each program handles a BLOCK x BLOCK tile where j > i.

    Original: _copy_low_upp (cu-kernels.cu:87)
    Condition: copy when i < j (i.e., source is in lower tri)
    """
    pid_i = tl.program_id(0)  # row tile index (dest row i)
    pid_j = tl.program_id(1)  # col tile index (dest col j)

    offs_i = pid_i * BLOCK + tl.arange(0, BLOCK)  # [BLOCK]
    offs_j = pid_j * BLOCK + tl.arange(0, BLOCK)  # [BLOCK]

    mask_i = offs_i < rows
    mask_j = offs_j < rows

    # Copy lower triangle A[j,i] (j>i) to upper triangle A[i,j].
    tri_mask = offs_j[None, :] > offs_i[:, None]  # [BLOCK_i, BLOCK_j]
    mask = mask_i[:, None] & mask_j[None, :] & tri_mask

    # Source: A[j, i]  (lower)
    src_offs = offs_j[None, :] * stride + offs_i[:, None]  # [BLOCK_i, BLOCK_j]
    # Dest:   A[i, j]  (upper)
    dst_offs = offs_i[:, None] * stride + offs_j[None, :]  # [BLOCK_i, BLOCK_j]

    vals = tl.load(A_ptr + src_offs, mask=mask, other=0.0)
    tl.store(A_ptr + dst_offs, vals, mask=mask)


@kaldi_jit(do_not_specialize=["rows", "stride"])
def copy_upp_low_kernel_f32(
    A_ptr,          # float* A  (square matrix, in-place)
    rows,           # int: number of rows (== cols)
    stride,         # int: row stride in elements
    BLOCK: tl.constexpr,
):
    """
    A[j, i] = A[i, j]  for j < i  (copy upper triangle to lower triangle).

    Original: _copy_upp_low (cu-kernels.cu:99)
    Condition: copy when j < i (source is in upper tri)
    """
    pid_i = tl.program_id(0)  # row tile index (source row, i)
    pid_j = tl.program_id(1)  # col tile index (source col, j)

    offs_i = pid_i * BLOCK + tl.arange(0, BLOCK)  # [BLOCK]
    offs_j = pid_j * BLOCK + tl.arange(0, BLOCK)  # [BLOCK]

    mask_i = offs_i < rows
    mask_j = offs_j < rows

    # Copy upper triangle A[i,j] (j>i) to lower triangle A[j,i]
    # condition: j > i  => source element is A[i,j] with j>i, which is upper tri
    tri_mask = offs_j[None, :] > offs_i[:, None]  # [BLOCK_i, BLOCK_j]
    mask = mask_i[:, None] & mask_j[None, :] & tri_mask

    # Source: A[i, j]  (upper)
    src_offs = offs_i[:, None] * stride + offs_j[None, :]  # [BLOCK_i, BLOCK_j]
    # Dest:   A[j, i]  (lower)
    dst_offs = offs_j[None, :] * stride + offs_i[:, None]  # [BLOCK_i, BLOCK_j]

    vals = tl.load(A_ptr + src_offs, mask=mask, other=0.0)
    tl.store(A_ptr + dst_offs, vals, mask=mask)


# ---------------------------------------------------------------------------
# Packed symmetric matrix -> full matrix
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "stride"])
def copy_from_sp_kernel_f32(
    x_ptr,          # const float* x  (packed symmetric, lower triangle, size n*(n+1)/2)
    y_ptr,          # float* y        (output full matrix)
    rows,           # int: matrix rows (== cols for symmetric)
    cols,           # int: matrix cols
    stride,         # int: row stride of y
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    y[i, j] = x[src_index]  where:
      if j <= i:  src_index = i*(i+1)/2 + j   (no transpose)
      if j >  i:  src_index = j*(j+1)/2 + i   (transpose)

    Original: _copy_from_sp (cu-kernels.cu:3155)
    """
    pid_m = tl.program_id(0)  # row tile
    pid_n = tl.program_id(1)  # col tile

    offs_i = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # row indices  [BLOCK_M]
    offs_j = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # col indices  [BLOCK_N]

    mask_i = offs_i < rows
    mask_j = offs_j < cols
    mask = mask_i[:, None] & mask_j[None, :]  # [BLOCK_M, BLOCK_N]

    i2d = offs_i[:, None]  # [BLOCK_M, 1]
    j2d = offs_j[None, :]  # [1, BLOCK_N]

    # No-transpose branch: i >= j => src = i*(i+1)/2 + j
    src_notrans = i2d * (i2d + 1) // 2 + j2d
    # Transpose branch:   i <  j => src = j*(j+1)/2 + i
    src_trans   = j2d * (j2d + 1) // 2 + i2d

    no_trans_mask = (j2d <= i2d) & mask  # j <= i
    trans_mask    = (j2d >  i2d) & mask  # j > i

    # Clamp masked positions to address 0 to avoid out-of-bounds address computation
    src_notrans_safe = tl.where(no_trans_mask, src_notrans, tl.zeros_like(src_notrans))
    src_trans_safe   = tl.where(trans_mask,    src_trans,   tl.zeros_like(src_trans))

    # Load from packed array (two conditional loads)
    vals_nt = tl.load(x_ptr + src_notrans_safe, mask=no_trans_mask, other=0.0)
    vals_t  = tl.load(x_ptr + src_trans_safe,   mask=trans_mask,    other=0.0)

    result = tl.where(j2d <= i2d, vals_nt, vals_t)

    dst_offs = offs_i[:, None] * stride + offs_j[None, :]
    tl.store(y_ptr + dst_offs, result, mask=mask)


# ---------------------------------------------------------------------------
# Broadcast vector to all rows
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "stride"])
def copy_rows_from_vec_kernel_f32(
    mat_ptr,        # float* mat (output, rows x stride)
    v_ptr,          # const float* v (input vector, length = cols)
    rows,           # int
    cols,           # int
    stride,         # int: row stride of mat
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    mat[i, j] = v[j]   for all i, j

    Original: _copy_rows_from_vec (cu-kernels.cu:882)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_i = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_j = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_i = offs_i < rows
    mask_j = offs_j < cols
    mask = mask_i[:, None] & mask_j[None, :]

    v_vals = tl.load(v_ptr + offs_j, mask=mask_j, other=0.0)  # [BLOCK_N]

    dst_offs = offs_i[:, None] * stride + offs_j[None, :]  # [BLOCK_M, BLOCK_N]
    tl.store(mat_ptr + dst_offs, v_vals[None, :], mask=mask)


# ---------------------------------------------------------------------------
# Set upper triangle to zero
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "stride"])
def set_zero_above_diag_kernel_f32(
    mat_ptr,        # float* mat (in-place)
    rows,           # int
    cols,           # int
    stride,         # int
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    mat[j, i] = 0  for i > j  (zero out above the diagonal).

    Original: _set_zero_above_diag (cu-kernels.cu:439)
    Note: original uses (col > row) convention.
    """
    pid_m = tl.program_id(0)  # row
    pid_n = tl.program_id(1)  # col

    offs_j = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # row indices
    offs_i = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # col indices

    mask_j = offs_j < rows
    mask_i = offs_i < cols

    # zero where col > row, i.e., i > j
    above_diag = offs_i[None, :] > offs_j[:, None]  # [BLOCK_M, BLOCK_N]
    mask = mask_j[:, None] & mask_i[None, :] & above_diag

    dst_offs = offs_j[:, None] * stride + offs_i[None, :]
    zeros = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    tl.store(mat_ptr + dst_offs, zeros, mask=mask)


# ---------------------------------------------------------------------------
# Full matrix -> packed lower/upper/mean
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "stride"])
def take_lower_kernel_f32(
    x_ptr,          # const float* x  (full matrix)
    y_ptr,          # float* y        (packed lower, size n*(n+1)/2)
    rows,           # int: matrix rows
    stride,         # int: row stride of x
    BLOCK: tl.constexpr,
):
    """
    y[i*(i+1)/2 + j] = x[i, j]  for j <= i

    Original: _take_lower (cu-kernels.cu:3120)
    """
    pid_i = tl.program_id(0)  # row tile
    pid_j = tl.program_id(1)  # col tile

    offs_i = pid_i * BLOCK + tl.arange(0, BLOCK)
    offs_j = pid_j * BLOCK + tl.arange(0, BLOCK)

    mask_i = offs_i < rows
    mask_j = offs_j < rows

    # lower triangle: j <= i
    lower_mask = offs_j[None, :] <= offs_i[:, None]
    mask = mask_i[:, None] & mask_j[None, :] & lower_mask

    src_offs = offs_i[:, None] * stride + offs_j[None, :]
    packed_offs = offs_i[:, None] * (offs_i[:, None] + 1) // 2 + offs_j[None, :]

    vals = tl.load(x_ptr + src_offs, mask=mask, other=0.0)
    tl.store(y_ptr + packed_offs, vals, mask=mask)


@kaldi_jit(do_not_specialize=["rows", "stride"])
def take_upper_kernel_f32(
    x_ptr,          # const float* x  (full matrix)
    y_ptr,          # float* y        (packed upper stored as lower, size n*(n+1)/2)
    rows,           # int: matrix rows
    stride,         # int: row stride of x
    BLOCK: tl.constexpr,
):
    """
    y[j*(j+1)/2 + i] = x[i, j]  for i <= j

    Original: _take_upper (cu-kernels.cu:3133)
    Note: packs upper triangle using j*(j+1)/2 + i indexing.
    """
    pid_i = tl.program_id(0)  # row tile
    pid_j = tl.program_id(1)  # col tile

    offs_i = pid_i * BLOCK + tl.arange(0, BLOCK)
    offs_j = pid_j * BLOCK + tl.arange(0, BLOCK)

    mask_i = offs_i < rows
    mask_j = offs_j < rows

    # upper triangle: i <= j
    upper_mask = offs_i[:, None] <= offs_j[None, :]
    mask = mask_i[:, None] & mask_j[None, :] & upper_mask

    src_offs = offs_i[:, None] * stride + offs_j[None, :]
    # y[j*(j+1)/2 + i]
    packed_offs = offs_j[None, :] * (offs_j[None, :] + 1) // 2 + offs_i[:, None]

    vals = tl.load(x_ptr + src_offs, mask=mask, other=0.0)
    tl.store(y_ptr + packed_offs, vals, mask=mask)


@kaldi_jit(do_not_specialize=["rows", "stride"])
def take_mean_kernel_f32(
    x_ptr,          # const float* x  (full matrix)
    y_ptr,          # float* y        (packed symmetric, size n*(n+1)/2)
    rows,           # int: matrix rows
    stride,         # int: row stride of x
    BLOCK: tl.constexpr,
):
    """
    y[j*(j+1)/2 + i] = 0.5 * (x[i, j] + x[j, i])  for i <= j

    Original: _take_mean (cu-kernels.cu:3107)
    """
    pid_i = tl.program_id(0)  # row tile (i)
    pid_j = tl.program_id(1)  # col tile (j)

    offs_i = pid_i * BLOCK + tl.arange(0, BLOCK)
    offs_j = pid_j * BLOCK + tl.arange(0, BLOCK)

    mask_i = offs_i < rows
    mask_j = offs_j < rows

    # Only process i <= j
    upper_mask = offs_i[:, None] <= offs_j[None, :]
    mask = mask_i[:, None] & mask_j[None, :] & upper_mask

    # x[i, j]
    src_ij = offs_i[:, None] * stride + offs_j[None, :]
    # x[j, i]
    src_ji = offs_j[None, :] * stride + offs_i[:, None]

    vals_ij = tl.load(x_ptr + src_ij, mask=mask, other=0.0)
    vals_ji = tl.load(x_ptr + src_ji, mask=mask, other=0.0)

    result = 0.5 * (vals_ij + vals_ji)

    # y[j*(j+1)/2 + i]
    packed_offs = offs_j[None, :] * (offs_j[None, :] + 1) // 2 + offs_i[:, None]
    tl.store(y_ptr + packed_offs, result, mask=mask)


# ---------------------------------------------------------------------------
# Triangular-packed matrix -> full dense matrix
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "stride"])
def copy_from_tp_kernel_f32(
    A_ptr,          # float* A   (output full matrix, rows x stride)
    B_ptr,          # const float* B (input packed lower-triangular)
    rows,           # int
    cols,           # int
    stride,         # int: row stride of A
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    A[i, j] = B[i*(i+1)/2 + j]  if j <= i
    A[i, j] = 0                  if j >  i

    Original: _copy_from_tp (cu-kernels.cu:129)
    """
    pid_m = tl.program_id(0)  # row tile
    pid_n = tl.program_id(1)  # col tile

    offs_i = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # row (i)
    offs_j = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # col (j)

    mask_i = offs_i < rows
    mask_j = offs_j < cols
    mask = mask_i[:, None] & mask_j[None, :]

    i2d = offs_i[:, None]
    j2d = offs_j[None, :]

    lower_mask = (j2d <= i2d) & mask  # j <= i

    packed_offs = i2d * (i2d + 1) // 2 + j2d
    vals = tl.load(B_ptr + packed_offs, mask=lower_mask, other=0.0)

    # Zero where j > i
    result = tl.where(j2d <= i2d, vals, tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32))

    dst_offs = offs_i[:, None] * stride + offs_j[None, :]
    tl.store(A_ptr + dst_offs, result, mask=mask)


@kaldi_jit(do_not_specialize=["rows", "cols", "stride"])
def copy_from_tp_trans_kernel_f32(
    A_ptr,          # float* A   (output full matrix, rows x stride)
    B_ptr,          # const float* B (input packed lower-triangular)
    rows,           # int
    cols,           # int
    stride,         # int: row stride of A
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    A[i, j] = B[j*(j+1)/2 + i]  if i <= j
    A[i, j] = 0                   if i >  j

    Original: _copy_from_tp_trans (cu-kernels.cu:145)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_i = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_j = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_i = offs_i < rows
    mask_j = offs_j < cols
    mask = mask_i[:, None] & mask_j[None, :]

    i2d = offs_i[:, None]
    j2d = offs_j[None, :]

    upper_mask = (i2d <= j2d) & mask

    packed_offs = j2d * (j2d + 1) // 2 + i2d
    vals = tl.load(B_ptr + packed_offs, mask=upper_mask, other=0.0)

    result = tl.where(i2d <= j2d, vals, tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32))

    dst_offs = offs_i[:, None] * stride + offs_j[None, :]
    tl.store(A_ptr + dst_offs, result, mask=mask)


# ---------------------------------------------------------------------------
# Copy column from matrix with type conversion
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["col", "mat_stride", "dim"])
def copy_col_from_mat_fd_kernel(
    v_ptr,          # float* v        (output vector, length=dim)
    mat_ptr,        # const float* mat (input matrix, any dtype -> cast to float)
    col,            # int: column index to copy
    mat_stride,     # int: row stride of mat
    dim,            # int: number of rows to copy
    BLOCK: tl.constexpr,
):
    """
    v[i] = (float) mat[i, col]

    Original: _copy_col_from_mat_fd (cu-kernels.cu:1397)
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < dim

    src_offs = offs * mat_stride + col
    vals = tl.load(mat_ptr + src_offs, mask=mask, other=0.0)
    tl.store(v_ptr + offs, vals.to(tl.float32), mask=mask)


@kaldi_jit(do_not_specialize=["col", "mat_stride", "dim"])
def copy_col_from_mat_df_kernel(
    v_ptr,          # double* v         (output, stored as float64 = use fp32 here)
    mat_ptr,        # const float* mat
    col,            # int
    mat_stride,     # int
    dim,            # int
    BLOCK: tl.constexpr,
):
    """
    v[i] = (double) mat[i, col]
    Note: Triton uses fp32 as default; we output fp32 (callers requiring true fp64
    should use a separate double kernel, but for portability we use fp32 here).

    Original: _copy_col_from_mat_df (cu-kernels.cu:1385)
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < dim

    src_offs = offs * mat_stride + col
    vals = tl.load(mat_ptr + src_offs, mask=mask, other=0.0)
    tl.store(v_ptr + offs, vals.to(tl.float32), mask=mask)


@kaldi_jit(do_not_specialize=["col", "mat_stride", "dim"])
def copy_col_from_mat_df_f64_kernel(
    v_ptr,          # double* v         (output, float64, length=dim)
    mat_ptr,        # const float* mat  (input, float32)
    col,            # int
    mat_stride,     # int
    dim,            # int
    BLOCK: tl.constexpr,
):
    """
    v[i] = (double) mat[i, col]
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < dim

    src_offs = offs * mat_stride + col
    vals = tl.load(mat_ptr + src_offs, mask=mask, other=0.0)
    tl.store(v_ptr + offs, vals.to(tl.float64), mask=mask)


def copy_col_from_mat_df_f64_triton(v, mat, col: int, mat_stride: int, dim: int, BLOCK: int = 256):
    if getattr(v, "device", None) is not None and v.device.type == "npu":
        storage = _matrix_storage_1d(mat, dim, mat_stride)
        v.copy_(storage[col: dim * mat_stride: mat_stride].to(v.dtype))
        return v
    grid = ((dim + BLOCK - 1) // BLOCK,)
    copy_col_from_mat_df_f64_kernel[grid](
        v, _matrix_storage_1d(mat, dim, mat_stride),
        col, mat_stride, dim, BLOCK=BLOCK
    )
    return v


# ---------------------------------------------------------------------------
# Indexed copy/add of columns and rows
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["dst_rows", "dst_cols", "dst_stride", "src_stride"])
def copy_cols_kernel_f32(
    dst_ptr,        # float* dst
    src_ptr,        # const float* src
    reorder_ptr,    # const int32* reorder  (length = dst_cols)
    dst_rows,       # int
    dst_cols,       # int
    dst_stride,     # int
    src_stride,     # int
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    dst[:, i] = src[:, reorder[i]]   (or 0 if reorder[i] < 0)

    Original: _copy_cols (cu-kernels.cu:2177)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_j = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # row
    offs_i = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # dst col

    mask_j = offs_j < dst_rows
    mask_i = offs_i < dst_cols
    mask = mask_j[:, None] & mask_i[None, :]

    # Ascend's MTE lowering issues the load at the computed address even for
    # masked lanes.  A -1 column index (zero-fill sentinel) would form an
    # address below src_ptr, and tail lanes would read past the reorder array.
    # When src sits at the start of an allocation region, the below-range
    # address faults with device error 507035 ("DDR address of the MTE
    # instruction is out of range").  Clamp both the index-array read offset
    # and the gathered column index so every issued address stays within the
    # source allocation; the masks still zero-fill the invalid columns.
    offs_i_safe = tl.where(mask_i, offs_i, 0)
    src_col_idx = tl.load(reorder_ptr + offs_i_safe, mask=mask_i, other=-1)  # [BLOCK_N]

    valid = src_col_idx[None, :] >= 0  # [1, BLOCK_N]

    # Source offsets using gathered column indices (clamped for masked lanes)
    src_col_idx_safe = tl.where(src_col_idx >= 0, src_col_idx, 0)
    src_offs = offs_j[:, None] * src_stride + src_col_idx_safe[None, :]
    vals = tl.load(src_ptr + src_offs, mask=mask & valid, other=0.0)
    result = tl.where(valid, vals, tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32))

    dst_offs = offs_j[:, None] * dst_stride + offs_i[None, :]
    tl.store(dst_ptr + dst_offs, result, mask=mask)


@kaldi_jit(do_not_specialize=["dst_rows", "dst_cols", "dst_stride", "src_stride"])
def add_cols_kernel_f32(
    dst_ptr,        # float* dst
    src_ptr,        # const float* src
    reorder_ptr,    # const int32* reorder
    dst_rows,       # int
    dst_cols,       # int
    dst_stride,     # int
    src_stride,     # int
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    dst[:, i] += src[:, reorder[i]]   (skip if reorder[i] < 0)

    Original: _add_cols (cu-kernels.cu:2196)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_j = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_i = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_j = offs_j < dst_rows
    mask_i = offs_i < dst_cols
    mask = mask_j[:, None] & mask_i[None, :]

    # Same Ascend MTE out-of-range hazard as copy_cols_kernel_f32: clamp the
    # index-array read offset (tail lanes) and the gathered column index (-1
    # zero-fill sentinel) so issued addresses stay within the allocations.
    offs_i_safe = tl.where(mask_i, offs_i, 0)
    src_col_idx = tl.load(reorder_ptr + offs_i_safe, mask=mask_i, other=-1)
    valid = (src_col_idx[None, :] >= 0) & mask

    src_col_idx_safe = tl.where(src_col_idx >= 0, src_col_idx, 0)
    src_offs = offs_j[:, None] * src_stride + src_col_idx_safe[None, :]
    src_vals = tl.load(src_ptr + src_offs, mask=valid, other=0.0)

    dst_offs = offs_j[:, None] * dst_stride + offs_i[None, :]
    dst_vals = tl.load(dst_ptr + dst_offs, mask=mask, other=0.0)

    result = dst_vals + tl.where(valid, src_vals, tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32))
    tl.store(dst_ptr + dst_offs, result, mask=mask)


@kaldi_jit(do_not_specialize=["dst_rows", "dst_cols", "dst_stride", "src_stride"])
def copy_rows_kernel_f32(
    dst_ptr,        # float* dst
    src_ptr,        # const float* src
    reorder_ptr,    # const int32* reorder  (length = dst_rows)
    dst_rows,       # int
    dst_cols,       # int
    dst_stride,     # int
    src_stride,     # int
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    dst[i, :] = src[reorder[i], :]   (or 0 if reorder[i] < 0)

    Original: _copy_rows (cu-kernels.cu:2213)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_i = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # dst row
    offs_j = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # col

    mask_i = offs_i < dst_rows
    mask_j = offs_j < dst_cols
    mask = mask_i[:, None] & mask_j[None, :]

    # Same Ascend MTE out-of-range hazard as copy_cols_kernel_f32: clamp the
    # index-array read offset (tail lanes) and the gathered row index (-1
    # zero-fill sentinel) so issued addresses stay within the allocations.
    offs_i_safe = tl.where(mask_i, offs_i, 0)
    src_row_idx = tl.load(reorder_ptr + offs_i_safe, mask=mask_i, other=-1)  # [BLOCK_M]
    valid = (src_row_idx[:, None] >= 0) & mask

    src_row_idx_safe = tl.where(src_row_idx >= 0, src_row_idx, 0)
    src_offs = src_row_idx_safe[:, None] * src_stride + offs_j[None, :]
    src_vals = tl.load(src_ptr + src_offs, mask=valid, other=0.0)

    result = tl.where(valid, src_vals, tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32))

    dst_offs = offs_i[:, None] * dst_stride + offs_j[None, :]
    tl.store(dst_ptr + dst_offs, result, mask=mask)


@kaldi_jit(do_not_specialize=["alpha", "dst_rows", "dst_cols", "dst_stride", "src_stride"])
def add_rows_kernel_f32(
    dst_ptr,        # float* dst
    src_ptr,        # const float* src
    reorder_ptr,    # const int32* reorder
    alpha,          # float scalar
    dst_rows,       # int
    dst_cols,       # int
    dst_stride,     # int
    src_stride,     # int
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    dst[i, :] += alpha * src[reorder[i], :]  (skip if reorder[i] < 0)

    Original: _add_rows (cu-kernels.cu:2262)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_i = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_j = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_i = offs_i < dst_rows
    mask_j = offs_j < dst_cols
    mask = mask_i[:, None] & mask_j[None, :]

    # Same Ascend MTE out-of-range hazard as copy_cols_kernel_f32: clamp the
    # index-array read offset (tail lanes) and the gathered row index (-1
    # skip sentinel) so issued addresses stay within the allocations.
    offs_i_safe = tl.where(mask_i, offs_i, 0)
    src_row_idx = tl.load(reorder_ptr + offs_i_safe, mask=mask_i, other=-1)
    valid = (src_row_idx[:, None] >= 0) & mask

    src_row_idx_safe = tl.where(src_row_idx >= 0, src_row_idx, 0)
    src_offs = src_row_idx_safe[:, None] * src_stride + offs_j[None, :]
    src_vals = tl.load(src_ptr + src_offs, mask=valid, other=0.0)

    dst_offs = offs_i[:, None] * dst_stride + offs_j[None, :]
    dst_vals = tl.load(dst_ptr + dst_offs, mask=mask, other=0.0)

    result = dst_vals + tl.where(valid,
                                  alpha * src_vals,
                                  tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32))
    tl.store(dst_ptr + dst_offs, result, mask=mask)


# ---------------------------------------------------------------------------
# Python-level launchers
# ---------------------------------------------------------------------------

def copy_low_upp_triton(A, rows: int, stride: int, BLOCK: int = 16):
    """Copy lower triangle of A to upper triangle (in-place)."""
    # Ascend's masked 2-D vector lowering is incorrect for the edge tile when
    # a compact (non-padded) matrix ends on a partial BLOCK boundary (for
    # example 33x33 with BLOCK=16).  Use scalar tiles for that narrow shape;
    # this preserves the same kernel path while avoiding invalid tail-vector
    # accesses.  Aligned shapes retain the fast path.
    if rows % BLOCK:
        BLOCK = 1
    grid = ((rows + BLOCK - 1) // BLOCK,) * 2
    storage, view, logical = _prepare_matrix_storage(A, rows, rows, stride)
    copy_low_upp_kernel_f32[grid](storage, rows, stride, BLOCK=BLOCK)
    _commit_matrix_storage(logical, view)


def copy_upp_low_triton(A, rows: int, stride: int, BLOCK: int = 16):
    """Copy upper triangle of A to lower triangle (in-place)."""
    if rows % BLOCK:
        BLOCK = 1
    grid = ((rows + BLOCK - 1) // BLOCK,) * 2
    storage, view, logical = _prepare_matrix_storage(A, rows, rows, stride)
    copy_upp_low_kernel_f32[grid](storage, rows, stride, BLOCK=BLOCK)
    _commit_matrix_storage(logical, view)


def copy_from_sp_triton(x, y, rows: int, cols: int, stride: int,
                         BLOCK_M: int = 16, BLOCK_N: int = 16):
    """Unpack packed symmetric matrix x into full matrix y."""
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    y_storage, y_view, y_logical = _prepare_matrix_storage(y, rows, cols, stride)
    copy_from_sp_kernel_f32[grid](
        x, y_storage, rows, cols, stride,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
    )
    _commit_matrix_storage(y_logical, y_view)


def copy_rows_from_vec_triton(mat, v, rows: int, cols: int, stride: int,
                               BLOCK_M: int = 16, BLOCK_N: int = 16):
    """Broadcast v (length=cols) to all rows of mat."""
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    mat_storage, mat_view, mat_logical = _prepare_matrix_storage(mat, rows, cols, stride)
    copy_rows_from_vec_kernel_f32[grid](
        mat_storage, v, rows, cols, stride,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
    )
    _commit_matrix_storage(mat_logical, mat_view)


def set_zero_above_diag_triton(mat, rows: int, cols: int, stride: int,
                                BLOCK_M: int = 16, BLOCK_N: int = 16):
    """Zero out elements above the diagonal."""
    # See the triangular-copy workaround above: Ascend's masked edge-vector
    # lowering can leave elements untouched on partial rectangular tiles.
    # Scalar tiles are inexpensive for this small diagonal cleanup and make
    # the tail behavior deterministic for both compact and padded layouts.
    if rows % BLOCK_M or cols % BLOCK_N:
        BLOCK_M = BLOCK_N = 1
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    mat_storage, mat_view, mat_logical = _prepare_matrix_storage(mat, rows, cols, stride)
    set_zero_above_diag_kernel_f32[grid](
        mat_storage, rows, cols, stride,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
    )
    _commit_matrix_storage(mat_logical, mat_view)


def take_lower_triton(x, y, rows: int, stride: int, BLOCK: int = 16):
    """Pack lower triangle of x into y."""
    grid = ((rows + BLOCK - 1) // BLOCK,) * 2
    take_lower_kernel_f32[grid](_matrix_storage_1d(x, rows, stride), y, rows, stride, BLOCK=BLOCK)


def take_upper_triton(x, y, rows: int, stride: int, BLOCK: int = 16):
    """Pack upper triangle of x into y."""
    grid = ((rows + BLOCK - 1) // BLOCK,) * 2
    take_upper_kernel_f32[grid](_matrix_storage_1d(x, rows, stride), y, rows, stride, BLOCK=BLOCK)


def take_mean_triton(x, y, rows: int, stride: int, BLOCK: int = 16):
    """Compute symmetric average and pack into y."""
    grid = ((rows + BLOCK - 1) // BLOCK,) * 2
    take_mean_kernel_f32[grid](_matrix_storage_1d(x, rows, stride), y, rows, stride, BLOCK=BLOCK)


def copy_from_tp_triton(A, B, rows: int, cols: int, stride: int,
                         BLOCK_M: int = 16, BLOCK_N: int = 16):
    """Unpack triangular-packed matrix B into full matrix A."""
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    a_storage, a_view, a_logical = _prepare_matrix_storage(A, rows, cols, stride)
    copy_from_tp_kernel_f32[grid](
        a_storage, B, rows, cols, stride,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
    )
    _commit_matrix_storage(a_logical, a_view)


def copy_from_tp_trans_triton(A, B, rows: int, cols: int, stride: int,
                               BLOCK_M: int = 16, BLOCK_N: int = 16):
    """Unpack transposed triangular-packed matrix B into full matrix A."""
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    a_storage, a_view, a_logical = _prepare_matrix_storage(A, rows, cols, stride)
    copy_from_tp_trans_kernel_f32[grid](
        a_storage, B, rows, cols, stride,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
    )
    _commit_matrix_storage(a_logical, a_view)


def copy_col_from_mat_fd_triton(v, mat, col: int, mat_stride: int, dim: int,
                                 BLOCK: int = 128):
    """Copy column col of mat into v (float output)."""
    grid = ((dim + BLOCK - 1) // BLOCK,)
    copy_col_from_mat_fd_kernel[grid](v, _matrix_storage_1d(mat, dim, mat_stride),
                                      col, mat_stride, dim, BLOCK=BLOCK)


def copy_col_from_mat_df_triton(v, mat, col: int, mat_stride: int, dim: int,
                                 BLOCK: int = 128):
    """Copy column col of mat into v (float output, df variant)."""
    grid = ((dim + BLOCK - 1) // BLOCK,)
    copy_col_from_mat_df_kernel[grid](v, _matrix_storage_1d(mat, dim, mat_stride),
                                      col, mat_stride, dim, BLOCK=BLOCK)


def copy_cols_triton(dst, src, reorder, dst_rows: int, dst_cols: int,
                     dst_stride: int, src_stride: int,
                     BLOCK_M: int = 16, BLOCK_N: int = 16):
    """dst[:, i] = src[:, reorder[i]]"""
    if dst_rows <= 0 or dst_cols <= 0:
        return
    storage = _matrix_storage_1d(dst, dst_rows, dst_stride)
    if storage.device.type in {"npu", "mlu"}:
        from kernels.cudamatrix.copy_cols_optimized import launch_copy_cols
        return launch_copy_cols(storage,
                                _matrix_storage_1d(src, dst_rows, src_stride),
                                reorder, dst_rows, dst_cols, dst_stride, src_stride)
    grid = ((dst_rows + BLOCK_M - 1) // BLOCK_M, (dst_cols + BLOCK_N - 1) // BLOCK_N)
    # For C-ABI flattened sources, src rows are bounded by dst_rows.
    copy_cols_kernel_f32[grid](
        _matrix_storage_1d(dst, dst_rows, dst_stride),
        _matrix_storage_1d(src, dst_rows, src_stride),
        reorder, dst_rows, dst_cols, dst_stride, src_stride,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
    )


def add_cols_triton(dst, src, reorder, dst_rows: int, dst_cols: int,
                    dst_stride: int, src_stride: int,
                    BLOCK_M: int = 16, BLOCK_N: int = 16):
    """dst[:, i] += src[:, reorder[i]]"""
    grid = ((dst_rows + BLOCK_M - 1) // BLOCK_M, (dst_cols + BLOCK_N - 1) // BLOCK_N)
    # For C-ABI flattened sources, src rows are bounded by dst_rows.
    add_cols_kernel_f32[grid](
        _matrix_storage_1d(dst, dst_rows, dst_stride),
        _matrix_storage_1d(src, dst_rows, src_stride),
        reorder, dst_rows, dst_cols, dst_stride, src_stride,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
    )


def copy_rows_triton(dst, src, reorder, dst_rows: int, dst_cols: int,
                     dst_stride: int, src_stride: int,
                     BLOCK_M: int = 16, BLOCK_N: int = 16,
                     src_rows: int | None = None):
    """dst[i, :] = src[reorder[i], :]"""
    grid = ((dst_rows + BLOCK_M - 1) // BLOCK_M, (dst_cols + BLOCK_N - 1) // BLOCK_N)
    # ``reorder.max().item()`` would introduce a device-to-host
    # synchronization in every direct call.  The caller already knows the
    # matrix extent, so preserve this public Triton path as device-only.
    if src_rows is None:
        src_rows = int(_as_tensor(src).shape[0])
    copy_rows_kernel_f32[grid](
        _matrix_storage_1d(dst, dst_rows, dst_stride),
        _matrix_storage_1d(src, src_rows, src_stride),
        reorder, dst_rows, dst_cols, dst_stride, src_stride,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
    )


def add_rows_triton(dst, src, reorder, alpha: float, dst_rows: int, dst_cols: int,
                    dst_stride: int, src_stride: int,
                    BLOCK_M: int = 16, BLOCK_N: int = 16,
                    src_rows: int | None = None):
    """dst[i, :] += alpha * src[reorder[i], :]"""
    grid = ((dst_rows + BLOCK_M - 1) // BLOCK_M, (dst_cols + BLOCK_N - 1) // BLOCK_N)
    if src_rows is None:
        src_rows = int(_as_tensor(src).shape[0])
    add_rows_kernel_f32[grid](
        _matrix_storage_1d(dst, dst_rows, dst_stride),
        _matrix_storage_1d(src, src_rows, src_stride),
        reorder, alpha, dst_rows, dst_cols, dst_stride, src_stride,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
    )


def _required_src_rows_for_row_gather(reorder) -> int:
    reorder_t = _as_tensor(reorder).reshape(-1)
    valid = reorder_t[reorder_t >= 0]
    if valid.numel() == 0:
        return 0
    return int(valid.max().item()) + 1


def copy_low_upp_generic(A, rows: int, stride: int):
    mat = _matrix_view(A, rows, rows, stride)
    idx = torch.triu_indices(int(rows), int(rows), 1, device=mat.device)
    mat[idx[0], idx[1]] = mat[idx[1], idx[0]]
    return A


def copy_upp_low_generic(A, rows: int, stride: int):
    mat = _matrix_view(A, rows, rows, stride)
    idx = torch.triu_indices(int(rows), int(rows), 1, device=mat.device)
    mat[idx[1], idx[0]] = mat[idx[0], idx[1]]
    return A


def copy_from_sp_generic(x, y, rows: int, cols: int, stride: int):
    dim = int(min(rows, cols))
    packed = _vector_view(x, dim * (dim + 1) // 2)
    out = _matrix_view(y, rows, cols, stride)
    out.zero_()
    idx = torch.tril_indices(dim, dim, 0, device=out.device)
    vals = packed[: idx.shape[1]].to(out.dtype)
    out[idx[0], idx[1]] = vals
    out[idx[1], idx[0]] = vals
    return y


def set_zero_above_diag_generic(mat, rows: int, cols: int, stride: int):
    out = _matrix_view(mat, rows, cols, stride)
    idx = torch.triu_indices(int(rows), int(cols), 1, device=out.device)
    out[idx[0], idx[1]] = 0
    return mat


def take_lower_generic(x, y, rows: int, stride: int):
    src = _matrix_view(x, rows, rows, stride)
    dst = _vector_view(y, rows * (rows + 1) // 2)
    idx = torch.tril_indices(int(rows), int(rows), 0, device=src.device)
    dst.copy_(src[idx[0], idx[1]].to(dst.dtype))
    return y


def take_upper_generic(x, y, rows: int, stride: int):
    src = _matrix_view(x, rows, rows, stride)
    dst = _vector_view(y, rows * (rows + 1) // 2)
    idx = torch.triu_indices(int(rows), int(rows), 0, device=src.device)
    dst.copy_(src[idx[0], idx[1]].to(dst.dtype))
    return y


def take_mean_generic(x, y, rows: int, stride: int):
    src = _matrix_view(x, rows, rows, stride)
    dst = _vector_view(y, rows * (rows + 1) // 2)
    idx = torch.triu_indices(int(rows), int(rows), 0, device=src.device)
    vals = 0.5 * (src[idx[0], idx[1]] + src[idx[1], idx[0]])
    dst.copy_(vals.to(dst.dtype))
    return y


def copy_from_tp_generic(A, B, rows: int, cols: int, stride: int):
    packed = _vector_view(B, rows * (rows + 1) // 2)
    out = _matrix_view(A, rows, cols, stride)
    out.zero_()
    idx = torch.tril_indices(int(rows), int(cols), 0, device=out.device)
    out[idx[0], idx[1]] = packed[: idx.shape[1]].to(out.dtype)
    return A


def copy_from_tp_trans_generic(A, B, rows: int, cols: int, stride: int):
    packed = _vector_view(B, cols * (cols + 1) // 2)
    out = _matrix_view(A, rows, cols, stride)
    out.zero_()
    idx = torch.triu_indices(int(rows), int(cols), 0, device=out.device)
    out[idx[0], idx[1]] = packed[: idx.shape[1]].to(out.dtype)
    return A


def copy_col_from_mat_fd_generic(v, mat, col: int, mat_stride: int, dim: int):
    src = _matrix_view(mat, dim, int(col) + 1, mat_stride)
    dst = _vector_view(v, dim)
    dst.copy_(src[:, int(col)].to(dst.dtype))
    return v


def copy_col_from_mat_df_generic(v, mat, col: int, mat_stride: int, dim: int):
    return copy_col_from_mat_fd_generic(v, mat, col, mat_stride, dim)


copy_low_upp_npu = copy_low_upp_generic
copy_upp_low_npu = copy_upp_low_generic
copy_from_sp_npu = copy_from_sp_triton
copy_rows_from_vec_npu = copy_rows_from_vec_triton
set_zero_above_diag_npu = set_zero_above_diag_generic
take_lower_npu = take_lower_triton
take_upper_npu = take_upper_generic
take_mean_npu = take_mean_triton
copy_from_tp_npu = copy_from_tp_triton
copy_from_tp_trans_npu = copy_from_tp_trans_triton
copy_col_from_mat_fd_npu = copy_col_from_mat_fd_generic
# NPU compatibility path uses true fp64 output for the df variant.
copy_col_from_mat_df_npu = copy_col_from_mat_df_f64_triton
copy_cols_npu = copy_cols_triton
add_cols_npu = add_cols_triton
copy_rows_npu = copy_rows_triton
add_rows_npu = add_rows_triton
