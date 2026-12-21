"""
Triton implementations of trace and diagonal operations from cudamatrix.

Corresponds to kernels in src/cudamatrix/cu-kernels.cu:
  _trace_mat_mat_trans, _trace_mat_mat,
  _add_diag_mat_mat_MNT, _add_diag_mat_mat_MTN, _add_diag_mat_mat_MN,
  _set_diag, _set_diag_packed, _add_diag_packed, _scale_diag_packed,
  _vec_copy_diag_from_packed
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


# ---------------------------------------------------------------------------
# Trace: tr(A * B^T) = sum_i sum_j A[i,j] * B[i,j]
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "A_stride", "B_stride"])
def trace_mat_mat_trans_kernel_f32(
    result_ptr,     # float* result  (scalar, must be zero-initialized)
    A_ptr,          # const float* A
    B_ptr,          # const float* B
    rows,           # int
    cols,           # int
    A_stride,       # int: row stride of A
    B_stride,       # int: row stride of B
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    result += sum_i sum_j A[i,j] * B[i,j]   (element-wise product sum = tr(A B^T))

    Uses atomic_add to accumulate across blocks.
    Original: _trace_mat_mat_trans_atomic (cu-kernels.cu:1009)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_i = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_j = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_i = offs_i < rows
    mask_j = offs_j < cols
    mask = mask_i[:, None] & mask_j[None, :]

    A_offs = offs_i[:, None] * A_stride + offs_j[None, :]
    B_offs = offs_i[:, None] * B_stride + offs_j[None, :]

    A_vals = tl.load(A_ptr + A_offs, mask=mask, other=0.0)
    B_vals = tl.load(B_ptr + B_offs, mask=mask, other=0.0)

    partial = tl.sum(A_vals * B_vals)

    tl.atomic_add(result_ptr, partial)


# ---------------------------------------------------------------------------
# Trace: tr(A * B) = sum_i sum_k A[i,k] * B[k,i]
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["A_rows", "A_cols", "A_stride", "B_stride"])
def trace_mat_mat_kernel_f32(
    partial_ptr,    # float* partial [grid_m * grid_k]
    A_ptr,          # const float* A  (A_rows x A_cols)
    B_ptr,          # const float* B  (A_cols x A_rows, B_stride per row)
    A_rows,         # int: rows of A
    A_cols,         # int: cols of A (== rows of B)
    A_stride,       # int: row stride of A
    B_stride,       # int: row stride of B
    BLOCK_M: tl.constexpr,  # tile along A rows
    BLOCK_K: tl.constexpr,  # tile along A cols (= B rows)
    PARTIAL_COLS: tl.constexpr,
):
    """
    Compute one tile's contribution to tr(A * B) and atomically accumulate
    it into the scalar result.  PARTIAL_COLS is retained for the generated
    launcher ABI, although the scalar reduction does not use it.
    """
    pid_m = tl.program_id(0)  # tile over i
    pid_k = tl.program_id(1)  # tile over k

    # Keep the tile addressing one-dimensional.  The Hygon Triton 3.0
    # compiler has an IndexError in its semantic pass for this kernel when
    # broadcasting two independent 1-D index vectors into a 2-D tensor.
    # A flattened tile is equivalent and avoids that compiler path.
    tile = tl.arange(0, BLOCK_M * BLOCK_K)
    tile_i = tile // BLOCK_K
    tile_k = tile % BLOCK_K
    offs_i = pid_m * BLOCK_M + tile_i
    offs_k = pid_k * BLOCK_K + tile_k

    mask = (offs_i < A_rows) & (offs_k < A_cols)

    # A[i, k]
    A_offs = offs_i * A_stride + offs_k
    A_vals = tl.load(A_ptr + A_offs, mask=mask, other=0.0)

    # B[k, i]
    B_offs = offs_k * B_stride + offs_i
    B_vals = tl.load(B_ptr + B_offs, mask=mask, other=0.0)

    partial = tl.sum(A_vals * B_vals)
    # The NVIDIA implementation uses the same scalar atomic reduction.  Keep
    # this form for cross-platform semantic parity while retaining the
    # flattened addressing above for the Hygon compiler workaround.
    tl.atomic_add(partial_ptr, partial)


# ---------------------------------------------------------------------------
# v = alpha * diag(M * N^T) + beta * v
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["alpha", "beta", "rows", "cols", "M_stride", "N_stride"])
def add_diag_mat_mat_MNT_kernel_f32(
    v_ptr,          # float* v  (length = rows, in-place)
    M_ptr,          # const float* M  (rows x cols)
    N_ptr,          # const float* N  (rows x cols, logically N^T for dot product)
    alpha,          # float
    beta,           # float
    rows,           # int: number of rows (= length of v)
    cols,           # int: number of cols of M and N
    M_stride,       # int: row stride of M
    N_stride,       # int: row stride of N
    BLOCK_K: tl.constexpr,  # tile size along cols (reduction dimension)
):
    """
    v[i] = alpha * dot(M[i,:], N[i,:]) + beta * v[i]
         = alpha * sum_j M[i,j] * N[i,j] + beta * v[i]

    One program per row i. Reduction over cols with BLOCK_K.
    Original: _add_diag_mat_mat_MNT (cu-kernels.cu:1196)
    """
    i = tl.program_id(0)

    # Row-wise dot product: sum over j
    acc = tl.zeros((), dtype=tl.float32)

    for j_start in tl.range(0, cols, BLOCK_K):
        offs_j = j_start + tl.arange(0, BLOCK_K)
        mask_j = offs_j < cols

        M_vals = tl.load(M_ptr + i * M_stride + offs_j, mask=mask_j, other=0.0)
        N_vals = tl.load(N_ptr + i * N_stride + offs_j, mask=mask_j, other=0.0)
        acc += tl.sum(M_vals * N_vals)

    v_old = tl.load(v_ptr + i)
    tl.store(v_ptr + i, alpha * acc + beta * v_old)


# ---------------------------------------------------------------------------
# v = alpha * diag(M^T * N) + beta * v
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["alpha", "beta", "cols", "rows", "M_stride", "N_stride"])
def add_diag_mat_mat_MTN_kernel_f32(
    v_ptr,          # float* v  (length = cols)
    M_ptr,          # const float* M  (rows x cols)
    N_ptr,          # const float* N  (rows x cols)
    alpha,          # float
    beta,           # float
    cols,           # int: number of columns (= length of v)
    rows,           # int: number of rows of M and N (reduction dimension)
    M_stride,       # int: row stride of M
    N_stride,       # int: row stride of N
    BLOCK_K: tl.constexpr,
):
    """
    v[j] = alpha * dot(M[:,j], N[:,j]) + beta * v[j]
         = alpha * sum_i M[i,j] * N[i,j] + beta * v[j]

    One program per column j. Reduction over rows with BLOCK_K.
    Original: _add_diag_mat_mat_MTN (cu-kernels.cu:1240)
    """
    j = tl.program_id(0)

    acc = tl.zeros((), dtype=tl.float32)

    for i_start in tl.range(0, rows, BLOCK_K):
        offs_i = i_start + tl.arange(0, BLOCK_K)
        mask_i = offs_i < rows

        M_vals = tl.load(M_ptr + offs_i * M_stride + j, mask=mask_i, other=0.0)
        N_vals = tl.load(N_ptr + offs_i * N_stride + j, mask=mask_i, other=0.0)
        acc += tl.sum(M_vals * N_vals)

    v_old = tl.load(v_ptr + j)
    tl.store(v_ptr + j, alpha * acc + beta * v_old)


# ---------------------------------------------------------------------------
# v = alpha * diag(M * N) + beta * v
# M has shape [out_dim x reduce_dim], N has shape [reduce_dim x out_dim]
# and v has length out_dim. Each output j gets sum_k M[j,k] * N[k,j].
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["alpha", "beta", "out_dim", "reduce_dim", "M_stride", "N_stride"])
def add_diag_mat_mat_MN_kernel_f32(
    v_ptr,
    M_ptr,
    N_ptr,
    alpha,
    beta,
    out_dim,
    reduce_dim,
    M_stride,
    N_stride,
    BLOCK_K: tl.constexpr,
):
    """
    v[j] = alpha * sum_k M[j,k] * N[k,j] + beta * v[j]

    Original: _add_diag_mat_mat_MN (cu-kernels.cu:1297)
    """
    j = tl.program_id(0)

    acc = tl.zeros((), dtype=tl.float32)

    for k_start in tl.range(0, reduce_dim, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        mask_k = offs_k < reduce_dim

        M_vals = tl.load(M_ptr + j * M_stride + offs_k, mask=mask_k, other=0.0)
        N_vals = tl.load(N_ptr + offs_k * N_stride + j, mask=mask_k, other=0.0)
        acc += tl.sum(M_vals * N_vals)

    v_old = tl.load(v_ptr + j)
    tl.store(v_ptr + j, alpha * acc + beta * v_old)


# ---------------------------------------------------------------------------
# Set diagonal elements
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["value", "rows", "cols", "stride"])
def set_diag_kernel_f32(
    mat_ptr,        # float* mat (in-place)
    value,          # float: value to set
    rows,           # int
    cols,           # int
    stride,         # int: row stride
    BLOCK: tl.constexpr,
):
    """
    mat[i, i] = value  for i < min(rows, cols)

    Original: _set_diag (cu-kernels.cu:399)
    """
    pid = tl.program_id(0)
    offs_i = pid * BLOCK + tl.arange(0, BLOCK)
    min_dim = rows if rows < cols else cols
    mask = offs_i < min_dim

    diag_offs = offs_i * stride + offs_i
    tl.store(mat_ptr + diag_offs, tl.full((BLOCK,), value, dtype=tl.float32), mask=mask)


@kaldi_jit(do_not_specialize=["value", "dim_size"])
def set_diag_packed_kernel_f32(
    mat_ptr,        # float* packed mat (size = dim*(dim+1)/2)
    value,          # float
    dim_size,       # int: dimension
    BLOCK: tl.constexpr,
):
    """
    mat_packed[(i+1)*(i+2)/2 - 1] = value   (diagonal elements of packed matrix)

    Original: _set_diag_packed (cu-kernels.cu:409)
    Index: (i+1)*(i+2)/2 - 1 = i*(i+1)/2 + i
    """
    pid = tl.program_id(0)
    offs_i = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs_i < dim_size

    packed_offs = (offs_i + 1) * (offs_i + 2) // 2 - 1
    tl.store(mat_ptr + packed_offs, tl.full((BLOCK,), value, dtype=tl.float32), mask=mask)


@kaldi_jit(do_not_specialize=["value", "dim_size"])
def add_diag_packed_kernel_f32(
    mat_ptr,        # float* packed mat
    value,          # float: value to add to each diagonal element
    dim_size,       # int
    BLOCK: tl.constexpr,
):
    """
    mat_packed[(i+1)*(i+2)/2 - 1] += value

    Original: _add_diag_packed (cu-kernels.cu:419)
    """
    pid = tl.program_id(0)
    offs_i = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs_i < dim_size

    packed_offs = (offs_i + 1) * (offs_i + 2) // 2 - 1
    old_vals = tl.load(mat_ptr + packed_offs, mask=mask, other=0.0)
    tl.store(mat_ptr + packed_offs, old_vals + value, mask=mask)


@kaldi_jit(do_not_specialize=["value", "dim_size"])
def scale_diag_packed_kernel_f32(
    mat_ptr,        # float* packed mat
    value,          # float: scale factor
    dim_size,       # int
    BLOCK: tl.constexpr,
):
    """
    mat_packed[(i+1)*(i+2)/2 - 1] *= value

    (No direct CUDA equivalent; corresponds to ScaleDiag in CuSpMatrix)
    """
    pid = tl.program_id(0)
    offs_i = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs_i < dim_size

    packed_offs = (offs_i + 1) * (offs_i + 2) // 2 - 1
    old_vals = tl.load(mat_ptr + packed_offs, mask=mask, other=0.0)
    tl.store(mat_ptr + packed_offs, old_vals * value, mask=mask)


@kaldi_jit(do_not_specialize=["dim_size"])
def vec_copy_diag_from_packed_kernel_f32(
    dst_ptr,        # float* dst (vector, length = dim)
    src_ptr,        # const float* src (packed matrix)
    dim_size,       # int
    BLOCK: tl.constexpr,
):
    """
    dst[i] = src[(i+1)*(i+2)/2 - 1]  (diagonal of packed matrix -> vector)

    Original: _vec_copy_diag_from_packed (cu-kernels.cu:3145)
    """
    pid = tl.program_id(0)
    offs_i = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs_i < dim_size

    packed_offs = (offs_i + 1) * (offs_i + 2) // 2 - 1
    vals = tl.load(src_ptr + packed_offs, mask=mask, other=0.0)
    tl.store(dst_ptr + offs_i, vals, mask=mask)


# ---------------------------------------------------------------------------
# Python-level launchers
# ---------------------------------------------------------------------------

def trace_mat_mat_trans_triton(A, B, rows: int, cols: int,
                                A_stride: int, B_stride: int,
                                BLOCK_M: int = 16, BLOCK_N: int = 16,
                                return_device_result: bool = False):
    """
    Compute tr(A * B^T) = sum_ij A[i,j]*B[i,j].
    Returns a Python float.
    """
    import torch
    result = torch.zeros(1, device=A.device, dtype=torch.float32)
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    trace_mat_mat_trans_kernel_f32[grid](
        result, A, B, rows, cols, A_stride, B_stride,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=1,
    )
    return result if return_device_result else result.item()


def trace_mat_mat_triton(A, B, A_rows: int, A_cols: int,
                          A_stride: int, B_stride: int,
                          BLOCK_M: int = 16, BLOCK_K: int = 16,
                          return_device_result: bool = False):
    """
    Compute tr(A * B) = sum_i sum_k A[i,k] * B[k,i].
    Returns a Python float.
    """
    import torch
    grid = ((A_rows + BLOCK_M - 1) // BLOCK_M, (A_cols + BLOCK_K - 1) // BLOCK_K)
    result = torch.zeros(1, device=A.device, dtype=torch.float32)
    trace_mat_mat_kernel_f32[grid](
        result, A, B, A_rows, A_cols, A_stride, B_stride,
        BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, PARTIAL_COLS=grid[1], num_warps=1,
    )
    return result if return_device_result else result.item()


def add_diag_mat_mat_MNT_triton(v, M, N, alpha: float, beta: float,
                                  rows: int, cols: int,
                                  M_stride: int, N_stride: int,
                                  BLOCK_K: int = 128):
    """v[i] = alpha * dot(M[i,:], N[i,:]) + beta * v[i]"""
    add_diag_mat_mat_MNT_kernel_f32[(rows,)](
        v, M, N, alpha, beta, rows, cols, M_stride, N_stride, BLOCK_K=BLOCK_K,
    )


def add_diag_mat_mat_MTN_triton(v, M, N, alpha: float, beta: float,
                                  cols: int, rows: int,
                                  M_stride: int, N_stride: int,
                                  BLOCK_K: int = 128):
    """v[j] = alpha * dot(M[:,j], N[:,j]) + beta * v[j]"""
    add_diag_mat_mat_MTN_kernel_f32[(cols,)](
        v, M, N, alpha, beta, cols, rows, M_stride, N_stride, BLOCK_K=BLOCK_K,
    )


def add_diag_mat_mat_MN_triton(v, M, N, alpha: float, beta: float,
                                 out_dim: int, reduce_dim: int,
                                 M_stride: int, N_stride: int,
                                 BLOCK_K: int = 128):
    """v[j] = alpha * sum_k M[j,k] * N[k,j] + beta * v[j]."""
    add_diag_mat_mat_MN_kernel_f32[(out_dim,)](
        v, M, N, alpha, beta, out_dim, reduce_dim, M_stride, N_stride, BLOCK_K=BLOCK_K,
    )


def set_diag_triton(mat, value: float, rows: int, cols: int, stride: int, BLOCK: int = 64):
    """Set diagonal of mat to value."""
    min_dim = min(rows, cols)
    grid = ((min_dim + BLOCK - 1) // BLOCK,)
    set_diag_kernel_f32[grid](mat, value, rows, cols, stride, BLOCK=BLOCK)


def set_diag_packed_triton(mat, value: float, dim: int, BLOCK: int = 64):
    """Set diagonal elements of packed matrix to value."""
    grid = ((dim + BLOCK - 1) // BLOCK,)
    set_diag_packed_kernel_f32[grid](mat, value, dim, BLOCK=BLOCK)


def add_diag_packed_triton(mat, value: float, dim: int, BLOCK: int = 64):
    """Add value to diagonal elements of packed matrix."""
    grid = ((dim + BLOCK - 1) // BLOCK,)
    add_diag_packed_kernel_f32[grid](mat, value, dim, BLOCK=BLOCK)


def scale_diag_packed_triton(mat, value: float, dim: int, BLOCK: int = 64):
    """Scale diagonal elements of packed matrix."""
    grid = ((dim + BLOCK - 1) // BLOCK,)
    scale_diag_packed_kernel_f32[grid](mat, value, dim, BLOCK=BLOCK)


def vec_copy_diag_from_packed_triton(dst, src, dim: int, BLOCK: int = 64):
    """Copy diagonal of packed matrix into vector."""
    grid = ((dim + BLOCK - 1) // BLOCK,)
    vec_copy_diag_from_packed_kernel_f32[grid](dst, src, dim, BLOCK=BLOCK)


def trace_mat_mat_trans_generic(result, A, B, rows: int, cols: int):
    result_t = _as_tensor(result)
    A_t = _as_tensor(A)
    B_t = _as_tensor(B)
    result_t.fill_(torch.sum(A_t[:rows, :cols] * B_t[:rows, :cols]).to(result_t.dtype))
    return result


def trace_mat_mat_generic(result, A, B, rows: int, cols: int):
    result_t = _as_tensor(result)
    A_t = _as_tensor(A)
    B_t = _as_tensor(B)
    val = torch.sum(A_t[:rows, :cols] * B_t[:cols, :rows].transpose(0, 1))
    result_t.fill_(val.to(result_t.dtype))
    return result


def add_diag_mat_mat_MNT_generic(v, M, N, alpha: float, beta: float,
                                 rows: int, cols: int, M_stride: int | None = None,
                                 N_stride: int | None = None):
    v_t = _as_tensor(v).reshape(-1)[: int(rows)]
    M_t = _as_tensor(M)[: int(rows), : int(cols)]
    N_t = _as_tensor(N)[: int(rows), : int(cols)]
    acc = torch.sum(M_t * N_t, dim=1)
    v_t.copy_((float(alpha) * acc + float(beta) * v_t).to(v_t.dtype))
    return v


def add_diag_mat_mat_MTN_generic(v, M, N, alpha: float, beta: float,
                                 cols: int, rows: int, M_stride: int | None = None,
                                 N_stride: int | None = None):
    v_t = _as_tensor(v).reshape(-1)[: int(cols)]
    M_t = _as_tensor(M)[: int(rows), : int(cols)]
    N_t = _as_tensor(N)[: int(rows), : int(cols)]
    acc = torch.sum(M_t * N_t, dim=0)
    v_t.copy_((float(alpha) * acc + float(beta) * v_t).to(v_t.dtype))
    return v


def add_diag_mat_mat_MN_generic(v, M, N, alpha: float, beta: float,
                                out_dim: int, reduce_dim: int,
                                M_stride: int | None = None, N_stride: int | None = None):
    v_t = _as_tensor(v).reshape(-1)[: int(out_dim)]
    M_t = _as_tensor(M)[: int(out_dim), : int(reduce_dim)]
    N_t = _as_tensor(N)[: int(reduce_dim), : int(out_dim)]
    acc = torch.sum(M_t * N_t.transpose(0, 1), dim=1)
    v_t.copy_((float(alpha) * acc + float(beta) * v_t).to(v_t.dtype))
    return v


def set_diag_generic(mat, value_or_vec, rows: int, cols: int | None = None, stride: int | None = None):
    mat_t = _as_tensor(mat)
    cols = rows if cols is None else int(cols)
    min_dim = min(int(rows), cols)
    diag = torch.arange(min_dim, device=mat_t.device)
    if hasattr(value_or_vec, "shape") or hasattr(value_or_vec, "tensor"):
        vec = _as_tensor(value_or_vec).reshape(-1)[:min_dim].to(mat_t.dtype)
        mat_t[diag, diag] = vec
    else:
        mat_t[diag, diag] = float(value_or_vec)
    return mat


def _packed_diag_indices(dim: int, device):
    offs = torch.arange(int(dim), device=device, dtype=torch.long)
    return offs * (offs + 3) // 2


def set_diag_packed_generic(mat, value_or_vec, dim: int):
    mat_t = _as_tensor(mat).reshape(-1)
    idx = _packed_diag_indices(dim, mat_t.device)
    if hasattr(value_or_vec, "shape") or hasattr(value_or_vec, "tensor"):
        vec = _as_tensor(value_or_vec).reshape(-1)[: int(dim)].to(mat_t.dtype)
        mat_t[idx] = vec
    else:
        mat_t[idx] = float(value_or_vec)
    return mat


def add_diag_packed_generic(mat, value_or_vec, alpha_or_dim, dim: int | None = None):
    mat_t = _as_tensor(mat).reshape(-1)
    if dim is None:
        dim = int(alpha_or_dim)
        idx = _packed_diag_indices(dim, mat_t.device)
        mat_t[idx] += float(value_or_vec)
    else:
        alpha = float(alpha_or_dim)
        idx = _packed_diag_indices(dim, mat_t.device)
        vec = _as_tensor(value_or_vec).reshape(-1)[: int(dim)].to(mat_t.dtype)
        mat_t[idx] += alpha * vec
    return mat


def scale_diag_packed_generic(mat, value: float, dim: int):
    mat_t = _as_tensor(mat).reshape(-1)
    idx = _packed_diag_indices(dim, mat_t.device)
    mat_t[idx] *= float(value)
    return mat


def vec_copy_diag_from_packed_generic(dst, src, dim: int):
    dst_t = _as_tensor(dst).reshape(-1)[: int(dim)]
    src_t = _as_tensor(src).reshape(-1)
    idx = _packed_diag_indices(dim, src_t.device)
    dst_t.copy_(src_t[idx].to(dst_t.dtype))
    return dst


trace_mat_mat_trans_npu = trace_mat_mat_trans_generic
trace_mat_mat_npu = trace_mat_mat_generic
add_diag_mat_mat_npu = add_diag_mat_mat_MNT_generic
add_diag_mat_mat_MNT_npu = add_diag_mat_mat_MNT_generic
add_diag_mat_mat_MTN_npu = add_diag_mat_mat_MTN_generic
add_diag_mat_mat_MN_npu = add_diag_mat_mat_MN_generic
set_diag_npu = set_diag_generic
set_diag_packed_npu = set_diag_packed_generic
add_diag_packed_npu = add_diag_packed_generic
scale_diag_packed_npu = scale_diag_packed_generic
vec_copy_diag_from_packed_npu = vec_copy_diag_from_packed_generic
