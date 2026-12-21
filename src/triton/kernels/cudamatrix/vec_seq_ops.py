"""
Triton implementations of vector and sequence operation kernels from cu-kernels.cu.

Covered kernels (A3 向量与序列操作扩展):
  vec_set_one            data[i] = 1.0  (in-place)
  sequence               data[i] = base + i  (float sequence)
  splice                 y[j,i] = x[clamp(j+off[i//in_cols], 0, in_rows-1), i%in_cols]
  randomize              y[j,i] = x[copy_from[j], i]
  vec_apply_ceiling      v[i] = min(v[i], ceiling_val); count[i] = 1.0 if exceeded
  vec_apply_floor        v[i] = max(v[i], floor_val);   count[i] = 1.0 if below
  add_row_ranges         data[row,col] += sum(src[r,col] for r in range(first,second))
  add_to_rows            dst[reorder[j],i] += alpha * src[j,i]  (scatter + atomic_add)
  copy_to_rows           dst[j,i] = src[j,i]  (simplified; AOT/Dispatch not wired)
  sum_column_ranges      data[row,col] = sum(src[row,c] for c in range(first,second))
  apply_mask             mat[i,j] = 0.0 if mask[i,j]==0 else mat[i,j]  (in-place)
  equal_element_mask     mask[i,j] = 1.0 if mat1[i,j]==mat2[i,j] else 0.0
  mul_rows               dst[j,i] *= src[reorder[j],i]  if reorder[j] >= 0
  set_mat_mat_div_mat    dst[i,j] = A[i,j] if C[i,j]==0.0 else A[i,j]*B[i,j]/C[i,j]

Kernel convention:
  - All float32, suffix _f32
  - Triton 3.0: no return inside JIT kernel; use mask for OOB
  - do_not_specialize for all scalar runtime parameters (rows, cols, stride, val, ...)
  - tl.constexpr only for BLOCK_M, BLOCK_N, BLOCK tile sizes
  - Int32Pair* is passed as int32_t* flat array (pair_ptr[idx*2+0]=first, pair_ptr[idx*2+1]=second)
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


# ---------------------------------------------------------------------------
# 1. vec_set_one
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["n"])
def vec_set_one_kernel_f32(
    data_ptr,
    n,
    BLOCK: tl.constexpr,
):
    """data[i] = 1.0  (in-place)"""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(data_ptr + offs, tl.full([BLOCK], 1.0, dtype=tl.float32), mask=mask)


def vec_set_one_triton(data, n: int, BLOCK: int = 256):
    grid = ((n + BLOCK - 1) // BLOCK,)
    vec_set_one_kernel_f32[grid](data, n, BLOCK=BLOCK)
    return data


# ---------------------------------------------------------------------------
# 2. sequence
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["n", "base"])
def sequence_kernel_f32(
    data_ptr,
    n,
    base,
    BLOCK: tl.constexpr,
):
    """data[i] = base + float(i)"""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    vals = base + offs.to(tl.float32)
    tl.store(data_ptr + offs, vals, mask=mask)


def sequence_triton(data, n: int, base: float, BLOCK: int = 256):
    grid = ((n + BLOCK - 1) // BLOCK,)
    sequence_kernel_f32[grid](data, n, base, BLOCK=BLOCK)
    return data


# ---------------------------------------------------------------------------
# 3. splice
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["out_rows", "out_cols", "out_stride",
                                "in_rows", "in_cols", "in_stride"])
def splice_kernel_f32(
    y_ptr,
    x_ptr,
    off_ptr,
    out_rows,
    out_cols,
    out_stride,
    in_rows,
    in_cols,
    in_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """y[j,i] = x[clamp(j + off[i // in_cols], 0, in_rows-1), i % in_cols]"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # output row  j
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)   # output col  i

    mask_out = (offs_m[:, None] < out_rows) & (offs_n[None, :] < out_cols)

    # src_col = i % in_cols
    src_col = offs_n % in_cols  # shape [BLOCK_N]

    # off[i // in_cols]  -- off is int32
    off_idx = offs_n // in_cols  # shape [BLOCK_N]
    # Clamp off_idx to [0, n_off-1] before loading to avoid speculative OOB reads.
    # When offs_n >= out_cols the mask suppresses the result, but hardware may still
    # speculatively access off_ptr + off_idx, causing illegal-memory-access errors.
    off_idx_safe = tl.where(offs_n < out_cols, off_idx, tl.zeros_like(off_idx))
    off_vals = tl.load(off_ptr + off_idx_safe, mask=offs_n < out_cols, other=0)  # [BLOCK_N]
    # off_vals shape [BLOCK_N], need broadcast to [BLOCK_M, BLOCK_N]
    off_vals_2d = off_vals[None, :]  # [1, BLOCK_N] -> broadcast

    # src_row = clamp(j + off[...], 0, in_rows-1)
    src_row_raw = offs_m[:, None] + off_vals_2d.to(tl.int32)
    src_row = tl.maximum(tl.minimum(src_row_raw, in_rows - 1), 0)

    x_offs = src_row * in_stride + src_col[None, :]
    x_vals = tl.load(x_ptr + x_offs, mask=mask_out, other=0.0)

    y_offs = offs_m[:, None] * out_stride + offs_n[None, :]
    tl.store(y_ptr + y_offs, x_vals, mask=mask_out)


def splice_triton(y, x, off, out_rows: int, out_cols: int, out_stride: int,
                  in_rows: int, in_cols: int, in_stride: int,
                  BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((out_rows + BLOCK_M - 1) // BLOCK_M,
            (out_cols + BLOCK_N - 1) // BLOCK_N)
    splice_kernel_f32[grid](y, x, off, out_rows, out_cols, out_stride,
                             in_rows, in_cols, in_stride,
                             BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return y


# ---------------------------------------------------------------------------
# 4. randomize
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["out_rows", "out_cols", "out_stride",
                                "in_rows", "in_cols", "in_stride"])
def randomize_kernel_f32(
    y_ptr,
    x_ptr,
    copy_from_ptr,
    out_rows,
    out_cols,
    out_stride,
    in_rows,
    in_cols,
    in_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """y[j,i] = x[copy_from[j], i]"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # output row j
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)   # col i

    mask_out = (offs_m[:, None] < out_rows) & (offs_n[None, :] < out_cols)

    # Load copy_from[j] -- int32
    src_row = tl.load(copy_from_ptr + offs_m,
                      mask=offs_m < out_rows, other=0)  # [BLOCK_M]
    src_row = tl.maximum(tl.minimum(src_row, in_rows - 1), 0)

    x_offs = src_row[:, None] * in_stride + offs_n[None, :]
    x_vals = tl.load(x_ptr + x_offs, mask=mask_out, other=0.0)

    y_offs = offs_m[:, None] * out_stride + offs_n[None, :]
    tl.store(y_ptr + y_offs, x_vals, mask=mask_out)


def randomize_triton(y, x, copy_from, out_rows: int, out_cols: int, out_stride: int,
                     in_rows: int, in_cols: int, in_stride: int,
                     BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((out_rows + BLOCK_M - 1) // BLOCK_M,
            (out_cols + BLOCK_N - 1) // BLOCK_N)
    randomize_kernel_f32[grid](y, x, copy_from, out_rows, out_cols, out_stride,
                                in_rows, in_cols, in_stride,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return y


# ---------------------------------------------------------------------------
# 5. vec_apply_ceiling
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["dim", "ceiling_val"])
def vec_apply_ceiling_kernel_f32(
    v_ptr,
    ceiling_val,
    count_ptr,
    dim,
    BLOCK: tl.constexpr,
):
    """v[i] = min(v[i], ceiling_val);  count[i] = 1.0 if was exceeded else 0.0
    (in-place for v, out-of-place for count)
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < dim
    v = tl.load(v_ptr + offs, mask=mask, other=0.0)
    exceeded = v > ceiling_val
    v_clamped = tl.where(exceeded, ceiling_val, v)
    tl.store(v_ptr + offs, v_clamped, mask=mask)
    count_vals = tl.where(exceeded, 1.0, 0.0)
    tl.store(count_ptr + offs, count_vals, mask=mask)


def vec_apply_ceiling_triton(v, ceiling_val: float, count, dim: int,
                              BLOCK: int = 256):
    grid = ((dim + BLOCK - 1) // BLOCK,)
    vec_apply_ceiling_kernel_f32[grid](v, ceiling_val, count, dim, BLOCK=BLOCK)
    return v


# ---------------------------------------------------------------------------
# 6. vec_apply_floor
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["dim", "floor_val"])
def vec_apply_floor_kernel_f32(
    v_ptr,
    floor_val,
    count_ptr,
    dim,
    BLOCK: tl.constexpr,
):
    """v[i] = max(v[i], floor_val);  count[i] = 1.0 if was below else 0.0
    (in-place for v, out-of-place for count)
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < dim
    v = tl.load(v_ptr + offs, mask=mask, other=0.0)
    below = v < floor_val
    v_clamped = tl.where(below, floor_val, v)
    tl.store(v_ptr + offs, v_clamped, mask=mask)
    count_vals = tl.where(below, 1.0, 0.0)
    tl.store(count_ptr + offs, count_vals, mask=mask)


def vec_apply_floor_triton(v, floor_val: float, count, dim: int,
                            BLOCK: int = 256):
    grid = ((dim + BLOCK - 1) // BLOCK,)
    vec_apply_floor_kernel_f32[grid](v, floor_val, count, dim, BLOCK=BLOCK)
    return v


# ---------------------------------------------------------------------------
# 7. add_row_ranges
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "stride",
                                "src_rows", "src_cols", "src_stride"])
def add_row_ranges_kernel_f32(
    data_ptr,
    rows,
    cols,
    stride,
    src_ptr,
    src_rows,
    src_cols,
    src_stride,
    indices_ptr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """data[row, col] += sum(src[r, col] for r in range(first, second))
    indices_ptr[row*2+0] = first, indices_ptr[row*2+1] = second

    Implementation: each output row is processed independently with a
    vector-of-cols accumulation over src rows in [first, second).
    We iterate over all src_rows and mask based on range membership.
    This is a BLOCK_M x BLOCK_N tile kernel where the variable-length
    reduction is done per-row using a Python for loop unrolled at compile time.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # row indices in output
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)   # col indices

    mask_out = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)

    # Load current data values
    data_offs = offs_m[:, None] * stride + offs_n[None, :]
    data_vals = tl.load(data_ptr + data_offs, mask=mask_out, other=0.0)

    # Load (first, second) for each row in the tile
    idx_mask = offs_m < rows
    firsts = tl.load(indices_ptr + offs_m * 2 + 0, mask=idx_mask, other=0)  # [BLOCK_M]
    seconds = tl.load(indices_ptr + offs_m * 2 + 1, mask=idx_mask, other=0)  # [BLOCK_M]

    # Accumulate: iterate over src rows, mask by each output row's [first, second)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for r in range(src_rows):
        # For each output row m, check if r is in [firsts[m], seconds[m])
        in_range = (r >= firsts) & (r < seconds)  # [BLOCK_M]
        src_col_mask = offs_n < src_cols          # [BLOCK_N]
        src_offs = r * src_stride + offs_n        # [BLOCK_N]
        src_vals = tl.load(src_ptr + src_offs, mask=src_col_mask, other=0.0)  # [BLOCK_N]
        # Accumulate: in_range[:, None] * src_vals[None, :]
        acc = acc + tl.where(in_range[:, None], src_vals[None, :], 0.0)

    data_vals = data_vals + acc
    tl.store(data_ptr + data_offs, data_vals, mask=mask_out)


def add_row_ranges_triton(data, rows: int, cols: int, stride: int,
                          src, src_rows: int, src_cols: int, src_stride: int,
                          indices, BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M,
            (cols + BLOCK_N - 1) // BLOCK_N)
    add_row_ranges_kernel_f32[grid](data, rows, cols, stride,
                                    src, src_rows, src_cols, src_stride,
                                    indices, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return data


# ---------------------------------------------------------------------------
# 8. add_to_rows  (row gather-reduce; avoids atomic scatter for portability)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["alpha", "src_rows", "src_cols",
                                "src_stride", "dst_stride"])
def add_to_rows_kernel_f32(
    alpha,
    dst_ptr,
    src_ptr,
    reorder_ptr,
    src_rows,
    src_cols,
    src_stride,
    dst_stride,
    BLOCK_M: tl.constexpr,  # should be 1 for scatter safety
    BLOCK_N: tl.constexpr,
):
    """dst[row, i] += alpha * sum(src[j, i] for j where reorder[j] == row).

    The original CUDA path uses atomic scatter writes. For cross-platform AOT,
    especially on Ascend, indirect atomic_add has proven brittle. This kernel
    instead computes each destination row independently and reduces matching
    source rows inside the program, preserving semantics without atomic writes.
    Destination logical row range is assumed to match [0, src_rows).
    """
    pid_m = tl.program_id(0)   # destination row block
    pid_n = tl.program_id(1)   # col block
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # destination rows
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)   # [BLOCK_N]

    mask_m = offs_m < src_rows
    mask_n = offs_n < src_cols

    dst_offs = offs_m[:, None] * dst_stride + offs_n[None, :]
    valid_dst = mask_m[:, None] & mask_n[None, :]
    dst_vals = tl.load(dst_ptr + dst_offs, mask=valid_dst, other=0.0)

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for src_row in range(src_rows):
        reorder_val = tl.load(reorder_ptr + src_row)
        row_match = (reorder_val == offs_m) & mask_m
        src_offs = src_row * src_stride + offs_n
        src_vals = tl.load(src_ptr + src_offs, mask=mask_n, other=0.0)
        acc = acc + tl.where(row_match[:, None], src_vals[None, :], 0.0)

    tl.store(dst_ptr + dst_offs, dst_vals + alpha * acc, mask=valid_dst)


def add_to_rows_triton(alpha: float, dst, src, reorder,
                       src_rows: int, src_cols: int, src_stride: int,
                       dst_stride: int,
                       BLOCK_M: int = 1, BLOCK_N: int = 16):
    grid = ((src_rows + BLOCK_M - 1) // BLOCK_M,
            (src_cols + BLOCK_N - 1) // BLOCK_N)
    add_to_rows_kernel_f32[grid](alpha, dst, src, reorder,
                                  src_rows, src_cols, src_stride, dst_stride,
                                  BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return dst


# ---------------------------------------------------------------------------
# 9. copy_to_rows  (simplified: contiguous dst matrix, no NULL row-ptr support)
# NOTE: The original CUDA kernel signature is  Real* const* dst  (array of row ptrs).
#       Triton AOT cannot represent device-side pointer arrays.
#       This kernel uses a simplified interface: dst is treated as a contiguous matrix.
#       Dispatch layer design decision: NOT wired into Dispatch (same as copy_col_from_mat_df).
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["src_rows", "src_cols", "src_stride", "dst_stride"])
def copy_to_rows_kernel_f32(
    dst_ptr,
    src_ptr,
    src_rows,
    src_cols,
    src_stride,
    dst_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """dst[j,i] = src[j,i]  (simplified: dst is contiguous matrix, no NULL ptr support)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < src_rows) & (offs_n[None, :] < src_cols)
    src_offs = offs_m[:, None] * src_stride + offs_n[None, :]
    dst_offs = offs_m[:, None] * dst_stride + offs_n[None, :]
    vals = tl.load(src_ptr + src_offs, mask=mask, other=0.0)
    tl.store(dst_ptr + dst_offs, vals, mask=mask)


def copy_to_rows_triton(dst, src, src_rows: int, src_cols: int,
                        src_stride: int, dst_stride: int,
                        BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((src_rows + BLOCK_M - 1) // BLOCK_M,
            (src_cols + BLOCK_N - 1) // BLOCK_N)
    copy_to_rows_kernel_f32[grid](dst, src, src_rows, src_cols, src_stride, dst_stride,
                                   BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return dst


# ---------------------------------------------------------------------------
# 10. sum_column_ranges
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "stride",
                                "src_rows", "src_cols", "src_stride"])
def sum_column_ranges_kernel_f32(
    data_ptr,
    rows,
    cols,
    stride,
    src_ptr,
    src_rows,
    src_cols,
    src_stride,
    indices_ptr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """data[row, col] = sum(src[row, c] for c in range(first, second))
    indices_ptr[col*2+0] = first, indices_ptr[col*2+1] = second
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # row
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)   # col

    mask_out = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)

    # Load (first, second) for each col in the tile
    idx_mask = offs_n < cols
    firsts = tl.load(indices_ptr + offs_n * 2 + 0, mask=idx_mask, other=0)   # [BLOCK_N]
    seconds = tl.load(indices_ptr + offs_n * 2 + 1, mask=idx_mask, other=0)  # [BLOCK_N]

    # Accumulate: iterate over src cols, mask by each output col's [first, second)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for c in range(src_cols):
        # For each output col n, check if c is in [firsts[n], seconds[n])
        in_range = (c >= firsts) & (c < seconds)   # [BLOCK_N]
        src_row_mask = offs_m < src_rows            # [BLOCK_M]
        src_offs = offs_m * src_stride + c          # [BLOCK_M]
        src_vals = tl.load(src_ptr + src_offs, mask=src_row_mask, other=0.0)  # [BLOCK_M]
        # Accumulate: src_vals[:, None] * in_range[None, :]
        acc = acc + tl.where(in_range[None, :], src_vals[:, None], 0.0)

    data_offs = offs_m[:, None] * stride + offs_n[None, :]
    tl.store(data_ptr + data_offs, acc, mask=mask_out)


def sum_column_ranges_triton(data, rows: int, cols: int, stride: int,
                              src, src_rows: int, src_cols: int, src_stride: int,
                              indices, BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M,
            (cols + BLOCK_N - 1) // BLOCK_N)
    sum_column_ranges_kernel_f32[grid](data, rows, cols, stride,
                                       src, src_rows, src_cols, src_stride,
                                       indices, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return data


# ---------------------------------------------------------------------------
# 11. apply_mask
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["mat_rows", "mat_cols", "mat_stride", "mask_stride"])
def apply_mask_kernel_f32(
    mat_ptr,
    mask_ptr,
    mat_rows,
    mat_cols,
    mat_stride,
    mask_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """mat[i,j] = 0.0 if mask[i,j]==0 else mat[i,j]  (in-place)
    mask is int8 (char).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_valid = (offs_m[:, None] < mat_rows) & (offs_n[None, :] < mat_cols)
    mat_offs = offs_m[:, None] * mat_stride + offs_n[None, :]
    mask_offs = offs_m[:, None] * mask_stride + offs_n[None, :]
    mat_vals = tl.load(mat_ptr + mat_offs, mask=mask_valid, other=0.0)
    mask_vals = tl.load(mask_ptr + mask_offs, mask=mask_valid,
                        other=tl.zeros([], dtype=tl.int8)).to(tl.int8)
    result = tl.where(mask_vals == 0, tl.zeros_like(mat_vals), mat_vals)
    tl.store(mat_ptr + mat_offs, result, mask=mask_valid)


def apply_mask_triton(mat, mask, mat_rows: int, mat_cols: int,
                      mat_stride: int, mask_stride: int,
                      BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((mat_rows + BLOCK_M - 1) // BLOCK_M,
            (mat_cols + BLOCK_N - 1) // BLOCK_N)
    apply_mask_kernel_f32[grid](mat, mask, mat_rows, mat_cols, mat_stride, mask_stride,
                                 BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return mat


# ---------------------------------------------------------------------------
# 12. equal_element_mask
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols",
                                "mat1_stride", "mat2_stride", "mask_stride"])
def equal_element_mask_kernel_f32(
    mat1_ptr,
    mat2_ptr,
    mask_ptr,
    rows,
    cols,
    mat1_stride,
    mat2_stride,
    mask_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """mask[i,j] = 1.0 if mat1[i,j] == mat2[i,j] else 0.0"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_valid = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    mat1_offs = offs_m[:, None] * mat1_stride + offs_n[None, :]
    mat2_offs = offs_m[:, None] * mat2_stride + offs_n[None, :]
    mask_offs = offs_m[:, None] * mask_stride + offs_n[None, :]
    a = tl.load(mat1_ptr + mat1_offs, mask=mask_valid, other=0.0)
    b = tl.load(mat2_ptr + mat2_offs, mask=mask_valid, other=1.0)  # other != 0 ensures mismatch
    result = tl.where(a == b, 1.0, 0.0)
    tl.store(mask_ptr + mask_offs, result, mask=mask_valid)


def equal_element_mask_triton(mat1, mat2, mask, rows: int, cols: int,
                               mat1_stride: int, mat2_stride: int, mask_stride: int,
                               BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M,
            (cols + BLOCK_N - 1) // BLOCK_N)
    equal_element_mask_kernel_f32[grid](mat1, mat2, mask, rows, cols,
                                        mat1_stride, mat2_stride, mask_stride,
                                        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return mask


# ---------------------------------------------------------------------------
# 13. mul_rows  (in-place: dst[j,i] *= src[reorder[j],i])
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["dst_rows", "dst_cols", "dst_stride", "src_stride"])
def mul_rows_kernel_f32(
    dst_ptr,
    src_ptr,
    reorder_ptr,
    dst_rows,
    dst_cols,
    dst_stride,
    src_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """dst[j,i] *= src[reorder[j], i]  if reorder[j] >= 0  (in-place)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_valid = (offs_m[:, None] < dst_rows) & (offs_n[None, :] < dst_cols)

    # Load reorder[j].  Ascend's MTE lowering issues the load at the computed
    # address even for masked lanes, so clamp the index-array read offset (tail
    # lanes would read past the reorder array) and the gathered row index (the
    # -1 skip sentinel would form an address below src_ptr; device error 507035
    # when src sits at an allocation-region start).  Same pattern as the
    # copy_rows/copy_cols clamp fix in copy_ops.py.
    offs_m_safe = tl.where(offs_m < dst_rows, offs_m, 0)
    src_row = tl.load(reorder_ptr + offs_m_safe,
                      mask=offs_m < dst_rows, other=-1)  # [BLOCK_M]

    dst_offs = offs_m[:, None] * dst_stride + offs_n[None, :]
    dst_vals = tl.load(dst_ptr + dst_offs, mask=mask_valid, other=0.0)

    src_row_safe = tl.where(src_row >= 0, src_row, 0)
    src_offs = src_row_safe[:, None] * src_stride + offs_n[None, :]
    # Only load where reorder[j] >= 0
    valid_reorder = mask_valid & (src_row[:, None] >= 0)
    src_vals = tl.load(src_ptr + src_offs, mask=valid_reorder, other=1.0)

    result = tl.where(valid_reorder, dst_vals * src_vals, dst_vals)
    tl.store(dst_ptr + dst_offs, result, mask=mask_valid)


def mul_rows_triton(dst, src, reorder, dst_rows: int, dst_cols: int,
                    dst_stride: int, src_stride: int,
                    BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((dst_rows + BLOCK_M - 1) // BLOCK_M,
            (dst_cols + BLOCK_N - 1) // BLOCK_N)
    mul_rows_kernel_f32[grid](dst, src, reorder, dst_rows, dst_cols,
                               dst_stride, src_stride,
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return dst


# ---------------------------------------------------------------------------
# 14. set_mat_mat_div_mat
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols",
                                "dst_stride", "a_stride", "b_stride", "c_stride"])
def set_mat_mat_div_mat_kernel_f32(
    A_ptr,
    B_ptr,
    C_ptr,
    dst_ptr,
    rows,
    cols,
    dst_stride,
    a_stride,
    b_stride,
    c_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """dst[i,j] = A[i,j] if C[i,j] == 0.0 else A[i,j] * B[i,j] / C[i,j]"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_valid = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    a_offs = offs_m[:, None] * a_stride + offs_n[None, :]
    b_offs = offs_m[:, None] * b_stride + offs_n[None, :]
    c_offs = offs_m[:, None] * c_stride + offs_n[None, :]
    dst_offs = offs_m[:, None] * dst_stride + offs_n[None, :]
    a = tl.load(A_ptr + a_offs, mask=mask_valid, other=0.0)
    b = tl.load(B_ptr + b_offs, mask=mask_valid, other=0.0)
    c = tl.load(C_ptr + c_offs, mask=mask_valid, other=1.0)
    result = tl.where(c == 0.0, a, a * b / c)
    tl.store(dst_ptr + dst_offs, result, mask=mask_valid)


def set_mat_mat_div_mat_triton(A, B, C, dst, rows: int, cols: int,
                                dst_stride: int, a_stride: int, b_stride: int,
                                c_stride: int,
                                BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M,
            (cols + BLOCK_N - 1) // BLOCK_N)
    set_mat_mat_div_mat_kernel_f32[grid](A, B, C, dst, rows, cols,
                                         dst_stride, a_stride, b_stride, c_stride,
                                         BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return dst

# Compatibility aliases for NPU-side unit/integration scripts.
vec_set_one_npu = vec_set_one_triton
sequence_npu = sequence_triton
splice_npu = splice_triton
randomize_npu = randomize_triton
vec_apply_ceiling_npu = vec_apply_ceiling_triton
vec_apply_floor_npu = vec_apply_floor_triton
add_row_ranges_npu = add_row_ranges_triton
add_to_rows_npu = add_to_rows_triton
copy_to_rows_npu = copy_to_rows_triton
sum_column_ranges_npu = sum_column_ranges_triton
apply_mask_npu = apply_mask_triton
equal_element_mask_npu = equal_element_mask_triton
mul_rows_npu = mul_rows_triton
set_mat_mat_div_mat_npu = set_mat_mat_div_mat_triton
