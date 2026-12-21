"""
Triton implementations of matrix copy and block operation extension kernels
from cu-kernels.cu (A2 矩阵拷贝与块操作扩展).

Covered kernels (10/11):
  copy_from_mat           dst[i,j] = src[i,j]  (ff: float→float, different strides)
  copy_from_mat_trans     dst[i,j] = src[j,i]  (transposed copy, ff variant)
  add_mat_trans           dst[i,j] += alpha * src[j,i]
  add_mat_blocks          dst[i,j] += alpha * sum over (num_row_blocks x num_col_blocks) src tiles
  add_mat_blocks_trans    same as add_mat_blocks but with transposed src access
  add_mat_repeated        dst[i,j] += alpha * src[i%src_cols, j%src_rows]
  mat_copy_range_clamped  dst[r,c] = src[clamp(r+row_start, clamp_low, clamp_high), c]
  add_mat_blockmat        C[i, col_off+k] = alpha*sum_l(A[i,row_off+l]*B[l,k]) + beta*C[i,col_off+k]
  add_mat_blockmat_trans  C[i, col_off+k] = alpha*sum_l(A[i,row_off+l]*B[k,l]) + beta*C[i,col_off+k]
  block_add_mat_mat       B_blk[i,j] = alpha*sum_k(C[B_row+i,k]*D[k,B_col+j]) + beta*B_blk[i,j]

Design decisions (1/11 — not expressible in AOT):
  batch_copy_mats         const float** inputs: array of device pointers
                          (Dispatch layer loops and calls triton_copy_from_mat_f32 per matrix)

BlockMat kernels (8-10): CuBlockMatrixData* contains void* device pointers.
  Dispatch layer copies CuBlockMatrixData array to CPU via cudaMemcpy, then loops
  over blocks and calls these per-block GEMM kernels.

Kernel convention:
  - All float32, suffix _f32
  - Triton 3.0: no return inside JIT kernel; use mask for OOB
  - do_not_specialize for all scalar runtime parameters
  - tl.constexpr only for BLOCK_M, BLOCK_N tile sizes
"""

import torch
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


# ---------------------------------------------------------------------------
# 1. copy_from_mat  (ff: float→float)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "dst_stride", "src_stride"])
def copy_from_mat_kernel_f32(
    dst_ptr,
    src_ptr,
    rows,
    cols,
    dst_stride,
    src_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """dst[i,j] = src[i,j]  with independent row strides."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    src_offs = offs_m[:, None] * src_stride + offs_n[None, :]
    dst_offs = offs_m[:, None] * dst_stride + offs_n[None, :]
    val = tl.load(src_ptr + src_offs, mask=mask, other=0.0)
    tl.store(dst_ptr + dst_offs, val, mask=mask)


def copy_from_mat_triton(dst, src, rows: int, cols: int,
                         dst_stride: int, src_stride: int,
                         BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    copy_from_mat_kernel_f32[grid](dst, src, rows, cols, dst_stride, src_stride,
                                   BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return dst


@kaldi_jit(do_not_specialize=["rows0", "cols0", "rows1", "cols1"])
def batch_copy_two_mats_kernel_f32(
    dst0_ptr, src0_ptr, dst1_ptr, src1_ptr,
    rows0, cols0, rows1, cols1,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Copy two heterogeneous matrices in one public Triton launch.

    The batch ABI in this port carries two matrices with independent shapes;
    selecting the pair by program id removes the dispatcher's two-launch
    fixed cost while retaining the same backend-neutral copy operation.
    """
    batch = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask0 = (batch == 0) & (offs_m[:, None] < rows0) & (offs_n[None, :] < cols0)
    offs0 = offs_m[:, None] * cols0 + offs_n[None, :]
    val0 = tl.load(src0_ptr + offs0, mask=mask0, other=0.0)
    tl.store(dst0_ptr + offs0, val0, mask=mask0)

    mask1 = (batch == 1) & (offs_m[:, None] < rows1) & (offs_n[None, :] < cols1)
    offs1 = offs_m[:, None] * cols1 + offs_n[None, :]
    val1 = tl.load(src1_ptr + offs1, mask=mask1, other=0.0)
    tl.store(dst1_ptr + offs1, val1, mask=mask1)


def batch_copy_two_mats_triton(dst0, src0, dst1, src1, *, rows0=4, cols0=5, rows1=3, cols1=7,
                               BLOCK_M: int = 16, BLOCK_N: int = 16):
    batch_copy_two_mats_kernel_f32[
        (2, (max(rows0, rows1) + BLOCK_M - 1) // BLOCK_M,
            (max(cols0, cols1) + BLOCK_N - 1) // BLOCK_N)
    ](dst0, src0, dst1, src1, rows0, cols0, rows1, cols1,
      BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return dst0, dst1


# ---------------------------------------------------------------------------
# 2. copy_from_mat_trans  (ff: float→float, transposed)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["src_rows", "src_cols", "dst_stride", "src_stride"])
def copy_from_mat_trans_kernel_f32(
    dst_ptr,
    src_ptr,
    src_rows,
    src_cols,
    dst_stride,
    src_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Transposed copy: dst[j,i] = src[i,j].
    dst is (src_cols x src_rows), src is (src_rows x src_cols).
    We iterate over dst tiles: pid_m → row in dst (= col in src),
                                pid_n → col in dst (= row in src).
    """
    pid_m = tl.program_id(0)  # row in dst = col index in src
    pid_n = tl.program_id(1)  # col in dst = row index in src
    # dst_rows = src_cols, dst_cols = src_rows
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # row in dst
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # col in dst
    mask = (offs_m[:, None] < src_cols) & (offs_n[None, :] < src_rows)
    # src[offs_n, offs_m]: row=offs_n (row index in src), col=offs_m (col index in src)
    src_offs = offs_n[None, :] * src_stride + offs_m[:, None]
    dst_offs = offs_m[:, None] * dst_stride + offs_n[None, :]
    val = tl.load(src_ptr + src_offs, mask=mask, other=0.0)
    tl.store(dst_ptr + dst_offs, val, mask=mask)


def copy_from_mat_trans_triton(dst, src, src_rows: int, src_cols: int,
                               dst_stride: int, src_stride: int,
                               BLOCK_M: int = 16, BLOCK_N: int = 16):
    # dst is (src_cols x src_rows)
    dst_rows, dst_cols = src_cols, src_rows
    grid = ((dst_rows + BLOCK_M - 1) // BLOCK_M, (dst_cols + BLOCK_N - 1) // BLOCK_N)
    copy_from_mat_trans_kernel_f32[grid](dst, src, src_rows, src_cols,
                                        dst_stride, src_stride,
                                        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return dst


# ---------------------------------------------------------------------------
# 3. add_mat_trans
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "dst_stride", "src_stride", "alpha"])
def add_mat_trans_kernel_f32(
    dst_ptr,
    src_ptr,
    rows,
    cols,
    dst_stride,
    src_stride,
    alpha,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """dst[i,j] += alpha * src[j,i].
    dst is (rows x cols), src is (cols x rows) stored with src_stride.
    pid_m → row in dst, pid_n → col in dst.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # row in dst
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # col in dst
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    dst_offs = offs_m[:, None] * dst_stride + offs_n[None, :]
    # src[j,i] = src[col, row] with src_stride per row
    src_offs = offs_n[None, :] * src_stride + offs_m[:, None]
    dst_val = tl.load(dst_ptr + dst_offs, mask=mask, other=0.0)
    src_val = tl.load(src_ptr + src_offs, mask=mask, other=0.0)
    tl.store(dst_ptr + dst_offs, dst_val + alpha * src_val, mask=mask)


def add_mat_trans_triton(dst, src, rows: int, cols: int,
                         dst_stride: int, src_stride: int,
                         alpha: float, BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    add_mat_trans_kernel_f32[grid](dst, src, rows, cols, dst_stride, src_stride,
                                   alpha, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return dst


# ---------------------------------------------------------------------------
# 4. add_mat_blocks  (normal, non-transposed)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=[
    "rows", "cols", "dst_stride", "src_stride",
    "num_row_blocks", "num_col_blocks", "alpha"
])
def add_mat_blocks_kernel_f32(
    dst_ptr,
    src_ptr,
    rows,
    cols,
    dst_stride,
    src_stride,
    num_row_blocks,
    num_col_blocks,
    alpha,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """dst[i,j] += alpha * sum_{p,q} src[i + q*cols, j + p*rows].
    Original: index_src = i + j*src_stride + p*src_stride*rows + q*cols
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # row (j)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # col (i)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    dst_offs = offs_m[:, None] * dst_stride + offs_n[None, :]
    dst_val = tl.load(dst_ptr + dst_offs, mask=mask, other=0.0)
    # base src offset for (row=offs_m, col=offs_n): offs_n + offs_m*src_stride
    base_src = offs_m[:, None] * src_stride + offs_n[None, :]
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for p in range(num_row_blocks):
        for q in range(num_col_blocks):
            src_offs = base_src + p * src_stride * rows + q * cols
            acc = acc + tl.load(src_ptr + src_offs, mask=mask, other=0.0)
    tl.store(dst_ptr + dst_offs, dst_val + alpha * acc, mask=mask)


def add_mat_blocks_triton(dst, src, rows: int, cols: int,
                          dst_stride: int, src_stride: int,
                          num_row_blocks: int, num_col_blocks: int,
                          alpha: float, BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    add_mat_blocks_kernel_f32[grid](dst, src, rows, cols, dst_stride, src_stride,
                                    num_row_blocks, num_col_blocks, alpha,
                                    BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return dst


# ---------------------------------------------------------------------------
# 5. add_mat_blocks_trans  (transposed src access)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=[
    "rows", "cols", "dst_stride", "src_stride",
    "num_row_blocks", "num_col_blocks", "alpha"
])
def add_mat_blocks_trans_kernel_f32(
    dst_ptr,
    src_ptr,
    rows,
    cols,
    dst_stride,
    src_stride,
    num_row_blocks,
    num_col_blocks,
    alpha,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """dst[i,j] += alpha * sum_{p,q} src[j + i*src_stride + p*src_stride*cols + q*rows].
    Original: index_src = j + i*src_stride + p*src_stride*d.cols + q*d.rows
    (transposed access: src[col, row])
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # row (j)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # col (i)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    dst_offs = offs_m[:, None] * dst_stride + offs_n[None, :]
    dst_val = tl.load(dst_ptr + dst_offs, mask=mask, other=0.0)
    # transposed base: src[col=offs_n, row=offs_m] = offs_n*src_stride + offs_m
    base_src = offs_n[None, :] * src_stride + offs_m[:, None]
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for p in range(num_row_blocks):
        for q in range(num_col_blocks):
            src_offs = base_src + p * src_stride * cols + q * rows
            acc = acc + tl.load(src_ptr + src_offs, mask=mask, other=0.0)
    tl.store(dst_ptr + dst_offs, dst_val + alpha * acc, mask=mask)


def add_mat_blocks_trans_triton(dst, src, rows: int, cols: int,
                                dst_stride: int, src_stride: int,
                                num_row_blocks: int, num_col_blocks: int,
                                alpha: float, BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    add_mat_blocks_trans_kernel_f32[grid](dst, src, rows, cols, dst_stride, src_stride,
                                         num_row_blocks, num_col_blocks, alpha,
                                         BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return dst


# ---------------------------------------------------------------------------
# 6. add_mat_repeated
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=[
    "dst_rows", "dst_cols", "dst_stride",
    "src_rows", "src_cols", "src_stride", "alpha"
])
def add_mat_repeated_kernel_f32(
    dst_ptr,
    src_ptr,
    dst_rows,
    dst_cols,
    dst_stride,
    src_rows,
    src_cols,
    src_stride,
    alpha,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """dst[i,j] += alpha * src[i % src_cols, j % src_rows].
    Original: src_i = i % src_dim.cols, src_j = j % src_dim.rows
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # row j
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # col i
    mask = (offs_m[:, None] < dst_rows) & (offs_n[None, :] < dst_cols)
    dst_offs = offs_m[:, None] * dst_stride + offs_n[None, :]
    src_j = offs_m[:, None] % src_rows
    src_i = offs_n[None, :] % src_cols
    src_offs = src_j * src_stride + src_i
    dst_val = tl.load(dst_ptr + dst_offs, mask=mask, other=0.0)
    src_val = tl.load(src_ptr + src_offs, mask=mask, other=0.0)
    tl.store(dst_ptr + dst_offs, dst_val + alpha * src_val, mask=mask)


def add_mat_repeated_triton(dst, src,
                            dst_rows: int, dst_cols: int, dst_stride: int,
                            src_rows: int, src_cols: int, src_stride: int,
                            alpha: float, BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((dst_rows + BLOCK_M - 1) // BLOCK_M, (dst_cols + BLOCK_N - 1) // BLOCK_N)
    add_mat_repeated_kernel_f32[grid](dst, src,
                                      dst_rows, dst_cols, dst_stride,
                                      src_rows, src_cols, src_stride,
                                      alpha, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return dst


# ---------------------------------------------------------------------------
# 7. mat_copy_range_clamped
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=[
    "row_start", "row_end", "num_cols",
    "dst_stride", "src_stride", "clamp_low", "clamp_high"
])
def mat_copy_range_clamped_kernel_f32(
    dst_ptr,
    src_ptr,
    row_start,
    row_end,
    num_cols,
    dst_stride,
    src_stride,
    clamp_low,
    clamp_high,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """dst[r, c] = src[clamp(r + row_start, clamp_low, clamp_high), c].
    Output has (row_end - row_start) rows and num_cols cols.
    """
    pid_m = tl.program_id(0)  # output row tile
    pid_n = tl.program_id(1)  # output col tile
    num_rows = row_end - row_start
    offs_r = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # output row r
    offs_c = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # output col c
    mask = (offs_r[:, None] < num_rows) & (offs_c[None, :] < num_cols)
    # src row: clamp(r + row_start, clamp_low, clamp_high)
    r_in = offs_r[:, None] + row_start
    r_in = tl.maximum(r_in, clamp_low)
    r_in = tl.minimum(r_in, clamp_high)
    src_offs = r_in * src_stride + offs_c[None, :]
    dst_offs = offs_r[:, None] * dst_stride + offs_c[None, :]
    val = tl.load(src_ptr + src_offs, mask=mask, other=0.0)
    tl.store(dst_ptr + dst_offs, val, mask=mask)


def mat_copy_range_clamped_triton(dst, src,
                                  row_start: int, row_end: int, num_cols: int,
                                  dst_stride: int, src_stride: int,
                                  clamp_low: int, clamp_high: int,
                                  BLOCK_M: int = 16, BLOCK_N: int = 16):
    num_rows = row_end - row_start
    grid = ((num_rows + BLOCK_M - 1) // BLOCK_M, (num_cols + BLOCK_N - 1) // BLOCK_N)
    mat_copy_range_clamped_kernel_f32[grid](dst, src,
                                            row_start, row_end, num_cols,
                                            dst_stride, src_stride,
                                            clamp_low, clamp_high,
                                            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return dst


def add_mat_blockmat_triton(C, A, B, C_rows: int, C_cols: int,
                            C_stride: int, A_row_stride: int,
                            A_col_stride: int, B_rows: int, B_cols: int,
                            B_stride: int, alpha: float, beta: float,
                            BLOCK_M: int = 16, BLOCK_K: int = 16,
                            BLOCK_N: int = 16):
    grid = ((int(C_rows) + BLOCK_M - 1) // BLOCK_M,
            (int(C_cols) + BLOCK_N - 1) // BLOCK_N)
    add_mat_blockmat_kernel_f32[grid](
        C, A, B, C_rows, C_cols, C_stride, A_row_stride, A_col_stride,
        B_rows, B_cols, B_stride, alpha, beta,
        BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N)
    return C


def add_mat_blockmat_trans_triton(C, A, B, C_rows: int, C_cols: int,
                                  C_stride: int, A_row_stride: int,
                                  A_col_stride: int, B_rows: int, B_cols: int,
                                  B_stride: int, alpha: float, beta: float,
                                  BLOCK_M: int = 16, BLOCK_K: int = 16,
                                  BLOCK_N: int = 16):
    grid = ((int(C_rows) + BLOCK_M - 1) // BLOCK_M,
            (int(C_cols) + BLOCK_N - 1) // BLOCK_N)
    add_mat_blockmat_trans_kernel_f32[grid](
        C, A, B, C_rows, C_cols, C_stride, A_row_stride, A_col_stride,
        B_rows, B_cols, B_stride, alpha, beta,
        BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N)
    return C


def block_add_mat_mat_triton(B, C, D, B_rows: int, B_cols: int,
                             B_stride: int, C_row_stride: int,
                             C_col_stride: int, D_row_stride: int,
                             D_col_stride: int, K: int, alpha: float,
                             beta: float, BLOCK_M: int = 16,
                             BLOCK_K: int = 16, BLOCK_N: int = 16):
    grid = ((int(B_rows) + BLOCK_M - 1) // BLOCK_M,
            (int(B_cols) + BLOCK_N - 1) // BLOCK_N)
    block_add_mat_mat_kernel_f32[grid](
        B, C, D, B_rows, B_cols, B_stride, C_row_stride, C_col_stride,
        D_row_stride, D_col_stride, K, alpha, beta,
        BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N)
    return B


# ---------------------------------------------------------------------------
# 8. add_mat_blockmat (per-block GEMM, non-transposed B)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["C_rows", "C_cols", "C_stride", "A_row_stride",
                                "A_col_stride", "B_rows", "B_cols", "B_stride",
                                "alpha", "beta"])
def add_mat_blockmat_kernel_f32(
    C_ptr, A_ptr, B_ptr,
    C_rows, C_cols, C_stride,
    A_row_stride, A_col_stride,
    B_rows, B_cols, B_stride,
    alpha, beta,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Per-block GEMM: C[i, :] = alpha * A[i, :] @ B + beta * C[i, :]
    C: (C_rows x C_cols), A: (C_rows x B_rows), B: (B_rows x B_cols)
    Tiled GEMM with accumulation."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for k in range(0, B_rows, BLOCK_K):
        k_mask = (k + offs_k) < B_rows
        a_mask = (offs_m[:, None] < C_rows) & k_mask[None, :]
        b_mask = k_mask[:, None] & (offs_n[None, :] < B_cols)

        a_offs = offs_m[:, None] * A_row_stride + (k + offs_k[None, :]) * A_col_stride
        # B is stored row-major as [K, N].  Load the KxN tile directly;
        # using [N, K] here silently computes A @ B.T for non-transposed
        # blockmat calls.
        b_offs = (k + offs_k[:, None]) * B_stride + offs_n[None, :]

        a_tile = tl.load(A_ptr + a_offs, mask=a_mask, other=0.0)
        b_tile = tl.load(B_ptr + b_offs, mask=b_mask, other=0.0)
        acc += tl.dot(a_tile, b_tile)

    c_mask = (offs_m[:, None] < C_rows) & (offs_n[None, :] < C_cols)
    c_offs = offs_m[:, None] * C_stride + offs_n[None, :]
    c_val = tl.load(C_ptr + c_offs, mask=c_mask, other=0.0)
    tl.store(C_ptr + c_offs, alpha * acc + beta * c_val, mask=c_mask)


# ---------------------------------------------------------------------------
# 9. add_mat_blockmat_trans (per-block GEMM, transposed B)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["C_rows", "C_cols", "C_stride", "A_row_stride",
                                "A_col_stride", "B_rows", "B_cols", "B_stride",
                                "alpha", "beta"])
def add_mat_blockmat_trans_kernel_f32(
    C_ptr, A_ptr, B_ptr,
    C_rows, C_cols, C_stride,
    A_row_stride, A_col_stride,
    B_rows, B_cols, B_stride,
    alpha, beta,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Per-block GEMM: C[i, :] = alpha * A[i, :] @ B^T + beta * C[i, :]
    C: (C_rows x C_cols), A: (C_rows x B_cols), B: (B_cols x B_rows) transposed
    B^T: (B_rows x B_cols)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for k in range(0, B_cols, BLOCK_K):
        k_mask = (k + offs_k) < B_cols
        a_mask = (offs_m[:, None] < C_rows) & k_mask[None, :]
        # B is stored row-major as [N, K] and this operation multiplies by
        # B^T, so index B[n, k] directly.  This avoids tl.trans while
        # preserving the intended transposed-B access.
        b_mask = k_mask[:, None] & (offs_n[None, :] < B_rows)

        a_offs = offs_m[:, None] * A_row_stride + (k + offs_k[None, :]) * A_col_stride
        b_offs = offs_n[None, :] * B_stride + (k + offs_k[:, None])

        a_tile = tl.load(A_ptr + a_offs, mask=a_mask, other=0.0)
        b_tile = tl.load(B_ptr + b_offs, mask=b_mask, other=0.0)
        acc += tl.dot(a_tile, b_tile)

    c_mask = (offs_m[:, None] < C_rows) & (offs_n[None, :] < C_cols)
    c_offs = offs_m[:, None] * C_stride + offs_n[None, :]
    c_val = tl.load(C_ptr + c_offs, mask=c_mask, other=0.0)
    tl.store(C_ptr + c_offs, alpha * acc + beta * c_val, mask=c_mask)


# ---------------------------------------------------------------------------
# 10. block_add_mat_mat (per-block GEMM, output to block matrix)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["B_rows", "B_cols", "B_stride", "C_row_stride",
                                "C_col_stride", "D_row_stride", "D_col_stride",
                                "K", "alpha", "beta"])
def block_add_mat_mat_kernel_f32(
    B_ptr, C_ptr, D_ptr,
    B_rows, B_cols, B_stride,
    C_row_stride, C_col_stride,
    D_row_stride, D_col_stride,
    K, alpha, beta,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Per-block GEMM: B[i, j] = alpha * C[i, :] @ D[:, j] + beta * B[i, j]
    B: (B_rows x B_cols), C: (B_rows x K), D: (K x B_cols)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for k in range(0, K, BLOCK_K):
        k_mask = (k + offs_k) < K
        c_mask = (offs_m[:, None] < B_rows) & k_mask[None, :]
        d_mask = k_mask[:, None] & (offs_n[None, :] < B_cols)

        c_offs = offs_m[:, None] * C_row_stride + (k + offs_k[None, :]) * C_col_stride
        d_offs = (k + offs_k[:, None]) * D_row_stride + offs_n[None, :] * D_col_stride

        c_tile = tl.load(C_ptr + c_offs, mask=c_mask, other=0.0)
        d_tile = tl.load(D_ptr + d_offs, mask=d_mask, other=0.0)
        acc += tl.dot(c_tile, d_tile)

    b_mask = (offs_m[:, None] < B_rows) & (offs_n[None, :] < B_cols)
    b_offs = offs_m[:, None] * B_stride + offs_n[None, :]
    b_val = tl.load(B_ptr + b_offs, mask=b_mask, other=0.0)
    tl.store(B_ptr + b_offs, alpha * acc + beta * b_val, mask=b_mask)


def copy_from_mat_generic(dst, src, rows: int, cols: int,
                          dst_stride: int, src_stride: int):
    _matrix_view(dst, rows, cols, dst_stride).copy_(_matrix_view(src, rows, cols, src_stride))
    return dst


def copy_from_mat_trans_generic(dst, src, src_rows: int, src_cols: int,
                                dst_stride: int, src_stride: int):
    _matrix_view(dst, src_cols, src_rows, dst_stride).copy_(
        _matrix_view(src, src_rows, src_cols, src_stride).transpose(0, 1)
    )
    return dst


def add_mat_trans_generic(dst, src, rows: int, cols: int,
                          dst_stride: int, src_stride: int, alpha: float):
    _matrix_view(dst, rows, cols, dst_stride).add_(
        _matrix_view(src, cols, rows, src_stride).transpose(0, 1),
        alpha=float(alpha),
    )
    return dst


def add_mat_blocks_generic(dst, src, rows: int, cols: int,
                           dst_stride: int, src_stride: int,
                           num_row_blocks: int, num_col_blocks: int,
                           alpha: float):
    dst_view = _matrix_view(dst, rows, cols, dst_stride)
    src_view = _matrix_view(src, rows * int(num_row_blocks), cols * int(num_col_blocks), src_stride)
    acc = torch.zeros((rows, cols), device=dst_view.device, dtype=dst_view.dtype)
    for rb in range(int(num_row_blocks)):
        for cb in range(int(num_col_blocks)):
            acc.add_(src_view[rb * rows:(rb + 1) * rows, cb * cols:(cb + 1) * cols])
    dst_view.add_(acc, alpha=float(alpha))
    return dst


def add_mat_blocks_trans_generic(dst, src, rows: int, cols: int,
                                 dst_stride: int, src_stride: int,
                                 num_row_blocks: int, num_col_blocks: int,
                                 alpha: float):
    dst_view = _matrix_view(dst, rows, cols, dst_stride)
    src_view = _matrix_view(src, cols * int(num_row_blocks), rows * int(num_col_blocks), src_stride)
    acc = torch.zeros((rows, cols), device=dst_view.device, dtype=dst_view.dtype)
    for rb in range(int(num_row_blocks)):
        for cb in range(int(num_col_blocks)):
            tile = src_view[rb * cols:(rb + 1) * cols, cb * rows:(cb + 1) * rows]
            acc.add_(tile.transpose(0, 1))
    dst_view.add_(acc, alpha=float(alpha))
    return dst


def add_mat_repeated_generic(dst, src, dst_rows: int, dst_cols: int, dst_stride: int,
                             src_rows: int, src_cols: int, src_stride: int, alpha: float):
    dst_view = _matrix_view(dst, dst_rows, dst_cols, dst_stride)
    src_view = _matrix_view(src, src_rows, src_cols, src_stride)
    r_idx = torch.arange(int(dst_rows), device=dst_view.device) % int(src_rows)
    c_idx = torch.arange(int(dst_cols), device=dst_view.device) % int(src_cols)
    tiled = src_view.index_select(0, r_idx).index_select(1, c_idx)
    dst_view.add_(tiled, alpha=float(alpha))
    return dst


def mat_copy_range_clamped_generic(dst, src, row_start: int, row_end: int, num_cols: int,
                                   dst_stride: int, src_stride: int,
                                   clamp_low: int, clamp_high: int):
    num_rows = int(row_end) - int(row_start)
    dst_view = _matrix_view(dst, num_rows, num_cols, dst_stride)
    src_view = _matrix_view(src, int(clamp_high) + 1, num_cols, src_stride)
    src_rows = torch.arange(int(row_start), int(row_end), device=dst_view.device)
    src_rows = src_rows.clamp(int(clamp_low), int(clamp_high))
    dst_view.copy_(src_view.index_select(0, src_rows))
    return dst


def add_mat_blockmat_generic(data, A, B, rows: int, row_offset: int, col_offset: int,
                             b_rows: int, b_cols: int, alpha: float, beta: float):
    data_t = _as_tensor(data)
    A_t = _as_tensor(A)
    B_t = _as_tensor(B)
    rhs = A_t[:rows, row_offset:row_offset + b_rows].matmul(B_t[:b_rows, :b_cols])
    data_t[:rows, col_offset:col_offset + b_cols].mul_(float(beta)).add_(rhs, alpha=float(alpha))
    return data


def add_mat_blockmat_trans_generic(data, A, B, rows: int, row_offset: int, col_offset: int,
                                   b_rows: int, b_cols: int, alpha: float, beta: float):
    data_t = _as_tensor(data)
    A_t = _as_tensor(A)
    B_t = _as_tensor(B)
    rhs = A_t[:rows, row_offset:row_offset + b_cols].matmul(B_t[:b_rows, :b_cols].transpose(0, 1))
    data_t[:rows, col_offset:col_offset + b_rows].mul_(float(beta)).add_(rhs, alpha=float(alpha))
    return data


def block_add_mat_mat_generic(B, C, D, b_rows: int, b_cols: int,
                              row_offset: int, col_offset: int, k: int,
                              alpha: float, beta: float):
    B_t = _as_tensor(B)
    C_t = _as_tensor(C)
    D_t = _as_tensor(D)
    rhs = C_t[row_offset:row_offset + b_rows, :k].matmul(D_t[:k, col_offset:col_offset + b_cols])
    B_t[:b_rows, :b_cols].mul_(float(beta)).add_(rhs, alpha=float(alpha))
    return B


def batch_copy_mats_generic(batch_count: int, num_rows, num_cols, src_mats, src_strides, dst_mats, dst_strides):
    for i in range(int(batch_count)):
        rows = int(num_rows[i])
        cols = int(num_cols[i])
        copy_from_mat_generic(
            _as_tensor(dst_mats[i]),
            _as_tensor(src_mats[i]),
            rows,
            cols,
            int(dst_strides[i]),
            int(src_strides[i]),
        )
    return dst_mats


# Compatibility entry points for generated Ascend C-ABI wrappers.
def copy_from_mat_npu(dst, src, rows: int, cols: int):
    return copy_from_mat_generic(dst, src, rows, cols, _as_tensor(dst).stride(0), _as_tensor(src).stride(0))


def copy_from_mat_trans_npu(dst, src, src_rows: int, src_cols: int):
    return copy_from_mat_trans_generic(dst, src, src_rows, src_cols, _as_tensor(dst).stride(0), _as_tensor(src).stride(0))


add_mat_trans_npu = add_mat_trans_generic
add_mat_blocks_npu = add_mat_blocks_generic
add_mat_blocks_trans_npu = add_mat_blocks_trans_generic
add_mat_repeated_npu = add_mat_repeated_generic
mat_copy_range_clamped_npu = mat_copy_range_clamped_generic


def add_mat_blockmat_npu(data, A, B,
                         A_num_rows: int, A_num_cols: int,
                         A_row_offset: int, A_col_offset: int,
                         B_row_offset: int, B_col_offset: int,
                         B_num_rows: int, B_num_cols: int,
                         alpha: float, beta: float, B_trans: int):
    if int(B_trans):
        return add_mat_blockmat_trans_generic(
            data, A, B,
            int(A_num_rows), int(A_row_offset), int(A_col_offset),
            int(B_num_rows), int(B_num_cols),
            float(alpha), float(beta),
        )
    return add_mat_blockmat_generic(
        data, A, B,
        int(A_num_rows), int(A_row_offset), int(A_col_offset),
        int(B_num_rows), int(B_num_cols),
        float(alpha), float(beta),
    )


def add_mat_blockmat_trans_npu(data, A, B,
                               A_num_rows: int, A_num_cols: int,
                               A_row_offset: int, A_col_offset: int,
                               B_row_offset: int, B_col_offset: int,
                               B_num_rows: int, B_num_cols: int,
                               alpha: float, beta: float):
    return add_mat_blockmat_trans_generic(
        data, A, B,
        int(A_num_rows), int(A_row_offset), int(A_col_offset),
        int(B_num_rows), int(B_num_cols),
        float(alpha), float(beta),
    )


block_add_mat_mat_npu = block_add_mat_mat_generic
batch_copy_mats_npu = batch_copy_mats_generic
