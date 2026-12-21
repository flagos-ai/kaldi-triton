"""
Triton implementations of elementwise binary/scalar kernels from cu-kernels.cu.

Covered kernels:
  _add              mat[i,j] += value  (scalar)
  _scale            mat[i,j] *= value  (scalar)
  _set_const        mat[i,j] = value   (scalar fill)
  _mul_elements     mat[i,j] *= A[i,j] (A has src_stride)
  _div_elements     mat[i,j] /= A[i,j]
  _max_elements     mat[i,j] = max(mat[i,j], A[i,j])
  _min_elements     mat[i,j] = min(mat[i,j], A[i,j])
  _add_mat          dst[i,j] += alpha * src[i,j]  (src optionally transposed)
  _ensure_nonzero   y[i,j] = max(|x[i,j]|, epsilon) * sign(x[i,j]) or epsilon if x==0

Kernel convention (matches ANSI-C wrappers):
  mat_ptr, rows, cols, stride, ...
  BLOCK_M, BLOCK_N  (tl.constexpr tile sizes)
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
# Add scalar: mat[i,j] += value
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "stride", "value"])
def add_scalar_kernel_f32(
    mat_ptr,
    rows,
    cols,
    stride,
    value,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """mat[i,j] += value  (in-place)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    offs = offs_m[:, None] * stride + offs_n[None, :]
    x = tl.load(mat_ptr + offs, mask=mask, other=0.0)
    tl.store(mat_ptr + offs, x + value, mask=mask)


def add_scalar_triton(mat, rows: int, cols: int, stride: int, value: float,
                      BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    add_scalar_kernel_f32[grid](mat, rows, cols, stride, value,
                                 BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return mat


# ---------------------------------------------------------------------------
# Scale scalar: mat[i,j] *= value
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "stride", "value"])
def scale_kernel_f32(
    mat_ptr,
    rows,
    cols,
    stride,
    value,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """mat[i,j] *= value  (in-place)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    offs = offs_m[:, None] * stride + offs_n[None, :]
    x = tl.load(mat_ptr + offs, mask=mask, other=0.0)
    tl.store(mat_ptr + offs, x * value, mask=mask)


def scale_triton(mat, rows: int, cols: int, stride: int, value: float,
                 BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    scale_kernel_f32[grid](mat, rows, cols, stride, value,
                            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return mat


# ---------------------------------------------------------------------------
# Set constant: mat[i,j] = value
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "stride", "value"])
def set_const_kernel_f32(
    mat_ptr,
    rows,
    cols,
    stride,
    value,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """mat[i,j] = value  (fill)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    offs = offs_m[:, None] * stride + offs_n[None, :]
    tl.store(mat_ptr + offs, tl.full([BLOCK_M, BLOCK_N], value, dtype=tl.float32), mask=mask)


def set_const_triton(mat, rows: int, cols: int, stride: int, value: float,
                     BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    set_const_kernel_f32[grid](mat, rows, cols, stride, value,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return mat


# ---------------------------------------------------------------------------
# Mul elements: mat[i,j] *= A[i,j]
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "mat_stride", "src_stride"])
def mul_elements_kernel_f32(
    mat_ptr,
    src_ptr,
    rows,
    cols,
    mat_stride,
    src_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """mat[i,j] *= src[i,j]  (in-place; src has its own stride)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    mat_offs = offs_m[:, None] * mat_stride + offs_n[None, :]
    src_offs = offs_m[:, None] * src_stride + offs_n[None, :]
    x = tl.load(mat_ptr + mat_offs, mask=mask, other=0.0)
    a = tl.load(src_ptr + src_offs, mask=mask, other=1.0)
    tl.store(mat_ptr + mat_offs, x * a, mask=mask)


def mul_elements_triton(mat, src, rows: int, cols: int,
                        mat_stride: int, src_stride: int,
                        BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    mul_elements_kernel_f32[grid](mat, src, rows, cols, mat_stride, src_stride,
                                   BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return mat


# ---------------------------------------------------------------------------
# Div elements: mat[i,j] /= A[i,j]
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "mat_stride", "src_stride"])
def div_elements_kernel_f32(
    mat_ptr,
    src_ptr,
    rows,
    cols,
    mat_stride,
    src_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """mat[i,j] /= src[i,j]  (in-place)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    mat_offs = offs_m[:, None] * mat_stride + offs_n[None, :]
    src_offs = offs_m[:, None] * src_stride + offs_n[None, :]
    x = tl.load(mat_ptr + mat_offs, mask=mask, other=0.0)
    a = tl.load(src_ptr + src_offs, mask=mask, other=1.0)
    tl.store(mat_ptr + mat_offs, x / a, mask=mask)


def div_elements_triton(mat, src, rows: int, cols: int,
                        mat_stride: int, src_stride: int,
                        BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    div_elements_kernel_f32[grid](mat, src, rows, cols, mat_stride, src_stride,
                                   BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return mat


# ---------------------------------------------------------------------------
# Max elements: mat[i,j] = max(mat[i,j], A[i,j])
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "mat_stride", "src_stride"])
def max_elements_kernel_f32(
    mat_ptr,
    src_ptr,
    rows,
    cols,
    mat_stride,
    src_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """mat[i,j] = max(mat[i,j], src[i,j])  (in-place)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    mat_offs = offs_m[:, None] * mat_stride + offs_n[None, :]
    src_offs = offs_m[:, None] * src_stride + offs_n[None, :]
    x = tl.load(mat_ptr + mat_offs, mask=mask, other=0.0)
    a = tl.load(src_ptr + src_offs, mask=mask, other=0.0)
    tl.store(mat_ptr + mat_offs, tl.maximum(x, a), mask=mask)


def max_elements_triton(mat, src, rows: int, cols: int,
                        mat_stride: int, src_stride: int,
                        BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    max_elements_kernel_f32[grid](mat, src, rows, cols, mat_stride, src_stride,
                                   BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return mat


# ---------------------------------------------------------------------------
# Min elements: mat[i,j] = min(mat[i,j], A[i,j])
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "mat_stride", "src_stride"])
def min_elements_kernel_f32(
    mat_ptr,
    src_ptr,
    rows,
    cols,
    mat_stride,
    src_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """mat[i,j] = min(mat[i,j], src[i,j])  (in-place)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    mat_offs = offs_m[:, None] * mat_stride + offs_n[None, :]
    src_offs = offs_m[:, None] * src_stride + offs_n[None, :]
    x = tl.load(mat_ptr + mat_offs, mask=mask, other=0.0)
    a = tl.load(src_ptr + src_offs, mask=mask, other=0.0)
    tl.store(mat_ptr + mat_offs, tl.minimum(x, a), mask=mask)


def min_elements_triton(mat, src, rows: int, cols: int,
                        mat_stride: int, src_stride: int,
                        BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    min_elements_kernel_f32[grid](mat, src, rows, cols, mat_stride, src_stride,
                                   BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return mat


# ---------------------------------------------------------------------------
# Add mat: dst[i,j] += alpha * src[i,j]  (src may be transposed)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "dst_stride", "src_stride",
                                "alpha", "trans"])
def add_mat_kernel_f32(
    dst_ptr,
    src_ptr,
    rows,
    cols,
    dst_stride,
    src_stride,
    alpha,
    trans,              # 0 = normal, 1 = transposed src
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    dst[i,j] += alpha * src[i,j]          (trans=0)
    dst[i,j] += alpha * src[j,i]          (trans=1, i.e. src is stored col-major)
    When trans=1: src index = j + i*src_stride (col stored first)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    dst_offs = offs_m[:, None] * dst_stride + offs_n[None, :]
    src_offs_normal = offs_m[:, None] * src_stride + offs_n[None, :]
    # transposed: src[j,i] = src[offs_n, offs_m] with src stride per row=src_stride
    src_offs_trans = offs_n[None, :] * src_stride + offs_m[:, None]
    src_offs = tl.where(trans != 0, src_offs_trans, src_offs_normal)
    dst = tl.load(dst_ptr + dst_offs, mask=mask, other=0.0)
    src = tl.load(src_ptr + src_offs, mask=mask, other=0.0)
    tl.store(dst_ptr + dst_offs, dst + alpha * src, mask=mask)


def add_mat_triton(dst, src, rows: int, cols: int,
                   dst_stride: int, src_stride: int,
                   alpha: float, trans: int = 0,
                   BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    add_mat_kernel_f32[grid](dst, src, rows, cols, dst_stride, src_stride,
                              alpha, trans,
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return dst


# ---------------------------------------------------------------------------
# Ensure nonzero: y[i,j] = sign(x) * max(|x|, epsilon), or epsilon if x==0
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "y_stride", "x_stride", "epsilon"])
def ensure_nonzero_kernel_f32(
    y_ptr,
    x_ptr,
    rows,
    cols,
    y_stride,
    x_stride,
    epsilon,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    y[i,j] = max(|x[i,j]|, epsilon) * sign(x[i,j])
    If x[i,j] == 0, result = epsilon (positive).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    x_offs = offs_m[:, None] * x_stride + offs_n[None, :]
    y_offs = offs_m[:, None] * y_stride + offs_n[None, :]
    x = tl.load(x_ptr + x_offs, mask=mask, other=epsilon)
    abs_x = tl.abs(x)
    sign = tl.where(x >= 0.0, 1.0, -1.0)
    # If x == 0, sign is +1 and abs_x=0 => result = epsilon * 1 = epsilon
    y = tl.maximum(abs_x, epsilon) * sign
    tl.store(y_ptr + y_offs, y, mask=mask)


def ensure_nonzero_triton(y, x, rows: int, cols: int,
                          y_stride: int, x_stride: int,
                          epsilon: float,
                          BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    ensure_nonzero_kernel_f32[grid](y, x, rows, cols, y_stride, x_stride, epsilon,
                                     BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return y


def add_scalar_npu(mat, rows: int, cols: int, stride: int, value: float,
                   BLOCK_M: int = 32, BLOCK_N: int = 32):
    return add_scalar_triton(mat, rows, cols, stride, value,
                             BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def scale_npu(mat, rows: int, cols: int, stride: int, value: float,
              BLOCK_M: int = 32, BLOCK_N: int = 32):
    return scale_triton(mat, rows, cols, stride, value,
                        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def set_const_npu(mat, rows: int, cols: int, stride: int, value: float,
                  BLOCK_M: int = 32, BLOCK_N: int = 32):
    return set_const_triton(mat, rows, cols, stride, value,
                            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def mul_elements_npu(mat, src, rows: int, cols: int,
                     mat_stride: int, src_stride: int,
                     BLOCK_M: int = 32, BLOCK_N: int = 32):
    return mul_elements_triton(mat, src, rows, cols, mat_stride, src_stride,
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def div_elements_npu(mat, src, rows: int, cols: int,
                     mat_stride: int, src_stride: int,
                     BLOCK_M: int = 32, BLOCK_N: int = 32):
    return div_elements_triton(mat, src, rows, cols, mat_stride, src_stride,
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def max_elements_npu(mat, src, rows: int, cols: int,
                     mat_stride: int, src_stride: int,
                     BLOCK_M: int = 32, BLOCK_N: int = 32):
    return max_elements_triton(mat, src, rows, cols, mat_stride, src_stride,
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def min_elements_npu(mat, src, rows: int, cols: int,
                     mat_stride: int, src_stride: int,
                     BLOCK_M: int = 32, BLOCK_N: int = 32):
    return min_elements_triton(mat, src, rows, cols, mat_stride, src_stride,
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def add_mat_npu(dst, src, rows: int, cols: int,
                dst_stride: int, src_stride: int,
                alpha: float, trans: int = 0,
                BLOCK_M: int = 32, BLOCK_N: int = 32):
    if rows == 0 or cols == 0:
        return dst
    # Ascend's lowering of this 2-D load can touch masked-out rows of a
    # partial tile (e.g. 3x83, stride 84), faulting at an allocation boundary.
    # Tile only complete physical rows.  For a transposed source its row
    # dimension is cols, so the N tile must divide that dimension as well.
    # Keep the shared kernel and all other platform launch policies unchanged.
    BLOCK_M = min(BLOCK_M, rows & -rows)
    if trans:
        BLOCK_N = min(BLOCK_N, cols & -cols)
    return add_mat_triton(dst, src, rows, cols, dst_stride, src_stride, alpha, trans=trans,
                          BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def ensure_nonzero_npu(y, x, rows: int, cols: int,
                       y_stride: int, x_stride: int, epsilon: float,
                       BLOCK_M: int = 32, BLOCK_N: int = 32):
    return ensure_nonzero_triton(y, x, rows, cols, y_stride, x_stride, epsilon,
                                 BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
