"""Shared vec-rowcol kernel sources."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
import triton.language as tl


_COMPAT_PATH = Path(__file__).resolve().parents[1] / "compat.py"
_SPEC = spec_from_file_location("kaldi_shared_compat_vec_rowcol", _COMPAT_PATH)
_COMPAT = module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_COMPAT)
kaldi_jit = _COMPAT.kaldi_jit


def _as_tensor(x):
    tensor_fn = getattr(x, "tensor", None)
    if callable(tensor_fn):
        return tensor_fn()
    return x


@kaldi_jit(do_not_specialize=["rows", "cols", "stride"])
def mul_cols_vec_kernel_f32(mat_ptr, scale_ptr, rows, cols, stride, BLOCK_M: tl.constexpr,
                            BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    mat_offs = offs_m[:, None] * stride + offs_n[None, :]
    scale = tl.load(scale_ptr + offs_n, mask=offs_n < cols, other=1.0)
    x = tl.load(mat_ptr + mat_offs, mask=mask, other=0.0)
    tl.store(mat_ptr + mat_offs, x * scale[None, :], mask=mask)


@kaldi_jit(do_not_specialize=["rows", "cols", "stride"])
def mul_rows_vec_kernel_f32(mat_ptr, scale_ptr, rows, cols, stride, BLOCK_M: tl.constexpr,
                            BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    mat_offs = offs_m[:, None] * stride + offs_n[None, :]
    scale = tl.load(scale_ptr + offs_m, mask=offs_m < rows, other=1.0)
    x = tl.load(mat_ptr + mat_offs, mask=mask, other=0.0)
    tl.store(mat_ptr + mat_offs, x * scale[:, None], mask=mask)


@kaldi_jit(do_not_specialize=["rows", "cols", "stride"])
def div_rows_vec_kernel_f32(mat_ptr, vec_ptr, rows, cols, stride, BLOCK_M: tl.constexpr,
                            BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    mat_offs = offs_m[:, None] * stride + offs_n[None, :]
    v = tl.load(vec_ptr + offs_m, mask=offs_m < rows, other=1.0)
    x = tl.load(mat_ptr + mat_offs, mask=mask, other=0.0)
    tl.store(mat_ptr + mat_offs, x / v[:, None], mask=mask)


@kaldi_jit(do_not_specialize=["rows", "cols", "stride", "alpha", "beta"])
def add_vec_to_cols_kernel_f32(mat_ptr, col_ptr, rows, cols, stride, alpha, beta,
                               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    mat_offs = offs_m[:, None] * stride + offs_n[None, :]
    c = tl.load(col_ptr + offs_m, mask=offs_m < rows, other=0.0)
    x = tl.load(mat_ptr + mat_offs, mask=mask, other=0.0)
    tl.store(mat_ptr + mat_offs, alpha * c[:, None] + beta * x, mask=mask)


@kaldi_jit(do_not_specialize=["rows", "cols", "stride", "alpha", "beta"])
def add_vec_to_rows_kernel_f32(mat_ptr, row_ptr, rows, cols, stride, alpha, beta,
                               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    mat_offs = offs_m[:, None] * stride + offs_n[None, :]
    r = tl.load(row_ptr + offs_n, mask=offs_n < cols, other=0.0)
    x = tl.load(mat_ptr + mat_offs, mask=mask, other=0.0)
    tl.store(mat_ptr + mat_offs, alpha * r[None, :] + beta * x, mask=mask)


@kaldi_jit(do_not_specialize=["rows", "cols", "mat_stride", "mat2_stride", "alpha", "beta"])
def add_mat_diag_vec_kernel_f32(mat_ptr, mat2_ptr, vec_ptr, rows, cols, mat_stride, mat2_stride,
                                alpha, beta, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    mat_offs = offs_m[:, None] * mat_stride + offs_n[None, :]
    mat2_offs = offs_m[:, None] * mat2_stride + offs_n[None, :]
    v = tl.load(vec_ptr + offs_n, mask=offs_n < cols, other=0.0)
    m = tl.load(mat_ptr + mat_offs, mask=mask, other=0.0)
    m2 = tl.load(mat2_ptr + mat2_offs, mask=mask, other=0.0)
    tl.store(mat_ptr + mat_offs, alpha * m2 * v[None, :] + beta * m, mask=mask)


@kaldi_jit(do_not_specialize=["rows", "cols", "y_stride", "x_stride", "group_size"])
def mul_rows_group_mat_kernel_f32(y_ptr, x_ptr, rows, cols, y_stride, x_stride, group_size,
                                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    block = BLOCK_M * BLOCK_N
    pid = tl.program_id(0)
    offs = pid * block + tl.arange(0, BLOCK_M * BLOCK_N)
    total = rows * cols
    mask = offs < total

    row = offs // cols
    col = offs - row * cols
    y_offs = row * y_stride + col
    x_offs = row * x_stride + (col // group_size)

    y = tl.load(y_ptr + y_offs, mask=mask, other=0.0)
    x = tl.load(x_ptr + x_offs, mask=mask, other=1.0)
    tl.store(y_ptr + y_offs, y * x, mask=mask)


@kaldi_jit(do_not_specialize=["n"])
def vec_mul_elements_kernel_f32(v_ptr, a_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(v_ptr + offs, mask=mask, other=0.0)
    a = tl.load(a_ptr + offs, mask=mask, other=1.0)
    tl.store(v_ptr + offs, v * a, mask=mask)


@kaldi_jit(do_not_specialize=["n", "alpha", "beta"])
def add_vec_vec_kernel_f32(v_ptr, x_ptr, y_ptr, n, alpha, beta, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(v_ptr + offs, mask=mask, other=0.0)
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    tl.store(v_ptr + offs, alpha * x * y + beta * v, mask=mask)


@kaldi_jit(do_not_specialize=["n", "orig", "changed"])
def replace_value_kernel_f32(v_ptr, n, orig, changed, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    safe_offs = tl.where(mask, offs, 0)
    v = tl.load(v_ptr + safe_offs)
    tl.store(v_ptr + offs, tl.where(v == orig, changed, v), mask=mask)


def mul_cols_vec(mat, scale, rows: int, cols: int, stride: int,
                 BLOCK_M: int = 16, BLOCK_N: int = 16):
    mul_cols_vec_kernel_f32[((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)](
        mat, scale, rows, cols, stride, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
    )
    return mat


def mul_rows_vec(mat, scale, rows: int, cols: int, stride: int,
                 BLOCK_M: int = 16, BLOCK_N: int = 16):
    mul_rows_vec_kernel_f32[((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)](
        mat, scale, rows, cols, stride, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
    )
    return mat


def div_rows_vec(mat, vec, rows: int, cols: int, stride: int,
                 BLOCK_M: int = 16, BLOCK_N: int = 16):
    div_rows_vec_kernel_f32[((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)](
        mat, vec, rows, cols, stride, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
    )
    return mat


def add_vec_to_cols(mat, col, rows: int, cols: int, stride: int,
                    alpha: float = 1.0, beta: float = 1.0,
                    BLOCK_M: int = 16, BLOCK_N: int = 16):
    add_vec_to_cols_kernel_f32[((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)](
        mat, col, rows, cols, stride, alpha, beta, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
    )
    return mat


def add_vec_to_rows(mat, row, rows: int, cols: int, stride: int,
                    alpha: float = 1.0, beta: float = 1.0,
                    BLOCK_M: int = 16, BLOCK_N: int = 16):
    add_vec_to_rows_kernel_f32[((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)](
        mat, row, rows, cols, stride, alpha, beta, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
    )
    return mat


def add_mat_diag_vec(mat, mat2, vec, rows: int, cols: int, mat_stride: int, mat2_stride: int,
                     alpha: float, beta: float, BLOCK_M: int = 16, BLOCK_N: int = 16):
    add_mat_diag_vec_kernel_f32[((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)](
        mat, mat2, vec, rows, cols, mat_stride, mat2_stride, alpha, beta,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
    )
    return mat


def mul_rows_group_mat(y, x, rows: int, cols: int, y_stride: int, x_stride: int, group_size: int,
                       BLOCK_M: int = 16, BLOCK_N: int = 16):
    block = BLOCK_M * BLOCK_N
    mul_rows_group_mat_kernel_f32[
        ((rows * cols + block - 1) // block,)
    ](y, x, rows, cols, y_stride, x_stride, group_size, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return y


def vec_mul_elements(v, a, n: int, BLOCK: int = 256):
    vec_mul_elements_kernel_f32[((n + BLOCK - 1) // BLOCK,)](v, a, n, BLOCK=BLOCK)
    return v


def add_vec_vec(v, x, y, n: int, alpha: float, beta: float, BLOCK: int = 256):
    add_vec_vec_kernel_f32[((n + BLOCK - 1) // BLOCK,)](v, x, y, n, alpha, beta, BLOCK=BLOCK)
    return v


def replace_value(v, n: int, orig: float, changed: float, BLOCK: int = 256):
    replace_value_kernel_f32[((n + BLOCK - 1) // BLOCK,)](v, n, orig, changed, BLOCK=BLOCK)
    return v


def mul_cols_vec_triton(mat, scale, rows: int, cols: int, stride: int,
                        BLOCK_M: int = 16, BLOCK_N: int = 16):
    return mul_cols_vec(mat, scale, rows, cols, stride, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def mul_rows_vec_triton(mat, scale, rows: int, cols: int, stride: int,
                        BLOCK_M: int = 16, BLOCK_N: int = 16):
    return mul_rows_vec(mat, scale, rows, cols, stride, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def div_rows_vec_triton(mat, vec, rows: int, cols: int, stride: int,
                        BLOCK_M: int = 16, BLOCK_N: int = 16):
    return div_rows_vec(mat, vec, rows, cols, stride, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def add_vec_to_cols_triton(mat, col, rows: int, cols: int, stride: int,
                           alpha: float = 1.0, beta: float = 1.0,
                           BLOCK_M: int = 16, BLOCK_N: int = 16):
    return add_vec_to_cols(mat, col, rows, cols, stride, alpha=alpha, beta=beta,
                           BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def add_vec_to_rows_triton(mat, row, rows: int, cols: int, stride: int,
                           alpha: float = 1.0, beta: float = 1.0,
                           BLOCK_M: int = 16, BLOCK_N: int = 16):
    return add_vec_to_rows(mat, row, rows, cols, stride, alpha=alpha, beta=beta,
                           BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def add_mat_diag_vec_triton(mat, mat2, vec, rows: int, cols: int,
                            mat_stride: int, mat2_stride: int,
                            alpha: float, beta: float,
                            BLOCK_M: int = 16, BLOCK_N: int = 16):
    return add_mat_diag_vec(mat, mat2, vec, rows, cols, mat_stride, mat2_stride,
                            alpha=alpha, beta=beta, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def mul_rows_group_mat_triton(y, x, rows: int, cols: int,
                              y_stride: int, x_stride: int, group_size: int,
                              BLOCK_M: int = 16, BLOCK_N: int = 16):
    return mul_rows_group_mat(y, x, rows, cols, y_stride, x_stride, group_size,
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def vec_mul_elements_triton(v, a, n: int, BLOCK: int = 256):
    return vec_mul_elements(v, a, n, BLOCK=BLOCK)


def add_vec_vec_triton(v, x, y, n: int, alpha: float, beta: float, BLOCK: int = 256):
    return add_vec_vec(v, x, y, n, alpha=alpha, beta=beta, BLOCK=BLOCK)


def replace_value_triton(v, n: int, orig: float, changed: float, BLOCK: int = 256):
    return replace_value(v, n, orig=orig, changed=changed, BLOCK=BLOCK)


def mul_cols_vec_npu(mat, scale, rows: int, cols: int, stride: int,
                     BLOCK_M: int = 32, BLOCK_N: int = 32):
    return mul_cols_vec(mat, scale, rows, cols, stride, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def mul_rows_vec_npu(mat, scale, rows: int, cols: int, stride: int,
                     BLOCK_M: int = 32, BLOCK_N: int = 32):
    return mul_rows_vec(mat, scale, rows, cols, stride, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def div_rows_vec_npu(mat, vec, rows: int, cols: int, stride: int,
                     BLOCK_M: int = 32, BLOCK_N: int = 32):
    return div_rows_vec(mat, vec, rows, cols, stride, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def add_vec_to_cols_npu(mat, col, rows: int, cols: int, stride: int,
                        alpha: float = 1.0, beta: float = 1.0,
                        BLOCK_M: int = 32, BLOCK_N: int = 32):
    return add_vec_to_cols(mat, col, rows, cols, stride, alpha=alpha, beta=beta,
                           BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def add_vec_to_rows_npu(mat, row, rows: int, cols: int, stride: int,
                        alpha: float = 1.0, beta: float = 1.0,
                        BLOCK_M: int = 32, BLOCK_N: int = 32):
    return add_vec_to_rows(mat, row, rows, cols, stride, alpha=alpha, beta=beta,
                           BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def add_mat_diag_vec_npu(mat, mat2, vec, rows: int, cols: int,
                         mat_stride: int, mat2_stride: int,
                         alpha: float, beta: float,
                         BLOCK_M: int = 32, BLOCK_N: int = 32):
    return add_mat_diag_vec(mat, mat2, vec, rows, cols, mat_stride, mat2_stride,
                            alpha=alpha, beta=beta, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def mul_rows_group_mat_npu(y, x, rows: int, cols: int,
                           y_stride: int, x_stride: int, group_size: int,
                           BLOCK_M: int = 32, BLOCK_N: int = 32):
    return mul_rows_group_mat(y, x, rows, cols, y_stride, x_stride, group_size,
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def vec_mul_elements_npu(v, a, n: int, BLOCK: int = 256):
    return vec_mul_elements(v, a, n, BLOCK=BLOCK)


def add_vec_vec_npu(v, x, y, n: int, alpha: float, beta: float, BLOCK: int = 256):
    return add_vec_vec(v, x, y, n, alpha=alpha, beta=beta, BLOCK=BLOCK)


def replace_value_npu(v, n: int, orig: float, changed: float, BLOCK: int = 256):
    return replace_value(v, n, orig=orig, changed=changed, BLOCK=BLOCK)


def replace_value_generic(v, n: int, orig: float, changed: float):
    v_t = _as_tensor(v)
    v_view = v_t.reshape(-1)[: int(n)]
    v_view.copy_(torch.where(v_view == orig, v_view.new_full((), changed), v_view))
    return v


def add_vec_vec_generic(v, x, y, n: int, alpha: float, beta: float):
    v_t = _as_tensor(v).reshape(-1)[: int(n)]
    x_t = _as_tensor(x).reshape(-1)[: int(n)]
    y_t = _as_tensor(y).reshape(-1)[: int(n)]
    v_t.copy_(float(alpha) * x_t * y_t + float(beta) * v_t)
    return v


def mul_cols_vec_generic(mat, scale, rows: int, cols: int, stride: int,
                         BLOCK_M: int = 16, BLOCK_N: int = 16):
    return mul_cols_vec(mat, scale, rows, cols, stride, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def mul_rows_vec_generic(mat, scale, rows: int, cols: int, stride: int,
                         BLOCK_M: int = 16, BLOCK_N: int = 16):
    return mul_rows_vec(mat, scale, rows, cols, stride, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def div_rows_vec_generic(mat, vec, rows: int, cols: int, stride: int,
                         BLOCK_M: int = 16, BLOCK_N: int = 16):
    return div_rows_vec(mat, vec, rows, cols, stride, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
