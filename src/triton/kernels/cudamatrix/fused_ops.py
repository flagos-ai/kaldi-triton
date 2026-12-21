"""Fused inference kernels for the non-CUDA accelerator backends.

All kernels use row-major matrices and keep the result in the supplied output
buffer.  The signatures are deliberately C-ABI friendly so the same source can
be compiled by the Cambricon AOT toolchain (and later by the other platform
wrappers).
"""

import triton
import triton.language as tl

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

_COMPAT_PATH = Path(__file__).resolve().parents[1] / "compat.py"
_SPEC = spec_from_file_location("kaldi_shared_compat_fused_ops", _COMPAT_PATH)
_COMPAT = module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_COMPAT)
kaldi_jit = _COMPAT.kaldi_jit


@kaldi_jit(do_not_specialize=["M", "N", "K", "lda", "ldb", "ldc", "relu"])
def matmul_bias_relu_kernel_f32(
    a_ptr, b_ptr, bias_ptr, c_ptr,
    M, N, K, lda, ldb, ldc, relu,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """C = relu(A @ B.T + bias), with B laid out as [N, K]."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (m[:, None] < M) & (n[None, :] < N)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        for kk in range(BLOCK_K):
            k = k0 + kk
            av = tl.load(a_ptr + m * lda + k, mask=(m < M) & (k < K), other=0.0)
            bv = tl.load(b_ptr + n * ldb + k, mask=(n < N) & (k < K), other=0.0)
            acc += av[:, None] * bv[None, :]
    bias = tl.load(bias_ptr + n, mask=n < N, other=0.0)
    out = acc + bias[None, :]
    out = tl.where(relu != 0, tl.maximum(out, 0.0), out)
    tl.store(c_ptr + m[:, None] * ldc + n[None, :], out, mask=mask)


@kaldi_jit(do_not_specialize=["rows", "cols", "x_stride", "y_stride", "vec_stride"])
def scale_bias_kernel_f32(
    x_ptr, scale_ptr, bias_ptr, y_ptr,
    rows, cols, x_stride, y_stride, vec_stride,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Y[r,c] = X[r,c] * scale[c] + bias[c]."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    r = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    c = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (r[:, None] < rows) & (c[None, :] < cols)
    x = tl.load(x_ptr + r[:, None] * x_stride + c[None, :], mask=mask, other=0.0)
    scale = tl.load(scale_ptr + c * vec_stride, mask=c < cols, other=1.0)
    bias = tl.load(bias_ptr + c * vec_stride, mask=c < cols, other=0.0)
    tl.store(y_ptr + r[:, None] * y_stride + c[None, :],
             x * scale[None, :] + bias[None, :], mask=mask)


@kaldi_jit(do_not_specialize=["rows", "cols", "stride"])
def residual_add_relu_kernel_f32(
    x_ptr, residual_ptr, y_ptr, rows, cols, x_stride, residual_stride, y_stride,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Y = relu(X + residual)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    r = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    c = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (r[:, None] < rows) & (c[None, :] < cols)
    xoff = r[:, None] * x_stride + c[None, :]
    roff = r[:, None] * residual_stride + c[None, :]
    yoff = r[:, None] * y_stride + c[None, :]
    x = tl.load(x_ptr + xoff, mask=mask, other=0.0)
    residual = tl.load(residual_ptr + roff, mask=mask, other=0.0)
    tl.store(y_ptr + yoff, tl.maximum(x + residual, 0.0), mask=mask)


@kaldi_jit(do_not_specialize=["M", "N", "K", "lda", "lorder", "ldb", "ldc"])
def reorder_matmul_kernel_f32(
    a_ptr, order_ptr, b_ptr, c_ptr,
    M, N, K, lda, lorder, ldb, ldc,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """C = gather(A, order) @ B.T; the gather is fused into GEMM loads."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (m[:, None] < M) & (n[None, :] < N)
    # Clamp the order-array read offset (tail lanes would read past the order
    # array, overshooting by up to (BLOCK_M-1)*lorder) and the gathered row
    # index (the -1 sentinel would form an address below a_ptr).  Ascend's MTE
    # issues loads at the computed address even for masked lanes (device error
    # 507035 when the base sits at an allocation-region start).  Same clamp
    # pattern as the copy_rows fix in copy_ops.py.
    m_safe = tl.where(m < M, m, 0)
    src_rows = tl.load(order_ptr + m_safe * lorder, mask=m < M, other=-1)
    valid_rows = src_rows >= 0
    src_rows_safe = tl.where(valid_rows, src_rows, 0)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        for kk in range(BLOCK_K):
            k = k0 + kk
            av = tl.load(a_ptr + src_rows_safe * lda + k,
                         mask=valid_rows & (k < K), other=0.0)
            bv = tl.load(b_ptr + n * ldb + k, mask=(n < N) & (k < K), other=0.0)
            acc += av[:, None] * bv[None, :]
    tl.store(c_ptr + m[:, None] * ldc + n[None, :], acc, mask=mask)


# Python launch helpers are shared by the Ascend C-ABI adapter and by the
# platform AOT warm-up scripts.  Keeping grid/constant selection here avoids
# duplicating Triton launch details in C++ and makes the ABI independent of the
# backend-specific launcher cache format.
def matmul_bias_relu(a, b, bias, c, M: int, N: int, K: int,
                     lda: int, ldb: int, ldc: int, relu: int = 1,
                     BLOCK_M: int = 16, BLOCK_N: int = 16,
                     BLOCK_K: int = 16):
    grid = ((int(M) + BLOCK_M - 1) // BLOCK_M,
            (int(N) + BLOCK_N - 1) // BLOCK_N)
    matmul_bias_relu_kernel_f32[grid](
        a, b, bias, c, M, N, K, lda, ldb, ldc, relu,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
    return c


def scale_bias(x, scale, bias, y, rows: int, cols: int,
               x_stride: int, y_stride: int, vec_stride: int = 1,
               BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((int(rows) + BLOCK_M - 1) // BLOCK_M,
            (int(cols) + BLOCK_N - 1) // BLOCK_N)
    scale_bias_kernel_f32[grid](
        x, scale, bias, y, rows, cols, x_stride, y_stride, vec_stride,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return y


def residual_add_relu(x, residual, y, rows: int, cols: int,
                      x_stride: int, residual_stride: int, y_stride: int,
                      BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((int(rows) + BLOCK_M - 1) // BLOCK_M,
            (int(cols) + BLOCK_N - 1) // BLOCK_N)
    residual_add_relu_kernel_f32[grid](
        x, residual, y, rows, cols, x_stride, residual_stride, y_stride,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return y


def reorder_matmul(a, order, b, c, M: int, N: int, K: int,
                   lda: int, lorder: int, ldb: int, ldc: int,
                   BLOCK_M: int = 32, BLOCK_N: int = 32,
                   BLOCK_K: int = 32):
    grid = ((int(M) + BLOCK_M - 1) // BLOCK_M,
            (int(N) + BLOCK_N - 1) // BLOCK_N)
    reorder_matmul_kernel_f32[grid](
        a, order, b, c, M, N, K, lda, lorder, ldb, ldc,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
    return c


# Explicit aliases make the intended NPU ABI entry points discoverable without
# changing the shared kernel source or relying on backend-specific names.
matmul_bias_relu_npu = matmul_bias_relu
scale_bias_npu = scale_bias
residual_add_relu_npu = residual_add_relu
reorder_matmul_npu = reorder_matmul
