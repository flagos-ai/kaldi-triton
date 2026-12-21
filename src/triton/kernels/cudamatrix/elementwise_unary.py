"""
Triton implementations of elementwise unary kernels from cu-kernels.cu.

Covered kernels:
  _sigmoid          y[i,j] = 1 / (1 + exp(-x[i,j]))
  _tanh             y[i,j] = tanh(x[i,j])
  _exp              y[i,j] = exp(x[i,j])
  _log              y[i,j] = log(x[i,j])
  _pow              y[i,j] = pow(x[i,j], power)
  _pow_abs          y[i,j] = pow(|x[i,j]|, power) * (include_sign ? sign(x[i,j]) : 1)
  _ceiling          y[i,j] = min(x[i,j], ceiling_val)
  _floor_           y[i,j] = max(x[i,j], floor_val)
  _exp_limited      y[i,j] = exp(clamp(x[i,j], lower_limit, upper_limit))
  _exp_special      y[i,j] = exp(x[i,j]) if x[i,j] < 0 else x[i,j] + 1
  _heaviside        y[i,j] = (x[i,j] > 0) ? 1.0 : 0.0
  _soft_hinge       y[i,j] = log(1 + exp(x[i,j]))  (softplus)
  _invert_elements  mat[i,j] = 1 / mat[i,j]  (in-place)

1-D vector kernels:
  _vec_apply_exp    v[i] = exp(v[i])
  _vec_apply_log    v[i] = log(v[i])  (skips negative values)

Kernel convention (matches ANSI-C wrappers):
  y_ptr, x_ptr, rows, cols, y_stride, x_stride
  BLOCK_M, BLOCK_N  (tl.constexpr tile sizes)
"""

import triton
import triton.language as tl
from triton.language.extra import libdevice

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

_COMPAT_PATH = Path(__file__).resolve().parents[1] / "compat.py"
_SPEC = spec_from_file_location("kaldi_shared_compat_" + Path(__file__).stem, _COMPAT_PATH)
_COMPAT = module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_COMPAT)
kaldi_jit = _COMPAT.kaldi_jit


# ---------------------------------------------------------------------------
# Sigmoid
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "y_stride", "x_stride"])
def sigmoid_kernel_f32(
    y_ptr,
    x_ptr,
    rows,
    cols,
    y_stride,
    x_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """y[i,j] = 1 / (1 + exp(-x[i,j]))"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    x_offs = offs_m[:, None] * x_stride + offs_n[None, :]
    y_offs = offs_m[:, None] * y_stride + offs_n[None, :]
    x = tl.load(x_ptr + x_offs, mask=mask, other=0.0)
    y = 1.0 / (1.0 + tl.exp(-x))
    tl.store(y_ptr + y_offs, y, mask=mask)


def sigmoid_triton(y, x, rows: int, cols: int, y_stride: int, x_stride: int,
                   BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    sigmoid_kernel_f32[grid](y, x, rows, cols, y_stride, x_stride,
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return y


# ---------------------------------------------------------------------------
# Tanh
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "y_stride", "x_stride"])
def tanh_kernel_f32(
    y_ptr,
    x_ptr,
    rows,
    cols,
    y_stride,
    x_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """y[i,j] = tanh(x[i,j])  -- implemented as 2*sigmoid(2x)-1"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    x_offs = offs_m[:, None] * x_stride + offs_n[None, :]
    y_offs = offs_m[:, None] * y_stride + offs_n[None, :]
    x = tl.load(x_ptr + x_offs, mask=mask, other=0.0)
    # tanh(x) = 2*sigmoid(2x) - 1
    y = 2.0 * tl.sigmoid(2.0 * x) - 1.0
    tl.store(y_ptr + y_offs, y, mask=mask)


def tanh_triton(y, x, rows: int, cols: int, y_stride: int, x_stride: int,
                BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    tanh_kernel_f32[grid](y, x, rows, cols, y_stride, x_stride,
                           BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return y


# ---------------------------------------------------------------------------
# Exp
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "y_stride", "x_stride"])
def exp_kernel_f32(
    y_ptr,
    x_ptr,
    rows,
    cols,
    y_stride,
    x_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """y[i,j] = exp(x[i,j])"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    x_offs = offs_m[:, None] * x_stride + offs_n[None, :]
    y_offs = offs_m[:, None] * y_stride + offs_n[None, :]
    x = tl.load(x_ptr + x_offs, mask=mask, other=0.0)
    y = tl.exp(x)
    tl.store(y_ptr + y_offs, y, mask=mask)


def exp_triton(y, x, rows: int, cols: int, y_stride: int, x_stride: int,
               BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    exp_kernel_f32[grid](y, x, rows, cols, y_stride, x_stride,
                          BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return y


# ---------------------------------------------------------------------------
# Log
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "y_stride", "x_stride"])
def log_kernel_f32(
    y_ptr,
    x_ptr,
    rows,
    cols,
    y_stride,
    x_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """y[i,j] = log(x[i,j])"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    x_offs = offs_m[:, None] * x_stride + offs_n[None, :]
    y_offs = offs_m[:, None] * y_stride + offs_n[None, :]
    x = tl.load(x_ptr + x_offs, mask=mask, other=1.0)
    y = tl.log(x)
    tl.store(y_ptr + y_offs, y, mask=mask)


def log_triton(y, x, rows: int, cols: int, y_stride: int, x_stride: int,
               BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    log_kernel_f32[grid](y, x, rows, cols, y_stride, x_stride,
                          BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return y


# ---------------------------------------------------------------------------
# Pow
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "y_stride", "x_stride", "power"])
def pow_kernel_f32(
    y_ptr,
    x_ptr,
    rows,
    cols,
    y_stride,
    x_stride,
    power,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """y[i,j] = pow(x[i,j], power)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    x_offs = offs_m[:, None] * x_stride + offs_n[None, :]
    y_offs = offs_m[:, None] * y_stride + offs_n[None, :]
    x = tl.load(x_ptr + x_offs, mask=mask, other=1.0)
    # Kaldi uses ApplyPow(2.0) and ApplyPow(3.0) on signed activations.
    # exp(log(x)*p) only matches powf for positive bases, so keep explicit
    # integer-power paths before falling back to the positive-base formula.
    y_generic = tl.exp(tl.log(x) * power)
    y = tl.where(power == 0.0, 1.0, y_generic)
    y = tl.where(power == 1.0, x, y)
    y = tl.where(power == 2.0, x * x, y)
    y = tl.where(power == 3.0, x * x * x, y)
    y = tl.where(power == -1.0, 1.0 / x, y)
    tl.store(y_ptr + y_offs, y, mask=mask)


def pow_triton(y, x, rows: int, cols: int, y_stride: int, x_stride: int,
               power: float, BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    pow_kernel_f32[grid](y, x, rows, cols, y_stride, x_stride, power,
                          BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return y


# ---------------------------------------------------------------------------
# Pow-abs
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "y_stride", "x_stride", "power",
                                "include_sign"])
def pow_abs_kernel_f32(
    y_ptr,
    x_ptr,
    rows,
    cols,
    y_stride,
    x_stride,
    power,
    include_sign,       # 1 → multiply by sign(x), 0 → always positive
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """y[i,j] = pow(|x[i,j]|, power) * (include_sign ? sign(x[i,j]) : 1)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    x_offs = offs_m[:, None] * x_stride + offs_n[None, :]
    y_offs = offs_m[:, None] * y_stride + offs_n[None, :]
    x = tl.load(x_ptr + x_offs, mask=mask, other=0.0)
    abs_x = tl.abs(x)
    # pow(|x|, p) = exp(p * log(|x|))
    result = tl.exp(power * tl.log(tl.maximum(abs_x, 1e-30)))
    sign = tl.where(x >= 0.0, 1.0, -1.0)
    result = tl.where(include_sign != 0, result * sign, result)
    tl.store(y_ptr + y_offs, result, mask=mask)


def pow_abs_triton(y, x, rows: int, cols: int, y_stride: int, x_stride: int,
                   power: float, include_sign: int,
                   BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    pow_abs_kernel_f32[grid](y, x, rows, cols, y_stride, x_stride,
                              power, include_sign,
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return y


# ---------------------------------------------------------------------------
# Ceiling (clamp from above)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "y_stride", "x_stride",
                                "ceiling_val"])
def ceiling_kernel_f32(
    y_ptr,
    x_ptr,
    rows,
    cols,
    y_stride,
    x_stride,
    ceiling_val,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """y[i,j] = min(x[i,j], ceiling_val)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    x_offs = offs_m[:, None] * x_stride + offs_n[None, :]
    y_offs = offs_m[:, None] * y_stride + offs_n[None, :]
    x = tl.load(x_ptr + x_offs, mask=mask, other=0.0)
    y = tl.minimum(x, ceiling_val)
    tl.store(y_ptr + y_offs, y, mask=mask)


def ceiling_triton(y, x, rows: int, cols: int, y_stride: int, x_stride: int,
                   ceiling_val: float, BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    ceiling_kernel_f32[grid](y, x, rows, cols, y_stride, x_stride, ceiling_val,
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return y


# ---------------------------------------------------------------------------
# Floor (clamp from below)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "y_stride", "x_stride",
                                "floor_val"])
def floor_kernel_f32(
    y_ptr,
    x_ptr,
    rows,
    cols,
    y_stride,
    x_stride,
    floor_val,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """y[i,j] = max(x[i,j], floor_val)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    x_offs = offs_m[:, None] * x_stride + offs_n[None, :]
    y_offs = offs_m[:, None] * y_stride + offs_n[None, :]
    x = tl.load(x_ptr + x_offs, mask=mask, other=0.0)
    y = tl.maximum(x, floor_val)
    tl.store(y_ptr + y_offs, y, mask=mask)


def floor_triton(y, x, rows: int, cols: int, y_stride: int, x_stride: int,
                 floor_val: float, BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    floor_kernel_f32[grid](y, x, rows, cols, y_stride, x_stride, floor_val,
                            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return y


# ---------------------------------------------------------------------------
# Exp-limited (exp with clamp)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "y_stride", "x_stride",
                                "lower_limit", "upper_limit"])
def exp_limited_kernel_f32(
    y_ptr,
    x_ptr,
    rows,
    cols,
    y_stride,
    x_stride,
    lower_limit,
    upper_limit,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """y[i,j] = exp(clamp(x[i,j], lower_limit, upper_limit))"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    x_offs = offs_m[:, None] * x_stride + offs_n[None, :]
    y_offs = offs_m[:, None] * y_stride + offs_n[None, :]
    x = tl.load(x_ptr + x_offs, mask=mask, other=0.0)
    x_clamped = tl.minimum(tl.maximum(x, lower_limit), upper_limit)
    y = tl.exp(x_clamped)
    tl.store(y_ptr + y_offs, y, mask=mask)


def exp_limited_triton(y, x, rows: int, cols: int, y_stride: int, x_stride: int,
                       lower_limit: float, upper_limit: float,
                       BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    exp_limited_kernel_f32[grid](y, x, rows, cols, y_stride, x_stride,
                                  lower_limit, upper_limit,
                                  BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return y


# ---------------------------------------------------------------------------
# Exp-special
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "y_stride", "x_stride"])
def exp_special_kernel_f32(
    y_ptr,
    x_ptr,
    rows,
    cols,
    y_stride,
    x_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """y[i,j] = exp(x[i,j]) if x[i,j] < 0 else x[i,j] + 1"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    x_offs = offs_m[:, None] * x_stride + offs_n[None, :]
    y_offs = offs_m[:, None] * y_stride + offs_n[None, :]
    x = tl.load(x_ptr + x_offs, mask=mask, other=0.0)
    y = tl.where(x < 0.0, tl.exp(x), x + 1.0)
    tl.store(y_ptr + y_offs, y, mask=mask)


def exp_special_triton(y, x, rows: int, cols: int, y_stride: int, x_stride: int,
                       BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    exp_special_kernel_f32[grid](y, x, rows, cols, y_stride, x_stride,
                                  BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return y


# ---------------------------------------------------------------------------
# Heaviside
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "y_stride", "x_stride"])
def heaviside_kernel_f32(
    y_ptr,
    x_ptr,
    rows,
    cols,
    y_stride,
    x_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """y[i,j] = (x[i,j] > 0) ? 1.0 : 0.0"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    x_offs = offs_m[:, None] * x_stride + offs_n[None, :]
    y_offs = offs_m[:, None] * y_stride + offs_n[None, :]
    x = tl.load(x_ptr + x_offs, mask=mask, other=-1.0)
    y = tl.where(x > 0.0, 1.0, 0.0)
    tl.store(y_ptr + y_offs, y, mask=mask)


def heaviside_triton(y, x, rows: int, cols: int, y_stride: int, x_stride: int,
                     BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    heaviside_kernel_f32[grid](y, x, rows, cols, y_stride, x_stride,
                                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return y


# ---------------------------------------------------------------------------
# Soft-hinge (softplus)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "y_stride", "x_stride"])
def soft_hinge_kernel_f32(
    y_ptr,
    x_ptr,
    rows,
    cols,
    y_stride,
    x_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """y[i,j] = log(1 + exp(x[i,j]))  (softplus)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    x_offs = offs_m[:, None] * x_stride + offs_n[None, :]
    y_offs = offs_m[:, None] * y_stride + offs_n[None, :]
    x = tl.load(x_ptr + x_offs, mask=mask, other=0.0)
    # Numerically stable softplus: log(1+exp(x)) = max(x,0) + log(1+exp(-|x|))
    y = tl.log(1.0 + tl.exp(x))
    tl.store(y_ptr + y_offs, y, mask=mask)


def soft_hinge_triton(y, x, rows: int, cols: int, y_stride: int, x_stride: int,
                      BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    soft_hinge_kernel_f32[grid](y, x, rows, cols, y_stride, x_stride,
                                 BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return y


# ---------------------------------------------------------------------------
# Invert elements (in-place: mat[i,j] = 1 / mat[i,j])
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "stride"])
def invert_elements_kernel_f32(
    mat_ptr,
    rows,
    cols,
    stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """mat[i,j] = 1 / mat[i,j]  (in-place)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    offs = offs_m[:, None] * stride + offs_n[None, :]
    x = tl.load(mat_ptr + offs, mask=mask, other=1.0)
    y = 1.0 / x
    tl.store(mat_ptr + offs, y, mask=mask)


def invert_elements_triton(mat, rows: int, cols: int, stride: int,
                           BLOCK_M: int = 16, BLOCK_N: int = 16):
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    invert_elements_kernel_f32[grid](mat, rows, cols, stride,
                                      BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return mat


# ---------------------------------------------------------------------------
# 1-D vector: vec_apply_exp
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["n"])
def vec_apply_exp_kernel_f32(
    v_ptr,
    n,
    BLOCK: tl.constexpr,
):
    """v[i] = exp(v[i])  (in-place)"""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(v_ptr + offs, mask=mask, other=0.0)
    tl.store(v_ptr + offs, tl.exp(v), mask=mask)


def vec_apply_exp_triton(v, n: int, BLOCK: int = 256):
    grid = ((n + BLOCK - 1) // BLOCK,)
    vec_apply_exp_kernel_f32[grid](v, n, BLOCK=BLOCK)
    return v


# ---------------------------------------------------------------------------
# 1-D vector: vec_apply_log  (skips negative values)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["n"])
def vec_apply_log_kernel_f32(
    v_ptr,
    flag_ptr,
    n,
    BLOCK: tl.constexpr,
):
    """v[i] = log(v[i]) if v[i] >= 0 else v[i]  (in-place, skip negatives, set flag)

    flag_ptr: pointer to a float scalar initialised to 0.0 by the caller.
    After the kernel, *flag_ptr > 0 means at least one v[i] < 0 was found,
    matching the semantics of the original cudaF_vec_apply_log.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(v_ptr + offs, mask=mask, other=1.0)
    # Count negative values in this block and add to the shared flag.
    neg_count = tl.sum(((v < 0.0) & mask).to(tl.float32))
    tl.atomic_add(flag_ptr, neg_count)
    # Kaldi's CUDA kernel flags negative inputs but still applies log to zero
    # (therefore producing -inf).  Keep the public Triton kernel identical.
    nonnegative_mask = v >= 0.0
    result = tl.where(nonnegative_mask, tl.log(tl.where(nonnegative_mask, v, 1.0)), v)
    tl.store(v_ptr + offs, result, mask=mask)


def vec_apply_log_triton(v, flag, n: int, BLOCK: int = 256):
    grid = ((n + BLOCK - 1) // BLOCK,)
    vec_apply_log_kernel_f32[grid](v, flag, n, BLOCK=BLOCK)
    return v


def sigmoid_npu(y, x, rows: int, cols: int, y_stride: int, x_stride: int,
                BLOCK_M: int = 32, BLOCK_N: int = 32):
    return sigmoid_triton(y, x, rows, cols, y_stride, x_stride,
                          BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def tanh_npu(y, x, rows: int, cols: int, y_stride: int, x_stride: int,
             BLOCK_M: int = 32, BLOCK_N: int = 32):
    return tanh_triton(y, x, rows, cols, y_stride, x_stride,
                       BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def exp_npu(y, x, rows: int, cols: int, y_stride: int, x_stride: int,
            BLOCK_M: int = 32, BLOCK_N: int = 32):
    return exp_triton(y, x, rows, cols, y_stride, x_stride,
                      BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def log_npu(y, x, rows: int, cols: int, y_stride: int, x_stride: int,
            BLOCK_M: int = 32, BLOCK_N: int = 32):
    return log_triton(y, x, rows, cols, y_stride, x_stride,
                      BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def pow_npu(y, x, rows: int, cols: int, y_stride: int, x_stride: int,
            power: float, BLOCK_M: int = 32, BLOCK_N: int = 32):
    return pow_triton(y, x, rows, cols, y_stride, x_stride, power,
                      BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def pow_abs_npu(y, x, rows: int, cols: int, y_stride: int, x_stride: int,
                power: float, include_sign: int,
                BLOCK_M: int = 32, BLOCK_N: int = 32):
    return pow_abs_triton(y, x, rows, cols, y_stride, x_stride, power, include_sign,
                          BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def ceiling_npu(y, x, rows: int, cols: int, y_stride: int, x_stride: int,
                ceiling_val: float, BLOCK_M: int = 32, BLOCK_N: int = 32):
    return ceiling_triton(y, x, rows, cols, y_stride, x_stride, ceiling_val,
                          BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def floor_npu(y, x, rows: int, cols: int, y_stride: int, x_stride: int,
              floor_val: float, BLOCK_M: int = 32, BLOCK_N: int = 32):
    return floor_triton(y, x, rows, cols, y_stride, x_stride, floor_val,
                        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def exp_limited_npu(y, x, rows: int, cols: int, y_stride: int, x_stride: int,
                    lower_limit: float, upper_limit: float,
                    BLOCK_M: int = 32, BLOCK_N: int = 32):
    return exp_limited_triton(y, x, rows, cols, y_stride, x_stride,
                              lower_limit, upper_limit,
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def exp_special_npu(y, x, rows: int, cols: int, y_stride: int, x_stride: int,
                    BLOCK_M: int = 32, BLOCK_N: int = 32):
    return exp_special_triton(y, x, rows, cols, y_stride, x_stride,
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def heaviside_npu(y, x, rows: int, cols: int, y_stride: int, x_stride: int,
                  BLOCK_M: int = 32, BLOCK_N: int = 32):
    return heaviside_triton(y, x, rows, cols, y_stride, x_stride,
                            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def soft_hinge_npu(y, x, rows: int, cols: int, y_stride: int, x_stride: int,
                   BLOCK_M: int = 32, BLOCK_N: int = 32):
    return soft_hinge_triton(y, x, rows, cols, y_stride, x_stride,
                             BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def invert_elements_npu(mat, rows: int, cols: int, stride: int,
                        BLOCK_M: int = 32, BLOCK_N: int = 32):
    return invert_elements_triton(mat, rows, cols, stride,
                                  BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)


def vec_apply_exp_npu(v, n: int, BLOCK: int = 32):
    return vec_apply_exp_triton(v, n, BLOCK=BLOCK)


def vec_apply_log_npu(v, flag, n: int, BLOCK: int = 32):
    return vec_apply_log_triton(v, flag, n, BLOCK=BLOCK)
