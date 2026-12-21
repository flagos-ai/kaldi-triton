"""
Triton implementations of activation-function gradient kernels from
src/cudamatrix/cu-kernels.cu.

Kernels implemented:
    - diff_sigmoid_kernel_f32         -> _diff_sigmoid
    - diff_tanh_kernel_f32            -> _diff_tanh
    - parametric_relu_kernel_f32      -> _parametric_relu
    - diff_parametric_relu_kernel_f32 -> _diff_parametric_relu
    - group_pnorm_kernel_f32          -> _group_pnorm
    - group_max_kernel_f32            -> _group_max
    - calc_group_max_deriv_kernel_f32 -> _calc_group_max_deriv
    - mul_rows_group_mat_kernel_f32   -> _mul_rows_group_mat
    - diff_xent_kernel_f32            -> _diff_xent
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
import torch


# ---------------------------------------------------------------------------
# Sigmoid / Tanh gradient
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "y_stride", "e_stride", "eout_stride"])
def diff_sigmoid_kernel_f32(
    eout_ptr,   # float* eout  [rows x eout_stride]
    e_ptr,      # const float* e   [rows x e_stride]      upstream gradient
    y_ptr,      # const float* y   [rows x y_stride]      sigmoid output
    rows,
    cols,
    y_stride,
    e_stride,
    eout_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    eout[i,j] = e[i,j] * y[i,j] * (1 - y[i,j])
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < rows
    mask_n = offs_n < cols
    mask   = mask_m[:, None] & mask_n[None, :]

    y_offs    = offs_m[:, None] * y_stride    + offs_n[None, :]
    e_offs    = offs_m[:, None] * e_stride    + offs_n[None, :]
    eout_offs = offs_m[:, None] * eout_stride + offs_n[None, :]

    y    = tl.load(y_ptr    + y_offs,    mask=mask, other=0.0)
    e    = tl.load(e_ptr    + e_offs,    mask=mask, other=0.0)
    eout = e * y * (1.0 - y)
    tl.store(eout_ptr + eout_offs, eout, mask=mask)


@kaldi_jit(do_not_specialize=["rows", "cols", "y_stride", "e_stride", "eout_stride"])
def diff_tanh_kernel_f32(
    eout_ptr,
    e_ptr,
    y_ptr,
    rows,
    cols,
    y_stride,
    e_stride,
    eout_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    eout[i,j] = e[i,j] * (1 - y[i,j]^2)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < rows
    mask_n = offs_n < cols
    mask   = mask_m[:, None] & mask_n[None, :]

    y_offs    = offs_m[:, None] * y_stride    + offs_n[None, :]
    e_offs    = offs_m[:, None] * e_stride    + offs_n[None, :]
    eout_offs = offs_m[:, None] * eout_stride + offs_n[None, :]

    y    = tl.load(y_ptr + y_offs, mask=mask, other=0.0)
    e    = tl.load(e_ptr + e_offs, mask=mask, other=0.0)
    eout = e * (1.0 - y * y)
    tl.store(eout_ptr + eout_offs, eout, mask=mask)


# ---------------------------------------------------------------------------
# Parametric ReLU  (a, b are column vectors)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "x_stride", "y_stride"])
def parametric_relu_kernel_f32(
    y_ptr,
    x_ptr,
    a_ptr,  # const float* a [cols]
    b_ptr,  # const float* b [cols]
    rows,
    cols,
    x_stride,
    y_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    y[i,j] = (x[i,j] > 0) ? a[j]*x[i,j] : b[j]*x[i,j]
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < rows
    mask_n = offs_n < cols
    mask   = mask_m[:, None] & mask_n[None, :]

    x_offs = offs_m[:, None] * x_stride + offs_n[None, :]
    y_offs = offs_m[:, None] * y_stride + offs_n[None, :]

    x = tl.load(x_ptr + x_offs, mask=mask, other=0.0)
    a = tl.load(a_ptr + offs_n,  mask=mask_n, other=1.0)
    b = tl.load(b_ptr + offs_n,  mask=mask_n, other=0.0)

    y = tl.where(x > 0.0, a[None, :] * x, b[None, :] * x)
    tl.store(y_ptr + y_offs, y, mask=mask)


@kaldi_jit(do_not_specialize=["rows", "cols", "y_stride", "e_stride", "eout_stride"])
def diff_parametric_relu_kernel_f32(
    eout_ptr,
    e_ptr,
    y_ptr,      # prelu output (used to determine sign)
    a_ptr,
    b_ptr,
    rows,
    cols,
    y_stride,
    e_stride,
    eout_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    eout[i,j] = e[i,j] * (y[i,j] > 0 ? a[j] : b[j])
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < rows
    mask_n = offs_n < cols
    mask   = mask_m[:, None] & mask_n[None, :]

    y_offs    = offs_m[:, None] * y_stride    + offs_n[None, :]
    e_offs    = offs_m[:, None] * e_stride    + offs_n[None, :]
    eout_offs = offs_m[:, None] * eout_stride + offs_n[None, :]

    y = tl.load(y_ptr + y_offs, mask=mask, other=0.0)
    e = tl.load(e_ptr + e_offs, mask=mask, other=0.0)
    a = tl.load(a_ptr + offs_n, mask=mask_n, other=1.0)
    b = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)

    coeff = tl.where(y > 0.0, a[None, :], b[None, :])
    tl.store(eout_ptr + eout_offs, e * coeff, mask=mask)


# ---------------------------------------------------------------------------
# Group Lp-norm  (_group_pnorm)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "x_stride", "y_stride"])
def group_pnorm_singleton_kernel_f32(
    y_ptr,
    x_ptr,
    rows,
    cols,
    x_stride,
    y_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Lp-norm of a singleton group is ``abs(x)`` for every finite p."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)
    values = tl.load(x_ptr + offs_m[:, None] * x_stride + offs_n[None, :], mask=mask, other=0.0)
    tl.store(y_ptr + offs_m[:, None] * y_stride + offs_n[None, :], tl.abs(values), mask=mask)


@kaldi_jit(do_not_specialize=["rows", "in_cols", "group_size", "x_stride", "y_stride"])
def group_pnorm_kernel_f32(
    y_ptr,          # float* y  [rows x num_groups]
    x_ptr,          # const float* x  [rows x in_cols]
    rows,
    in_cols,        # must equal num_groups * group_size
    group_size,
    p,              # float: norm order
    x_stride,
    y_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_GS: tl.constexpr,  # tile over group_size (must cover group_size)
):
    """
    For each row i and group g:
      y[i, g] = (sum(|x[i, g*gs:(g+1)*gs]|^p))^(1/p)
    One program per (row_tile, group).
    """
    pid_m = tl.program_id(0)  # row tile
    pid_g = tl.program_id(1)  # group index

    num_groups = in_cols // group_size
    group_valid = pid_g < num_groups

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = (offs_m < rows) & group_valid

    col_start = pid_g * group_size
    offs_k = col_start + tl.arange(0, BLOCK_GS)   # BLOCK_GS must >= group_size
    mask_k = offs_k < (col_start + group_size)

    # 2D tile load: [BLOCK_M, BLOCK_GS]
    x_offs = offs_m[:, None] * x_stride + offs_k[None, :]
    mask_2d = mask_m[:, None] & mask_k[None, :]
    x_vals = tl.load(x_ptr + x_offs, mask=mask_2d, other=0.0)

    # sum(|x|^p) along group axis, then raise to 1/p
    abs_x = tl.abs(x_vals)
    pow_x = tl.exp(p * tl.log(tl.maximum(abs_x, 1e-30)))
    acc = tl.sum(pow_x, axis=1)   # [BLOCK_M]
    norm_val = tl.exp((1.0 / p) * tl.log(tl.maximum(acc, 1e-30)))

    tl.store(y_ptr + offs_m * y_stride + pid_g, norm_val, mask=mask_m)


# ---------------------------------------------------------------------------
# Group max  (_group_max)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "in_cols", "group_size", "x_stride", "y_stride"])
def group_max_kernel_f32(
    y_ptr,
    x_ptr,
    rows,
    in_cols,
    group_size,
    x_stride,
    y_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_GS: tl.constexpr,
):
    """
    y[i, g] = max(x[i, g*gs:(g+1)*gs])
    """
    pid_m = tl.program_id(0)
    pid_g = tl.program_id(1)

    num_groups = in_cols // group_size
    group_valid = pid_g < num_groups

    offs_m    = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m    = (offs_m < rows) & group_valid
    col_start = pid_g * group_size
    offs_k    = col_start + tl.arange(0, BLOCK_GS)
    mask_k    = offs_k < (col_start + group_size)

    # 2D tile load: [BLOCK_M, BLOCK_GS]
    x_offs = offs_m[:, None] * x_stride + offs_k[None, :]
    mask_2d = mask_m[:, None] & mask_k[None, :]
    x_vals = tl.load(x_ptr + x_offs, mask=mask_2d, other=float('-inf'))

    max_val = tl.max(x_vals, axis=1)   # [BLOCK_M]
    tl.store(y_ptr + offs_m * y_stride + pid_g, max_val, mask=mask_m)


# ---------------------------------------------------------------------------
# Group max derivative  (_calc_group_max_deriv)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "in_cols", "group_size", "vec_stride", "maxv_stride", "deriv_stride"])
def calc_group_max_deriv_kernel_f32(
    deriv_ptr,  # float* deriv  [rows x in_cols]
    vec_ptr,    # const float* vec   [rows x in_cols]  (original input)
    maxv_ptr,   # const float* maxv  [rows x num_groups]
    rows,
    in_cols,
    group_size,
    vec_stride,
    maxv_stride,
    deriv_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    deriv[i,j] = 1.0 if vec[i,j] == maxv[i, j/group_size] else 0.0
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < rows
    mask_n = offs_n < in_cols
    mask   = mask_m[:, None] & mask_n[None, :]

    vec_offs   = offs_m[:, None] * vec_stride   + offs_n[None, :]
    deriv_offs = offs_m[:, None] * deriv_stride + offs_n[None, :]

    # group index for each column
    group_idx = offs_n // group_size  # [BLOCK_N]
    num_groups = in_cols // group_size
    safe_group_idx = tl.minimum(group_idx, num_groups - 1)
    maxv_offs = offs_m[:, None] * maxv_stride + safe_group_idx[None, :]

    vec_vals  = tl.load(vec_ptr  + vec_offs,  mask=mask, other=0.0)
    maxv_vals = tl.load(maxv_ptr + maxv_offs, mask=mask, other=float('inf'))

    deriv = tl.where(vec_vals == maxv_vals, 1.0, 0.0).to(tl.float32)
    tl.store(deriv_ptr + deriv_offs, deriv, mask=mask)


# ---------------------------------------------------------------------------
# Mul rows by group mat  (_mul_rows_group_mat)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "in_cols", "group_size", "y_stride", "x_stride"])
def mul_rows_group_mat_kernel_f32(
    y_ptr,      # float* y  [rows x in_cols]  (in-place multiply)
    x_ptr,      # const float* x  [rows x num_groups]
    rows,
    in_cols,
    group_size,
    y_stride,
    x_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    y[i,j] *= x[i, j/group_size]
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < rows
    mask_n = offs_n < in_cols
    mask   = mask_m[:, None] & mask_n[None, :]

    y_offs = offs_m[:, None] * y_stride + offs_n[None, :]
    group_idx = offs_n // group_size
    x_offs    = offs_m[:, None] * x_stride + group_idx[None, :]

    y = tl.load(y_ptr + y_offs, mask=mask, other=0.0)
    x = tl.load(x_ptr + x_offs, mask=mask, other=1.0)
    tl.store(y_ptr + y_offs, y * x, mask=mask)


# ---------------------------------------------------------------------------
# Cross-entropy diff  (_diff_xent)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "mat_stride", "vec_tgt_size"])
def diff_xent_kernel_f32(
    vec_log_post_ptr,   # float* vec_log_post [rows]  (output: log-prob of target)
    mat_net_out_ptr,    # float* mat_net_out  [rows x mat_stride]  (modified in-place)
    vec_tgt_ptr,        # const int32* vec_tgt [rows]
    rows,
    cols,
    mat_stride,
    vec_tgt_size,       # same as rows; passed for do_not_specialize
    BLOCK_M: tl.constexpr,
):
    """
    For each row i:
      vec_log_post[i]          = log(mat_net_out[i, vec_tgt[i]])
      mat_net_out[i, vec_tgt[i]] -= 1.0
    One program per tile of rows.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = offs < rows

    tgt = tl.load(vec_tgt_ptr + offs, mask=mask, other=0).to(tl.int32)

    flat_idx = offs * mat_stride + tgt
    prob = tl.load(mat_net_out_ptr + flat_idx, mask=mask, other=1.0)

    log_prob = tl.log(tl.maximum(prob, 1e-20))
    tl.store(vec_log_post_ptr + offs, log_prob, mask=mask)

    # Subtract 1 from the target class (one-hot gradient)
    tl.store(mat_net_out_ptr + flat_idx, prob - 1.0, mask=mask)


# ---------------------------------------------------------------------------
# Python-level launchers
# ---------------------------------------------------------------------------

def _make_grid_2d(rows, cols, BLOCK_M, BLOCK_N):
    return ((rows + BLOCK_M - 1) // BLOCK_M,
            (cols + BLOCK_N - 1) // BLOCK_N)


def diff_sigmoid_triton(e: torch.Tensor, y: torch.Tensor,
                        eout: torch.Tensor = None,
                        BLOCK_M: int = 16, BLOCK_N: int = 16) -> torch.Tensor:
    rows, cols = e.shape[0], e.shape[1]
    if eout is None:
        eout = torch.empty_like(e)
    grid = _make_grid_2d(rows, cols, BLOCK_M, BLOCK_N)
    diff_sigmoid_kernel_f32[grid](eout, e, y, rows, cols,
                                  y.stride(0), e.stride(0), eout.stride(0),
                                  BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return eout


def diff_tanh_triton(e: torch.Tensor, y: torch.Tensor,
                     eout: torch.Tensor = None,
                     BLOCK_M: int = 16, BLOCK_N: int = 16) -> torch.Tensor:
    rows, cols = e.shape[0], e.shape[1]
    if eout is None:
        eout = torch.empty_like(e)
    grid = _make_grid_2d(rows, cols, BLOCK_M, BLOCK_N)
    diff_tanh_kernel_f32[grid](eout, e, y, rows, cols,
                               y.stride(0), e.stride(0), eout.stride(0),
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return eout


def parametric_relu_triton(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
                            y: torch.Tensor = None,
                            BLOCK_M: int = 16, BLOCK_N: int = 16) -> torch.Tensor:
    rows, cols = x.shape[0], x.shape[1]
    if y is None:
        y = torch.empty_like(x)
    grid = _make_grid_2d(rows, cols, BLOCK_M, BLOCK_N)
    parametric_relu_kernel_f32[grid](y, x, a, b, rows, cols,
                                     x.stride(0), y.stride(0),
                                     BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return y


def diff_parametric_relu_triton(e: torch.Tensor, y: torch.Tensor,
                                 a: torch.Tensor, b: torch.Tensor,
                                 eout: torch.Tensor = None,
                                 BLOCK_M: int = 16, BLOCK_N: int = 16) -> torch.Tensor:
    rows, cols = e.shape[0], e.shape[1]
    if eout is None:
        eout = torch.empty_like(e)
    grid = _make_grid_2d(rows, cols, BLOCK_M, BLOCK_N)
    diff_parametric_relu_kernel_f32[grid](eout, e, y, a, b, rows, cols,
                                          y.stride(0), e.stride(0), eout.stride(0),
                                          BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return eout


def _next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


def group_pnorm_triton(x: torch.Tensor, group_size: int, p: float = 2.0,
                       y: torch.Tensor = None, BLOCK_M: int = 8) -> torch.Tensor:
    rows, in_cols = x.shape
    assert in_cols % group_size == 0
    if group_size == 1:
        if y is None:
            y = torch.empty_like(x)
        block_m, block_n = 16, 16
        group_pnorm_singleton_kernel_f32[
            ((rows + block_m - 1) // block_m, (in_cols + block_n - 1) // block_n)
        ](y, x, rows, in_cols, x.stride(0), y.stride(0), BLOCK_M=block_m, BLOCK_N=block_n)
        return y
    num_groups = in_cols // group_size
    if y is None:
        y = torch.zeros((rows, num_groups), device=x.device, dtype=x.dtype)
    BLOCK_GS = _next_pow2(group_size)
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, num_groups)
    group_pnorm_kernel_f32[grid](y, x, rows, in_cols, group_size, p,
                                 x.stride(0), y.stride(0),
                                 BLOCK_M=BLOCK_M, BLOCK_GS=BLOCK_GS)
    return y


def group_max_triton(x: torch.Tensor, group_size: int,
                     BLOCK_M: int = 8) -> torch.Tensor:
    rows, in_cols = x.shape
    assert in_cols % group_size == 0
    num_groups = in_cols // group_size
    y = torch.empty((rows, num_groups), device=x.device, dtype=x.dtype)
    BLOCK_GS = _next_pow2(group_size)
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, num_groups)
    group_max_kernel_f32[grid](y, x, rows, in_cols, group_size,
                               x.stride(0), y.stride(0),
                               BLOCK_M=BLOCK_M, BLOCK_GS=BLOCK_GS)
    return y


def calc_group_max_deriv_triton(vec: torch.Tensor, maxv: torch.Tensor,
                                 group_size: int,
                                 BLOCK_M: int = 16, BLOCK_N: int = 16) -> torch.Tensor:
    rows, in_cols = vec.shape
    deriv = torch.empty_like(vec)
    grid = _make_grid_2d(rows, in_cols, BLOCK_M, BLOCK_N)
    calc_group_max_deriv_kernel_f32[grid](deriv, vec, maxv, rows, in_cols, group_size,
                                          vec.stride(0), maxv.stride(0), deriv.stride(0),
                                          BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return deriv


def mul_rows_group_mat_triton(y: torch.Tensor, x: torch.Tensor,
                               group_size: int,
                               BLOCK_M: int = 16, BLOCK_N: int = 16) -> torch.Tensor:
    """y[i,j] *= x[i, j//group_size]   (in-place)"""
    rows, in_cols = y.shape
    grid = _make_grid_2d(rows, in_cols, BLOCK_M, BLOCK_N)
    mul_rows_group_mat_kernel_f32[grid](y, x, rows, in_cols, group_size,
                                        y.stride(0), x.stride(0),
                                        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    return y


def diff_xent_triton(mat_net_out: torch.Tensor, vec_tgt: torch.Tensor,
                     BLOCK_M: int = 128) -> torch.Tensor:
    """
    In-place:  mat_net_out[i, vec_tgt[i]] -= 1.0
    Returns:   vec_log_post [rows]  = log(mat_net_out_original[i, vec_tgt[i]])
    """
    rows, cols = mat_net_out.shape
    vec_log_post = torch.empty(rows, device=mat_net_out.device, dtype=mat_net_out.dtype)
    grid = ((rows + BLOCK_M - 1) // BLOCK_M,)
    diff_xent_kernel_f32[grid](vec_log_post, mat_net_out, vec_tgt.to(torch.int32),
                               rows, cols, mat_net_out.stride(0), rows,
                               BLOCK_M=BLOCK_M)
    return vec_log_post


diff_sigmoid_npu = diff_sigmoid_triton
diff_tanh_npu = diff_tanh_triton
parametric_relu_npu = parametric_relu_triton
diff_parametric_relu_npu = diff_parametric_relu_triton
group_pnorm_npu = group_pnorm_triton
group_max_npu = group_max_triton
calc_group_max_deriv_npu = calc_group_max_deriv_triton
mul_rows_group_mat_npu = mul_rows_group_mat_triton
diff_xent_npu = diff_xent_triton
