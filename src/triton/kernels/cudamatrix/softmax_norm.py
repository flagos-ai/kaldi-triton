"""
Triton implementations of softmax, log-softmax, their gradients, and row
normalization kernels from src/cudamatrix/cu-kernels.cu.

Kernels implemented:
    - softmax_kernel_f32           -> _softmax_reduce
    - log_softmax_kernel_f32       -> _log_softmax_reduce
    - diff_softmax_kernel_f32      -> _diff_softmax
    - diff_log_softmax_kernel_f32  -> _diff_log_softmax
    - normalize_per_row_kernel_f32 -> _normalize_per_row

NOTE: All kernels are written for Triton 3.0 compatibility.
  - No early `return` inside JIT functions (use masks instead)
  - tl.zeros([1]) accumulator replaced by Python scalar (0.0 / float('-inf'))
  - tl.full([1], ...) replaced by Python scalar
  - tl.sum/tl.max with axis=0 returns scalar when applied to 1-D tensor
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
# Softmax  (numerically stable, one program per row)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "in_stride", "out_stride"])
def softmax_kernel_f32(
    out_ptr,        # float* out  [rows x out_stride]
    inp_ptr,        # const float* inp  [rows x in_stride]
    rows,
    cols,
    in_stride,      # row stride of inp in elements
    out_stride,     # row stride of out in elements
    BLOCK_N: tl.constexpr,
):
    """
    Numerically stable row-wise softmax.
      max_val = max(inp[i, :])
      sum_exp = sum(exp(inp[i, :] - max_val))
      out[i, j] = exp(inp[i, j] - max_val) / sum_exp
    """
    row = tl.program_id(0)
    row_valid = row < rows

    row_in  = inp_ptr + row * in_stride
    row_out = out_ptr + row * out_stride

    # Pass 1: find row max
    max_val = float('-inf')
    for col_start in range(0, cols, BLOCK_N):
        offs = col_start + tl.arange(0, BLOCK_N)
        safe_offs = tl.minimum(offs, cols - 1)
        mask = (offs < cols) & row_valid
        vals = tl.load(row_in + safe_offs, mask=mask, other=float('-inf'))
        block_max = tl.max(vals, axis=0)
        max_val = tl.maximum(max_val, block_max)

    # Pass 2: sum(exp(x - max))
    sum_exp = 0.0
    for col_start in range(0, cols, BLOCK_N):
        offs = col_start + tl.arange(0, BLOCK_N)
        safe_offs = tl.minimum(offs, cols - 1)
        mask = (offs < cols) & row_valid
        vals = tl.load(row_in + safe_offs, mask=mask, other=float('-inf'))
        sum_exp = sum_exp + tl.sum(tl.exp(vals - max_val), axis=0)

    # Pass 3: write output
    for col_start in range(0, cols, BLOCK_N):
        offs = col_start + tl.arange(0, BLOCK_N)
        safe_offs = tl.minimum(offs, cols - 1)
        mask = (offs < cols) & row_valid
        vals = tl.load(row_in + safe_offs, mask=mask, other=float('-inf'))
        result = tl.exp(vals - max_val) / sum_exp
        tl.store(row_out + safe_offs, result, mask=mask)


@kaldi_jit(do_not_specialize=["rows", "cols", "in_stride", "out_stride"])
def log_softmax_kernel_f32(
    out_ptr,
    inp_ptr,
    rows,
    cols,
    in_stride,
    out_stride,
    BLOCK_N: tl.constexpr,
):
    """
    Numerically stable row-wise log-softmax.
      max_val  = max(inp[i, :])
      log_sum  = log(sum(exp(inp[i, :] - max_val)))
      out[i,j] = inp[i,j] - max_val - log_sum
    """
    row = tl.program_id(0)
    row_valid = row < rows

    row_in  = inp_ptr + row * in_stride
    row_out = out_ptr + row * out_stride

    # Pass 1: max
    max_val = float('-inf')
    for col_start in range(0, cols, BLOCK_N):
        offs = col_start + tl.arange(0, BLOCK_N)
        safe_offs = tl.minimum(offs, cols - 1)
        mask = (offs < cols) & row_valid
        vals = tl.load(row_in + safe_offs, mask=mask, other=float('-inf'))
        block_max = tl.max(vals, axis=0)
        max_val = tl.maximum(max_val, block_max)

    # Pass 2: log-sum-exp
    sum_exp = 0.0
    for col_start in range(0, cols, BLOCK_N):
        offs = col_start + tl.arange(0, BLOCK_N)
        safe_offs = tl.minimum(offs, cols - 1)
        mask = (offs < cols) & row_valid
        vals = tl.load(row_in + safe_offs, mask=mask, other=float('-inf'))
        sum_exp = sum_exp + tl.sum(tl.exp(vals - max_val), axis=0)
    log_sum = tl.log(sum_exp)

    # Pass 3: write output
    for col_start in range(0, cols, BLOCK_N):
        offs = col_start + tl.arange(0, BLOCK_N)
        safe_offs = tl.minimum(offs, cols - 1)
        mask = (offs < cols) & row_valid
        vals = tl.load(row_in + safe_offs, mask=mask, other=0.0)
        result = vals - max_val - log_sum
        tl.store(row_out + safe_offs, result, mask=mask)


# ---------------------------------------------------------------------------
# Softmax gradient  (_diff_softmax)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "val_stride", "diff_stride", "out_stride"])
def diff_softmax_kernel_f32(
    out_ptr,        # float* in_deriv  [rows x out_stride]  (written)
    value_ptr,      # const float* softmax_out  [rows x val_stride]
    diff_ptr,       # const float* upstream_grad  [rows x diff_stride]
    rows,
    cols,
    val_stride,
    diff_stride,
    out_stride,
    BLOCK_N: tl.constexpr,
):
    """
    Backward pass of softmax.
      dot    = sum(value[i,:] * diff[i,:])
      out[i,j] = value[i,j] * (diff[i,j] - dot)
    """
    row = tl.program_id(0)
    row_valid = row < rows

    row_val  = value_ptr + row * val_stride
    row_diff = diff_ptr  + row * diff_stride
    row_out  = out_ptr   + row * out_stride

    # Pass 1: dot product
    dot = 0.0
    for col_start in range(0, cols, BLOCK_N):
        offs = col_start + tl.arange(0, BLOCK_N)
        safe_offs = tl.minimum(offs, cols - 1)
        mask = (offs < cols) & row_valid
        v = tl.load(row_val  + safe_offs, mask=mask, other=0.0)
        d = tl.load(row_diff + safe_offs, mask=mask, other=0.0)
        dot = dot + tl.sum(v * d, axis=0)

    # Pass 2: write
    for col_start in range(0, cols, BLOCK_N):
        offs = col_start + tl.arange(0, BLOCK_N)
        safe_offs = tl.minimum(offs, cols - 1)
        mask = (offs < cols) & row_valid
        v = tl.load(row_val  + safe_offs, mask=mask, other=0.0)
        d = tl.load(row_diff + safe_offs, mask=mask, other=0.0)
        result = v * (d - dot)
        tl.store(row_out + safe_offs, result, mask=mask)


# ---------------------------------------------------------------------------
# Log-softmax gradient  (_diff_log_softmax)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "outval_stride", "outderiv_stride", "inderiv_stride"])
def diff_log_softmax_kernel_f32(
    in_deriv_ptr,   # float* in_deriv  [rows x inderiv_stride]
    out_value_ptr,  # const float* log_softmax_out  [rows x outval_stride]
    out_deriv_ptr,  # const float* upstream_grad    [rows x outderiv_stride]
    rows,
    cols,
    outval_stride,
    outderiv_stride,
    inderiv_stride,
    BLOCK_N: tl.constexpr,
):
    """
    Backward pass of log-softmax.
      sum_deriv = sum(out_deriv[i, :])
      in_deriv[i,j] = out_deriv[i,j] - exp(out_value[i,j]) * sum_deriv
    """
    row = tl.program_id(0)
    row_valid = row < rows

    row_outval   = out_value_ptr  + row * outval_stride
    row_outderiv = out_deriv_ptr  + row * outderiv_stride
    row_inderiv  = in_deriv_ptr   + row * inderiv_stride

    # Pass 1: sum of upstream gradients
    sum_deriv = 0.0
    for col_start in range(0, cols, BLOCK_N):
        offs = col_start + tl.arange(0, BLOCK_N)
        safe_offs = tl.minimum(offs, cols - 1)
        mask = (offs < cols) & row_valid
        d = tl.load(row_outderiv + safe_offs, mask=mask, other=0.0)
        sum_deriv = sum_deriv + tl.sum(d, axis=0)

    # Pass 2: write in_deriv
    for col_start in range(0, cols, BLOCK_N):
        offs = col_start + tl.arange(0, BLOCK_N)
        safe_offs = tl.minimum(offs, cols - 1)
        mask = (offs < cols) & row_valid
        ov = tl.load(row_outval   + safe_offs, mask=mask, other=0.0)
        d  = tl.load(row_outderiv + safe_offs, mask=mask, other=0.0)
        result = d - tl.exp(ov) * sum_deriv
        tl.store(row_inderiv + safe_offs, result, mask=mask)


# ---------------------------------------------------------------------------
# Row normalization  (_normalize_per_row)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "in_stride", "out_stride", "add_log_stddev"])
def normalize_per_row_kernel_f32(
    out_ptr,        # float* out  [rows x out_stride]
    inp_ptr,        # const float* inp  [rows x in_stride]
    rows,
    cols,
    in_stride,
    out_stride,
    target_rms,     # float
    add_log_stddev, # int (0 or 1); if 1, write log(scale) at out[i, cols]
    BLOCK_N: tl.constexpr,
):
    """
    RMS normalization per row.
      norm  = sum(inp[i,:]^2) / (cols * target_rms^2)
      norm  = max(norm, 2^-66)
      scale = norm^(-0.5)
      out[i,j] = inp[i,j] * scale
      if add_log_stddev: out[i, cols] = log(target_rms) - log(scale)
    """
    row = tl.program_id(0)
    row_valid = row < rows

    row_in  = inp_ptr + row * in_stride
    row_out = out_ptr + row * out_stride

    # Sum of squares
    sq_sum = 0.0
    for col_start in range(0, cols, BLOCK_N):
        offs = col_start + tl.arange(0, BLOCK_N)
        safe_offs = tl.minimum(offs, cols - 1)
        mask = (offs < cols) & row_valid
        v = tl.load(row_in + safe_offs, mask=mask, other=0.0)
        sq_sum = sq_sum + tl.sum(v * v, axis=0)

    k_squared_norm_floor = 1.35525271560688e-20  # 2^-66
    norm = sq_sum / (cols * target_rms * target_rms)
    norm = tl.maximum(norm, k_squared_norm_floor)
    stddev_div_target_rms = tl.sqrt(norm)
    scale = 1.0 / stddev_div_target_rms

    # Write scaled output
    for col_start in range(0, cols, BLOCK_N):
        offs = col_start + tl.arange(0, BLOCK_N)
        safe_offs = tl.minimum(offs, cols - 1)
        mask = (offs < cols) & row_valid
        v = tl.load(row_in + safe_offs, mask=mask, other=0.0)
        tl.store(row_out + safe_offs, v * scale, mask=mask)

    # Optional: append log(stddev) at column `cols`, matching CUDA baseline.
    if add_log_stddev:
        tl.store(row_out + cols, tl.log(stddev_div_target_rms * target_rms), mask=row_valid)


# ---------------------------------------------------------------------------
# Python-level launchers
# ---------------------------------------------------------------------------

def softmax_triton(inp: torch.Tensor, out: torch.Tensor = None,
                   BLOCK_N: int = 256) -> torch.Tensor:
    """Row-wise softmax. out shape == inp shape."""
    rows, cols = inp.shape[0], inp.shape[1]
    if out is None:
        out = torch.empty_like(inp)
    in_stride  = inp.stride(0)
    out_stride = out.stride(0)
    softmax_kernel_f32[(rows,)](out, inp, rows, cols, in_stride, out_stride, BLOCK_N=BLOCK_N)
    return out


def log_softmax_triton(inp: torch.Tensor, out: torch.Tensor = None,
                       BLOCK_N: int = 256) -> torch.Tensor:
    """Row-wise log-softmax."""
    rows, cols = inp.shape[0], inp.shape[1]
    if out is None:
        out = torch.empty_like(inp)
    in_stride  = inp.stride(0)
    out_stride = out.stride(0)
    log_softmax_kernel_f32[(rows,)](out, inp, rows, cols, in_stride, out_stride, BLOCK_N=BLOCK_N)
    return out


def diff_softmax_triton(value: torch.Tensor, diff: torch.Tensor,
                        out: torch.Tensor = None, BLOCK_N: int = 256) -> torch.Tensor:
    """Backward of row-wise softmax."""
    rows, cols = value.shape[0], value.shape[1]
    if out is None:
        out = torch.empty_like(value)
    diff_softmax_kernel_f32[(rows,)](
        out, value, diff, rows, cols,
        value.stride(0), diff.stride(0), out.stride(0),
        BLOCK_N=BLOCK_N
    )
    return out


def diff_log_softmax_triton(out_value: torch.Tensor, out_deriv: torch.Tensor,
                             in_deriv: torch.Tensor = None,
                             BLOCK_N: int = 256) -> torch.Tensor:
    """Backward of row-wise log-softmax."""
    rows, cols = out_value.shape[0], out_value.shape[1]
    if in_deriv is None:
        in_deriv = torch.empty_like(out_value)
    diff_log_softmax_kernel_f32[(rows,)](
        in_deriv, out_value, out_deriv, rows, cols,
        out_value.stride(0), out_deriv.stride(0), in_deriv.stride(0),
        BLOCK_N=BLOCK_N
    )
    return in_deriv


def normalize_per_row_triton(inp: torch.Tensor, target_rms: float = 1.0,
                              add_log_stddev: bool = False,
                              BLOCK_N: int = 256) -> torch.Tensor:
    """
    RMS row normalization.
    If add_log_stddev=True, output has cols+1 columns (last = log(stddev)).
    """
    rows, cols = inp.shape[0], inp.shape[1]
    out_cols = cols + 1 if add_log_stddev else cols
    out = torch.empty((rows, out_cols), device=inp.device, dtype=inp.dtype)
    normalize_per_row_kernel_f32[(rows,)](
        out, inp, rows, cols,
        inp.stride(0), out.stride(0),
        target_rms, int(add_log_stddev),
        BLOCK_N=BLOCK_N
    )
    return out


def softmax_generic(out: torch.Tensor, inp: torch.Tensor, rows: int, cols: int,
                    in_stride: int | None = None, out_stride: int | None = None,
                    BLOCK_N: int = 256) -> torch.Tensor:
    if in_stride is None:
        in_stride = int(inp.stride(0)) if inp.dim() >= 2 else cols
    if out_stride is None:
        out_stride = int(out.stride(0)) if out.dim() >= 2 else cols
    softmax_kernel_f32[(rows,)](out, inp, rows, cols, in_stride, out_stride, BLOCK_N=BLOCK_N)
    return out


def log_softmax_generic(out: torch.Tensor, inp: torch.Tensor, rows: int, cols: int,
                        in_stride: int | None = None, out_stride: int | None = None,
                        BLOCK_N: int = 256) -> torch.Tensor:
    if in_stride is None:
        in_stride = int(inp.stride(0)) if inp.dim() >= 2 else cols
    if out_stride is None:
        out_stride = int(out.stride(0)) if out.dim() >= 2 else cols
    log_softmax_kernel_f32[(rows,)](out, inp, rows, cols, in_stride, out_stride, BLOCK_N=BLOCK_N)
    return out


def diff_softmax_generic(out: torch.Tensor, value: torch.Tensor, diff: torch.Tensor, rows: int,
                         cols: int, val_stride: int | None = None, diff_stride: int | None = None,
                         out_stride: int | None = None, BLOCK_N: int = 256) -> torch.Tensor:
    if val_stride is None:
        val_stride = int(value.stride(0)) if value.dim() >= 2 else cols
    if diff_stride is None:
        diff_stride = int(diff.stride(0)) if diff.dim() >= 2 else cols
    if out_stride is None:
        out_stride = int(out.stride(0)) if out.dim() >= 2 else cols
    diff_softmax_kernel_f32[(rows,)](
        out, value, diff, rows, cols, val_stride, diff_stride, out_stride, BLOCK_N=BLOCK_N
    )
    return out


def diff_log_softmax_generic(in_deriv: torch.Tensor, out_value: torch.Tensor,
                             out_deriv: torch.Tensor, rows: int, cols: int,
                             outval_stride: int | None = None, outderiv_stride: int | None = None,
                             inderiv_stride: int | None = None, BLOCK_N: int = 256) -> torch.Tensor:
    if outval_stride is None:
        outval_stride = int(out_value.stride(0)) if out_value.dim() >= 2 else cols
    if outderiv_stride is None:
        outderiv_stride = int(out_deriv.stride(0)) if out_deriv.dim() >= 2 else cols
    if inderiv_stride is None:
        inderiv_stride = int(in_deriv.stride(0)) if in_deriv.dim() >= 2 else cols
    diff_log_softmax_kernel_f32[(rows,)](
        in_deriv, out_value, out_deriv, rows, cols,
        outval_stride, outderiv_stride, inderiv_stride, BLOCK_N=BLOCK_N
    )
    return in_deriv


def normalize_per_row_generic(out: torch.Tensor, inp: torch.Tensor, rows: int, cols: int,
                              in_stride: int | None = None, out_stride: int | None = None,
                              target_rms: float = 1.0, add_log_stddev: bool = False,
                              BLOCK_N: int = 256) -> torch.Tensor:
    if in_stride is None:
        in_stride = int(inp.stride(0)) if inp.dim() >= 2 else cols
    if out_stride is None:
        out_stride = int(out.stride(0)) if out.dim() >= 2 else (cols + int(add_log_stddev))
    normalize_per_row_kernel_f32[(rows,)](
        out, inp, rows, cols, in_stride, out_stride,
        target_rms, int(add_log_stddev), BLOCK_N=BLOCK_N
    )
    return out


def softmax_npu(out: torch.Tensor, inp: torch.Tensor, rows: int, cols: int,
                in_stride: int = None, out_stride: int = None, BLOCK_N: int = 256):
    if in_stride is None:
        in_stride = cols
    if out_stride is None:
        out_stride = cols
    softmax_kernel_f32[(rows,)](out, inp, rows, cols, in_stride, out_stride, BLOCK_N=BLOCK_N)
    return out


def log_softmax_npu(out: torch.Tensor, inp: torch.Tensor, rows: int, cols: int,
                    in_stride: int = None, out_stride: int = None, BLOCK_N: int = 256):
    if in_stride is None:
        in_stride = cols
    if out_stride is None:
        out_stride = cols
    log_softmax_kernel_f32[(rows,)](out, inp, rows, cols, in_stride, out_stride, BLOCK_N=BLOCK_N)
    return out


def diff_softmax_npu(out: torch.Tensor, value: torch.Tensor, diff: torch.Tensor, rows: int,
                     cols: int, val_stride: int = None, diff_stride: int = None,
                     out_stride: int = None, BLOCK_N: int = 256):
    if val_stride is None:
        val_stride = cols
    if diff_stride is None:
        diff_stride = cols
    if out_stride is None:
        out_stride = cols
    diff_softmax_kernel_f32[(rows,)](
        out, value, diff, rows, cols, val_stride, diff_stride, out_stride, BLOCK_N=BLOCK_N
    )
    return out


def diff_log_softmax_npu(in_deriv: torch.Tensor, out_value: torch.Tensor, out_deriv: torch.Tensor,
                         rows: int, cols: int, outval_stride: int = None,
                         outderiv_stride: int = None, inderiv_stride: int = None,
                         BLOCK_N: int = 256):
    if outval_stride is None:
        outval_stride = cols
    if outderiv_stride is None:
        outderiv_stride = cols
    if inderiv_stride is None:
        inderiv_stride = cols
    diff_log_softmax_kernel_f32[(rows,)](
        in_deriv, out_value, out_deriv, rows, cols,
        outval_stride, outderiv_stride, inderiv_stride, BLOCK_N=BLOCK_N
    )
    return in_deriv


def normalize_per_row_npu(out: torch.Tensor, inp: torch.Tensor, rows: int, cols: int,
                          in_stride: int = None, out_stride: int = None,
                          target_rms: float = 1.0, add_log_stddev: bool = False,
                          BLOCK_N: int = 256):
    if in_stride is None:
        in_stride = cols
    if out_stride is None:
        out_stride = cols
    normalize_per_row_kernel_f32[(rows,)](
        out, inp, rows, cols, in_stride, out_stride,
        target_rms, int(add_log_stddev), BLOCK_N=BLOCK_N
    )
    return out
