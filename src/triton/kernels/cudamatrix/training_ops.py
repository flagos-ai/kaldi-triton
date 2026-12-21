"""
Triton implementations of training-related operations from cudamatrix.

Corresponds to kernels in src/cudamatrix/cu-kernels.cu:
  _set_bias_params, _regularize_l1, _find_row_max_id
"""

import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Bias parameter initialization (inverse-sigmoid style update)
# ---------------------------------------------------------------------------

@triton.jit(do_not_specialize=["param_1", "param_2", "param_3", "dim"])
def set_bias_params_kernel_f32(
    v_ptr,          # float* v   (biases, read-write)
    a_ptr,          # const float* a  (mean values)
    param_1,        # float: target ratio  (e.g., 0.05 for 5% active)
    param_2,        # float: max factor    (clamp on update factor)
    param_3,        # float: normalizer    (e.g., total_frames)
    flag_ptr,       # int*  flag (set to 1 if invalid ratio encountered)
    dim,            # int: length of v and a
    BLOCK: tl.constexpr,
):
    """
    For each i:
      ratio = a[i] / param_3
      if ratio < 0 or ratio >= 1.01:  flag = 1; skip
      if ratio < param_1:
          factor = min(param_1 / ratio, param_2)
          v[i] /= factor
      elif ratio > param_1:
          factor = min(ratio / param_1, param_2)
          v[i] *= factor
      # else: ratio == param_1, no change

    Original: _set_bias_params (cu-kernels.cu:848)
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < dim

    a_vals = tl.load(a_ptr + offs, mask=mask, other=0.0)
    v_vals = tl.load(v_ptr + offs, mask=mask, other=0.0)

    ratio = a_vals / param_3

    # Invalid: ratio < 0 or >= 1.01
    invalid = (ratio < 0.0) | (ratio >= 1.01)
    # If any element is invalid, set flag (approximate: we can't do early-return per thread)
    if tl.sum(invalid.to(tl.int32)) > 0:
        tl.atomic_add(flag_ptr, 1)

    # Compute factors
    ratio_safe = tl.where(invalid | (ratio == 0.0), param_1, ratio)  # avoid div-by-zero

    # ratio < param_1: factor = min(param_1/ratio, param_2),  v /= factor
    factor_low = param_1 / ratio_safe
    factor_low = tl.where(factor_low > param_2, param_2, factor_low)

    # ratio > param_1: factor = min(ratio/param_1, param_2),  v *= factor
    factor_high = ratio_safe / param_1
    factor_high = tl.where(factor_high > param_2, param_2, factor_high)

    is_low  = (ratio < param_1) & (~invalid) & mask
    is_high = (ratio > param_1) & (~invalid) & mask
    keep    = (~invalid) & mask

    v_new = tl.where(is_low,  v_vals / factor_low,
            tl.where(is_high, v_vals * factor_high,
                              v_vals))

    tl.store(v_ptr + offs, v_new, mask=keep)


# ---------------------------------------------------------------------------
# L1 regularization update
# ---------------------------------------------------------------------------

@triton.jit(do_not_specialize=["l1", "lr", "rows", "cols", "stride", "grad_stride"])
def regularize_l1_kernel_f32(
    wei_ptr,        # float* wei  (weights, read-write)
    grad_ptr,       # float* grad (gradients, read-write)
    l1,             # float: L1 penalty
    lr,             # float: learning rate
    rows,           # int
    cols,           # int
    stride,         # int: row stride of wei
    grad_stride,    # int: row stride of grad
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    For each element (i, j):
      if wei == 0: skip
      l1_signed = l1 if wei > 0 else -l1
      before = wei
      after  = wei - lr * grad - l1_signed
      if sign(before) != sign(after):
          wei = 0; grad = 0
      else:
          wei -= l1_signed

    Original: _regularize_l1 (cu-kernels.cu:3210)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_i = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_j = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_i = offs_i < rows
    mask_j = offs_j < cols
    mask = mask_i[:, None] & mask_j[None, :]

    wei_offs  = offs_i[:, None] * stride      + offs_j[None, :]
    grad_offs = offs_i[:, None] * grad_stride + offs_j[None, :]

    wei_vals  = tl.load(wei_ptr  + wei_offs,  mask=mask, other=0.0)
    grad_vals = tl.load(grad_ptr + grad_offs, mask=mask, other=0.0)

    # Skip if weight is exactly zero
    nonzero = (wei_vals != 0.0) & mask

    # l1_signed: +l1 if wei > 0, else -l1
    l1_signed = tl.where(wei_vals >= 0.0, l1, -l1)

    before = wei_vals
    after  = wei_vals - lr * grad_vals - l1_signed

    # Sign changed?
    sign_changed = ((after > 0.0) != (before > 0.0)) & nonzero

    # Apply update
    wei_new  = tl.where(sign_changed, 0.0,
               tl.where(nonzero, wei_vals - l1_signed, wei_vals))
    grad_new = tl.where(sign_changed, 0.0, grad_vals)

    tl.store(wei_ptr  + wei_offs,  wei_new,  mask=mask)
    tl.store(grad_ptr + grad_offs, grad_new, mask=mask)


# ---------------------------------------------------------------------------
# Find row maximum value and index
# ---------------------------------------------------------------------------

@triton.jit(do_not_specialize=["rows", "cols", "stride"])
def find_row_max_id_kernel_f32(
    mat_ptr,        # const float* mat
    vec_val_ptr,    # float* vec_val  (output max values, or NULL)
    vec_id_ptr,     # int32* vec_id   (output argmax indices)
    rows,           # int
    cols,           # int
    stride,         # int: row stride
    BLOCK_K: tl.constexpr,  # tile size along cols
):
    """
    vec_val[i] = max(mat[i, :])
    vec_id[i]  = argmax(mat[i, :])

    One program per row. Reduction over cols.
    Original: _find_row_max_id (cu-kernels.cu:3238)
    """
    i = tl.program_id(0)

    # Initialize with very small value
    cur_max = tl.full((), -3.4028235e+38, dtype=tl.float32)
    cur_idx = tl.full((), -1, dtype=tl.int32)

    for j_start in tl.range(0, cols, BLOCK_K):
        offs_j = j_start + tl.arange(0, BLOCK_K)
        mask_j = offs_j < cols

        vals = tl.load(mat_ptr + i * stride + offs_j, mask=mask_j, other=0.0)
        vals = tl.where(mask_j, vals, tl.full([BLOCK_K], -3.4028235e+38, tl.float32))

        # Find max in this block
        block_max = tl.max(vals)
        block_idx = tl.argmax(vals, axis=0)

        # Update global max for this row
        if block_max > cur_max:
            cur_max = block_max
            cur_idx = (j_start + block_idx).to(tl.int32)

    # AOT dispatch may pass a literal nullptr here. `is not None` is a Python-side
    # compile-time check and does not protect the device store in generated PTX.
    # Use a runtime pointer test instead so the kernel matches the C++ contract.
    has_vec_val = tl.cast(vec_val_ptr, tl.int64) != 0
    tl.store(vec_val_ptr + i, cur_max, mask=has_vec_val)
    tl.store(vec_id_ptr + i, cur_idx)


# ---------------------------------------------------------------------------
# Python-level launchers
# ---------------------------------------------------------------------------

def set_bias_params_triton(v, a, param_1: float, param_2: float, param_3: float,
                             flag, dim: int, BLOCK: int = 128):
    """
    Update biases v based on mean activations a.
    flag: int32 tensor of size 1, must be zero-initialized, set to 1 on invalid input.
    """
    grid = ((dim + BLOCK - 1) // BLOCK,)
    set_bias_params_kernel_f32[grid](
        v, a, param_1, param_2, param_3, flag, dim, BLOCK=BLOCK,
    )


def regularize_l1_triton(wei, grad, l1: float, lr: float,
                          rows: int, cols: int, stride: int, grad_stride: int,
                          BLOCK_M: int = 16, BLOCK_N: int = 16):
    """Apply L1 regularization update to weights and gradients."""
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, (cols + BLOCK_N - 1) // BLOCK_N)
    regularize_l1_kernel_f32[grid](
        wei, grad, l1, lr, rows, cols, stride, grad_stride,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
    )


def find_row_max_id_triton(mat, vec_val, vec_id,
                            rows: int, cols: int, stride: int,
                            BLOCK_K: int = 128):
    """
    Find max value and argmax for each row of mat.
    vec_val: float32 tensor of length rows (or None to skip value output)
    vec_id:  int32  tensor of length rows
    """
    find_row_max_id_kernel_f32[(rows,)](
        mat, vec_val, vec_id, rows, cols, stride, BLOCK_K=BLOCK_K,
    )
