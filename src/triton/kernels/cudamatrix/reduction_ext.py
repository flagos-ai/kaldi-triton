"""Shared reduction_ext kernel sources for Triton CUDA and Triton Ascend."""

import math
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
import triton
import triton.language as tl

_COMPAT_PATH = Path(__file__).resolve().parents[1] / "compat.py"
_SPEC = spec_from_file_location("kaldi_shared_compat_reduction_ext", _COMPAT_PATH)
_COMPAT = module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_COMPAT)
kaldi_jit = _COMPAT.kaldi_jit

MODE_L0 = 0
MODE_L1 = 1
MODE_L2 = 2
MODE_LINF = 3
MODE_LP = 4


@kaldi_jit(do_not_specialize=["rows", "cols", "mat_stride"])
def frobenius_norm_kernel_f32(
    result_ptr,
    mat_ptr,
    rows,
    cols,
    mat_stride,
    BLOCK_COLS: tl.constexpr,
):
    row = tl.program_id(0)
    row_valid = row < rows

    row_sum = 0.0
    for col_start in range(0, cols, BLOCK_COLS):
        offs = col_start + tl.arange(0, BLOCK_COLS)
        mask = (offs < cols) & row_valid
        vals = tl.load(mat_ptr + row * mat_stride + offs, mask=mask, other=0.0)
        row_sum = row_sum + tl.sum(vals * vals, axis=0)

    tl.atomic_add(result_ptr, row_sum, mask=row_valid)


@kaldi_jit(do_not_specialize=["rows", "cols", "mat_stride", "power"])
def transform_reduce_mat_cols_kernel_f32(
    result_ptr,
    mat_ptr,
    rows,
    cols,
    mat_stride,
    power,
    MODE: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    row = tl.program_id(0)
    row_valid = row < rows

    acc = 0.0
    for col_start in range(0, cols, BLOCK_COLS):
        offs = col_start + tl.arange(0, BLOCK_COLS)
        mask = (offs < cols) & row_valid
        vals = tl.load(mat_ptr + row * mat_stride + offs, mask=mask, other=0.0)

        if MODE == 3:
            block_val = tl.max(tl.abs(vals), axis=0)
            acc = tl.maximum(acc, block_val)
        elif MODE == 0:
            block_val = tl.sum((vals != 0.0).to(tl.float32), axis=0)
            acc = acc + block_val
        elif MODE == 1:
            block_val = tl.sum(tl.abs(vals), axis=0)
            acc = acc + block_val
        elif MODE == 2:
            block_val = tl.sum(vals * vals, axis=0)
            acc = acc + block_val
        else:
            block_val = tl.sum(tl.exp(power * tl.log(tl.maximum(tl.abs(vals), 1e-30))), axis=0)
            acc = acc + block_val

    if MODE == 2:
        final_val = tl.sqrt(acc)
    elif MODE == 4:
        final_val = tl.exp((1.0 / power) * tl.log(tl.maximum(acc, 1e-30)))
    else:
        final_val = acc

    tl.store(result_ptr + row, final_val, mask=row_valid)


@kaldi_jit(do_not_specialize=["rows", "cols", "mat_stride", "power"])
def transform_reduce_mat_rows_kernel_f32(
    result_ptr,
    mat_ptr,
    rows,
    cols,
    mat_stride,
    power,
    MODE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    col = tl.program_id(0)
    col_valid = col < cols

    acc = 0.0
    for row_start in range(0, rows, BLOCK_ROWS):
        offs_rows = row_start + tl.arange(0, BLOCK_ROWS)
        mask = (offs_rows < rows) & col_valid
        vals = tl.load(mat_ptr + offs_rows * mat_stride + col, mask=mask, other=0.0)

        if MODE == 3:
            block_val = tl.max(tl.abs(vals), axis=0)
            acc = tl.maximum(acc, block_val)
        elif MODE == 0:
            block_val = tl.sum((vals != 0.0).to(tl.float32), axis=0)
            acc = acc + block_val
        elif MODE == 1:
            block_val = tl.sum(tl.abs(vals), axis=0)
            acc = acc + block_val
        elif MODE == 2:
            block_val = tl.sum(vals * vals, axis=0)
            acc = acc + block_val
        else:
            block_val = tl.sum(tl.exp(power * tl.log(tl.maximum(tl.abs(vals), 1e-30))), axis=0)
            acc = acc + block_val

    if MODE == 2:
        final_val = tl.sqrt(acc)
    elif MODE == 4:
        final_val = tl.exp((1.0 / power) * tl.log(tl.maximum(acc, 1e-30)))
    else:
        final_val = acc

    tl.store(result_ptr + col, final_val, mask=col_valid)


@kaldi_jit(do_not_specialize=["rows", "y_cols", "src_stride", "y_stride", "group_size", "power"])
def group_transform_reduce_kernel_f32(
    y_ptr,
    x_ptr,
    rows,
    y_cols,
    src_stride,
    y_stride,
    group_size,
    power,
    MODE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_GS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_g = tl.program_id(1)

    group_valid = pid_g < y_cols

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = (offs_m < rows) & group_valid
    col_start = pid_g * group_size

    acc = tl.zeros([BLOCK_M], dtype=tl.float32)

    for gs_start in range(0, group_size, BLOCK_GS):
        offs_k = gs_start + tl.arange(0, BLOCK_GS)
        mask_k = offs_k < group_size
        x_offs = offs_m[:, None] * src_stride + col_start + offs_k[None, :]
        mask_2d = mask_m[:, None] & mask_k[None, :]

        vals = tl.load(x_ptr + x_offs, mask=mask_2d, other=0.0)
        if MODE == 3:
            block_val = tl.max(tl.abs(vals), axis=1)
            acc = tl.maximum(acc, block_val)
        elif MODE == 0:
            block_val = tl.sum((vals != 0.0).to(tl.float32), axis=1)
            acc = acc + block_val
        elif MODE == 1:
            block_val = tl.sum(tl.abs(vals), axis=1)
            acc = acc + block_val
        elif MODE == 2:
            block_val = tl.sum(vals * vals, axis=1)
            acc = acc + block_val
        else:
            block_val = tl.sum(tl.exp(power * tl.log(tl.maximum(tl.abs(vals), 1e-30))), axis=1)
            acc = acc + block_val

    if MODE == 2:
        result = tl.sqrt(acc)
    elif MODE == 4:
        result = tl.exp((1.0 / power) * tl.log(tl.maximum(acc, 1e-30)))
    else:
        result = acc

    tl.store(y_ptr + offs_m * y_stride + pid_g, result, mask=mask_m)


@kaldi_jit(do_not_specialize=["dim", "power"])
def vec_transform_reduce_kernel_f32(
    result_ptr,
    vec_ptr,
    dim,
    power,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < dim
    vals = tl.load(vec_ptr + offs, mask=mask, other=0.0)

    if MODE == 3:
        partial = tl.max(tl.abs(vals), axis=0)
        tl.atomic_max(result_ptr, partial)
    elif MODE == 0:
        partial = tl.sum((vals != 0.0).to(tl.float32), axis=0)
        tl.atomic_add(result_ptr, partial)
    elif MODE == 1:
        partial = tl.sum(tl.abs(vals), axis=0)
        tl.atomic_add(result_ptr, partial)
    elif MODE == 2:
        partial = tl.sum(vals * vals, axis=0)
        tl.atomic_add(result_ptr, partial)
    else:
        partial = tl.sum(tl.exp(power * tl.log(tl.maximum(tl.abs(vals), 1e-30))), axis=0)
        tl.atomic_add(result_ptr, partial)


def _resolve_mode(power, mode):
    if mode is not None:
        m = int(mode)
        if MODE_L0 <= m <= MODE_LP:
            return m
    if power == 0.0:
        return MODE_L0
    if power == 1.0:
        return MODE_L1
    if power == 2.0:
        return MODE_L2
    if math.isinf(power):
        return MODE_LINF
    return MODE_LP


def _as_tensor(x):
    if hasattr(x, "tensor"):
        return x.tensor()
    return x


def frobenius_norm_triton(mat, result=None, BLOCK_COLS: int = 128):
    rows, cols = mat.shape
    if result is None:
        result = mat.new_zeros(1)
    frobenius_norm_kernel_f32[(rows,)](
        result, mat, rows, cols, mat.stride(0), BLOCK_COLS=BLOCK_COLS
    )
    return result


def transform_reduce_mat_cols_triton(mat, power=2.0, mode=2, BLOCK_COLS: int = 128):
    rows, cols = mat.shape
    result = mat.new_zeros(rows)
    mode_v = _resolve_mode(float(power), mode)
    transform_reduce_mat_cols_kernel_f32[(rows,)](
        result, mat, rows, cols, mat.stride(0), float(power), MODE=mode_v, BLOCK_COLS=BLOCK_COLS
    )
    return result


def transform_reduce_mat_rows_triton(mat, power=2.0, mode=2, BLOCK_ROWS: int = 128):
    rows, cols = mat.shape
    result = mat.new_zeros(cols)
    mode_v = _resolve_mode(float(power), mode)
    transform_reduce_mat_rows_kernel_f32[(cols,)](
        result, mat, rows, cols, mat.stride(0), float(power), MODE=mode_v, BLOCK_ROWS=BLOCK_ROWS
    )
    return result


def group_transform_reduce_triton(x, group_size, power=2.0, mode=2,
                                  BLOCK_M: int = 1, BLOCK_GS: int = 32):
    rows, in_cols = x.shape
    y_cols = in_cols // group_size
    y = x.new_zeros(rows, y_cols)
    mode_v = _resolve_mode(float(power), mode)
    grid = ((rows + BLOCK_M - 1) // BLOCK_M, y_cols)
    group_transform_reduce_kernel_f32[grid](
        y, x, rows, y_cols, x.stride(0), y.stride(0), group_size, float(power),
        MODE=mode_v, BLOCK_M=BLOCK_M, BLOCK_GS=BLOCK_GS
    )
    return y


def vec_transform_reduce_triton(vec, power=2.0, mode=2, BLOCK: int = 512):
    dim = vec.shape[0]
    mode_v = _resolve_mode(float(power), mode)
    result = vec.new_zeros(1)
    grid = ((dim + BLOCK - 1) // BLOCK,)
    vec_transform_reduce_kernel_f32[grid](
        result, vec, dim, float(power), MODE=mode_v, BLOCK=BLOCK
    )
    if mode_v == MODE_L2:
        result = result.sqrt()
    elif mode_v == MODE_LP:
        result = result.pow(1.0 / float(power))
    return result


def frobenius_norm_sq_npu(result, mat, rows, cols, mat_stride):
    frobenius_norm_kernel_f32[(rows,)](
        result, mat, rows, cols, mat_stride, BLOCK_COLS=32
    )
    return result


def transform_reduce_mat_cols_npu(result, mat, rows, cols, mat_stride, power, mode):
    mode_v = _resolve_mode(float(power), mode)
    transform_reduce_mat_cols_kernel_f32[(rows,)](
        result, mat, rows, cols, mat_stride, float(power), MODE=mode_v, BLOCK_COLS=32
    )
    return result


def transform_reduce_mat_rows_npu(result, mat, rows, cols, mat_stride, power, mode):
    mode_v = _resolve_mode(float(power), mode)
    transform_reduce_mat_rows_kernel_f32[(cols,)](
        result, mat, rows, cols, mat_stride, float(power), MODE=mode_v, BLOCK_ROWS=32
    )
    return result


def group_transform_reduce_npu(y, x, rows, y_cols, src_stride, y_stride, group_size, power):
    mode_v = _resolve_mode(float(power), None)
    block_m = 1
    grid = ((rows + block_m - 1) // block_m, y_cols)
    group_transform_reduce_kernel_f32[grid](
        y, x, rows, y_cols, src_stride, y_stride, group_size, float(power),
        MODE=mode_v, BLOCK_M=block_m, BLOCK_GS=32
    )
    return y


def vec_transform_reduce_npu(result, vec, dim, power, mode):
    mode_v = _resolve_mode(float(power), mode)
    out_t = _as_tensor(result)
    out_t.zero_()

    block = 32
    grid = ((dim + block - 1) // block,)
    vec_transform_reduce_kernel_f32[grid](
        result, vec, dim, float(power), MODE=mode_v, BLOCK=block
    )

    if mode_v == MODE_L2:
        out_t[0] = torch.sqrt(torch.clamp(out_t[0], min=0.0))
    elif mode_v == MODE_LP:
        out_t[0] = torch.pow(torch.clamp(out_t[0], min=1e-30), 1.0 / float(power))

    return result
