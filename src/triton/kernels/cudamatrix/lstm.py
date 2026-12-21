"""
Shared Triton implementations of LSTM kernels from cu-kernels.cu (A5).

Kernels implemented:
    - lstm_nonlinearity_kernel_f32
    - lstm_nonlinearity_kernel_f64
    - diff_lstm_nonlinearity_kernel_f32
    - diff_lstm_nonlinearity_kernel_f64
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
import triton.language as tl

_COMPAT_PATH = Path(__file__).resolve().parents[1] / "compat.py"
_SPEC = spec_from_file_location("kaldi_shared_compat_" + Path(__file__).stem, _COMPAT_PATH)
_COMPAT = module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_COMPAT)
kaldi_jit = _COMPAT.kaldi_jit


@kaldi_jit(
    do_not_specialize=[
        "num_rows",
        "cell_dim",
        "in_stride",
        "params_stride",
        "out_stride",
        "have_dropout_mask",
    ]
)
def lstm_nonlinearity_kernel_f32(
    in_ptr,
    params_ptr,
    out_ptr,
    num_rows,
    cell_dim,
    in_stride,
    params_stride,
    out_stride,
    have_dropout_mask,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < num_rows) & (offs_n[None, :] < cell_dim)

    row_in = offs_m[:, None] * in_stride
    col = offs_n[None, :]

    i_part = tl.load(in_ptr + row_in + col, mask=mask, other=0.0)
    f_part = tl.load(in_ptr + row_in + cell_dim + col, mask=mask, other=0.0)
    c_part = tl.load(in_ptr + row_in + 2 * cell_dim + col, mask=mask, other=0.0)
    o_part = tl.load(in_ptr + row_in + 3 * cell_dim + col, mask=mask, other=0.0)
    c_prev = tl.load(in_ptr + row_in + 4 * cell_dim + col, mask=mask, other=0.0)

    params_col = offs_n
    params_mask = params_col < cell_dim
    w_ic = tl.load(params_ptr + params_col, mask=params_mask, other=0.0)[None, :]
    w_fc = tl.load(params_ptr + params_stride + params_col, mask=params_mask, other=0.0)[None, :]
    w_oc = tl.load(params_ptr + 2 * params_stride + params_col, mask=params_mask, other=0.0)[None, :]

    # tl.where evaluates both branches, so the dropout-scale loads must be
    # masked off entirely when have_dropout_mask == 0: with dropout_dim == 0
    # the input has exactly 5*cell_dim columns and these loads would read past
    # the end of the tensor (illegal memory access on the last row).
    dropout_row_mask = (offs_m < num_rows) & (have_dropout_mask != 0)
    i_scale = tl.where(
        have_dropout_mask != 0,
        tl.load(in_ptr + offs_m * in_stride + 5 * cell_dim, mask=dropout_row_mask, other=1.0),
        1.0,
    )[:, None]
    f_scale = tl.where(
        have_dropout_mask != 0,
        tl.load(in_ptr + offs_m * in_stride + 5 * cell_dim + 1, mask=dropout_row_mask, other=1.0),
        1.0,
    )[:, None]
    o_scale = tl.where(
        have_dropout_mask != 0,
        tl.load(in_ptr + offs_m * in_stride + 5 * cell_dim + 2, mask=dropout_row_mask, other=1.0),
        1.0,
    )[:, None]

    i_t = 1.0 / (1.0 + tl.exp(-(i_part + w_ic * c_prev)))
    f_t = 1.0 / (1.0 + tl.exp(-(f_part + w_fc * c_prev)))
    tanh_c_part = 2.0 / (1.0 + tl.exp(-2.0 * c_part)) - 1.0
    c_t = f_t * f_scale * c_prev + i_t * i_scale * tanh_c_part
    o_t = 1.0 / (1.0 + tl.exp(-(o_part + w_oc * c_t)))
    m_t = o_t * o_scale * (2.0 / (1.0 + tl.exp(-2.0 * c_t)) - 1.0)

    row_out = offs_m[:, None] * out_stride
    tl.store(out_ptr + row_out + col, c_t, mask=mask)
    tl.store(out_ptr + row_out + cell_dim + col, m_t, mask=mask)


@kaldi_jit(
    do_not_specialize=[
        "cell_dim",
        "have_dropout_mask",
        "num_rows",
        "input_stride",
        "params_stride",
        "output_deriv_stride",
        "deriv_sum_in_stride",
        "input_deriv_stride",
        "params_deriv_stride",
        "value_sum_out_stride",
        "deriv_sum_out_stride",
        "self_repair_sum_out_stride",
        "count",
    ]
)
def diff_lstm_nonlinearity_kernel_f32(
    input_ptr,
    params_ptr,
    output_deriv_ptr,
    deriv_sum_in_ptr,
    self_repair_config_ptr,
    input_deriv_ptr,
    params_deriv_ptr,
    value_sum_out_ptr,
    deriv_sum_out_ptr,
    self_repair_sum_out_ptr,
    cell_dim,
    have_dropout_mask,
    num_rows,
    input_stride,
    params_stride,
    output_deriv_stride,
    deriv_sum_in_stride,
    input_deriv_stride,
    params_deriv_stride,
    value_sum_out_stride,
    deriv_sum_out_stride,
    self_repair_sum_out_stride,
    count,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = offs_n < cell_dim
    mask = (offs_m[:, None] < num_rows) & col_mask[None, :]

    w_ic = tl.load(params_ptr + offs_n, mask=col_mask, other=0.0)
    w_fc = tl.load(params_ptr + params_stride + offs_n, mask=col_mask, other=0.0)
    w_oc = tl.load(params_ptr + 2 * params_stride + offs_n, mask=col_mask, other=0.0)

    sr0 = tl.load(self_repair_config_ptr + 0)
    sr1 = tl.load(self_repair_config_ptr + 1)
    sr2 = tl.load(self_repair_config_ptr + 2)
    sr3 = tl.load(self_repair_config_ptr + 3)
    sr4 = tl.load(self_repair_config_ptr + 4)
    sr5 = tl.load(self_repair_config_ptr + 5)
    sr6 = tl.load(self_repair_config_ptr + 6)
    sr7 = tl.load(self_repair_config_ptr + 7)
    sr8 = tl.load(self_repair_config_ptr + 8)
    sr9 = tl.load(self_repair_config_ptr + 9)

    ds0 = tl.load(deriv_sum_in_ptr + offs_n, mask=col_mask, other=0.0)
    ds1 = tl.load(deriv_sum_in_ptr + deriv_sum_in_stride + offs_n, mask=col_mask, other=0.0)
    ds2 = tl.load(deriv_sum_in_ptr + 2 * deriv_sum_in_stride + offs_n, mask=col_mask, other=0.0)
    ds3 = tl.load(deriv_sum_in_ptr + 3 * deriv_sum_in_stride + offs_n, mask=col_mask, other=0.0)
    ds4 = tl.load(deriv_sum_in_ptr + 4 * deriv_sum_in_stride + offs_n, mask=col_mask, other=0.0)

    i_t_active = ds0 < sr0 * count
    f_t_active = ds1 < sr1 * count
    c_part_active = ds2 < sr2 * count
    o_t_active = ds3 < sr3 * count
    c_t_active = ds4 < sr4 * count

    i_t_self_repair = tl.where(i_t_active, sr5, 0.0)
    f_t_self_repair = tl.where(f_t_active, sr6, 0.0)
    c_part_self_repair = tl.where(c_part_active, sr7, 0.0)
    o_t_self_repair = tl.where(o_t_active, sr8, 0.0)
    c_t_self_repair = tl.where(c_t_active, sr9, 0.0)

    w_ic_deriv_sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    w_fc_deriv_sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    w_oc_deriv_sum = tl.zeros([BLOCK_N], dtype=tl.float32)

    i_t_value_sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    f_t_value_sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    c_part_value_sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    o_t_value_sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    c_t_value_sum = tl.zeros([BLOCK_N], dtype=tl.float32)

    i_t_deriv_sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    f_t_deriv_sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    c_part_deriv_sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    o_t_deriv_sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    c_t_deriv_sum = tl.zeros([BLOCK_N], dtype=tl.float32)

    row_in = offs_m[:, None] * input_stride
    col = offs_n[None, :]

    i_part = tl.load(input_ptr + row_in + col, mask=mask, other=0.0)
    f_part = tl.load(input_ptr + row_in + cell_dim + col, mask=mask, other=0.0)
    c_part = tl.load(input_ptr + row_in + 2 * cell_dim + col, mask=mask, other=0.0)
    o_part = tl.load(input_ptr + row_in + 3 * cell_dim + col, mask=mask, other=0.0)
    c_prev = tl.load(input_ptr + row_in + 4 * cell_dim + col, mask=mask, other=0.0)

    # See lstm_nonlinearity_kernel_f32: mask the dropout-scale loads off
    # entirely when have_dropout_mask == 0 (tl.where evaluates both branches,
    # and the dropout columns are out of bounds when dropout_dim == 0).
    dropout_row_mask = (offs_m < num_rows) & (have_dropout_mask != 0)
    i_scale = tl.where(
        have_dropout_mask != 0,
        tl.load(input_ptr + offs_m * input_stride + 5 * cell_dim, mask=dropout_row_mask, other=1.0),
        1.0,
    )[:, None]
    f_scale = tl.where(
        have_dropout_mask != 0,
        tl.load(input_ptr + offs_m * input_stride + 5 * cell_dim + 1, mask=dropout_row_mask, other=1.0),
        1.0,
    )[:, None]
    o_scale = tl.where(
        have_dropout_mask != 0,
        tl.load(input_ptr + offs_m * input_stride + 5 * cell_dim + 2, mask=dropout_row_mask, other=1.0),
        1.0,
    )[:, None]

    i_t = 1.0 / (1.0 + tl.exp(-(i_part + w_ic[None, :] * c_prev)))
    f_t = 1.0 / (1.0 + tl.exp(-(f_part + w_fc[None, :] * c_prev)))
    tanh_c_part = 2.0 / (1.0 + tl.exp(-2.0 * c_part)) - 1.0
    c_t = f_t * f_scale * c_prev + i_t * i_scale * tanh_c_part
    o_t = 1.0 / (1.0 + tl.exp(-(o_part + w_oc[None, :] * c_t)))
    tanh_c_t = 2.0 / (1.0 + tl.exp(-2.0 * c_t)) - 1.0

    i_t_deriv = i_t * (1.0 - i_t)
    f_t_deriv = f_t * (1.0 - f_t)
    c_part_deriv = 1.0 - tanh_c_part * tanh_c_part
    o_t_deriv = o_t * (1.0 - o_t)
    c_t_deriv = 1.0 - tanh_c_t * tanh_c_t

    i_t_value_sum += tl.sum(tl.where(mask, i_t, 0.0), axis=0)
    f_t_value_sum += tl.sum(tl.where(mask, f_t, 0.0), axis=0)
    c_part_value_sum += tl.sum(tl.where(mask, tanh_c_part, 0.0), axis=0)
    o_t_value_sum += tl.sum(tl.where(mask, o_t, 0.0), axis=0)
    c_t_value_sum += tl.sum(tl.where(mask, tanh_c_t, 0.0), axis=0)

    i_t_deriv_sum += tl.sum(tl.where(mask, i_t_deriv, 0.0), axis=0)
    f_t_deriv_sum += tl.sum(tl.where(mask, f_t_deriv, 0.0), axis=0)
    c_part_deriv_sum += tl.sum(tl.where(mask, c_part_deriv, 0.0), axis=0)
    o_t_deriv_sum += tl.sum(tl.where(mask, o_t_deriv, 0.0), axis=0)
    c_t_deriv_sum += tl.sum(tl.where(mask, c_t_deriv, 0.0), axis=0)

    row_od = offs_m[:, None] * output_deriv_stride
    dc_t_out = tl.load(output_deriv_ptr + row_od + col, mask=mask, other=0.0)
    dm_t = tl.load(output_deriv_ptr + row_od + cell_dim + col, mask=mask, other=0.0)

    dtanh_c_t = o_t * o_scale * dm_t
    do_t = o_scale * tanh_c_t * dm_t
    do_t_input = o_t_deriv * do_t - (2.0 * o_t - 1.0) * o_t_self_repair[None, :]
    dc_t = c_t_deriv * dtanh_c_t + dc_t_out + do_t_input * w_oc[None, :] - tanh_c_t * c_t_self_repair[None, :]
    dtanh_c_part = i_t * i_scale * dc_t
    df_t = dc_t * f_scale * c_prev
    df_t_input = df_t * f_t_deriv - (2.0 * f_t - 1.0) * f_t_self_repair[None, :]
    di_t = dc_t * i_scale * tanh_c_part
    di_t_input = di_t * i_t_deriv - (2.0 * i_t - 1.0) * i_t_self_repair[None, :]

    w_ic_deriv_sum += tl.sum(tl.where(mask, c_prev * di_t_input, 0.0), axis=0)
    w_fc_deriv_sum += tl.sum(tl.where(mask, c_prev * df_t_input, 0.0), axis=0)
    w_oc_deriv_sum += tl.sum(tl.where(mask, c_t * do_t_input, 0.0), axis=0)

    dc_prev = w_ic[None, :] * di_t_input + w_fc[None, :] * df_t_input + f_t * f_scale * dc_t
    do_part = do_t_input
    dc_part = c_part_deriv * dtanh_c_part - tanh_c_part * c_part_self_repair[None, :]
    df_part = df_t_input
    di_part = di_t_input

    row_id = offs_m[:, None] * input_deriv_stride
    tl.store(input_deriv_ptr + row_id + col, di_part, mask=mask)
    tl.store(input_deriv_ptr + row_id + cell_dim + col, df_part, mask=mask)
    tl.store(input_deriv_ptr + row_id + 2 * cell_dim + col, dc_part, mask=mask)
    tl.store(input_deriv_ptr + row_id + 3 * cell_dim + col, do_part, mask=mask)
    tl.store(input_deriv_ptr + row_id + 4 * cell_dim + col, dc_prev, mask=mask)

    # With one row tile there is one producer for each column.  Use ordinary
    # stores (and load/add/store for diagnostic accumulators) rather than
    # global atomics.  Larger inputs retain the same atomic reduction path.
    # This is public Triton control flow based on logical shape only.
    if num_rows <= BLOCK_M:
        tl.store(params_deriv_ptr + offs_n, w_ic_deriv_sum, mask=col_mask)
        tl.store(params_deriv_ptr + params_deriv_stride + offs_n, w_fc_deriv_sum, mask=col_mask)
        tl.store(params_deriv_ptr + 2 * params_deriv_stride + offs_n, w_oc_deriv_sum, mask=col_mask)

        old_value = tl.load(value_sum_out_ptr + offs_n, mask=col_mask, other=0.0)
        tl.store(value_sum_out_ptr + offs_n, old_value + i_t_value_sum.to(tl.float64), mask=col_mask)
        old_value = tl.load(value_sum_out_ptr + value_sum_out_stride + offs_n, mask=col_mask, other=0.0)
        tl.store(value_sum_out_ptr + value_sum_out_stride + offs_n, old_value + f_t_value_sum.to(tl.float64), mask=col_mask)
        old_value = tl.load(value_sum_out_ptr + 2 * value_sum_out_stride + offs_n, mask=col_mask, other=0.0)
        tl.store(value_sum_out_ptr + 2 * value_sum_out_stride + offs_n, old_value + c_part_value_sum.to(tl.float64), mask=col_mask)
        old_value = tl.load(value_sum_out_ptr + 3 * value_sum_out_stride + offs_n, mask=col_mask, other=0.0)
        tl.store(value_sum_out_ptr + 3 * value_sum_out_stride + offs_n, old_value + o_t_value_sum.to(tl.float64), mask=col_mask)
        old_value = tl.load(value_sum_out_ptr + 4 * value_sum_out_stride + offs_n, mask=col_mask, other=0.0)
        tl.store(value_sum_out_ptr + 4 * value_sum_out_stride + offs_n, old_value + c_t_value_sum.to(tl.float64), mask=col_mask)

        old_deriv = tl.load(deriv_sum_out_ptr + offs_n, mask=col_mask, other=0.0)
        tl.store(deriv_sum_out_ptr + offs_n, old_deriv + i_t_deriv_sum.to(tl.float64), mask=col_mask)
        old_deriv = tl.load(deriv_sum_out_ptr + deriv_sum_out_stride + offs_n, mask=col_mask, other=0.0)
        tl.store(deriv_sum_out_ptr + deriv_sum_out_stride + offs_n, old_deriv + f_t_deriv_sum.to(tl.float64), mask=col_mask)
        old_deriv = tl.load(deriv_sum_out_ptr + 2 * deriv_sum_out_stride + offs_n, mask=col_mask, other=0.0)
        tl.store(deriv_sum_out_ptr + 2 * deriv_sum_out_stride + offs_n, old_deriv + c_part_deriv_sum.to(tl.float64), mask=col_mask)
        old_deriv = tl.load(deriv_sum_out_ptr + 3 * deriv_sum_out_stride + offs_n, mask=col_mask, other=0.0)
        tl.store(deriv_sum_out_ptr + 3 * deriv_sum_out_stride + offs_n, old_deriv + o_t_deriv_sum.to(tl.float64), mask=col_mask)
        old_deriv = tl.load(deriv_sum_out_ptr + 4 * deriv_sum_out_stride + offs_n, mask=col_mask, other=0.0)
        tl.store(deriv_sum_out_ptr + 4 * deriv_sum_out_stride + offs_n, old_deriv + c_t_deriv_sum.to(tl.float64), mask=col_mask)
    else:
        tl.atomic_add(params_deriv_ptr + offs_n, w_ic_deriv_sum, mask=col_mask)
        tl.atomic_add(params_deriv_ptr + params_deriv_stride + offs_n, w_fc_deriv_sum, mask=col_mask)
        tl.atomic_add(params_deriv_ptr + 2 * params_deriv_stride + offs_n, w_oc_deriv_sum, mask=col_mask)

        tl.atomic_add(value_sum_out_ptr + offs_n, i_t_value_sum.to(tl.float64), mask=col_mask)
        tl.atomic_add(value_sum_out_ptr + value_sum_out_stride + offs_n, f_t_value_sum.to(tl.float64), mask=col_mask)
        tl.atomic_add(value_sum_out_ptr + 2 * value_sum_out_stride + offs_n, c_part_value_sum.to(tl.float64), mask=col_mask)
        tl.atomic_add(value_sum_out_ptr + 3 * value_sum_out_stride + offs_n, o_t_value_sum.to(tl.float64), mask=col_mask)
        tl.atomic_add(value_sum_out_ptr + 4 * value_sum_out_stride + offs_n, c_t_value_sum.to(tl.float64), mask=col_mask)

        tl.atomic_add(deriv_sum_out_ptr + offs_n, i_t_deriv_sum.to(tl.float64), mask=col_mask)
        tl.atomic_add(deriv_sum_out_ptr + deriv_sum_out_stride + offs_n, f_t_deriv_sum.to(tl.float64), mask=col_mask)
        tl.atomic_add(deriv_sum_out_ptr + 2 * deriv_sum_out_stride + offs_n, c_part_deriv_sum.to(tl.float64), mask=col_mask)
        tl.atomic_add(deriv_sum_out_ptr + 3 * deriv_sum_out_stride + offs_n, o_t_deriv_sum.to(tl.float64), mask=col_mask)
        tl.atomic_add(deriv_sum_out_ptr + 4 * deriv_sum_out_stride + offs_n, c_t_deriv_sum.to(tl.float64), mask=col_mask)

    if pid_m == 0:
        sr_count = tl.full([BLOCK_N], num_rows, dtype=tl.float32)
        tl.store(self_repair_sum_out_ptr + offs_n, tl.where(i_t_active, sr_count, 0.0), mask=col_mask)
        tl.store(self_repair_sum_out_ptr + self_repair_sum_out_stride + offs_n,
                 tl.where(f_t_active, sr_count, 0.0), mask=col_mask)
        tl.store(self_repair_sum_out_ptr + 2 * self_repair_sum_out_stride + offs_n,
                 tl.where(c_part_active, sr_count, 0.0), mask=col_mask)
        tl.store(self_repair_sum_out_ptr + 3 * self_repair_sum_out_stride + offs_n,
                 tl.where(o_t_active, sr_count, 0.0), mask=col_mask)
        tl.store(self_repair_sum_out_ptr + 4 * self_repair_sum_out_stride + offs_n,
                 tl.where(c_t_active, sr_count, 0.0), mask=col_mask)


@kaldi_jit(
    do_not_specialize=[
        "num_rows",
        "cell_dim",
        "in_stride",
        "params_stride",
        "out_stride",
        "have_dropout_mask",
    ]
)
def lstm_nonlinearity_kernel_f64(
    in_ptr,
    params_ptr,
    out_ptr,
    num_rows,
    cell_dim,
    in_stride,
    params_stride,
    out_stride,
    have_dropout_mask,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < num_rows) & (offs_n[None, :] < cell_dim)

    row_in = offs_m[:, None] * in_stride
    col = offs_n[None, :]

    i_part = tl.load(in_ptr + row_in + col, mask=mask, other=0.0)
    f_part = tl.load(in_ptr + row_in + cell_dim + col, mask=mask, other=0.0)
    c_part = tl.load(in_ptr + row_in + 2 * cell_dim + col, mask=mask, other=0.0)
    o_part = tl.load(in_ptr + row_in + 3 * cell_dim + col, mask=mask, other=0.0)
    c_prev = tl.load(in_ptr + row_in + 4 * cell_dim + col, mask=mask, other=0.0)

    params_col = offs_n
    params_mask = params_col < cell_dim
    w_ic = tl.load(params_ptr + params_col, mask=params_mask, other=0.0)[None, :]
    w_fc = tl.load(params_ptr + params_stride + params_col, mask=params_mask, other=0.0)[None, :]
    w_oc = tl.load(params_ptr + 2 * params_stride + params_col, mask=params_mask, other=0.0)[None, :]

    # tl.where evaluates both branches, so the dropout-scale loads must be
    # masked off entirely when have_dropout_mask == 0: with dropout_dim == 0
    # the input has exactly 5*cell_dim columns and these loads would read past
    # the end of the tensor (illegal memory access on the last row).
    dropout_row_mask = (offs_m < num_rows) & (have_dropout_mask != 0)
    i_scale = tl.where(
        have_dropout_mask != 0,
        tl.load(in_ptr + offs_m * in_stride + 5 * cell_dim, mask=dropout_row_mask, other=1.0),
        1.0,
    )[:, None]
    f_scale = tl.where(
        have_dropout_mask != 0,
        tl.load(in_ptr + offs_m * in_stride + 5 * cell_dim + 1, mask=dropout_row_mask, other=1.0),
        1.0,
    )[:, None]
    o_scale = tl.where(
        have_dropout_mask != 0,
        tl.load(in_ptr + offs_m * in_stride + 5 * cell_dim + 2, mask=dropout_row_mask, other=1.0),
        1.0,
    )[:, None]

    i_t = 1.0 / (1.0 + tl.exp(-(i_part + w_ic * c_prev)))
    f_t = 1.0 / (1.0 + tl.exp(-(f_part + w_fc * c_prev)))
    tanh_c_part = 2.0 / (1.0 + tl.exp(-2.0 * c_part)) - 1.0
    c_t = f_t * f_scale * c_prev + i_t * i_scale * tanh_c_part
    o_t = 1.0 / (1.0 + tl.exp(-(o_part + w_oc * c_t)))
    m_t = o_t * o_scale * (2.0 / (1.0 + tl.exp(-2.0 * c_t)) - 1.0)

    row_out = offs_m[:, None] * out_stride
    tl.store(out_ptr + row_out + col, c_t, mask=mask)
    tl.store(out_ptr + row_out + cell_dim + col, m_t, mask=mask)


@kaldi_jit(
    do_not_specialize=[
        "cell_dim",
        "have_dropout_mask",
        "num_rows",
        "input_stride",
        "params_stride",
        "output_deriv_stride",
        "deriv_sum_in_stride",
        "input_deriv_stride",
        "params_deriv_stride",
        "value_sum_out_stride",
        "deriv_sum_out_stride",
        "self_repair_sum_out_stride",
        "count",
    ]
)
def diff_lstm_nonlinearity_kernel_f64(
    input_ptr,
    params_ptr,
    output_deriv_ptr,
    deriv_sum_in_ptr,
    self_repair_config_ptr,
    input_deriv_ptr,
    params_deriv_ptr,
    value_sum_out_ptr,
    deriv_sum_out_ptr,
    self_repair_sum_out_ptr,
    cell_dim,
    have_dropout_mask,
    num_rows,
    input_stride,
    params_stride,
    output_deriv_stride,
    deriv_sum_in_stride,
    input_deriv_stride,
    params_deriv_stride,
    value_sum_out_stride,
    deriv_sum_out_stride,
    self_repair_sum_out_stride,
    count,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = offs_n < cell_dim
    mask = (offs_m[:, None] < num_rows) & col_mask[None, :]

    w_ic = tl.load(params_ptr + offs_n, mask=col_mask, other=0.0)
    w_fc = tl.load(params_ptr + params_stride + offs_n, mask=col_mask, other=0.0)
    w_oc = tl.load(params_ptr + 2 * params_stride + offs_n, mask=col_mask, other=0.0)

    sr0 = tl.load(self_repair_config_ptr + 0)
    sr1 = tl.load(self_repair_config_ptr + 1)
    sr2 = tl.load(self_repair_config_ptr + 2)
    sr3 = tl.load(self_repair_config_ptr + 3)
    sr4 = tl.load(self_repair_config_ptr + 4)
    sr5 = tl.load(self_repair_config_ptr + 5)
    sr6 = tl.load(self_repair_config_ptr + 6)
    sr7 = tl.load(self_repair_config_ptr + 7)
    sr8 = tl.load(self_repair_config_ptr + 8)
    sr9 = tl.load(self_repair_config_ptr + 9)

    ds0 = tl.load(deriv_sum_in_ptr + offs_n, mask=col_mask, other=0.0)
    ds1 = tl.load(deriv_sum_in_ptr + deriv_sum_in_stride + offs_n, mask=col_mask, other=0.0)
    ds2 = tl.load(deriv_sum_in_ptr + 2 * deriv_sum_in_stride + offs_n, mask=col_mask, other=0.0)
    ds3 = tl.load(deriv_sum_in_ptr + 3 * deriv_sum_in_stride + offs_n, mask=col_mask, other=0.0)
    ds4 = tl.load(deriv_sum_in_ptr + 4 * deriv_sum_in_stride + offs_n, mask=col_mask, other=0.0)

    i_t_active = ds0 < sr0 * count
    f_t_active = ds1 < sr1 * count
    c_part_active = ds2 < sr2 * count
    o_t_active = ds3 < sr3 * count
    c_t_active = ds4 < sr4 * count

    i_t_self_repair = tl.where(i_t_active, sr5, 0.0)
    f_t_self_repair = tl.where(f_t_active, sr6, 0.0)
    c_part_self_repair = tl.where(c_part_active, sr7, 0.0)
    o_t_self_repair = tl.where(o_t_active, sr8, 0.0)
    c_t_self_repair = tl.where(c_t_active, sr9, 0.0)

    w_ic_deriv_sum = tl.zeros([BLOCK_N], dtype=tl.float64)
    w_fc_deriv_sum = tl.zeros([BLOCK_N], dtype=tl.float64)
    w_oc_deriv_sum = tl.zeros([BLOCK_N], dtype=tl.float64)

    i_t_value_sum = tl.zeros([BLOCK_N], dtype=tl.float64)
    f_t_value_sum = tl.zeros([BLOCK_N], dtype=tl.float64)
    c_part_value_sum = tl.zeros([BLOCK_N], dtype=tl.float64)
    o_t_value_sum = tl.zeros([BLOCK_N], dtype=tl.float64)
    c_t_value_sum = tl.zeros([BLOCK_N], dtype=tl.float64)

    i_t_deriv_sum = tl.zeros([BLOCK_N], dtype=tl.float64)
    f_t_deriv_sum = tl.zeros([BLOCK_N], dtype=tl.float64)
    c_part_deriv_sum = tl.zeros([BLOCK_N], dtype=tl.float64)
    o_t_deriv_sum = tl.zeros([BLOCK_N], dtype=tl.float64)
    c_t_deriv_sum = tl.zeros([BLOCK_N], dtype=tl.float64)

    row_in = offs_m[:, None] * input_stride
    col = offs_n[None, :]

    i_part = tl.load(input_ptr + row_in + col, mask=mask, other=0.0)
    f_part = tl.load(input_ptr + row_in + cell_dim + col, mask=mask, other=0.0)
    c_part = tl.load(input_ptr + row_in + 2 * cell_dim + col, mask=mask, other=0.0)
    o_part = tl.load(input_ptr + row_in + 3 * cell_dim + col, mask=mask, other=0.0)
    c_prev = tl.load(input_ptr + row_in + 4 * cell_dim + col, mask=mask, other=0.0)

    # See lstm_nonlinearity_kernel_f32: mask the dropout-scale loads off
    # entirely when have_dropout_mask == 0 (tl.where evaluates both branches,
    # and the dropout columns are out of bounds when dropout_dim == 0).
    dropout_row_mask = (offs_m < num_rows) & (have_dropout_mask != 0)
    i_scale = tl.where(
        have_dropout_mask != 0,
        tl.load(input_ptr + offs_m * input_stride + 5 * cell_dim, mask=dropout_row_mask, other=1.0),
        1.0,
    )[:, None]
    f_scale = tl.where(
        have_dropout_mask != 0,
        tl.load(input_ptr + offs_m * input_stride + 5 * cell_dim + 1, mask=dropout_row_mask, other=1.0),
        1.0,
    )[:, None]
    o_scale = tl.where(
        have_dropout_mask != 0,
        tl.load(input_ptr + offs_m * input_stride + 5 * cell_dim + 2, mask=dropout_row_mask, other=1.0),
        1.0,
    )[:, None]

    i_t = 1.0 / (1.0 + tl.exp(-(i_part + w_ic[None, :] * c_prev)))
    f_t = 1.0 / (1.0 + tl.exp(-(f_part + w_fc[None, :] * c_prev)))
    tanh_c_part = 2.0 / (1.0 + tl.exp(-2.0 * c_part)) - 1.0
    c_t = f_t * f_scale * c_prev + i_t * i_scale * tanh_c_part
    o_t = 1.0 / (1.0 + tl.exp(-(o_part + w_oc[None, :] * c_t)))
    tanh_c_t = 2.0 / (1.0 + tl.exp(-2.0 * c_t)) - 1.0

    i_t_deriv = i_t * (1.0 - i_t)
    f_t_deriv = f_t * (1.0 - f_t)
    c_part_deriv = 1.0 - tanh_c_part * tanh_c_part
    o_t_deriv = o_t * (1.0 - o_t)
    c_t_deriv = 1.0 - tanh_c_t * tanh_c_t

    i_t_value_sum += tl.sum(tl.where(mask, i_t, 0.0), axis=0)
    f_t_value_sum += tl.sum(tl.where(mask, f_t, 0.0), axis=0)
    c_part_value_sum += tl.sum(tl.where(mask, tanh_c_part, 0.0), axis=0)
    o_t_value_sum += tl.sum(tl.where(mask, o_t, 0.0), axis=0)
    c_t_value_sum += tl.sum(tl.where(mask, tanh_c_t, 0.0), axis=0)

    i_t_deriv_sum += tl.sum(tl.where(mask, i_t_deriv, 0.0), axis=0)
    f_t_deriv_sum += tl.sum(tl.where(mask, f_t_deriv, 0.0), axis=0)
    c_part_deriv_sum += tl.sum(tl.where(mask, c_part_deriv, 0.0), axis=0)
    o_t_deriv_sum += tl.sum(tl.where(mask, o_t_deriv, 0.0), axis=0)
    c_t_deriv_sum += tl.sum(tl.where(mask, c_t_deriv, 0.0), axis=0)

    row_od = offs_m[:, None] * output_deriv_stride
    dc_t_out = tl.load(output_deriv_ptr + row_od + col, mask=mask, other=0.0)
    dm_t = tl.load(output_deriv_ptr + row_od + cell_dim + col, mask=mask, other=0.0)

    dtanh_c_t = o_t * o_scale * dm_t
    do_t = o_scale * tanh_c_t * dm_t
    do_t_input = o_t_deriv * do_t - (2.0 * o_t - 1.0) * o_t_self_repair[None, :]
    dc_t = c_t_deriv * dtanh_c_t + dc_t_out + do_t_input * w_oc[None, :] - tanh_c_t * c_t_self_repair[None, :]
    dtanh_c_part = i_t * i_scale * dc_t
    df_t = dc_t * f_scale * c_prev
    df_t_input = df_t * f_t_deriv - (2.0 * f_t - 1.0) * f_t_self_repair[None, :]
    di_t = dc_t * i_scale * tanh_c_part
    di_t_input = di_t * i_t_deriv - (2.0 * i_t - 1.0) * i_t_self_repair[None, :]

    w_ic_deriv_sum += tl.sum(tl.where(mask, c_prev * di_t_input, 0.0), axis=0)
    w_fc_deriv_sum += tl.sum(tl.where(mask, c_prev * df_t_input, 0.0), axis=0)
    w_oc_deriv_sum += tl.sum(tl.where(mask, c_t * do_t_input, 0.0), axis=0)

    dc_prev = w_ic[None, :] * di_t_input + w_fc[None, :] * df_t_input + f_t * f_scale * dc_t
    do_part = do_t_input
    dc_part = c_part_deriv * dtanh_c_part - tanh_c_part * c_part_self_repair[None, :]
    df_part = df_t_input
    di_part = di_t_input

    row_id = offs_m[:, None] * input_deriv_stride
    tl.store(input_deriv_ptr + row_id + col, di_part, mask=mask)
    tl.store(input_deriv_ptr + row_id + cell_dim + col, df_part, mask=mask)
    tl.store(input_deriv_ptr + row_id + 2 * cell_dim + col, dc_part, mask=mask)
    tl.store(input_deriv_ptr + row_id + 3 * cell_dim + col, do_part, mask=mask)
    tl.store(input_deriv_ptr + row_id + 4 * cell_dim + col, dc_prev, mask=mask)

    tl.atomic_add(params_deriv_ptr + offs_n, w_ic_deriv_sum, mask=col_mask)
    tl.atomic_add(params_deriv_ptr + params_deriv_stride + offs_n, w_fc_deriv_sum, mask=col_mask)
    tl.atomic_add(params_deriv_ptr + 2 * params_deriv_stride + offs_n, w_oc_deriv_sum, mask=col_mask)

    tl.atomic_add(value_sum_out_ptr + offs_n, i_t_value_sum, mask=col_mask)
    tl.atomic_add(value_sum_out_ptr + value_sum_out_stride + offs_n, f_t_value_sum, mask=col_mask)
    tl.atomic_add(value_sum_out_ptr + 2 * value_sum_out_stride + offs_n, c_part_value_sum, mask=col_mask)
    tl.atomic_add(value_sum_out_ptr + 3 * value_sum_out_stride + offs_n, o_t_value_sum, mask=col_mask)
    tl.atomic_add(value_sum_out_ptr + 4 * value_sum_out_stride + offs_n, c_t_value_sum, mask=col_mask)

    tl.atomic_add(deriv_sum_out_ptr + offs_n, i_t_deriv_sum, mask=col_mask)
    tl.atomic_add(deriv_sum_out_ptr + deriv_sum_out_stride + offs_n, f_t_deriv_sum, mask=col_mask)
    tl.atomic_add(deriv_sum_out_ptr + 2 * deriv_sum_out_stride + offs_n, c_part_deriv_sum, mask=col_mask)
    tl.atomic_add(deriv_sum_out_ptr + 3 * deriv_sum_out_stride + offs_n, o_t_deriv_sum, mask=col_mask)
    tl.atomic_add(deriv_sum_out_ptr + 4 * deriv_sum_out_stride + offs_n, c_t_deriv_sum, mask=col_mask)

    if pid_m == 0:
        sr_count = tl.full([BLOCK_N], num_rows, dtype=tl.float64)
        tl.store(self_repair_sum_out_ptr + offs_n, tl.where(i_t_active, sr_count, 0.0), mask=col_mask)
        tl.store(self_repair_sum_out_ptr + self_repair_sum_out_stride + offs_n,
                 tl.where(f_t_active, sr_count, 0.0), mask=col_mask)
        tl.store(self_repair_sum_out_ptr + 2 * self_repair_sum_out_stride + offs_n,
                 tl.where(c_part_active, sr_count, 0.0), mask=col_mask)
        tl.store(self_repair_sum_out_ptr + 3 * self_repair_sum_out_stride + offs_n,
                 tl.where(o_t_active, sr_count, 0.0), mask=col_mask)
        tl.store(self_repair_sum_out_ptr + 4 * self_repair_sum_out_stride + offs_n,
                 tl.where(c_t_active, sr_count, 0.0), mask=col_mask)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _as_tensor(x):
    if hasattr(x, "tensor") and callable(getattr(x, "tensor")):
        return x.tensor()
    return x


def _should_use_host_fallback(tensor: torch.Tensor) -> bool:
    # Keep platform specifics inside the execution policy, not the public API.
    return tensor.device.type == "npu" and tensor.dtype == torch.float64


def _run_forward_fallback(
    input_tensor: torch.Tensor,
    params_tensor: torch.Tensor,
    *,
    have_dropout_mask: bool,
) -> torch.Tensor:
    if _should_use_host_fallback(input_tensor):
        return _lstm_forward_eager(
            input_tensor.cpu(),
            params_tensor.cpu(),
            have_dropout_mask=have_dropout_mask,
        ).to(input_tensor.device)
    return _lstm_forward_eager(
        input_tensor,
        params_tensor,
        have_dropout_mask=have_dropout_mask,
    )


def _run_backward_fallback(
    input_tensor: torch.Tensor,
    params_tensor: torch.Tensor,
    output_deriv_tensor: torch.Tensor,
    deriv_sum_in_tensor: torch.Tensor,
    self_repair_config_tensor: torch.Tensor,
    *,
    have_dropout_mask: bool,
    count: float,
):
    if _should_use_host_fallback(input_tensor):
        result = _lstm_backward_eager(
            input_tensor.cpu(),
            params_tensor.cpu(),
            output_deriv_tensor.cpu(),
            deriv_sum_in_tensor.cpu(),
            self_repair_config_tensor.cpu(),
            have_dropout_mask=have_dropout_mask,
            count=count,
        )
        return tuple(item.to(input_tensor.device) for item in result)
    return _lstm_backward_eager(
        input_tensor,
        params_tensor,
        output_deriv_tensor,
        deriv_sum_in_tensor,
        self_repair_config_tensor,
        have_dropout_mask=have_dropout_mask,
        count=count,
    )


def _write_backward_outputs(
    result,
    input_deriv,
    params_deriv,
    value_sum_out,
    deriv_sum_out,
    self_repair_sum_out,
    *,
    cell_dim: int,
):
    input_deriv_t = _as_tensor(input_deriv)
    params_deriv_t = _as_tensor(params_deriv)
    value_sum_out_t = _as_tensor(value_sum_out)
    deriv_sum_out_t = _as_tensor(deriv_sum_out)
    self_repair_sum_out_t = _as_tensor(self_repair_sum_out)

    written_cols = 5 * cell_dim
    input_deriv_t[:, :written_cols].copy_(result[0][:, :written_cols])
    params_deriv_t.copy_(result[1])
    value_sum_out_t.add_(result[2].to(value_sum_out_t.dtype))
    deriv_sum_out_t.add_(result[3].to(deriv_sum_out_t.dtype))
    self_repair_sum_out_t.copy_(result[4].to(self_repair_sum_out_t.dtype))
    return (
        input_deriv,
        params_deriv,
        value_sum_out,
        deriv_sum_out,
        self_repair_sum_out,
    )


def lstm_nonlinearity_triton(
    input_tensor: torch.Tensor,
    params_tensor: torch.Tensor,
    have_dropout_mask: bool = False,
    BLOCK_M: int = 4,
    BLOCK_N: int = 128,
) -> torch.Tensor:
    num_rows = input_tensor.shape[0]
    cell_dim = params_tensor.shape[1]
    output = torch.empty((num_rows, 2 * cell_dim), device=input_tensor.device, dtype=input_tensor.dtype)
    grid = (
        (num_rows + BLOCK_M - 1) // BLOCK_M,
        (cell_dim + BLOCK_N - 1) // BLOCK_N,
    )
    lstm_nonlinearity_kernel_f32[grid](
        input_tensor,
        params_tensor,
        output,
        num_rows,
        cell_dim,
        input_tensor.stride(0),
        params_tensor.stride(0),
        output.stride(0),
        int(have_dropout_mask),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
    )
    return output


def diff_lstm_nonlinearity_triton(
    input_tensor: torch.Tensor,
    params_tensor: torch.Tensor,
    output_deriv_tensor: torch.Tensor,
    deriv_sum_in_tensor: torch.Tensor,
    self_repair_config_tensor: torch.Tensor,
    have_dropout_mask: bool = False,
    BLOCK_M: int = 8,
    BLOCK_N: int = 64,
):
    num_rows = input_tensor.shape[0]
    cell_dim = params_tensor.shape[1]
    input_deriv = torch.empty_like(input_tensor)
    params_deriv = torch.zeros_like(params_tensor)
    value_sum_out = torch.zeros((5, cell_dim), device=input_tensor.device, dtype=torch.float64)
    deriv_sum_out = torch.zeros((5, cell_dim), device=input_tensor.device, dtype=torch.float64)
    self_repair_sum_out = torch.empty((5, cell_dim), device=input_tensor.device, dtype=input_tensor.dtype)

    grid = (
        (cell_dim + BLOCK_N - 1) // BLOCK_N,
        (num_rows + BLOCK_M - 1) // BLOCK_M,
    )
    diff_lstm_nonlinearity_kernel_f32[grid](
        input_tensor,
        params_tensor,
        output_deriv_tensor,
        deriv_sum_in_tensor,
        self_repair_config_tensor,
        input_deriv,
        params_deriv,
        value_sum_out,
        deriv_sum_out,
        self_repair_sum_out,
        cell_dim,
        int(have_dropout_mask),
        num_rows,
        input_tensor.stride(0),
        params_tensor.stride(0),
        output_deriv_tensor.stride(0),
        deriv_sum_in_tensor.stride(0),
        input_deriv.stride(0),
        params_deriv.stride(0),
        value_sum_out.stride(0),
        deriv_sum_out.stride(0),
        self_repair_sum_out.stride(0),
        1.0,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
    )
    return input_deriv, params_deriv, value_sum_out, deriv_sum_out, self_repair_sum_out


def _lstm_forward_eager(
    input_tensor: torch.Tensor,
    params_tensor: torch.Tensor,
    *,
    have_dropout_mask: bool,
) -> torch.Tensor:
    cell_dim = params_tensor.shape[1]
    i_part = input_tensor[:, 0:cell_dim]
    f_part = input_tensor[:, cell_dim:2 * cell_dim]
    c_part = input_tensor[:, 2 * cell_dim:3 * cell_dim]
    o_part = input_tensor[:, 3 * cell_dim:4 * cell_dim]
    c_prev = input_tensor[:, 4 * cell_dim:5 * cell_dim]

    w_ic = params_tensor[0:1, :]
    w_fc = params_tensor[1:2, :]
    w_oc = params_tensor[2:3, :]

    if have_dropout_mask:
        i_scale = input_tensor[:, 5 * cell_dim + 0:5 * cell_dim + 1]
        f_scale = input_tensor[:, 5 * cell_dim + 1:5 * cell_dim + 2]
        o_scale = input_tensor[:, 5 * cell_dim + 2:5 * cell_dim + 3]
    else:
        i_scale = 1.0
        f_scale = 1.0
        o_scale = 1.0

    i_t = torch.sigmoid(i_part + w_ic * c_prev)
    f_t = torch.sigmoid(f_part + w_fc * c_prev)
    tanh_c_part = torch.tanh(c_part)
    c_t = f_t * f_scale * c_prev + i_t * i_scale * tanh_c_part
    o_t = torch.sigmoid(o_part + w_oc * c_t)
    m_t = o_t * o_scale * torch.tanh(c_t)
    return torch.cat((c_t, m_t), dim=1)


def _lstm_backward_eager(
    input_tensor: torch.Tensor,
    params_tensor: torch.Tensor,
    output_deriv_tensor: torch.Tensor,
    deriv_sum_in_tensor: torch.Tensor,
    self_repair_config_tensor: torch.Tensor,
    *,
    have_dropout_mask: bool,
    count: float = 1.0,
):
    cell_dim = params_tensor.shape[1]
    dtype = input_tensor.dtype
    rows = input_tensor.shape[0]

    i_part = input_tensor[:, 0:cell_dim]
    f_part = input_tensor[:, cell_dim:2 * cell_dim]
    c_part = input_tensor[:, 2 * cell_dim:3 * cell_dim]
    o_part = input_tensor[:, 3 * cell_dim:4 * cell_dim]
    c_prev = input_tensor[:, 4 * cell_dim:5 * cell_dim]

    w_ic = params_tensor[0:1, :]
    w_fc = params_tensor[1:2, :]
    w_oc = params_tensor[2:3, :]

    if have_dropout_mask:
        i_scale = input_tensor[:, 5 * cell_dim + 0:5 * cell_dim + 1]
        f_scale = input_tensor[:, 5 * cell_dim + 1:5 * cell_dim + 2]
        o_scale = input_tensor[:, 5 * cell_dim + 2:5 * cell_dim + 3]
    else:
        i_scale = 1.0
        f_scale = 1.0
        o_scale = 1.0

    i_t = torch.sigmoid(i_part + w_ic * c_prev)
    f_t = torch.sigmoid(f_part + w_fc * c_prev)
    tanh_c_part = torch.tanh(c_part)
    c_t = f_t * f_scale * c_prev + i_t * i_scale * tanh_c_part
    o_t = torch.sigmoid(o_part + w_oc * c_t)
    tanh_c_t = torch.tanh(c_t)

    i_t_deriv = i_t * (1.0 - i_t)
    f_t_deriv = f_t * (1.0 - f_t)
    c_part_deriv = 1.0 - tanh_c_part * tanh_c_part
    o_t_deriv = o_t * (1.0 - o_t)
    c_t_deriv = 1.0 - tanh_c_t * tanh_c_t

    sr = self_repair_config_tensor.reshape(-1)
    ds0 = deriv_sum_in_tensor[0, :]
    ds1 = deriv_sum_in_tensor[1, :]
    ds2 = deriv_sum_in_tensor[2, :]
    ds3 = deriv_sum_in_tensor[3, :]
    ds4 = deriv_sum_in_tensor[4, :]

    i_t_active = ds0 < sr[0] * count
    f_t_active = ds1 < sr[1] * count
    c_part_active = ds2 < sr[2] * count
    o_t_active = ds3 < sr[3] * count
    c_t_active = ds4 < sr[4] * count

    i_t_self_repair = torch.where(i_t_active, sr[5], torch.zeros((), device=sr.device, dtype=sr.dtype)).to(dtype)
    f_t_self_repair = torch.where(f_t_active, sr[6], torch.zeros((), device=sr.device, dtype=sr.dtype)).to(dtype)
    c_part_self_repair = torch.where(c_part_active, sr[7], torch.zeros((), device=sr.device, dtype=sr.dtype)).to(dtype)
    o_t_self_repair = torch.where(o_t_active, sr[8], torch.zeros((), device=sr.device, dtype=sr.dtype)).to(dtype)
    c_t_self_repair = torch.where(c_t_active, sr[9], torch.zeros((), device=sr.device, dtype=sr.dtype)).to(dtype)

    dc_t_out = output_deriv_tensor[:, 0:cell_dim]
    dm_t = output_deriv_tensor[:, cell_dim:2 * cell_dim]

    dtanh_c_t = o_t * o_scale * dm_t
    do_t = o_scale * tanh_c_t * dm_t
    do_t_input = o_t_deriv * do_t - (2.0 * o_t - 1.0) * o_t_self_repair.unsqueeze(0)
    dc_t = c_t_deriv * dtanh_c_t + dc_t_out + do_t_input * w_oc - tanh_c_t * c_t_self_repair.unsqueeze(0)
    dtanh_c_part = i_t * i_scale * dc_t
    df_t = dc_t * f_scale * c_prev
    df_t_input = df_t * f_t_deriv - (2.0 * f_t - 1.0) * f_t_self_repair.unsqueeze(0)
    di_t = dc_t * i_scale * tanh_c_part
    di_t_input = di_t * i_t_deriv - (2.0 * i_t - 1.0) * i_t_self_repair.unsqueeze(0)

    dc_prev = w_ic * di_t_input + w_fc * df_t_input + f_t * f_scale * dc_t
    do_part = do_t_input
    dc_part = c_part_deriv * dtanh_c_part - tanh_c_part * c_part_self_repair.unsqueeze(0)
    df_part = df_t_input
    di_part = di_t_input

    input_deriv = torch.zeros(input_tensor.shape, device=input_tensor.device, dtype=input_tensor.dtype)
    input_deriv[:, 0:cell_dim] = di_part
    input_deriv[:, cell_dim:2 * cell_dim] = df_part
    input_deriv[:, 2 * cell_dim:3 * cell_dim] = dc_part
    input_deriv[:, 3 * cell_dim:4 * cell_dim] = do_part
    input_deriv[:, 4 * cell_dim:5 * cell_dim] = dc_prev

    params_deriv = torch.zeros(params_tensor.shape, device=params_tensor.device, dtype=params_tensor.dtype)
    params_deriv[0, :] = torch.sum(c_prev * di_t_input, dim=0)
    params_deriv[1, :] = torch.sum(c_prev * df_t_input, dim=0)
    params_deriv[2, :] = torch.sum(c_t * do_t_input, dim=0)

    value_sum_out = torch.stack(
        [
            torch.sum(i_t, dim=0),
            torch.sum(f_t, dim=0),
            torch.sum(tanh_c_part, dim=0),
            torch.sum(o_t, dim=0),
            torch.sum(tanh_c_t, dim=0),
        ],
        dim=0,
    ).to(torch.float64)
    deriv_sum_out = torch.stack(
        [
            torch.sum(i_t_deriv, dim=0),
            torch.sum(f_t_deriv, dim=0),
            torch.sum(c_part_deriv, dim=0),
            torch.sum(o_t_deriv, dim=0),
            torch.sum(c_t_deriv, dim=0),
        ],
        dim=0,
    ).to(torch.float64)

    sr_count = torch.full((cell_dim,), float(rows), device=input_tensor.device, dtype=dtype)
    zero = torch.zeros((cell_dim,), device=input_tensor.device, dtype=dtype)
    self_repair_sum_out = torch.stack(
        [
            torch.where(i_t_active, sr_count, zero),
            torch.where(f_t_active, sr_count, zero),
            torch.where(c_part_active, sr_count, zero),
            torch.where(o_t_active, sr_count, zero),
            torch.where(c_t_active, sr_count, zero),
        ],
        dim=0,
    )

    return input_deriv, params_deriv, value_sum_out, deriv_sum_out, self_repair_sum_out


def lstm_nonlinearity_fallback(
    input_tensor: torch.Tensor,
    params_tensor: torch.Tensor,
    out=None,
    have_dropout_mask: bool = False,
    BLOCK_M: int = 4,
    BLOCK_N: int = 128,
) -> torch.Tensor:
    input_t = _as_tensor(input_tensor)
    params_t = _as_tensor(params_tensor)
    result = _run_forward_fallback(
        input_t,
        params_t,
        have_dropout_mask=have_dropout_mask,
    )
    if out is None:
        return result
    out_t = _as_tensor(out)
    out_t.copy_(result)
    return out


def diff_lstm_nonlinearity_fallback(
    input_tensor: torch.Tensor,
    params_tensor: torch.Tensor,
    output_deriv_tensor: torch.Tensor,
    deriv_sum_in_tensor: torch.Tensor,
    self_repair_config_tensor: torch.Tensor,
    input_deriv=None,
    params_deriv=None,
    value_sum_out=None,
    deriv_sum_out=None,
    self_repair_sum_out=None,
    count: float = 1.0,
    have_dropout_mask: bool = False,
    BLOCK_M: int = 8,
    BLOCK_N: int = 64,
):
    input_t = _as_tensor(input_tensor)
    params_t = _as_tensor(params_tensor)
    output_deriv_t = _as_tensor(output_deriv_tensor)
    deriv_sum_in_t = _as_tensor(deriv_sum_in_tensor)
    self_repair_config_t = _as_tensor(self_repair_config_tensor)
    result = _run_backward_fallback(
        input_t,
        params_t,
        output_deriv_t,
        deriv_sum_in_t,
        self_repair_config_t,
        have_dropout_mask=have_dropout_mask,
        count=count,
    )
    if (
        input_deriv is None
        or params_deriv is None
        or value_sum_out is None
        or deriv_sum_out is None
        or self_repair_sum_out is None
    ):
        return result
    return _write_backward_outputs(
        result,
        input_deriv,
        params_deriv,
        value_sum_out,
        deriv_sum_out,
        self_repair_sum_out,
        cell_dim=params_t.shape[1],
    )

# ---------------------------------------------------------------------------
# diff_lstm_nonlinearity (Ascend adapter variant: stats buffers are float32
# due backend fp64 limits).  Moved here from aot/ascend/compile_lstm.py when the
# 4-layer bridge scripts were removed; the kernel is shared JIT source, not
# AOT-layer code, so it lives in the common kernels directory.


@kaldi_jit(
    do_not_specialize=[
        "cell_dim",
        "have_dropout_mask",
        "num_rows",
        "input_stride",
        "params_stride",
        "output_deriv_stride",
        "deriv_sum_in_stride",
        "input_deriv_stride",
        "params_deriv_stride",
        "value_sum_out_stride",
        "deriv_sum_out_stride",
        "self_repair_sum_out_stride",
        "count",
    ]
)
def diff_lstm_nonlinearity_kernel_f32_stats_f32(
    input_ptr,
    params_ptr,
    output_deriv_ptr,
    deriv_sum_in_ptr,
    self_repair_config_ptr,
    input_deriv_ptr,
    params_deriv_ptr,
    value_sum_out_ptr,
    deriv_sum_out_ptr,
    self_repair_sum_out_ptr,
    cell_dim,
    have_dropout_mask,
    num_rows,
    input_stride,
    params_stride,
    output_deriv_stride,
    deriv_sum_in_stride,
    input_deriv_stride,
    params_deriv_stride,
    value_sum_out_stride,
    deriv_sum_out_stride,
    self_repair_sum_out_stride,
    count,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Ascend adapter variant: stats buffers are float32 due backend fp64 limits."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = offs_n < cell_dim
    mask = (offs_m[:, None] < num_rows) & col_mask[None, :]

    w_ic = tl.load(params_ptr + offs_n, mask=col_mask, other=0.0)
    w_fc = tl.load(params_ptr + params_stride + offs_n, mask=col_mask, other=0.0)
    w_oc = tl.load(params_ptr + 2 * params_stride + offs_n, mask=col_mask, other=0.0)

    sr0 = tl.load(self_repair_config_ptr + 0)
    sr1 = tl.load(self_repair_config_ptr + 1)
    sr2 = tl.load(self_repair_config_ptr + 2)
    sr3 = tl.load(self_repair_config_ptr + 3)
    sr4 = tl.load(self_repair_config_ptr + 4)
    sr5 = tl.load(self_repair_config_ptr + 5)
    sr6 = tl.load(self_repair_config_ptr + 6)
    sr7 = tl.load(self_repair_config_ptr + 7)
    sr8 = tl.load(self_repair_config_ptr + 8)
    sr9 = tl.load(self_repair_config_ptr + 9)

    ds0 = tl.load(deriv_sum_in_ptr + offs_n, mask=col_mask, other=0.0)
    ds1 = tl.load(deriv_sum_in_ptr + deriv_sum_in_stride + offs_n, mask=col_mask, other=0.0)
    ds2 = tl.load(deriv_sum_in_ptr + 2 * deriv_sum_in_stride + offs_n, mask=col_mask, other=0.0)
    ds3 = tl.load(deriv_sum_in_ptr + 3 * deriv_sum_in_stride + offs_n, mask=col_mask, other=0.0)
    ds4 = tl.load(deriv_sum_in_ptr + 4 * deriv_sum_in_stride + offs_n, mask=col_mask, other=0.0)

    i_t_active = ds0 < sr0 * count
    f_t_active = ds1 < sr1 * count
    c_part_active = ds2 < sr2 * count
    o_t_active = ds3 < sr3 * count
    c_t_active = ds4 < sr4 * count

    i_t_self_repair = tl.where(i_t_active, sr5, 0.0)
    f_t_self_repair = tl.where(f_t_active, sr6, 0.0)
    c_part_self_repair = tl.where(c_part_active, sr7, 0.0)
    o_t_self_repair = tl.where(o_t_active, sr8, 0.0)
    c_t_self_repair = tl.where(c_t_active, sr9, 0.0)

    w_ic_deriv_sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    w_fc_deriv_sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    w_oc_deriv_sum = tl.zeros([BLOCK_N], dtype=tl.float32)

    i_t_value_sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    f_t_value_sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    c_part_value_sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    o_t_value_sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    c_t_value_sum = tl.zeros([BLOCK_N], dtype=tl.float32)

    i_t_deriv_sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    f_t_deriv_sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    c_part_deriv_sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    o_t_deriv_sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    c_t_deriv_sum = tl.zeros([BLOCK_N], dtype=tl.float32)

    row_in = offs_m[:, None] * input_stride
    col = offs_n[None, :]

    i_part = tl.load(input_ptr + row_in + col, mask=mask, other=0.0)
    f_part = tl.load(input_ptr + row_in + cell_dim + col, mask=mask, other=0.0)
    c_part = tl.load(input_ptr + row_in + 2 * cell_dim + col, mask=mask, other=0.0)
    o_part = tl.load(input_ptr + row_in + 3 * cell_dim + col, mask=mask, other=0.0)
    c_prev = tl.load(input_ptr + row_in + 4 * cell_dim + col, mask=mask, other=0.0)

    i_scale = tl.where(
        have_dropout_mask != 0,
        tl.load(input_ptr + offs_m * input_stride + 5 * cell_dim, mask=offs_m < num_rows, other=1.0),
        1.0,
    )[:, None]
    f_scale = tl.where(
        have_dropout_mask != 0,
        tl.load(input_ptr + offs_m * input_stride + 5 * cell_dim + 1, mask=offs_m < num_rows, other=1.0),
        1.0,
    )[:, None]
    o_scale = tl.where(
        have_dropout_mask != 0,
        tl.load(input_ptr + offs_m * input_stride + 5 * cell_dim + 2, mask=offs_m < num_rows, other=1.0),
        1.0,
    )[:, None]

    i_t = 1.0 / (1.0 + tl.exp(-(i_part + w_ic[None, :] * c_prev)))
    f_t = 1.0 / (1.0 + tl.exp(-(f_part + w_fc[None, :] * c_prev)))
    tanh_c_part = 2.0 / (1.0 + tl.exp(-2.0 * c_part)) - 1.0
    c_t = f_t * f_scale * c_prev + i_t * i_scale * tanh_c_part
    o_t = 1.0 / (1.0 + tl.exp(-(o_part + w_oc[None, :] * c_t)))
    tanh_c_t = 2.0 / (1.0 + tl.exp(-2.0 * c_t)) - 1.0

    i_t_deriv = i_t * (1.0 - i_t)
    f_t_deriv = f_t * (1.0 - f_t)
    c_part_deriv = 1.0 - tanh_c_part * tanh_c_part
    o_t_deriv = o_t * (1.0 - o_t)
    c_t_deriv = 1.0 - tanh_c_t * tanh_c_t

    i_t_value_sum += tl.sum(tl.where(mask, i_t, 0.0), axis=0)
    f_t_value_sum += tl.sum(tl.where(mask, f_t, 0.0), axis=0)
    c_part_value_sum += tl.sum(tl.where(mask, tanh_c_part, 0.0), axis=0)
    o_t_value_sum += tl.sum(tl.where(mask, o_t, 0.0), axis=0)
    c_t_value_sum += tl.sum(tl.where(mask, tanh_c_t, 0.0), axis=0)

    i_t_deriv_sum += tl.sum(tl.where(mask, i_t_deriv, 0.0), axis=0)
    f_t_deriv_sum += tl.sum(tl.where(mask, f_t_deriv, 0.0), axis=0)
    c_part_deriv_sum += tl.sum(tl.where(mask, c_part_deriv, 0.0), axis=0)
    o_t_deriv_sum += tl.sum(tl.where(mask, o_t_deriv, 0.0), axis=0)
    c_t_deriv_sum += tl.sum(tl.where(mask, c_t_deriv, 0.0), axis=0)

    row_od = offs_m[:, None] * output_deriv_stride
    dc_t_out = tl.load(output_deriv_ptr + row_od + col, mask=mask, other=0.0)
    dm_t = tl.load(output_deriv_ptr + row_od + cell_dim + col, mask=mask, other=0.0)

    dtanh_c_t = o_t * o_scale * dm_t
    do_t = o_scale * tanh_c_t * dm_t
    do_t_input = o_t_deriv * do_t - (2.0 * o_t - 1.0) * o_t_self_repair[None, :]
    dc_t = c_t_deriv * dtanh_c_t + dc_t_out + do_t_input * w_oc[None, :] - tanh_c_t * c_t_self_repair[None, :]
    dtanh_c_part = i_t * i_scale * dc_t
    df_t = dc_t * f_scale * c_prev
    df_t_input = df_t * f_t_deriv - (2.0 * f_t - 1.0) * f_t_self_repair[None, :]
    di_t = dc_t * i_scale * tanh_c_part
    di_t_input = di_t * i_t_deriv - (2.0 * i_t - 1.0) * i_t_self_repair[None, :]

    w_ic_deriv_sum += tl.sum(tl.where(mask, c_prev * di_t_input, 0.0), axis=0)
    w_fc_deriv_sum += tl.sum(tl.where(mask, c_prev * df_t_input, 0.0), axis=0)
    w_oc_deriv_sum += tl.sum(tl.where(mask, c_t * do_t_input, 0.0), axis=0)

    dc_prev = w_ic[None, :] * di_t_input + w_fc[None, :] * df_t_input + f_t * f_scale * dc_t
    do_part = do_t_input
    dc_part = c_part_deriv * dtanh_c_part - tanh_c_part * c_part_self_repair[None, :]
    df_part = df_t_input
    di_part = di_t_input

    row_id = offs_m[:, None] * input_deriv_stride
    tl.store(input_deriv_ptr + row_id + col, di_part, mask=mask)
    tl.store(input_deriv_ptr + row_id + cell_dim + col, df_part, mask=mask)
    tl.store(input_deriv_ptr + row_id + 2 * cell_dim + col, dc_part, mask=mask)
    tl.store(input_deriv_ptr + row_id + 3 * cell_dim + col, do_part, mask=mask)
    tl.store(input_deriv_ptr + row_id + 4 * cell_dim + col, dc_prev, mask=mask)

    tl.atomic_add(params_deriv_ptr + offs_n, w_ic_deriv_sum, mask=col_mask)
    tl.atomic_add(params_deriv_ptr + params_stride + offs_n, w_fc_deriv_sum, mask=col_mask)
    tl.atomic_add(params_deriv_ptr + 2 * params_stride + offs_n, w_oc_deriv_sum, mask=col_mask)

    tl.atomic_add(value_sum_out_ptr + offs_n, i_t_value_sum, mask=col_mask)
    tl.atomic_add(value_sum_out_ptr + value_sum_out_stride + offs_n, f_t_value_sum, mask=col_mask)
    tl.atomic_add(value_sum_out_ptr + 2 * value_sum_out_stride + offs_n, c_part_value_sum, mask=col_mask)
    tl.atomic_add(value_sum_out_ptr + 3 * value_sum_out_stride + offs_n, o_t_value_sum, mask=col_mask)
    tl.atomic_add(value_sum_out_ptr + 4 * value_sum_out_stride + offs_n, c_t_value_sum, mask=col_mask)

    tl.atomic_add(deriv_sum_out_ptr + offs_n, i_t_deriv_sum, mask=col_mask)
    tl.atomic_add(deriv_sum_out_ptr + deriv_sum_out_stride + offs_n, f_t_deriv_sum, mask=col_mask)
    tl.atomic_add(deriv_sum_out_ptr + 2 * deriv_sum_out_stride + offs_n, c_part_deriv_sum, mask=col_mask)
    tl.atomic_add(deriv_sum_out_ptr + 3 * deriv_sum_out_stride + offs_n, o_t_deriv_sum, mask=col_mask)
    tl.atomic_add(deriv_sum_out_ptr + 4 * deriv_sum_out_stride + offs_n, c_t_deriv_sum, mask=col_mask)

    if pid_m == 0:
        sr_count = tl.full([BLOCK_N], num_rows, dtype=tl.float32)
        tl.store(self_repair_sum_out_ptr + offs_n, tl.where(i_t_active, sr_count, 0.0), mask=col_mask)
        tl.store(self_repair_sum_out_ptr + self_repair_sum_out_stride + offs_n,
                 tl.where(f_t_active, sr_count, 0.0), mask=col_mask)
        tl.store(self_repair_sum_out_ptr + 2 * self_repair_sum_out_stride + offs_n,
                 tl.where(c_part_active, sr_count, 0.0), mask=col_mask)
        tl.store(self_repair_sum_out_ptr + 3 * self_repair_sum_out_stride + offs_n,
                 tl.where(o_t_active, sr_count, 0.0), mask=col_mask)
        tl.store(self_repair_sum_out_ptr + 4 * self_repair_sum_out_stride + offs_n,
                 tl.where(c_t_active, sr_count, 0.0), mask=col_mask)
