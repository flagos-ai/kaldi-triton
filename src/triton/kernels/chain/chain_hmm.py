"""
Shared Chain HMM kernels for Triton/NPU backends.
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


def _unwrap(x):
    tensor_fn = getattr(x, "tensor", None)
    if callable(tensor_fn):
        return tensor_fn()
    return x


def _to_index_list(x):
    x = _unwrap(x)
    if hasattr(x, "tolist"):
        return [int(v) for v in x.to(torch.int64).cpu().tolist()]
    return [int(v) for v in x]


@kaldi_jit(do_not_specialize=[
    "num_sequences", "num_hmm_states", "prob_stride",
])
def chain_hmm_forward_kernel(
    bt_first_ptr,
    bt_second_ptr,
    trans_hmm_state_ptr,
    trans_pdf_id_ptr,
    trans_prob_ptr,
    num_sequences,
    num_hmm_states,
    probs_ptr,
    prob_stride,
    prev_alpha_ptr,
    this_alpha_ptr,
    BLOCK_S: tl.constexpr,
):
    h = tl.program_id(1)
    pid_s = tl.program_id(0)
    s_base = pid_s * BLOCK_S
    s_offs = s_base + tl.arange(0, BLOCK_S)
    mask_s = s_offs < num_sequences

    arb_scale_offs = num_hmm_states * num_sequences + s_offs
    arbitrary_scale = tl.load(prev_alpha_ptr + arb_scale_offs, mask=mask_s, other=1.0)
    inv_arb_scale = 1.0 / arbitrary_scale

    t_start = tl.load(bt_first_ptr + h)
    t_end = tl.load(bt_second_ptr + h)

    tot_alpha = tl.zeros([BLOCK_S], dtype=tl.float32)
    for t in range(t_start, t_end):
        prev_hmm_state = tl.load(trans_hmm_state_ptr + t)
        pdf_id = tl.load(trans_pdf_id_ptr + t)
        trans_prob = tl.load(trans_prob_ptr + t)

        prev_alpha_offs = prev_hmm_state * num_sequences + s_offs
        prev_alpha_vals = tl.load(prev_alpha_ptr + prev_alpha_offs, mask=mask_s, other=0.0)

        prob_offs = pdf_id * prob_stride + s_offs
        prob_vals = tl.load(probs_ptr + prob_offs, mask=mask_s, other=0.0)

        tot_alpha = tot_alpha + prev_alpha_vals * trans_prob * prob_vals

    result = tot_alpha * inv_arb_scale
    out_offs = h * num_sequences + s_offs
    tl.store(this_alpha_ptr + out_offs, result, mask=mask_s)


def chain_hmm_forward_triton(
    bt_first,
    bt_second,
    trans_hmm_state,
    trans_pdf_id,
    trans_prob,
    num_sequences: int,
    num_hmm_states: int,
    probs,
    prob_stride: int,
    prev_alpha,
    this_alpha,
    BLOCK_S: int = 32,
):
    grid_s = (num_sequences + BLOCK_S - 1) // BLOCK_S
    chain_hmm_forward_kernel[(grid_s, num_hmm_states)](
        bt_first,
        bt_second,
        trans_hmm_state,
        trans_pdf_id,
        trans_prob,
        num_sequences,
        num_hmm_states,
        probs,
        prob_stride,
        prev_alpha,
        this_alpha,
        BLOCK_S=BLOCK_S,
    )
    return this_alpha


@kaldi_jit(do_not_specialize=[
    "num_sequences", "num_hmm_states", "prob_stride", "log_prob_deriv_stride",
])
def chain_hmm_backward_kernel(
    ft_first_ptr,
    ft_second_ptr,
    trans_hmm_state_ptr,
    trans_pdf_id_ptr,
    trans_prob_ptr,
    num_sequences,
    num_hmm_states,
    probs_ptr,
    prob_stride,
    this_alpha_ptr,
    next_beta_ptr,
    this_beta_ptr,
    log_prob_deriv_ptr,
    log_prob_deriv_stride,
    BLOCK_S: tl.constexpr,
):
    h = tl.program_id(1)
    pid_s = tl.program_id(0)
    s_base = pid_s * BLOCK_S
    s_offs = s_base + tl.arange(0, BLOCK_S)
    mask_s = s_offs < num_sequences

    this_alpha_offs = h * num_sequences + s_offs
    this_alpha_prob = tl.load(this_alpha_ptr + this_alpha_offs, mask=mask_s, other=0.0)

    inv_arb_scale_offs = num_hmm_states * num_sequences + s_offs
    inv_arbitrary_scale = tl.load(this_alpha_ptr + inv_arb_scale_offs, mask=mask_s, other=1.0)
    occupation_factor = this_alpha_prob / inv_arbitrary_scale

    t_start = tl.load(ft_first_ptr + h)
    t_end = tl.load(ft_second_ptr + h)

    tot_variable_factor = tl.zeros([BLOCK_S], dtype=tl.float32)
    for t in range(t_start, t_end):
        next_hmm_state = tl.load(trans_hmm_state_ptr + t)
        pdf_id = tl.load(trans_pdf_id_ptr + t)
        trans_prob_val = tl.load(trans_prob_ptr + t)

        next_beta_offs = next_hmm_state * num_sequences + s_offs
        next_beta_vals = tl.load(next_beta_ptr + next_beta_offs, mask=mask_s, other=0.0)

        prob_offs = pdf_id * prob_stride + s_offs
        prob_vals = tl.load(probs_ptr + prob_offs, mask=mask_s, other=0.0)

        variable_factor = trans_prob_val * next_beta_vals * prob_vals
        tot_variable_factor = tot_variable_factor + variable_factor

        occupation_prob = variable_factor * occupation_factor
        deriv_offs = pdf_id * log_prob_deriv_stride + s_offs
        tl.atomic_add(log_prob_deriv_ptr + deriv_offs, occupation_prob, mask=mask_s)

    beta = tot_variable_factor / inv_arbitrary_scale
    out_offs = h * num_sequences + s_offs
    tl.store(this_beta_ptr + out_offs, beta, mask=mask_s)


def chain_hmm_backward_triton(
    ft_first,
    ft_second,
    trans_hmm_state,
    trans_pdf_id,
    trans_prob,
    num_sequences: int,
    num_hmm_states: int,
    probs,
    prob_stride: int,
    this_alpha,
    next_beta,
    this_beta,
    log_prob_deriv,
    log_prob_deriv_stride: int,
    BLOCK_S: int = 32,
):
    grid_s = (num_sequences + BLOCK_S - 1) // BLOCK_S
    chain_hmm_backward_kernel[(grid_s, num_hmm_states)](
        ft_first,
        ft_second,
        trans_hmm_state,
        trans_pdf_id,
        trans_prob,
        num_sequences,
        num_hmm_states,
        probs,
        prob_stride,
        this_alpha,
        next_beta,
        this_beta,
        log_prob_deriv,
        log_prob_deriv_stride,
        BLOCK_S=BLOCK_S,
    )
    return this_beta, log_prob_deriv


@kaldi_jit(do_not_specialize=["limit", "scale", "out_stride"])
def penalize_out_of_range_kernel(
    in_data_ptr,
    rows,
    cols,
    in_stride,
    limit,
    scale,
    out_deriv_ptr,
    out_stride,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < rows) & (offs_n[None, :] < cols)

    in_offs = offs_m[:, None] * in_stride + offs_n[None, :]
    out_offs = offs_m[:, None] * out_stride + offs_n[None, :]

    val = tl.load(in_data_ptr + in_offs, mask=mask, other=0.0)
    out = tl.load(out_deriv_ptr + out_offs, mask=mask, other=0.0)

    above = tl.where(val > limit, -scale * (val - limit), 0.0)
    below = tl.where(val < -limit, -scale * (val + limit), 0.0)
    out = out + above + below
    tl.store(out_deriv_ptr + out_offs, out, mask=mask)


def penalize_out_of_range_triton(
    in_data,
    rows: int,
    cols: int,
    in_stride: int,
    limit: float,
    scale: float,
    out_deriv,
    out_stride: int,
    BLOCK_M: int = 16,
    BLOCK_N: int = 16,
):
    grid = (
        (rows + BLOCK_M - 1) // BLOCK_M,
        (cols + BLOCK_N - 1) // BLOCK_N,
    )
    penalize_out_of_range_kernel[grid](
        in_data,
        rows,
        cols,
        in_stride,
        limit,
        scale,
        out_deriv,
        out_stride,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
    )
    return out_deriv


def chain_hmm_forward_npu(
    bt_first,
    bt_second,
    trans_hmm_state,
    trans_pdf_id,
    trans_prob,
    num_sequences,
    num_hmm_states,
    num_pdfs,
    probs,
    prob_stride,
    prev_alpha,
    this_alpha,
):
    del num_pdfs
    bt_first = _to_index_list(bt_first)
    bt_second = _to_index_list(bt_second)
    trans_hmm_state = _to_index_list(trans_hmm_state)
    trans_pdf_id = _to_index_list(trans_pdf_id)
    trans_prob = _unwrap(trans_prob)
    probs = _unwrap(probs)
    prev_alpha = _unwrap(prev_alpha)
    this_alpha = _unwrap(this_alpha)

    num_sequences = int(num_sequences)
    num_hmm_states = int(num_hmm_states)
    prob_stride = int(prob_stride)

    probs_2d = probs.reshape(-1, prob_stride)
    prev_alpha_2d = prev_alpha.reshape(num_hmm_states + 1, num_sequences)
    this_alpha_2d = this_alpha.reshape(num_hmm_states, num_sequences)

    for h in range(num_hmm_states):
        start = max(0, min(bt_first[h], len(trans_hmm_state)))
        end = max(start, min(bt_second[h], len(trans_hmm_state)))
        for s in range(num_sequences):
            total = torch.zeros((), dtype=this_alpha_2d.dtype, device=this_alpha_2d.device)
            for t in range(start, end):
                prev_h = trans_hmm_state[t]
                pdf_id = trans_pdf_id[t]
                total = total + (
                    prev_alpha_2d[prev_h, s]
                    * trans_prob[t]
                    * probs_2d[pdf_id, s]
                )
            this_alpha_2d[h, s] = total / prev_alpha_2d[num_hmm_states, s]
    return this_alpha


def chain_hmm_backward_npu(
    ft_first,
    ft_second,
    trans_hmm_state,
    trans_pdf_id,
    trans_prob,
    num_sequences,
    num_hmm_states,
    num_pdfs,
    probs,
    prob_stride,
    this_alpha,
    next_beta,
    this_beta,
    log_prob_deriv,
    log_prob_deriv_stride,
):
    del num_pdfs
    ft_first = _to_index_list(ft_first)
    ft_second = _to_index_list(ft_second)
    trans_hmm_state = _to_index_list(trans_hmm_state)
    trans_pdf_id = _to_index_list(trans_pdf_id)
    trans_prob = _unwrap(trans_prob)
    probs = _unwrap(probs)
    this_alpha = _unwrap(this_alpha)
    next_beta = _unwrap(next_beta)
    this_beta = _unwrap(this_beta)
    log_prob_deriv = _unwrap(log_prob_deriv)

    num_sequences = int(num_sequences)
    num_hmm_states = int(num_hmm_states)
    prob_stride = int(prob_stride)
    log_prob_deriv_stride = int(log_prob_deriv_stride)

    probs_2d = probs.reshape(-1, prob_stride)
    this_alpha_2d = this_alpha.reshape(num_hmm_states + 1, num_sequences)
    next_beta_2d = next_beta.reshape(num_hmm_states, num_sequences)
    this_beta_2d = this_beta.reshape(num_hmm_states, num_sequences)
    log_prob_deriv_2d = log_prob_deriv.reshape(-1, log_prob_deriv_stride)

    for h in range(num_hmm_states):
        start = max(0, min(ft_first[h], len(trans_hmm_state)))
        end = max(start, min(ft_second[h], len(trans_hmm_state)))
        for s in range(num_sequences):
            this_alpha_prob = this_alpha_2d[h, s]
            inv_arbitrary_scale = this_alpha_2d[num_hmm_states, s]
            occupation_factor = this_alpha_prob / inv_arbitrary_scale
            total = torch.zeros((), dtype=this_beta_2d.dtype, device=this_beta_2d.device)
            for t in range(start, end):
                next_h = trans_hmm_state[t]
                pdf_id = trans_pdf_id[t]
                variable_factor = (
                    trans_prob[t] * next_beta_2d[next_h, s] * probs_2d[pdf_id, s]
                )
                total = total + variable_factor
                log_prob_deriv_2d[pdf_id, s] = (
                    log_prob_deriv_2d[pdf_id, s] + variable_factor * occupation_factor
                )
            this_beta_2d[h, s] = total / inv_arbitrary_scale
    return this_beta, log_prob_deriv


def penalize_out_of_range_npu(
    in_data,
    rows,
    cols,
    in_stride,
    limit,
    scale,
    out_deriv,
    out_stride,
):
    in_data = _unwrap(in_data)
    out_deriv = _unwrap(out_deriv)
    rows = int(rows)
    cols = int(cols)
    in_stride = int(in_stride)
    out_stride = int(out_stride)

    flat_in = in_data.view(rows, in_stride)[:, :cols]
    flat_out = out_deriv.view(rows, out_stride)[:, :cols]
    mask_low = flat_in < -limit
    mask_high = flat_in > limit
    if mask_low.any():
        flat_out[mask_low] = flat_out[mask_low] + (-limit - flat_in[mask_low]) * scale
    if mask_high.any():
        flat_out[mask_high] = flat_out[mask_high] + (limit - flat_in[mask_high]) * scale
    return out_deriv
