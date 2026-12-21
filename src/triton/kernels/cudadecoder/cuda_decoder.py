"""Shared cuda_decoder Triton kernels for NVIDIA/portable backends."""

import struct
import torch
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

_HASHMAP_NO_KEY: tl.constexpr = -1
_HASHMAP_NO_COUNT: tl.constexpr = 0
_HASHMAP_NO_MIN_AND_ARG: tl.constexpr = 0xFFFFFFFFFFFFFFFF
_HASHMAP_I32_FIELDS: tl.constexpr = 4
_HASHMAP_U64_FIELDS: tl.constexpr = 2
_INT_MAX: tl.constexpr = 2147483647
_HISTO_NBINS: tl.constexpr = 255
_INFO_TOKEN_NO_LABEL: tl.constexpr = -2147483648
# int32 sign bit (0x80000000), used to flip a non-negative ordered cost
# into the negative int32 half. The hashmap slot minimum is stored
# sign-flipped so that a plain SIGNED atomic_min keeps the all-ones clear
# sentinel (which flips to the largest value) out of the aggregation -
# see fill_hashmap_with_main_q_kernel.
_SIGN_FLIP: tl.constexpr = -2147483648


def _py_float_to_ordered_int(x: float) -> int:
    bits = struct.unpack("=i", struct.pack("=f", float(x)))[0]
    return bits if bits >= 0 else (bits ^ 0x7FFFFFFF)


def _py_ordered_int_to_float(x: int) -> float:
    bits = int(x) if int(x) >= 0 else (int(x) ^ 0x7FFFFFFF)
    return struct.unpack("=f", struct.pack("=i", bits))[0]


@kaldi_jit
def _float_to_ordered_int(x):
    bits = tl.cast(x, tl.int32, bitcast=True)
    return tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)


@kaldi_jit
def _ordered_int_to_float(x):
    bits = tl.where(x >= 0, x, x ^ 0x7FFFFFFF)
    return tl.cast(bits, tl.float32, bitcast=True)


@kaldi_jit
def _int_bits_to_float(x):
    return tl.cast(x, tl.float32, bitcast=True)


@kaldi_jit
def _pack_argmin_u64(min_cost, arg):
    min_u = tl.cast(min_cost, tl.uint64)
    arg_u = tl.cast(arg, tl.uint32).to(tl.uint64)
    return (min_u << 32) | arg_u


@kaldi_jit
def _packed_min_i32(pack):
    return tl.cast(pack >> 32, tl.int32)


@kaldi_jit
def _packed_arg_i32(pack):
    return tl.cast(pack & 0xFFFFFFFF, tl.int32)


@kaldi_jit
def _set_fst_state_hash_index(hash_idx, representative):
    return tl.where(representative, -hash_idx - 1, hash_idx)


@kaldi_jit
def _get_fst_state_hash_index(encoded):
    representative = encoded < 0
    hash_idx = tl.where(representative, -(encoded + 1), encoded)
    return hash_idx, representative


@kaldi_jit
def _binsearch_prefix_maxle(prefix_ptr, targets, lo, hi, prefix_ncols):
    low = lo
    high = hi
    for _ in range(20):
        active = low < high
        mid = (low + high + 1) // 2
        mid_val = tl.load(prefix_ptr + mid, mask=active & (mid >= 0) & (mid < prefix_ncols), other=_INT_MAX)
        take_mid = active & (mid_val <= targets)
        high = tl.where(active & ~take_mid, mid - 1, high)
        low = tl.where(take_mid, mid, low)
    return low


@kaldi_jit(do_not_specialize=["hashmap_ncols", "max_nlanes", "hashmap_capacity"])
def init_hashmap_kernel(
    hashmap_values_i32,
    hashmap_values_u64,
    hashmap_ncols,
    max_nlanes,
    hashmap_capacity,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = max_nlanes * hashmap_capacity
    mask = offs < total

    lane = offs // hashmap_capacity
    idx = offs - lane * hashmap_capacity
    elem = lane * hashmap_ncols + idx

    i32_base = elem * _HASHMAP_I32_FIELDS
    u64_base = elem * _HASHMAP_U64_FIELDS
    tl.store(hashmap_values_i32 + i32_base + 0, _HASHMAP_NO_KEY, mask=mask)
    tl.store(hashmap_values_i32 + i32_base + 1, _HASHMAP_NO_COUNT, mask=mask)
    tl.store(hashmap_values_u64 + u64_base + 1, _HASHMAP_NO_MIN_AND_ARG, mask=mask)


def init_hashmap(hashmap_values_i32, hashmap_values_u64, hashmap_ncols, max_nlanes, hashmap_capacity, block=256):
    grid = (triton.cdiv(max_nlanes * hashmap_capacity, block),)
    init_hashmap_kernel[grid](
        hashmap_values_i32,
        hashmap_values_u64,
        hashmap_ncols,
        max_nlanes,
        hashmap_capacity,
        BLOCK=block,
    )


@kaldi_jit
def initialize_initial_lane_kernel(
    lane_main_q_narcs_and_end,
    lane_main_q_requested,
    lane_aux_q_requested,
    lane_aux_q_end,
    lane_post_expand_aux_q_end,
    lane_main_q_n_extra_prev_tokens,
    lane_main_q_n_emitting_tokens,
    lane_main_q_local_offset,
    lane_main_q_global_offset,
    lane_min_int_cost,
    lane_int_beam,
    lane_int_cutoff,
    lane_prev_arg_min_int_cost,
    aux_q_state_and_cost,
    aux_q_info,
    default_beam,
    init_state,
    init_cost,
):
    int_beam = _float_to_ordered_int(default_beam)
    int_init_cost = _float_to_ordered_int(init_cost)
    int_cutoff = _float_to_ordered_int(init_cost + default_beam)

    tl.store(lane_aux_q_end, 0)
    tl.store(lane_aux_q_requested, 0)
    tl.store(lane_post_expand_aux_q_end, 1)
    tl.store(lane_main_q_global_offset, 0)
    tl.store(lane_main_q_local_offset, 0)
    tl.store(lane_main_q_n_extra_prev_tokens, 0)
    tl.store(lane_int_cutoff, _INT_MAX)
    tl.store(lane_main_q_n_emitting_tokens, 0)
    tl.store(lane_int_beam, int_beam)
    tl.store(lane_main_q_narcs_and_end + 0, 0)
    tl.store(lane_main_q_narcs_and_end + 1, 0)
    tl.store(lane_main_q_requested, 0)
    tl.store(lane_prev_arg_min_int_cost, 0)
    tl.store(aux_q_state_and_cost + 0, init_state)
    tl.store(aux_q_state_and_cost + 1, int_init_cost)
    tl.store(lane_min_int_cost, int_init_cost)
    tl.store(lane_int_cutoff, int_cutoff)
    tl.store(aux_q_info + 0, -2147483648)
    tl.store(aux_q_info + 1, -1)


def initialize_initial_lane(*args):
    initialize_initial_lane_kernel[(1,)](*args)


def init_decoding_on_device(
    lane_counters_i32,
    lane_stride_i32: int,
    lane_channel_to_compute_offset_i32: int,
    channel_counters_i32,
    channel_stride_i32: int,
    ch_prev_main_q_narcs_and_end_offset_i32: int,
    ch_prev_main_q_n_extra_prev_tokens_offset_i32: int,
    ch_prev_main_q_global_offset_i32: int,
    ch_prev_main_q_extra_prev_tokens_global_offset_i32: int,
    ch_prev_beam_offset_i32: int,
    main_q_state_and_cost_i32,
    main_q_degrees_prefix_sum,
    main_q_arc_offsets,
    main_q_state_and_cost_ncols: int,
    main_q_degrees_prefix_sum_ncols: int,
    main_q_arc_offsets_ncols: int,
    init_ichannel: int,
    nlanes: int,
    default_beam: float,
):
    lane_flat = lane_counters_i32.reshape(-1)
    channel_i32 = channel_counters_i32.reshape(-1)
    channel_f32 = channel_counters_i32.view(torch.float32).reshape(-1)
    state_cost = main_q_state_and_cost_i32.reshape(-1)
    degrees = main_q_degrees_prefix_sum.reshape(-1)
    arcs = main_q_arc_offsets.reshape(-1)

    init_ch_base = init_ichannel * channel_stride_i32
    init_prev_base = init_ch_base + ch_prev_main_q_narcs_and_end_offset_i32
    init_main_q_narcs = int(channel_i32[init_prev_base + 0].item())
    init_main_q_end = int(channel_i32[init_prev_base + 1].item())
    init_extra = int(channel_i32[init_ch_base + ch_prev_main_q_n_extra_prev_tokens_offset_i32].item())

    for ilane in range(nlanes):
        lane_base = ilane * lane_stride_i32
        ichannel = int(lane_flat[lane_base + lane_channel_to_compute_offset_i32].item())
        if init_main_q_end > 0:
            src_sc = (init_ichannel * main_q_state_and_cost_ncols) * 2
            dst_sc = (ichannel * main_q_state_and_cost_ncols) * 2
            state_cost[dst_sc:dst_sc + init_main_q_end * 2].copy_(
                state_cost[src_sc:src_sc + init_main_q_end * 2]
            )

            src_deg = init_ichannel * main_q_degrees_prefix_sum_ncols
            dst_deg = ichannel * main_q_degrees_prefix_sum_ncols
            degrees[dst_deg:dst_deg + init_main_q_end].copy_(
                degrees[src_deg:src_deg + init_main_q_end]
            )

            src_arc = init_ichannel * main_q_arc_offsets_ncols
            dst_arc = ichannel * main_q_arc_offsets_ncols
            arcs[dst_arc:dst_arc + init_main_q_end].copy_(
                arcs[src_arc:src_arc + init_main_q_end]
            )

        dst_ch_base = ichannel * channel_stride_i32
        channel_i32[dst_ch_base + ch_prev_main_q_narcs_and_end_offset_i32 + 0] = init_main_q_narcs
        channel_i32[dst_ch_base + ch_prev_main_q_narcs_and_end_offset_i32 + 1] = init_main_q_end
        channel_i32[dst_ch_base + ch_prev_main_q_n_extra_prev_tokens_offset_i32] = init_extra
        channel_i32[dst_ch_base + ch_prev_main_q_global_offset_i32] = 0
        channel_i32[dst_ch_base + ch_prev_main_q_extra_prev_tokens_global_offset_i32] = 0
        channel_f32[dst_ch_base + ch_prev_beam_offset_i32] = float(default_beam)


@kaldi_jit(do_not_specialize=[
    "lane_stride_i32", "lane_channel_to_compute_offset_i32",
    "channel_stride_i32", "ch_prev_main_q_narcs_and_end_offset_i32",
    "ch_prev_main_q_n_extra_prev_tokens_offset_i32",
    "ch_prev_main_q_global_offset_i32",
    "ch_prev_main_q_extra_prev_tokens_global_offset_i32",
    "ch_prev_beam_offset_i32",
    "main_q_state_and_cost_ncols", "main_q_degrees_prefix_sum_ncols",
    "main_q_arc_offsets_ncols", "init_ichannel", "nlanes", "BLOCK",
])
def init_decoding_on_device_kernel(
    lane_counters_i32,
    lane_stride_i32,
    lane_channel_to_compute_offset_i32,
    channel_counters_i32,
    channel_counters_f32,
    channel_stride_i32,
    ch_prev_main_q_narcs_and_end_offset_i32,
    ch_prev_main_q_n_extra_prev_tokens_offset_i32,
    ch_prev_main_q_global_offset_i32,
    ch_prev_main_q_extra_prev_tokens_global_offset_i32,
    ch_prev_beam_offset_i32,
    main_q_state_and_cost_i32,
    main_q_degrees_prefix_sum,
    main_q_arc_offsets,
    main_q_state_and_cost_ncols,
    main_q_degrees_prefix_sum_ncols,
    main_q_arc_offsets_ncols,
    init_ichannel,
    nlanes,
    default_beam,
    BLOCK: tl.constexpr,
):
    pid_x = tl.program_id(0)
    ilane = tl.program_id(1)
    idx = pid_x * BLOCK + tl.arange(0, BLOCK)

    init_ch_base = init_ichannel * channel_stride_i32
    init_prev_base = init_ch_base + ch_prev_main_q_narcs_and_end_offset_i32
    init_main_q_narcs = tl.load(channel_counters_i32 + init_prev_base + 0)
    init_main_q_end = tl.load(channel_counters_i32 + init_prev_base + 1)
    mask = (ilane < nlanes) & (idx < init_main_q_end)

    lane_base = ilane * lane_stride_i32
    ichannel = tl.load(
        lane_counters_i32 + lane_base + lane_channel_to_compute_offset_i32,
        mask=ilane < nlanes,
        other=0,
    )

    src_state_base = (init_ichannel * main_q_state_and_cost_ncols + idx) * 2
    dst_state_base = (ichannel * main_q_state_and_cost_ncols + idx) * 2
    state = tl.load(main_q_state_and_cost_i32 + src_state_base + 0, mask=mask, other=0)
    cost = tl.load(main_q_state_and_cost_i32 + src_state_base + 1, mask=mask, other=0)
    tl.store(main_q_state_and_cost_i32 + dst_state_base + 0, state, mask=mask)
    tl.store(main_q_state_and_cost_i32 + dst_state_base + 1, cost, mask=mask)

    deg = tl.load(
        main_q_degrees_prefix_sum + init_ichannel * main_q_degrees_prefix_sum_ncols + idx,
        mask=mask,
        other=0,
    )
    arc = tl.load(
        main_q_arc_offsets + init_ichannel * main_q_arc_offsets_ncols + idx,
        mask=mask,
        other=0,
    )
    tl.store(
        main_q_degrees_prefix_sum + ichannel * main_q_degrees_prefix_sum_ncols + idx,
        deg,
        mask=mask,
    )
    tl.store(
        main_q_arc_offsets + ichannel * main_q_arc_offsets_ncols + idx,
        arc,
        mask=mask,
    )

    first = (ilane < nlanes) & (pid_x == 0) & (init_main_q_end > 0)
    dst_ch_base = ichannel * channel_stride_i32
    init_extra = tl.load(
        channel_counters_i32 + init_ch_base + ch_prev_main_q_n_extra_prev_tokens_offset_i32,
        mask=first,
        other=0,
    )
    tl.store(
        channel_counters_i32 + dst_ch_base + ch_prev_main_q_narcs_and_end_offset_i32 + 0,
        init_main_q_narcs,
        mask=first,
    )
    tl.store(
        channel_counters_i32 + dst_ch_base + ch_prev_main_q_narcs_and_end_offset_i32 + 1,
        init_main_q_end,
        mask=first,
    )
    tl.store(
        channel_counters_i32 + dst_ch_base + ch_prev_main_q_n_extra_prev_tokens_offset_i32,
        init_extra,
        mask=first,
    )
    tl.store(
        channel_counters_i32 + dst_ch_base + ch_prev_main_q_global_offset_i32,
        0,
        mask=first,
    )
    tl.store(
        channel_counters_i32 + dst_ch_base + ch_prev_main_q_extra_prev_tokens_global_offset_i32,
        0,
        mask=first,
    )
    tl.store(
        channel_counters_i32 + dst_ch_base + ch_prev_beam_offset_i32,
        tl.cast(default_beam, tl.int32, bitcast=True),
        mask=first,
    )
    tl.static_assert(True)


@kaldi_jit(do_not_specialize=[
    "lane_stride_i32", "lane_channel_to_compute_offset_i32",
    "lane_main_q_narcs_and_end_offset_i32",
    "lane_main_q_n_extra_prev_tokens_offset_i32",
    "lane_main_q_global_offset_i32",
    "lane_main_q_extra_prev_tokens_global_offset_i32",
    "lane_int_beam_offset_i32",
    "lane_adaptive_int_beam_with_validity_index_offset_i32",
    "channel_stride_i32", "ch_prev_main_q_narcs_and_end_offset_i32",
    "ch_prev_main_q_n_extra_prev_tokens_offset_i32",
    "ch_prev_main_q_global_offset_i32",
    "ch_prev_main_q_extra_prev_tokens_global_offset_i32",
    "ch_prev_beam_offset_i32", "nlanes",
])
def load_channels_state_in_lanes_kernel(
    lane_counters_i32,
    lane_stride_i32,
    lane_channel_to_compute_offset_i32,
    lane_main_q_narcs_and_end_offset_i32,
    lane_main_q_n_extra_prev_tokens_offset_i32,
    lane_main_q_global_offset_i32,
    lane_main_q_extra_prev_tokens_global_offset_i32,
    lane_int_beam_offset_i32,
    lane_adaptive_int_beam_with_validity_index_offset_i32,
    channel_counters_i32,
    channel_counters_f32,
    channel_stride_i32,
    ch_prev_main_q_narcs_and_end_offset_i32,
    ch_prev_main_q_n_extra_prev_tokens_offset_i32,
    ch_prev_main_q_global_offset_i32,
    ch_prev_main_q_extra_prev_tokens_global_offset_i32,
    ch_prev_beam_offset_i32,
    adaptive_beam_static_segment,
    nlanes,
):
    ilane = tl.program_id(0)
    active = ilane < nlanes
    lane_base = ilane * lane_stride_i32
    ichannel = tl.load(
        lane_counters_i32 + lane_base + lane_channel_to_compute_offset_i32,
        mask=active,
        other=0,
    )
    ch_base = ichannel * channel_stride_i32
    narcs = tl.load(
        channel_counters_i32 + ch_base + ch_prev_main_q_narcs_and_end_offset_i32 + 0,
        mask=active,
        other=0,
    )
    end = tl.load(
        channel_counters_i32 + ch_base + ch_prev_main_q_narcs_and_end_offset_i32 + 1,
        mask=active,
        other=0,
    )
    extra = tl.load(
        channel_counters_i32 + ch_base + ch_prev_main_q_n_extra_prev_tokens_offset_i32,
        mask=active,
        other=0,
    )
    global_offset = tl.load(
        channel_counters_i32 + ch_base + ch_prev_main_q_global_offset_i32,
        mask=active,
        other=0,
    )
    extra_global_offset = tl.load(
        channel_counters_i32 + ch_base + ch_prev_main_q_extra_prev_tokens_global_offset_i32,
        mask=active,
        other=0,
    )
    beam = tl.load(
        channel_counters_f32 + ch_base + ch_prev_beam_offset_i32,
        mask=active,
        other=0.0,
    )
    int_beam = _float_to_ordered_int(beam)

    tl.store(lane_counters_i32 + lane_base + lane_main_q_narcs_and_end_offset_i32 + 0, narcs, mask=active)
    tl.store(lane_counters_i32 + lane_base + lane_main_q_narcs_and_end_offset_i32 + 1, end, mask=active)
    tl.store(lane_counters_i32 + lane_base + lane_main_q_n_extra_prev_tokens_offset_i32, extra, mask=active)
    tl.store(lane_counters_i32 + lane_base + lane_int_beam_offset_i32, int_beam, mask=active)
    tl.store(lane_counters_i32 + lane_base + lane_adaptive_int_beam_with_validity_index_offset_i32 + 0, int_beam, mask=active)
    tl.store(
        lane_counters_i32 + lane_base + lane_adaptive_int_beam_with_validity_index_offset_i32 + 1,
        adaptive_beam_static_segment,
        mask=active,
    )
    tl.store(lane_counters_i32 + lane_base + lane_main_q_global_offset_i32, global_offset, mask=active)
    tl.store(
        lane_counters_i32 + lane_base + lane_main_q_extra_prev_tokens_global_offset_i32,
        extra_global_offset,
        mask=active,
    )


@kaldi_jit(do_not_specialize=[
    "lane_stride_i32", "lane_channel_to_compute_offset_i32",
    "lane_main_q_narcs_and_end_offset_i32",
    "lane_main_q_n_extra_prev_tokens_offset_i32",
    "lane_main_q_global_offset_i32",
    "lane_main_q_extra_prev_tokens_global_offset_i32",
    "lane_int_beam_offset_i32",
    "channel_stride_i32", "ch_prev_main_q_narcs_and_end_offset_i32",
    "ch_prev_main_q_n_extra_prev_tokens_offset_i32",
    "ch_prev_main_q_global_offset_i32",
    "ch_prev_main_q_extra_prev_tokens_global_offset_i32",
    "ch_prev_beam_offset_i32", "nlanes",
])
def save_channels_state_from_lanes_kernel(
    lane_counters_i32,
    lane_stride_i32,
    lane_channel_to_compute_offset_i32,
    lane_main_q_narcs_and_end_offset_i32,
    lane_main_q_n_extra_prev_tokens_offset_i32,
    lane_main_q_global_offset_i32,
    lane_main_q_extra_prev_tokens_global_offset_i32,
    lane_int_beam_offset_i32,
    channel_counters_i32,
    channel_counters_f32,
    channel_stride_i32,
    ch_prev_main_q_narcs_and_end_offset_i32,
    ch_prev_main_q_n_extra_prev_tokens_offset_i32,
    ch_prev_main_q_global_offset_i32,
    ch_prev_main_q_extra_prev_tokens_global_offset_i32,
    ch_prev_beam_offset_i32,
    nlanes,
):
    ilane = tl.program_id(0)
    active = ilane < nlanes
    lane_base = ilane * lane_stride_i32
    ichannel = tl.load(
        lane_counters_i32 + lane_base + lane_channel_to_compute_offset_i32,
        mask=active,
        other=0,
    )
    ch_base = ichannel * channel_stride_i32
    narcs = tl.load(
        lane_counters_i32 + lane_base + lane_main_q_narcs_and_end_offset_i32 + 0,
        mask=active,
        other=0,
    )
    end = tl.load(
        lane_counters_i32 + lane_base + lane_main_q_narcs_and_end_offset_i32 + 1,
        mask=active,
        other=0,
    )
    extra = tl.load(
        lane_counters_i32 + lane_base + lane_main_q_n_extra_prev_tokens_offset_i32,
        mask=active,
        other=0,
    )
    global_offset = tl.load(
        lane_counters_i32 + lane_base + lane_main_q_global_offset_i32,
        mask=active,
        other=0,
    )
    extra_global_offset = tl.load(
        lane_counters_i32 + lane_base + lane_main_q_extra_prev_tokens_global_offset_i32,
        mask=active,
        other=0,
    )
    int_beam = tl.load(
        lane_counters_i32 + lane_base + lane_int_beam_offset_i32,
        mask=active,
        other=0,
    )
    beam = _ordered_int_to_float(int_beam)

    tl.store(channel_counters_i32 + ch_base + ch_prev_main_q_global_offset_i32, global_offset, mask=active)
    tl.store(
        channel_counters_i32 + ch_base + ch_prev_main_q_extra_prev_tokens_global_offset_i32,
        extra_global_offset,
        mask=active,
    )
    tl.store(channel_counters_i32 + ch_base + ch_prev_main_q_narcs_and_end_offset_i32 + 0, narcs, mask=active)
    tl.store(channel_counters_i32 + ch_base + ch_prev_main_q_narcs_and_end_offset_i32 + 1, end, mask=active)
    tl.store(channel_counters_i32 + ch_base + ch_prev_main_q_n_extra_prev_tokens_offset_i32, extra, mask=active)
    tl.store(channel_counters_f32 + ch_base + ch_prev_beam_offset_i32, beam, mask=active)


@kaldi_jit(do_not_specialize=[
    "lane_stride_i32", "lane_main_q_narcs_and_end_offset_i32",
    "lane_main_q_n_emitting_tokens_offset_i32",
    "lane_main_q_n_extra_prev_tokens_offset_i32",
    "lane_main_q_end_lane_offset_i32",
    "lane_main_q_n_emitting_tokens_lane_offset_i32",
    "lane_main_q_n_extra_prev_tokens_lane_offset_i32",
    "nlanes", "BLOCK",
])
def compute_lane_offsets_kernel(
    d_lane_counters_i32,
    h_lane_counters_i32,
    lane_stride_i32,
    lane_main_q_narcs_and_end_offset_i32,
    lane_main_q_n_emitting_tokens_offset_i32,
    lane_main_q_n_extra_prev_tokens_offset_i32,
    lane_main_q_end_lane_offset_i32,
    lane_main_q_n_emitting_tokens_lane_offset_i32,
    lane_main_q_n_extra_prev_tokens_lane_offset_i32,
    nlanes,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    read_mask = offs < nlanes
    write_mask = offs <= nlanes
    base = offs * lane_stride_i32
    main_q_end = tl.load(
        d_lane_counters_i32 + base + lane_main_q_narcs_and_end_offset_i32 + 1,
        mask=read_mask,
        other=0,
    )
    emitting = tl.load(
        d_lane_counters_i32 + base + lane_main_q_n_emitting_tokens_offset_i32,
        mask=read_mask,
        other=0,
    )
    extra = tl.load(
        d_lane_counters_i32 + base + lane_main_q_n_extra_prev_tokens_offset_i32,
        mask=read_mask,
        other=0,
    )
    main_q_prefix = tl.cumsum(main_q_end, 0) - main_q_end
    emitting_prefix = tl.cumsum(emitting, 0) - emitting
    extra_prefix = tl.cumsum(extra, 0) - extra

    tl.store(
        d_lane_counters_i32 + base + lane_main_q_end_lane_offset_i32,
        main_q_prefix,
        mask=write_mask,
    )
    tl.store(
        d_lane_counters_i32 + base + lane_main_q_n_emitting_tokens_lane_offset_i32,
        emitting_prefix,
        mask=write_mask,
    )
    tl.store(
        d_lane_counters_i32 + base + lane_main_q_n_extra_prev_tokens_lane_offset_i32,
        extra_prefix,
        mask=write_mask,
    )
    tl.store(
        h_lane_counters_i32 + base + lane_main_q_end_lane_offset_i32,
        main_q_prefix,
        mask=write_mask,
    )
    tl.store(
        h_lane_counters_i32 + base + lane_main_q_n_emitting_tokens_lane_offset_i32,
        emitting_prefix,
        mask=write_mask,
    )
    tl.store(
        h_lane_counters_i32 + base + lane_main_q_n_extra_prev_tokens_lane_offset_i32,
        extra_prefix,
        mask=write_mask,
    )


@kaldi_jit(do_not_specialize=[
    "src_ncols", "lane_offsets_stride_i32", "nlanes", "max_vec_size",
    "ELEM_WORDS", "BLOCK",
])
def concatenate_lanes_data_kernel(
    src_i32,
    concat_i32,
    lane_offsets,
    src_ncols,
    lane_offsets_stride_i32,
    nlanes,
    max_vec_size,
    ELEM_WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_x = tl.program_id(0)
    ilane = tl.program_id(1)
    idx = pid_x * BLOCK + tl.arange(0, BLOCK)

    beg = tl.load(lane_offsets + ilane * lane_offsets_stride_i32, mask=ilane < nlanes, other=0)
    end = tl.load(lane_offsets + (ilane + 1) * lane_offsets_stride_i32, mask=ilane < nlanes, other=0)
    active = (ilane < nlanes) & (idx < max_vec_size) & (idx < (end - beg))

    src_elem_base = (ilane * src_ncols + idx) * ELEM_WORDS
    dst_elem_base = (beg + idx) * ELEM_WORDS
    for word in tl.static_range(0, ELEM_WORDS):
        val = tl.load(src_i32 + src_elem_base + word, mask=active, other=0)
        tl.store(concat_i32 + dst_elem_base + word, val, mask=active)


def concatenate_lanes_data(
    src_i32,
    concat_i32,
    lane_offsets,
    src_ncols: int,
    lane_offsets_stride_i32: int,
    nlanes: int,
    max_vec_size: int,
    elem_words: int,
):
    src_flat = src_i32.reshape(-1)
    concat_flat = concat_i32.reshape(-1)
    lane_offsets_flat = lane_offsets.reshape(-1)
    for ilane in range(nlanes):
        beg = int(lane_offsets_flat[ilane * lane_offsets_stride_i32].item())
        end = int(lane_offsets_flat[(ilane + 1) * lane_offsets_stride_i32].item())
        count = min(max_vec_size, max(0, end - beg))
        if count == 0:
            continue
        src_base = ilane * src_ncols * elem_words
        dst_base = beg * elem_words
        total_words = count * elem_words
        concat_flat[dst_base:dst_base + total_words].copy_(
            src_flat[src_base:src_base + total_words]
        )


def get_best_cost_step1_step2(
    lane_counters_i32,
    channel_counters_i32,
    main_q_state_and_cost_i32,
    final_costs_f32,
    final_tokens_i32,
    *,
    lane_channel_to_compute_offset_i32: int,
    lane_min_int_cost_and_arg_offset_i32: int,
    lane_n_within_lattice_beam_offset_i32: int,
    lane_has_reached_final_offset_i32: int,
    ch_prev_main_q_narcs_and_end_offset_i32: int,
    ch_prev_main_q_global_offset_i32: int,
    ch_min_with_final_offset_i32: int,
    ch_min_without_final_offset_i32: int,
    final_costs_size: int,
    final_tokens_ncols: int,
    lattice_beam: float,
    fst_zero: float,
    q_limit: int,
    nlanes: int,
    use_final_probs: bool,
):
    lane = lane_counters_i32
    channel = channel_counters_i32
    main_q = main_q_state_and_cost_i32
    final_costs = final_costs_f32
    final_tokens = final_tokens_i32

    for ilane in range(nlanes):
        ichannel = int(lane[ilane, lane_channel_to_compute_offset_i32].item())
        main_q_end = int(channel[ichannel, ch_prev_main_q_narcs_and_end_offset_i32 + 1].item())
        global_offset = int(channel[ichannel, ch_prev_main_q_global_offset_i32].item())
        lane[ilane, lane_n_within_lattice_beam_offset_i32] = 0

        min_without = _INT_MAX
        min_with = _INT_MAX
        for idx in range(min(main_q_end, q_limit)):
            token_i = int(main_q[ichannel, idx, 1].item())
            if token_i < min_without:
                min_without = token_i
            if use_final_probs:
                state = int(main_q[ichannel, idx, 0].item())
                final = float(final_costs[state].item()) if 0 <= state < final_costs_size else float(fst_zero)
                if final != float(fst_zero):
                    with_final = _py_float_to_ordered_int(_py_ordered_int_to_float(token_i) + final)
                    if with_final < min_with:
                        min_with = with_final

        channel[ichannel, ch_min_without_final_offset_i32 + 0] = min_without
        channel[ichannel, ch_min_with_final_offset_i32 + 0] = min_with
        has_reached = min_with != _INT_MAX
        min_cost_to_use = min_with if (use_final_probs and has_reached) else min_without
        lane[ilane, lane_min_int_cost_and_arg_offset_i32 + 0] = min_cost_to_use
        lane[ilane, lane_has_reached_final_offset_i32] = 1 if has_reached else 0
        lattice_cutoff = _py_ordered_int_to_float(min_cost_to_use) + float(lattice_beam)
        lattice_int_cutoff = _py_float_to_ordered_int(lattice_cutoff)

        write_idx = 0
        for idx in range(min(main_q_end, q_limit)):
            token_i = int(main_q[ichannel, idx, 1].item())
            if use_final_probs:
                state = int(main_q[ichannel, idx, 0].item())
                final = float(final_costs[state].item()) if 0 <= state < final_costs_size else float(fst_zero)
                if has_reached:
                    if final != float(fst_zero):
                        token_i = _py_float_to_ordered_int(_py_ordered_int_to_float(token_i) + final)
                    else:
                        token_i = _INT_MAX
            if token_i == min_cost_to_use:
                lane[ilane, lane_min_int_cost_and_arg_offset_i32 + 1] = global_offset + idx
            if token_i < lattice_int_cutoff and write_idx < final_tokens_ncols:
                final_tokens[ilane, write_idx, 0] = global_offset + idx
                final_tokens[ilane, write_idx, 1] = token_i
                write_idx += 1
        lane[ilane, lane_n_within_lattice_beam_offset_i32] = write_idx


def fill_hashmap_with_main_q(
    lane_counters_i32,
    channel_counters_i32,
    main_q_state_and_cost_i32,
    main_q_state_hash_idx,
    main_q_local_idx,
    hashmap_values_i64,
    *,
    lane_stride_i32: int,
    lane_channel_to_compute_offset_i32: int,
    lane_main_q_narcs_and_end_offset_i32: int,
    lane_min_int_cost_offset_i32: int,
    lane_int_cutoff_offset_i32: int,
    lane_prev_arg_min_int_cost_offset_i32: int,
    lane_main_q_global_offset_i32: int,
    channel_stride_i32: int,
    ch_min_without_final_offset_i32: int,
    main_q_state_and_cost_ncols: int,
    main_q_state_hash_idx_ncols: int,
    local_idx_ncols: int,
    hashmap_ncols: int,
    hashmap_capacity: int,
    q_limit: int,
    nlanes: int,
):
    lane = lane_counters_i32
    channel = channel_counters_i32
    main_q = main_q_state_and_cost_i32
    state_hash = main_q_state_hash_idx
    local_idx = main_q_local_idx
    hashmap_i32 = hashmap_values_i64.view(torch.int32).reshape(-1)
    hashmap_i64 = hashmap_values_i64.view(torch.int64).reshape(-1)

    for ilane in range(nlanes):
        ichannel = int(lane[ilane, lane_channel_to_compute_offset_i32].item())
        main_q_end = int(lane[ilane, lane_main_q_narcs_and_end_offset_i32 + 1].item())
        min_int_cost = int(lane[ilane, lane_min_int_cost_offset_i32].item())
        min_cost = _py_ordered_int_to_float(min_int_cost)
        global_offset = int(lane[ilane, lane_main_q_global_offset_i32].item())

        cutoff_i = int(lane[ilane, lane_int_cutoff_offset_i32].item())
        cutoff_rel = _py_ordered_int_to_float(cutoff_i) - min_cost
        lane[ilane, lane_int_cutoff_offset_i32] = _py_float_to_ordered_int(cutoff_rel)

        for idx in range(min(main_q_end, q_limit)):
            state = int(main_q[ichannel, idx, 0].item())
            token_int = int(main_q[ichannel, idx, 1].item())
            is_min = token_int == min_int_cost
            rel_cost = _py_ordered_int_to_float(token_int) - min_cost
            rel_int = _py_float_to_ordered_int(0.0 if is_min else rel_cost)

            out_hash = state % hashmap_capacity
            elem = ilane * hashmap_ncols + out_hash
            i32_base = elem * _HASHMAP_I32_FIELDS
            u64_base = elem * _HASHMAP_U64_FIELDS
            local = int(hashmap_i32[i32_base + 1].item())
            if local == 0:
                hashmap_i32[i32_base + 0] = state
            hashmap_i32[i32_base + 1] = local + 1
            # Mirror the kernel's SIGNED int32 atomic min on the sign-flipped
            # high word of u64[1] (the native atomicMinULL argmin semantics);
            # the low word is left untouched for emitting_preprocess_step1's
            # representative claim. The comparison uses the signed 32-bit
            # interpretation, exactly like the kernel's atomic_min, so any
            # pre-existing slot content (including the all-ones sentinel and
            # raw legacy values) is handled identically.
            cur = int(hashmap_i64[u64_base + 1].item()) & 0xFFFFFFFFFFFFFFFF
            cur_hi = cur >> 32
            word = (int(rel_int) & 0xFFFFFFFF) ^ 0x80000000
            cur_hi_s = cur_hi - (1 << 32) if cur_hi >= (1 << 31) else cur_hi
            word_s = word - (1 << 32) if word >= (1 << 31) else word
            new_hi = min(cur_hi_s, word_s) & 0xFFFFFFFF
            pack = (new_hi << 32) | (cur & 0xFFFFFFFF)
            if pack >= (1 << 63):
                pack -= (1 << 64)
            hashmap_i64[u64_base + 1] = pack

            local_idx[ilane, idx] = local
            main_q[ichannel, idx, 1] = rel_int
            state_hash[ilane, idx] = out_hash

            if is_min:
                channel[ichannel, ch_min_without_final_offset_i32 + 0] = _py_float_to_ordered_int(0.0)
                channel[ichannel, ch_min_without_final_offset_i32 + 1] = global_offset + idx
                lane[ilane, lane_prev_arg_min_int_cost_offset_i32] = idx


@kaldi_jit(do_not_specialize=[
    "lane_stride_i32", "lane_min_int_cost_and_arg_offset_i32",
    "lane_n_within_lattice_beam_offset_i32",
    "lane_has_reached_final_offset_i32", "nlanes",
])
def get_best_cost_step3_kernel(
    d_lane_counters_i32,
    h_lane_counters_i32,
    lane_stride_i32,
    lane_min_int_cost_and_arg_offset_i32,
    lane_n_within_lattice_beam_offset_i32,
    lane_has_reached_final_offset_i32,
    nlanes,
):
    ilane = tl.program_id(0)
    active = ilane < nlanes
    base = ilane * lane_stride_i32
    min_cost = tl.load(
        d_lane_counters_i32 + base + lane_min_int_cost_and_arg_offset_i32 + 0,
        mask=active,
        other=0,
    )
    arg = tl.load(
        d_lane_counters_i32 + base + lane_min_int_cost_and_arg_offset_i32 + 1,
        mask=active,
        other=0,
    )
    n_within = tl.load(
        d_lane_counters_i32 + base + lane_n_within_lattice_beam_offset_i32,
        mask=active,
        other=0,
    )
    reached = tl.load(
        d_lane_counters_i32 + base + lane_has_reached_final_offset_i32,
        mask=active,
        other=0,
    )
    tl.store(h_lane_counters_i32 + base + lane_min_int_cost_and_arg_offset_i32 + 0, min_cost, mask=active)
    tl.store(h_lane_counters_i32 + base + lane_min_int_cost_and_arg_offset_i32 + 1, arg, mask=active)
    tl.store(h_lane_counters_i32 + base + lane_n_within_lattice_beam_offset_i32, n_within, mask=active)
    tl.store(h_lane_counters_i32 + base + lane_has_reached_final_offset_i32, reached, mask=active)


@kaldi_jit(do_not_specialize=[
    "lane_stride_i32", "lane_channel_to_compute_offset_i32",
    "lane_post_expand_aux_q_end_offset_i32", "lane_main_q_narcs_and_end_offset_i32",
    "lane_compute_max_active_offset_bytes", "lane_min_histo_cost_offset_i32",
    "lane_max_histo_cost_offset_i32", "lane_histo_bin_width_offset_i32",
    "channel_main_q_state_and_cost_ncols", "aux_q_state_and_cost_ncols",
    "histograms_ncols", "max_active", "q_limit", "nlanes", "USE_AUX_Q", "BLOCK",
])
def compute_costs_histogram_kernel(
    lane_counters_i32,
    lane_counters_u8,
    channel_main_q_state_and_cost_i32,
    aux_q_state_and_cost_i32,
    histograms_i32,
    lane_stride_i32,
    lane_channel_to_compute_offset_i32,
    lane_post_expand_aux_q_end_offset_i32,
    lane_main_q_narcs_and_end_offset_i32,
    lane_compute_max_active_offset_bytes,
    lane_min_histo_cost_offset_i32,
    lane_max_histo_cost_offset_i32,
    lane_histo_bin_width_offset_i32,
    channel_main_q_state_and_cost_ncols,
    aux_q_state_and_cost_ncols,
    histograms_ncols,
    max_active,
    q_limit,
    nlanes,
    USE_AUX_Q: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_x = tl.program_id(0)
    ilane = tl.program_id(1)
    idx = pid_x * BLOCK + tl.arange(0, BLOCK)
    active_lane = ilane < nlanes
    lane_base = ilane * lane_stride_i32
    q_end = tl.load(
        lane_counters_i32 + lane_base + lane_post_expand_aux_q_end_offset_i32,
        mask=active_lane,
        other=0,
    )
    if not USE_AUX_Q:
        q_end = tl.load(
            lane_counters_i32 + lane_base + lane_main_q_narcs_and_end_offset_i32 + 1,
            mask=active_lane,
            other=0,
        )
    compute_flag = tl.load(
        lane_counters_u8 + ilane * lane_stride_i32 * 4 + lane_compute_max_active_offset_bytes,
        mask=active_lane,
        other=0,
    )
    should_compute = (compute_flag != 0) | (q_end > max_active)
    tl.store(
        lane_counters_u8 + ilane * lane_stride_i32 * 4 + lane_compute_max_active_offset_bytes,
        1,
        mask=active_lane & (compute_flag == 0) & (q_end > max_active),
    )

    mask = active_lane & should_compute & (idx < q_end) & (idx < q_limit)
    min_histo = tl.load(
        lane_counters_i32 + lane_base + lane_min_histo_cost_offset_i32,
        mask=active_lane,
        other=0,
    )
    max_histo = tl.load(
        lane_counters_i32 + lane_base + lane_max_histo_cost_offset_i32,
        mask=active_lane,
        other=0,
    )
    bin_width = tl.load(
        lane_counters_i32 + lane_base + lane_histo_bin_width_offset_i32,
        mask=active_lane,
        other=1,
    )
    min_histo_f = _int_bits_to_float(min_histo)
    max_histo_f = _int_bits_to_float(max_histo)
    bin_width_f = _int_bits_to_float(bin_width)

    if USE_AUX_Q:
        cost_i = tl.load(
            aux_q_state_and_cost_i32 + (ilane * aux_q_state_and_cost_ncols + idx) * 2 + 1,
            mask=mask,
            other=_INT_MAX,
        )
    else:
        ichannel = tl.load(
            lane_counters_i32 + lane_base + lane_channel_to_compute_offset_i32,
            mask=active_lane,
            other=0,
        )
        cost_i = tl.load(
            channel_main_q_state_and_cost_i32 + (ichannel * channel_main_q_state_and_cost_ncols + idx) * 2 + 1,
            mask=mask,
            other=_INT_MAX,
        )
    cost = _ordered_int_to_float(cost_i)
    extra = cost - min_histo_f
    bin_f = extra / bin_width_f
    bin_i = tl.cast(tl.floor(bin_f), tl.int32) + 1
    bin_i = tl.where(extra <= 0.0, 0, bin_i)
    bin_i = tl.where(extra < max_histo_f, bin_i, _HISTO_NBINS)
    valid_bin = mask & (bin_i < _HISTO_NBINS)
    tl.atomic_add(histograms_i32 + ilane * histograms_ncols + bin_i, 1, sem="relaxed", mask=valid_bin)


@kaldi_jit(do_not_specialize=[
    "lane_stride_i32", "lane_compute_max_active_offset_bytes",
    "lane_int_beam_offset_i32", "lane_adaptive_int_beam_with_validity_index_offset_i32",
    "lane_int_cutoff_offset_i32", "lane_min_int_cost_offset_i32",
    "lane_min_histo_cost_offset_i32", "lane_histo_bin_width_offset_i32",
    "histograms_ncols", "max_active", "nlanes", "BLOCK",
])
def update_beam_using_histogram_kernel(
    lane_counters_i32,
    lane_counters_u8,
    histograms_i32,
    lane_stride_i32,
    lane_compute_max_active_offset_bytes,
    lane_int_beam_offset_i32,
    lane_adaptive_int_beam_with_validity_index_offset_i32,
    lane_int_cutoff_offset_i32,
    lane_min_int_cost_offset_i32,
    lane_min_histo_cost_offset_i32,
    lane_histo_bin_width_offset_i32,
    histograms_ncols,
    max_active,
    nlanes,
    BLOCK: tl.constexpr,
):
    ilane = tl.program_id(0)
    bins = tl.arange(0, BLOCK)
    active_lane = ilane < nlanes
    lane_base = ilane * lane_stride_i32
    compute_flag = tl.load(
        lane_counters_u8 + ilane * lane_stride_i32 * 4 + lane_compute_max_active_offset_bytes,
        mask=active_lane,
        other=0,
    )
    hist = tl.load(
        histograms_i32 + ilane * histograms_ncols + bins,
        mask=active_lane & (bins < _HISTO_NBINS),
        other=0,
    )
    prefix = tl.cumsum(hist, 0) - hist
    hit = (compute_flag != 0) & (bins < _HISTO_NBINS) & (prefix < max_active) & ((prefix + hist) >= max_active)

    min_int_cost = tl.load(
        lane_counters_i32 + lane_base + lane_min_int_cost_offset_i32,
        mask=active_lane,
        other=0,
    )
    min_histo = tl.load(
        lane_counters_i32 + lane_base + lane_min_histo_cost_offset_i32,
        mask=active_lane,
        other=0,
    )
    bin_width = tl.load(
        lane_counters_i32 + lane_base + lane_histo_bin_width_offset_i32,
        mask=active_lane,
        other=0,
    )
    current_min = _ordered_int_to_float(min_int_cost)
    min_histo_f = _int_bits_to_float(min_histo)
    bin_width_f = _int_bits_to_float(bin_width)
    new_beam = (min_histo_f - current_min) + bin_width_f * tl.cast(bins, tl.float32)
    new_int_beam = _float_to_ordered_int(new_beam)
    new_int_cutoff = _float_to_ordered_int(current_min + new_beam)
    any_hit = tl.sum(tl.where(hit, 1, 0), 0) > 0
    selected_beam = tl.min(tl.where(hit, new_int_beam, _INT_MAX), 0)
    selected_cutoff = tl.min(tl.where(hit, new_int_cutoff, _INT_MAX), 0)
    tl.store(lane_counters_i32 + lane_base + lane_int_beam_offset_i32, selected_beam, mask=active_lane & any_hit)
    tl.store(
        lane_counters_i32 + lane_base + lane_adaptive_int_beam_with_validity_index_offset_i32 + 0,
        selected_beam,
        mask=active_lane & any_hit,
    )
    tl.store(lane_counters_i32 + lane_base + lane_int_cutoff_offset_i32, selected_cutoff, mask=active_lane & any_hit)


@kaldi_jit(do_not_specialize=[
    "lane_stride_i32", "lane_channel_to_compute_offset_i32",
    "lane_n_within_lattice_beam_offset_i32",
    "channel_stride_i32", "ch_prev_main_q_narcs_and_end_offset_i32",
    "ch_min_with_final_offset_i32", "ch_min_without_final_offset_i32",
    "main_q_state_and_cost_ncols", "final_costs_size",
    "q_limit", "nlanes", "USE_FINAL_PROBS", "BLOCK",
])
def get_best_cost_step1_kernel(
    lane_counters_i32,
    channel_counters_i32,
    channel_counters_i64,
    main_q_state_and_cost_i32,
    final_costs_f32,
    lane_stride_i32,
    lane_channel_to_compute_offset_i32,
    lane_n_within_lattice_beam_offset_i32,
    channel_stride_i32,
    ch_prev_main_q_narcs_and_end_offset_i32,
    ch_min_with_final_offset_i32,
    ch_min_without_final_offset_i32,
    main_q_state_and_cost_ncols,
    final_costs_size,
    fst_zero,
    q_limit,
    nlanes,
    USE_FINAL_PROBS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_x = tl.program_id(0)
    ilane = tl.program_id(1)
    idx = pid_x * BLOCK + tl.arange(0, BLOCK)
    active_lane = ilane < nlanes
    lane_base = ilane * lane_stride_i32
    ichannel = tl.load(lane_counters_i32 + lane_base + lane_channel_to_compute_offset_i32, mask=active_lane, other=0)
    ch_base = ichannel * channel_stride_i32
    main_q_end = tl.load(
        channel_counters_i32 + ch_base + ch_prev_main_q_narcs_and_end_offset_i32 + 1,
        mask=active_lane,
        other=0,
    )
    if pid_x == 0:
        tl.store(lane_counters_i32 + lane_base + lane_n_within_lattice_beam_offset_i32, 0, mask=active_lane)
    active = active_lane & (idx < main_q_end) & (idx < q_limit)
    state = tl.load(
        main_q_state_and_cost_i32 + (ichannel * main_q_state_and_cost_ncols + idx) * 2 + 0,
        mask=active,
        other=0,
    )
    token_int_cost = tl.load(
        main_q_state_and_cost_i32 + (ichannel * main_q_state_and_cost_ncols + idx) * 2 + 1,
        mask=active,
        other=_INT_MAX,
    )
    min_wo = tl.min(tl.where(active, token_int_cost, _INT_MAX), 0)
    tl.atomic_min(
        channel_counters_i32 + ch_base + ch_min_without_final_offset_i32 + 0 + idx * 0,
        min_wo,
        sem="relaxed",
        mask=active_lane & active,
    )
    if USE_FINAL_PROBS:
        final_cost = tl.load(final_costs_f32 + state, mask=active & (state >= 0) & (state < final_costs_size), other=fst_zero)
        token_cost = _ordered_int_to_float(token_int_cost)
        token_final_i = _float_to_ordered_int(token_cost + final_cost)
        has_final = final_cost != fst_zero
        min_w = tl.min(tl.where(active & has_final, token_final_i, _INT_MAX), 0)
        tl.atomic_min(
            channel_counters_i32 + ch_base + ch_min_with_final_offset_i32 + 0 + idx * 0,
            min_w,
            sem="relaxed",
            mask=active_lane & active & has_final,
        )


@kaldi_jit(do_not_specialize=[
    "lane_stride_i32", "lane_channel_to_compute_offset_i32",
    "lane_min_int_cost_and_arg_offset_i32", "lane_n_within_lattice_beam_offset_i32",
    "lane_has_reached_final_offset_i32",
    "channel_stride_i32", "ch_prev_main_q_narcs_and_end_offset_i32",
    "ch_prev_main_q_global_offset_i32", "ch_min_with_final_offset_i32",
    "ch_min_without_final_offset_i32", "main_q_state_and_cost_ncols",
    "final_tokens_ncols", "final_costs_size", "q_limit", "nlanes",
    "USE_FINAL_PROBS", "BLOCK",
])
def get_best_cost_step2_kernel(
    lane_counters_i32,
    channel_counters_i32,
    channel_counters_i64,
    main_q_state_and_cost_i32,
    final_costs_f32,
    final_tokens_i32,
    lane_stride_i32,
    lane_channel_to_compute_offset_i32,
    lane_min_int_cost_and_arg_offset_i32,
    lane_n_within_lattice_beam_offset_i32,
    lane_has_reached_final_offset_i32,
    channel_stride_i32,
    ch_prev_main_q_narcs_and_end_offset_i32,
    ch_prev_main_q_global_offset_i32,
    ch_min_with_final_offset_i32,
    ch_min_without_final_offset_i32,
    main_q_state_and_cost_ncols,
    final_tokens_ncols,
    final_costs_size,
    lattice_beam,
    fst_zero,
    q_limit,
    nlanes,
    USE_FINAL_PROBS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_x = tl.program_id(0)
    ilane = tl.program_id(1)
    idx = pid_x * BLOCK + tl.arange(0, BLOCK)
    active_lane = ilane < nlanes
    lane_base = ilane * lane_stride_i32
    ichannel = tl.load(lane_counters_i32 + lane_base + lane_channel_to_compute_offset_i32, mask=active_lane, other=0)
    ch_base = ichannel * channel_stride_i32
    main_q_end = tl.load(channel_counters_i32 + ch_base + ch_prev_main_q_narcs_and_end_offset_i32 + 1, mask=active_lane, other=0)
    global_offset = tl.load(channel_counters_i32 + ch_base + ch_prev_main_q_global_offset_i32, mask=active_lane, other=0)
    min_with = tl.load(channel_counters_i32 + ch_base + ch_min_with_final_offset_i32 + 0, mask=active_lane, other=_INT_MAX)
    min_without = tl.load(channel_counters_i32 + ch_base + ch_min_without_final_offset_i32 + 0, mask=active_lane, other=_INT_MAX)
    has_reached_final = min_with != _INT_MAX
    compute_final = has_reached_final
    if not USE_FINAL_PROBS:
        compute_final = False
    min_cost_to_use = tl.where(compute_final, min_with, min_without)
    lattice_cutoff = _ordered_int_to_float(min_cost_to_use) + lattice_beam
    lattice_int_cutoff = _float_to_ordered_int(lattice_cutoff)
    if pid_x == 0:
        tl.store(lane_counters_i32 + lane_base + lane_min_int_cost_and_arg_offset_i32 + 0, min_cost_to_use, mask=active_lane)
        tl.store(lane_counters_i32 + lane_base + lane_has_reached_final_offset_i32, tl.cast(has_reached_final, tl.int32), mask=active_lane)

    active = active_lane & (idx < main_q_end) & (idx < q_limit)
    state = tl.load(main_q_state_and_cost_i32 + (ichannel * main_q_state_and_cost_ncols + idx) * 2 + 0, mask=active, other=0)
    token_int_cost = tl.load(
        main_q_state_and_cost_i32 + (ichannel * main_q_state_and_cost_ncols + idx) * 2 + 1,
        mask=active,
        other=_INT_MAX,
    )
    if USE_FINAL_PROBS:
        final_cost = tl.load(final_costs_f32 + state, mask=active & (state >= 0) & (state < final_costs_size), other=fst_zero)
        token_cost = _ordered_int_to_float(token_int_cost)
        with_final = _float_to_ordered_int(token_cost + final_cost)
        token_int_cost = tl.where(compute_final & (final_cost != fst_zero), with_final, token_int_cost)
        token_int_cost = tl.where(compute_final & (final_cost == fst_zero), _INT_MAX, token_int_cost)
    tl.store(
        lane_counters_i32 + lane_base + lane_min_int_cost_and_arg_offset_i32 + 1 + idx * 0,
        global_offset + idx,
        mask=active & (token_int_cost == min_cost_to_use),
    )
    keep = active & (token_int_cost < lattice_int_cutoff)
    write_idx = tl.atomic_add(
        lane_counters_i32 + lane_base + lane_n_within_lattice_beam_offset_i32 + idx * 0,
        1,
        sem="relaxed",
        mask=keep,
    )
    tl.store(final_tokens_i32 + (ilane * final_tokens_ncols + write_idx) * 2 + 0, global_offset + idx, mask=keep)
    tl.store(final_tokens_i32 + (ilane * final_tokens_ncols + write_idx) * 2 + 1, token_int_cost, mask=keep)


@kaldi_jit(do_not_specialize=[
    "lane_stride_i32", "lane_channel_to_compute_offset_i32",
    "lane_main_q_narcs_and_end_offset_i32", "lane_min_int_cost_offset_i32",
    "lane_int_cutoff_offset_i32", "lane_prev_arg_min_int_cost_offset_i32",
    "lane_main_q_global_offset_i32",
    "channel_stride_i32", "ch_min_without_final_offset_i32",
    "main_q_state_and_cost_ncols", "main_q_state_hash_idx_ncols",
    "local_idx_ncols", "hashmap_ncols", "hashmap_capacity",
    "q_limit", "nlanes", "BLOCK",
])
def fill_hashmap_with_main_q_kernel(
    lane_counters_i32,
    channel_counters_i32,
    main_q_state_and_cost_i32,
    main_q_state_hash_idx,
    main_q_local_idx,
    hashmap_values_i32,
    hashmap_values_u64,
    lane_stride_i32,
    lane_channel_to_compute_offset_i32,
    lane_main_q_narcs_and_end_offset_i32,
    lane_min_int_cost_offset_i32,
    lane_int_cutoff_offset_i32,
    lane_prev_arg_min_int_cost_offset_i32,
    lane_main_q_global_offset_i32,
    channel_stride_i32,
    ch_min_without_final_offset_i32,
    main_q_state_and_cost_ncols,
    main_q_state_hash_idx_ncols,
    local_idx_ncols,
    hashmap_ncols,
    hashmap_capacity,
    q_limit,
    nlanes,
    BLOCK: tl.constexpr,
):
    pid_x = tl.program_id(0)
    ilane = tl.program_id(1)
    idx = pid_x * BLOCK + tl.arange(0, BLOCK)
    active_lane = ilane < nlanes
    lane_base = ilane * lane_stride_i32
    ichannel = tl.load(lane_counters_i32 + lane_base + lane_channel_to_compute_offset_i32, mask=active_lane, other=0)
    main_q_end = tl.load(lane_counters_i32 + lane_base + lane_main_q_narcs_and_end_offset_i32 + 1, mask=active_lane, other=0)
    min_int_cost = tl.load(lane_counters_i32 + lane_base + lane_min_int_cost_offset_i32, mask=active_lane, other=_INT_MAX)
    min_cost = _ordered_int_to_float(min_int_cost)
    global_offset = tl.load(lane_counters_i32 + lane_base + lane_main_q_global_offset_i32, mask=active_lane, other=0)
    active = active_lane & (idx < main_q_end) & (idx < q_limit)
    state = tl.load(main_q_state_and_cost_i32 + (ichannel * main_q_state_and_cost_ncols + idx) * 2 + 0, mask=active, other=0)
    token_int = tl.load(main_q_state_and_cost_i32 + (ichannel * main_q_state_and_cost_ncols + idx) * 2 + 1, mask=active, other=_INT_MAX)
    is_min = token_int == min_int_cost
    rel_cost = _ordered_int_to_float(token_int) - min_cost
    rel_int = tl.where(is_min, _float_to_ordered_int(0.0), _float_to_ordered_int(rel_cost))
    if pid_x == 0:
        cutoff_i = tl.load(lane_counters_i32 + lane_base + lane_int_cutoff_offset_i32, mask=active_lane, other=_INT_MAX)
        cutoff_rel = _ordered_int_to_float(cutoff_i) - min_cost
        tl.store(lane_counters_i32 + lane_base + lane_int_cutoff_offset_i32, _float_to_ordered_int(cutoff_rel), mask=active_lane)

    out_hash = state % hashmap_capacity
    elem = ilane * hashmap_ncols + out_hash
    tl.store(hashmap_values_i32 + elem * _HASHMAP_I32_FIELDS + 0, state, mask=active)
    local = tl.atomic_add(hashmap_values_i32 + elem * _HASHMAP_I32_FIELDS + 1, 1, sem="relaxed", mask=active)
    # Native hashmap_insert_or_aggregate aggregates the duplicates of one
    # FST state with atomicMinULL on the packed (min_cost << 32 | arg), so
    # the state's representative is a minimum-cost token. The previous
    # plain u64 store here let the LAST writer win, which made the
    # backtrack in GetBestPredecessor follow a parallel high-weight arc
    # while the token costs stayed correct (best-path checksum defect).
    # Triton backends have no portable 64-bit atomic min, so the argmin is
    # split into two 32-bit atomics: a min on the high word of u64[1] plus
    # a claim counter on the low word, consumed by
    # emitting_preprocess_step1 to elect one unique representative among
    # the min-cost tokens. The min runs on SIGN-FLIPPED words with a plain
    # SIGNED int32 atomic_min: relative costs are non-negative ordered
    # ints, so flipping the sign bit maps them into the negative int32
    # half while the all-ones clear sentinel becomes the largest value and
    # therefore never wins the aggregation. This keeps every operation in
    # int32 - the first attempt used a bitcast uint32 pointer view and an
    # unsigned atomic min, which the Ascend backend cannot lower
    # ('hivm.hir.vcast' op ... cast uint32_t_to_half_rintmode).
    tl.atomic_min(
        hashmap_values_i32 + elem * _HASHMAP_I32_FIELDS + 3,
        rel_int ^ _SIGN_FLIP,
        sem="relaxed",
        mask=active,
    )
    tl.store(main_q_local_idx + ilane * local_idx_ncols + idx, local, mask=active)
    tl.store(main_q_state_and_cost_i32 + (ichannel * main_q_state_and_cost_ncols + idx) * 2 + 1, rel_int, mask=active)
    tl.store(main_q_state_hash_idx + ilane * main_q_state_hash_idx_ncols + idx, _set_fst_state_hash_index(out_hash, False), mask=active)
    ch_base = ichannel * channel_stride_i32
    tl.store(channel_counters_i32 + ch_base + ch_min_without_final_offset_i32 + 0 + idx * 0, _float_to_ordered_int(0.0), mask=active & is_min)
    tl.store(channel_counters_i32 + ch_base + ch_min_without_final_offset_i32 + 1 + idx * 0, global_offset + idx, mask=active & is_min)
    tl.store(lane_counters_i32 + lane_base + lane_prev_arg_min_int_cost_offset_i32 + idx * 0, idx, mask=active & is_min)


@kaldi_jit(do_not_specialize=[
    "lane_stride_i32", "lane_channel_to_compute_offset_i32",
    "lane_main_q_narcs_and_end_offset_i32", "lane_int_cutoff_offset_i32",
    "lane_int_relative_cost_offset_i32",
    "main_q_state_and_cost_ncols", "main_q_arc_offsets_ncols",
    "degrees_prefix_ncols", "extra_prefix_ncols", "block_sums_ncols",
    "state_hash_ncols", "hashmap_ncols", "arc_offsets_size",
    "final_costs_size", "q_limit", "nlanes", "BLOCK",
])
def emitting_preprocess_step1_kernel(
    lane_counters_i32,
    main_q_state_and_cost_i32,
    main_q_arc_offsets,
    main_q_degrees_prefix_sum,
    main_q_extra_prev_tokens_prefix_sum,
    main_q_block_sums_prefix_sum_i32,
    main_q_state_hash_idx,
    hashmap_values_i32,
    hashmap_values_u64,
    arc_e_offsets,
    final_costs_f32,
    lane_stride_i32,
    lane_channel_to_compute_offset_i32,
    lane_main_q_narcs_and_end_offset_i32,
    lane_int_cutoff_offset_i32,
    lane_int_relative_cost_offset_i32,
    main_q_state_and_cost_ncols,
    main_q_arc_offsets_ncols,
    degrees_prefix_ncols,
    extra_prefix_ncols,
    block_sums_ncols,
    state_hash_ncols,
    hashmap_ncols,
    arc_offsets_size,
    final_costs_size,
    fst_zero,
    q_limit,
    nlanes,
    BLOCK: tl.constexpr,
):
    pid_x = tl.program_id(0)
    ilane = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    idx = pid_x * BLOCK + offs
    active_lane = ilane < nlanes
    lane_base = ilane * lane_stride_i32
    ichannel = tl.load(lane_counters_i32 + lane_base + lane_channel_to_compute_offset_i32, mask=active_lane, other=0)
    main_q_end = tl.load(lane_counters_i32 + lane_base + lane_main_q_narcs_and_end_offset_i32 + 1, mask=active_lane, other=0)
    int_cutoff = tl.load(lane_counters_i32 + lane_base + lane_int_cutoff_offset_i32, mask=active_lane, other=_INT_MAX)
    active = active_lane & (idx < main_q_end) & (idx < q_limit)
    state = tl.load(main_q_state_and_cost_i32 + (ichannel * main_q_state_and_cost_ncols + idx) * 2 + 0, mask=active, other=0)
    token_int = tl.load(main_q_state_and_cost_i32 + (ichannel * main_q_state_and_cost_ncols + idx) * 2 + 1, mask=active, other=_INT_MAX)
    encoded = tl.load(main_q_state_hash_idx + ilane * state_hash_ncols + idx, mask=active, other=0)
    hash_idx, _ = _get_fst_state_hash_index(encoded)
    h_elem = ilane * hashmap_ncols + hash_idx
    count = tl.load(hashmap_values_i32 + h_elem * _HASHMAP_I32_FIELDS + 1, mask=active, other=0)
    # Representative election for a duplicated FST state. The high word of
    # u64[1] holds the state's final minimum cost (fill_hashmap's atomic
    # min), so only min-cost tokens are eligible.
    # The live decoder flow stores that minimum sign-flipped (top bit set,
    # see fill_hashmap_with_main_q_kernel); committed shared-baseline
    # fixtures store the raw ordered int (top bit clear). Exactly one of
    # the two encodings can equal a non-negative token cost, so both are
    # accepted and the CUDA baseline stays replayable.
    # Live flow: the low word still holds the -1 clear/init sentinel (fill
    # does not write it), and the first eligible token to claim it (atomic
    # add of -1 returning the sentinel) becomes the state's unique
    # representative - the argmin semantics of the native atomicMinULL
    # aggregation. The claim keeps the word negative so later readers can
    # never mistake it for the legacy format. Legacy fixtures instead
    # record the representative token index in the low word (old pack
    # format); those inputs elect the recorded token directly.
    slot_word = tl.load(hashmap_values_i32 + h_elem * _HASHMAP_I32_FIELDS + 3, mask=active, other=_INT_MAX)
    slot_min = tl.where(slot_word < 0, slot_word ^ _SIGN_FLIP, slot_word)
    is_min_cost = active & (token_int == slot_min)
    low_word = hashmap_values_i32 + h_elem * _HASHMAP_I32_FIELDS + 2
    legacy_arg = tl.load(low_word, mask=active, other=0)
    claim = tl.atomic_add(low_word, -1, sem="relaxed", mask=is_min_cost & (legacy_arg == -1))
    representative = tl.where(
        legacy_arg == -1,
        is_min_cost & (claim == -1),
        is_min_cost & (idx == legacy_arg),
    )
    start = tl.load(arc_e_offsets + state, mask=representative & (token_int < int_cutoff) & (state >= 0) & ((state + 1) < arc_offsets_size), other=0)
    end = tl.load(arc_e_offsets + state + 1, mask=representative & (token_int < int_cutoff) & (state >= 0) & ((state + 1) < arc_offsets_size), other=0)
    degree = tl.where(representative & (token_int < int_cutoff), end - start, 0)
    extra_n = tl.where(representative & (count > 1), count, 0)
    deg_prefix = tl.cumsum(degree, 0) - degree
    extra_prefix = tl.cumsum(extra_n, 0) - extra_n
    tl.store(main_q_arc_offsets + ichannel * main_q_arc_offsets_ncols + idx, start, mask=representative & (token_int < int_cutoff))
    tl.store(main_q_degrees_prefix_sum + ichannel * degrees_prefix_ncols + idx, deg_prefix, mask=active)
    tl.store(main_q_extra_prev_tokens_prefix_sum + ilane * extra_prefix_ncols + idx, extra_prefix, mask=active)
    tl.store(main_q_state_hash_idx + ilane * state_hash_ncols + idx, _set_fst_state_hash_index(hash_idx, representative), mask=active)

    final_cost = tl.load(final_costs_f32 + state, mask=representative & (token_int < int_cutoff) & (state >= 0) & (state < final_costs_size), other=fst_zero)
    final_i = _float_to_ordered_int(_ordered_int_to_float(token_int) + final_cost)
    final_mask = representative & (final_cost != fst_zero)
    block_final_rel = tl.min(tl.where(final_mask, final_i, _INT_MAX), 0)
    tl.atomic_min(
        lane_counters_i32 + lane_base + lane_int_relative_cost_offset_i32,
        block_final_rel,
        sem="relaxed",
        mask=active_lane & (block_final_rel != _INT_MAX),
    )

    tile_valid = pid_x < block_sums_ncols
    block_degree_total = tl.max(tl.where(offs == (BLOCK - 1), deg_prefix + degree, 0), 0)
    block_extra_total = tl.max(tl.where(offs == (BLOCK - 1), extra_prefix + extra_n, 0), 0)
    tl.store(
        main_q_block_sums_prefix_sum_i32 + (ilane * block_sums_ncols + pid_x) * 2 + 0,
        block_degree_total,
        mask=active_lane & tile_valid,
    )
    tl.store(
        main_q_block_sums_prefix_sum_i32 + (ilane * block_sums_ncols + pid_x) * 2 + 1,
        block_extra_total,
        mask=active_lane & tile_valid,
    )


@kaldi_jit(do_not_specialize=[
    "lane_stride_i32", "lane_main_q_narcs_and_end_offset_i32",
    "lane_main_q_n_extra_prev_tokens_offset_i32", "block_sums_ncols",
    "nlanes", "BLOCK",
])
def emitting_preprocess_step2_kernel(
    lane_counters_i32,
    main_q_block_sums_prefix_sum_i32,
    lane_stride_i32,
    lane_main_q_narcs_and_end_offset_i32,
    lane_main_q_n_extra_prev_tokens_offset_i32,
    block_sums_ncols,
    nlanes,
    BLOCK: tl.constexpr,
):
    ilane = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    active_lane = ilane < nlanes
    lane_base = ilane * lane_stride_i32
    main_q_end = tl.load(lane_counters_i32 + lane_base + lane_main_q_narcs_and_end_offset_i32 + 1, mask=active_lane, other=0)
    ntiles = tl.cdiv(main_q_end, 256)
    active = active_lane & (offs < ntiles) & (offs < block_sums_ncols)
    # Ascend triton's InterleaveStatusWithMaskOptimization pass aborts
    # lowering this kernel when masked loads/stores surround the tl.cumsum
    # chain (triton-adapter-opt MLIR assertion, BLOCK > 1). The previous
    # mitigation - a BLOCK=1 specialization in the Ascend AOT adapter -
    # silently dropped every tile except tile 0 and never wrote the lane
    # counters, so lanes with > 256 tokens got wrong narcs/n_extra totals.
    # Keep the cumsum chain mask-free instead: clamp all addresses into the
    # block_sums row (offs_c), materialize the active mask on the values
    # with tl.where, and write inactive lanes back unchanged. Semantics are
    # identical to the masked-load/store version.
    offs_c = tl.minimum(offs, block_sums_ncols - 1)
    raw_x = tl.load(main_q_block_sums_prefix_sum_i32 + (ilane * block_sums_ncols + offs_c) * 2 + 0)
    raw_y = tl.load(main_q_block_sums_prefix_sum_i32 + (ilane * block_sums_ncols + offs_c) * 2 + 1)
    val_x = tl.where(active, raw_x, 0)
    val_y = tl.where(active, raw_y, 0)
    pref_x = tl.cumsum(val_x, 0) - val_x
    pref_y = tl.cumsum(val_y, 0) - val_y
    tl.store(main_q_block_sums_prefix_sum_i32 + (ilane * block_sums_ncols + offs_c) * 2 + 0, tl.where(active, pref_x, raw_x))
    tl.store(main_q_block_sums_prefix_sum_i32 + (ilane * block_sums_ncols + offs_c) * 2 + 1, tl.where(active, pref_y, raw_y))
    # total over active tiles; pref + val at the last active tile equals the
    # inclusive cumsum, i.e. the sum of all active values
    total_x = tl.sum(val_x, 0)
    total_y = tl.sum(val_y, 0)
    last = active & (offs == (ntiles - 1))
    if tl.sum(tl.where(last, 1, 0), 0) > 0:
        tl.store(lane_counters_i32 + lane_base + lane_main_q_narcs_and_end_offset_i32 + 0, total_x)
        tl.store(lane_counters_i32 + lane_base + lane_main_q_n_extra_prev_tokens_offset_i32, total_y)


@kaldi_jit(do_not_specialize=[
    "lane_stride_i32", "lane_channel_to_compute_offset_i32",
    "lane_main_q_narcs_and_end_offset_i32",
    "degrees_prefix_ncols", "extra_prefix_ncols", "block_sums_ncols",
    "state_hash_ncols", "hashmap_ncols", "q_limit", "nlanes", "BLOCK",
])
def emitting_preprocess_step3_kernel(
    lane_counters_i32,
    main_q_degrees_prefix_sum,
    main_q_extra_prev_tokens_prefix_sum,
    main_q_block_sums_prefix_sum_i32,
    main_q_state_hash_idx,
    hashmap_values_u64,
    lane_stride_i32,
    lane_channel_to_compute_offset_i32,
    lane_main_q_narcs_and_end_offset_i32,
    degrees_prefix_ncols,
    extra_prefix_ncols,
    block_sums_ncols,
    state_hash_ncols,
    hashmap_ncols,
    q_limit,
    nlanes,
    BLOCK: tl.constexpr,
):
    pid_x = tl.program_id(0)
    ilane = tl.program_id(1)
    idx = pid_x * BLOCK + tl.arange(0, BLOCK)
    active_lane = ilane < nlanes
    lane_base = ilane * lane_stride_i32
    ichannel = tl.load(lane_counters_i32 + lane_base + lane_channel_to_compute_offset_i32, mask=active_lane, other=0)
    main_q_end = tl.load(lane_counters_i32 + lane_base + lane_main_q_narcs_and_end_offset_i32 + 1, mask=active_lane, other=0)
    active = active_lane & (idx < main_q_end) & (idx < q_limit)
    tile = idx // BLOCK
    off_x = tl.load(main_q_block_sums_prefix_sum_i32 + (ilane * block_sums_ncols + tile) * 2 + 0, mask=active, other=0)
    off_y = tl.load(main_q_block_sums_prefix_sum_i32 + (ilane * block_sums_ncols + tile) * 2 + 1, mask=active, other=0)
    deg = tl.load(main_q_degrees_prefix_sum + ichannel * degrees_prefix_ncols + idx, mask=active, other=0) + off_x
    extra = tl.load(main_q_extra_prev_tokens_prefix_sum + ilane * extra_prefix_ncols + idx, mask=active, other=0) + off_y
    tl.store(main_q_degrees_prefix_sum + ichannel * degrees_prefix_ncols + idx, deg, mask=active)
    encoded = tl.load(main_q_state_hash_idx + ilane * state_hash_ncols + idx, mask=active, other=0)
    hash_idx, representative = _get_fst_state_hash_index(encoded)
    h_elem = ilane * hashmap_ncols + hash_idx
    pack = tl.load(hashmap_values_u64 + h_elem * _HASHMAP_U64_FIELDS + 1, mask=active & representative, other=0)
    new_pack = _pack_argmin_u64(_packed_min_i32(pack), extra)
    tl.store(hashmap_values_u64 + h_elem * _HASHMAP_U64_FIELDS + 1, new_pack, mask=active & representative)


@kaldi_jit(do_not_specialize=[
    "lane_stride_i32", "lane_channel_to_compute_offset_i32",
    "lane_main_q_narcs_and_end_offset_i32", "lane_extra_global_offset_i32",
    "main_q_state_and_cost_ncols", "main_q_info_ncols",
    "main_q_acoustic_ncols", "extra_prev_tokens_ncols",
    "extra_acoustic_ncols", "local_idx_ncols", "state_hash_ncols",
    "hashmap_ncols", "q_limit", "nlanes", "BLOCK",
])
def emitting_preprocess_step4_kernel(
    lane_counters_i32,
    main_q_state_and_cost_i32,
    main_q_info_i32,
    main_q_acoustic_f32,
    main_q_extra_prev_tokens_i32,
    main_q_extra_and_acoustic_f32,
    main_q_local_idx,
    main_q_state_hash_idx,
    hashmap_values_i32,
    hashmap_values_u64,
    lane_stride_i32,
    lane_channel_to_compute_offset_i32,
    lane_main_q_narcs_and_end_offset_i32,
    lane_extra_global_offset_i32,
    main_q_state_and_cost_ncols,
    main_q_info_ncols,
    main_q_acoustic_ncols,
    extra_prev_tokens_ncols,
    extra_acoustic_ncols,
    local_idx_ncols,
    state_hash_ncols,
    hashmap_ncols,
    q_limit,
    nlanes,
    BLOCK: tl.constexpr,
):
    pid_x = tl.program_id(0)
    ilane = tl.program_id(1)
    idx = pid_x * BLOCK + tl.arange(0, BLOCK)
    active_lane = ilane < nlanes
    lane_base = ilane * lane_stride_i32
    ichannel = tl.load(lane_counters_i32 + lane_base + lane_channel_to_compute_offset_i32, mask=active_lane, other=0)
    main_q_end = tl.load(lane_counters_i32 + lane_base + lane_main_q_narcs_and_end_offset_i32 + 1, mask=active_lane, other=0)
    global_extra = tl.load(lane_counters_i32 + lane_base + lane_extra_global_offset_i32, mask=active_lane, other=0)
    active = active_lane & (idx < main_q_end) & (idx < q_limit)
    encoded = tl.load(main_q_state_hash_idx + ilane * state_hash_ncols + idx, mask=active, other=0)
    hash_idx, _ = _get_fst_state_hash_index(encoded)
    h_elem = ilane * hashmap_ncols + hash_idx
    count = tl.load(hashmap_values_i32 + h_elem * _HASHMAP_I32_FIELDS + 1, mask=active, other=0)
    must_move = active & (count > 1)
    pack = tl.load(hashmap_values_u64 + h_elem * _HASHMAP_U64_FIELDS + 1, mask=must_move, other=0)
    # The slot minimum is stored sign-flipped in the live flow (see
    # fill_hashmap_with_main_q_kernel); committed shared-baseline fixtures
    # store it as the raw ordered int. Only one of the two encodings can be
    # a valid non-negative ordered cost, so both are accepted.
    best_word = _packed_min_i32(pack)
    best_int = tl.where(best_word < 0, best_word ^ _SIGN_FLIP, best_word)
    extra_offset = _packed_arg_i32(pack)
    token_int = tl.load(main_q_state_and_cost_i32 + (ichannel * main_q_state_and_cost_ncols + idx) * 2 + 1, mask=must_move, other=0)
    extra_cost = _ordered_int_to_float(token_int) - _ordered_int_to_float(best_int)
    prev_token = tl.load(main_q_info_i32 + (ilane * main_q_info_ncols + idx) * 2 + 0, mask=must_move, other=0)
    arc_idx = tl.load(main_q_info_i32 + (ilane * main_q_info_ncols + idx) * 2 + 1, mask=must_move, other=0)
    acoustic = tl.load(main_q_acoustic_f32 + ilane * main_q_acoustic_ncols + idx, mask=must_move, other=0.0)
    local = tl.load(main_q_local_idx + ilane * local_idx_ncols + idx, mask=must_move, other=0)
    list_idx = extra_offset + local
    tl.store(main_q_info_i32 + (ilane * main_q_info_ncols + idx) * 2 + 0, global_extra + extra_offset, mask=must_move)
    tl.store(main_q_info_i32 + (ilane * main_q_info_ncols + idx) * 2 + 1, -count, mask=must_move)
    tl.store(main_q_extra_prev_tokens_i32 + (ilane * extra_prev_tokens_ncols + list_idx) * 2 + 0, prev_token, mask=must_move)
    tl.store(main_q_extra_prev_tokens_i32 + (ilane * extra_prev_tokens_ncols + list_idx) * 2 + 1, arc_idx, mask=must_move)
    tl.store(main_q_extra_and_acoustic_f32 + (ilane * extra_acoustic_ncols + list_idx) * 2 + 0, extra_cost, mask=must_move)
    tl.store(main_q_extra_and_acoustic_f32 + (ilane * extra_acoustic_ncols + list_idx) * 2 + 1, acoustic, mask=must_move)


@kaldi_jit(do_not_specialize=[
    "lane_stride_i32", "lane_channel_to_compute_offset_i32",
    "lane_main_q_narcs_and_end_offset_i32", "lane_main_q_requested_offset_i32",
    "lane_aux_q_requested_offset_i32", "lane_main_q_local_offset_i32",
    "lane_q_overflow_offset_i32", "lane_min_int_cost_offset_i32",
    "lane_int_relative_cost_offset_i32", "lane_int_beam_offset_i32",
    "lane_int_cutoff_offset_i32", "lane_prev_arg_min_int_cost_offset_i32",
    "lane_compute_max_active_offset_bytes",
    "channel_stride_i32", "ch_min_with_final_offset_i32",
    "main_q_state_and_cost_ncols", "histograms_ncols", "arc_offsets_size",
    "arc_weights_size", "pdf_ids_size", "loglikes_ncols",
    "nlanes", "BLOCK",
])
def reset_for_frame_and_estimate_cutoff_kernel(
    lane_counters_i32,
    lane_counters_u8,
    channel_counters_i32,
    main_q_state_and_cost_i32,
    arc_weights_f32,
    arc_pdf_ilabels,
    arc_e_offsets,
    loglikes_f32,
    histograms_i32,
    lane_stride_i32,
    lane_channel_to_compute_offset_i32,
    lane_main_q_narcs_and_end_offset_i32,
    lane_main_q_requested_offset_i32,
    lane_aux_q_requested_offset_i32,
    lane_main_q_local_offset_i32,
    lane_q_overflow_offset_i32,
    lane_min_int_cost_offset_i32,
    lane_int_relative_cost_offset_i32,
    lane_int_beam_offset_i32,
    lane_int_cutoff_offset_i32,
    lane_prev_arg_min_int_cost_offset_i32,
    lane_compute_max_active_offset_bytes,
    channel_stride_i32,
    ch_min_with_final_offset_i32,
    main_q_state_and_cost_ncols,
    histograms_ncols,
    arc_offsets_size,
    arc_weights_size,
    pdf_ids_size,
    loglikes_ncols,
    default_beam,
    recover_rate,
    nlanes,
    BLOCK: tl.constexpr,
):
    ilane = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    active_lane = ilane < nlanes
    lane_base = ilane * lane_stride_i32
    ichannel = tl.load(lane_counters_i32 + lane_base + lane_channel_to_compute_offset_i32, mask=active_lane, other=0)
    int_beam = tl.load(lane_counters_i32 + lane_base + lane_int_beam_offset_i32, mask=active_lane, other=0)
    current_beam = _ordered_int_to_float(int_beam)
    new_beam = tl.minimum(default_beam, current_beam * recover_rate)
    if tl.program_id(0) >= 0:
        first = active_lane
        tl.store(lane_counters_i32 + lane_base + lane_q_overflow_offset_i32, 0, mask=first)
        tl.store(lane_counters_i32 + lane_base + lane_aux_q_requested_offset_i32, 0, mask=first)
        tl.store(lane_counters_i32 + lane_base + lane_main_q_requested_offset_i32, 0, mask=first)
        tl.store(lane_counters_i32 + lane_base + lane_main_q_local_offset_i32, 0, mask=first)
        tl.store(lane_counters_i32 + lane_base + lane_min_int_cost_offset_i32, _INT_MAX, mask=first)
        tl.store(lane_counters_i32 + lane_base + lane_int_relative_cost_offset_i32, _INT_MAX, mask=first)
        tl.store(lane_counters_i32 + lane_base + lane_int_cutoff_offset_i32, _INT_MAX, mask=first)
        tl.store(lane_counters_i32 + lane_base + lane_int_beam_offset_i32, _float_to_ordered_int(new_beam), mask=first)
        tl.store(lane_counters_u8 + ilane * lane_stride_i32 * 4 + lane_compute_max_active_offset_bytes, 0, mask=first)
        tl.store(channel_counters_i32 + ichannel * channel_stride_i32 + ch_min_with_final_offset_i32 + 0, _INT_MAX, mask=first)
    prev_arg = tl.load(lane_counters_i32 + lane_base + lane_prev_arg_min_int_cost_offset_i32, mask=active_lane, other=0)
    prev_state = tl.load(main_q_state_and_cost_i32 + (ichannel * main_q_state_and_cost_ncols + prev_arg) * 2 + 0, mask=active_lane, other=0)
    prev_int_cost = tl.load(main_q_state_and_cost_i32 + (ichannel * main_q_state_and_cost_ncols + prev_arg) * 2 + 1, mask=active_lane, other=_INT_MAX)
    prev_cost = _ordered_int_to_float(prev_int_cost)
    arc_start = tl.load(arc_e_offsets + prev_state, mask=active_lane & (prev_state >= 0) & ((prev_state + 1) < arc_offsets_size), other=0)
    arc_end = tl.load(arc_e_offsets + prev_state + 1, mask=active_lane & (prev_state >= 0) & ((prev_state + 1) < arc_offsets_size), other=0)
    narcs = arc_end - arc_start
    iarc = arc_start + offs
    valid_arc = active_lane & (offs < narcs) & (iarc < arc_weights_size)
    arc_w = tl.load(arc_weights_f32 + iarc, mask=valid_arc, other=float("inf"))
    pdf = tl.load(arc_pdf_ilabels + iarc, mask=valid_arc & (iarc < pdf_ids_size), other=0)
    acoustic = -tl.load(loglikes_f32 + ilane * loglikes_ncols + pdf, mask=valid_arc & (pdf >= 0) & (pdf < loglikes_ncols), other=0.0)
    total = prev_cost + arc_w + acoustic
    min_cost = tl.min(tl.where(valid_arc, total, float("inf")), 0)
    has_arc = active_lane & (narcs > 0)
    tl.store(lane_counters_i32 + lane_base + lane_min_int_cost_offset_i32, _float_to_ordered_int(min_cost), mask=has_arc)
    tl.store(lane_counters_i32 + lane_base + lane_int_cutoff_offset_i32, _float_to_ordered_int(min_cost + new_beam), mask=has_arc)
    tl.store(histograms_i32 + ilane * histograms_ncols + offs, 0, mask=active_lane & (offs < _HISTO_NBINS))


@kaldi_jit(do_not_specialize=[
    "lane_stride_i32", "lane_post_expand_aux_q_end_offset_i32",
    "lane_q_overflow_offset_i32", "lane_aux_q_end_offset_i32",
    "lane_aux_q_requested_offset_i32", "lane_main_q_narcs_and_end_offset_i32",
    "lane_main_q_requested_offset_i32", "lane_main_q_global_offset_i32",
    "lane_main_q_extra_prev_tokens_global_offset_i32",
    "lane_main_q_n_extra_prev_tokens_offset_i32", "lane_main_q_local_offset_i32",
    "lane_min_int_cost_offset_i32", "lane_int_beam_offset_i32",
    "lane_adaptive_offset_i32", "lane_int_cutoff_offset_i32",
    "lane_min_histo_cost_offset_i32", "lane_max_histo_cost_offset_i32",
    "lane_histo_bin_width_offset_i32", "nlanes", "IS_EMITTING",
])
def post_expand_kernel(
    d_lane_counters_i32,
    h_lane_counters_i32,
    lane_stride_i32,
    lane_post_expand_aux_q_end_offset_i32,
    lane_q_overflow_offset_i32,
    lane_aux_q_end_offset_i32,
    lane_aux_q_requested_offset_i32,
    lane_main_q_narcs_and_end_offset_i32,
    lane_main_q_requested_offset_i32,
    lane_main_q_global_offset_i32,
    lane_main_q_extra_prev_tokens_global_offset_i32,
    lane_main_q_n_extra_prev_tokens_offset_i32,
    lane_main_q_local_offset_i32,
    lane_min_int_cost_offset_i32,
    lane_int_beam_offset_i32,
    lane_adaptive_offset_i32,
    lane_int_cutoff_offset_i32,
    lane_min_histo_cost_offset_i32,
    lane_max_histo_cost_offset_i32,
    lane_histo_bin_width_offset_i32,
    adaptive_static_segment,
    nlanes,
    IS_EMITTING: tl.constexpr,
):
    ilane = tl.program_id(0)
    active = ilane < nlanes
    base = ilane * lane_stride_i32
    prev_end = tl.load(d_lane_counters_i32 + base + lane_main_q_narcs_and_end_offset_i32 + 1, mask=active, other=0)
    prev_extra = tl.load(d_lane_counters_i32 + base + lane_main_q_n_extra_prev_tokens_offset_i32, mask=active, other=0)
    aux_end = tl.load(d_lane_counters_i32 + base + lane_aux_q_end_offset_i32, mask=active, other=0)
    q_over = tl.load(d_lane_counters_i32 + base + lane_q_overflow_offset_i32, mask=active, other=0)
    min_cost = _ordered_int_to_float(tl.load(d_lane_counters_i32 + base + lane_min_int_cost_offset_i32, mask=active, other=0))
    beam_i = tl.load(d_lane_counters_i32 + base + lane_int_beam_offset_i32, mask=active, other=0)
    beam = _ordered_int_to_float(beam_i)
    tl.store(d_lane_counters_i32 + base + lane_post_expand_aux_q_end_offset_i32, aux_end, mask=active)
    tl.store(h_lane_counters_i32 + base + lane_post_expand_aux_q_end_offset_i32, aux_end, mask=active)
    tl.store(h_lane_counters_i32 + base + lane_q_overflow_offset_i32, q_over, mask=active)
    tl.store(d_lane_counters_i32 + base + lane_aux_q_end_offset_i32, 0, mask=active)
    tl.store(d_lane_counters_i32 + base + lane_aux_q_requested_offset_i32, 0, mask=active)
    tl.store(d_lane_counters_i32 + base + lane_main_q_narcs_and_end_offset_i32 + 0, 0, mask=active)
    tl.store(d_lane_counters_i32 + base + lane_adaptive_offset_i32 + 0, beam_i, mask=active)
    tl.store(d_lane_counters_i32 + base + lane_adaptive_offset_i32 + 1, adaptive_static_segment, mask=active)
    tl.store(d_lane_counters_i32 + base + lane_int_cutoff_offset_i32, _float_to_ordered_int(min_cost + beam), mask=active)
    if IS_EMITTING:
        tl.store(d_lane_counters_i32 + base + lane_main_q_narcs_and_end_offset_i32 + 0, 0, mask=active)
        tl.store(d_lane_counters_i32 + base + lane_main_q_narcs_and_end_offset_i32 + 1, 0, mask=active)
        tl.store(d_lane_counters_i32 + base + lane_main_q_requested_offset_i32, 0, mask=active)
        old_global = tl.load(d_lane_counters_i32 + base + lane_main_q_global_offset_i32, mask=active, other=0)
        old_extra_global = tl.load(d_lane_counters_i32 + base + lane_main_q_extra_prev_tokens_global_offset_i32, mask=active, other=0)
        tl.store(d_lane_counters_i32 + base + lane_main_q_global_offset_i32, old_global + prev_end, mask=active)
        tl.store(d_lane_counters_i32 + base + lane_main_q_extra_prev_tokens_global_offset_i32, old_extra_global + prev_extra, mask=active)
        tl.store(d_lane_counters_i32 + base + lane_min_histo_cost_offset_i32, tl.cast(min_cost, tl.int32, bitcast=True), mask=active)
        tl.store(d_lane_counters_i32 + base + lane_max_histo_cost_offset_i32, tl.cast(min_cost + beam, tl.int32, bitcast=True), mask=active)
        tl.store(d_lane_counters_i32 + base + lane_histo_bin_width_offset_i32, tl.cast(beam / 254.0, tl.int32, bitcast=True), mask=active)
    else:
        tl.store(d_lane_counters_i32 + base + lane_main_q_local_offset_i32, prev_end, mask=active)
        tl.store(d_lane_counters_i32 + base + lane_main_q_requested_offset_i32, prev_end, mask=active)


@kaldi_jit(do_not_specialize=[
    "lane_stride_i32", "lane_main_q_narcs_and_end_offset_i32",
    "lane_q_overflow_offset_i32", "lane_main_q_n_emitting_tokens_offset_i32",
    "nlanes",
])
def post_contract_and_preprocess_kernel(
    d_lane_counters_i32,
    h_lane_counters_i32,
    lane_stride_i32,
    lane_main_q_narcs_and_end_offset_i32,
    lane_q_overflow_offset_i32,
    lane_main_q_n_emitting_tokens_offset_i32,
    nlanes,
):
    ilane = tl.program_id(0)
    active = ilane < nlanes
    base = ilane * lane_stride_i32
    narcs = tl.load(d_lane_counters_i32 + base + lane_main_q_narcs_and_end_offset_i32 + 0, mask=active, other=0)
    end = tl.load(d_lane_counters_i32 + base + lane_main_q_narcs_and_end_offset_i32 + 1, mask=active, other=0)
    q_over = tl.load(d_lane_counters_i32 + base + lane_q_overflow_offset_i32, mask=active, other=0)
    tl.store(h_lane_counters_i32 + base + lane_main_q_narcs_and_end_offset_i32 + 0, narcs, mask=active)
    tl.store(h_lane_counters_i32 + base + lane_main_q_narcs_and_end_offset_i32 + 1, end, mask=active)
    tl.store(h_lane_counters_i32 + base + lane_q_overflow_offset_i32, q_over, mask=active)
    tl.atomic_min(d_lane_counters_i32 + base + lane_main_q_n_emitting_tokens_offset_i32, end, sem="relaxed", mask=active)


@kaldi_jit(do_not_specialize=[
    "lane_stride_i32", "lane_channel_to_compute_offset_i32",
    "lane_post_expand_aux_q_end_offset_i32", "lane_int_cutoff_offset_i32",
    "lane_main_q_requested_offset_i32", "lane_main_q_narcs_and_end_offset_i32",
    "lane_q_overflow_offset_i32",
    "main_q_state_and_cost_ncols", "degrees_prefix_ncols",
    "main_q_arc_offsets_ncols", "main_q_acoustic_ncols",
    "main_q_info_ncols", "aux_q_state_and_cost_ncols", "aux_q_info_ncols",
    "arc_offsets_size", "main_q_capacity", "q_limit", "nlanes", "BLOCK",
])
def nonemitting_preprocess_and_contract_kernel(
    lane_counters_i32,
    main_q_state_and_cost_i32,
    main_q_degrees_prefix_sum,
    main_q_arc_offsets,
    main_q_acoustic_f32,
    main_q_info_i32,
    aux_q_state_and_cost_i32,
    aux_q_info_i32,
    arc_ne_offsets,
    lane_stride_i32,
    lane_channel_to_compute_offset_i32,
    lane_post_expand_aux_q_end_offset_i32,
    lane_int_cutoff_offset_i32,
    lane_main_q_requested_offset_i32,
    lane_main_q_narcs_and_end_offset_i32,
    lane_q_overflow_offset_i32,
    main_q_state_and_cost_ncols,
    degrees_prefix_ncols,
    main_q_arc_offsets_ncols,
    main_q_acoustic_ncols,
    main_q_info_ncols,
    aux_q_state_and_cost_ncols,
    aux_q_info_ncols,
    arc_offsets_size,
    main_q_capacity,
    q_limit,
    nlanes,
    BLOCK: tl.constexpr,
):
    pid_x = tl.program_id(0)
    ilane = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    idx = pid_x * BLOCK + offs
    active_lane = ilane < nlanes
    lane_base = ilane * lane_stride_i32
    ichannel = tl.load(lane_counters_i32 + lane_base + lane_channel_to_compute_offset_i32, mask=active_lane, other=0)
    aux_q_end = tl.load(lane_counters_i32 + lane_base + lane_post_expand_aux_q_end_offset_i32, mask=active_lane, other=0)
    int_cutoff = tl.load(lane_counters_i32 + lane_base + lane_int_cutoff_offset_i32, mask=active_lane, other=_INT_MAX)
    active = active_lane & (idx < aux_q_end) & (idx < q_limit)

    state = tl.load(aux_q_state_and_cost_i32 + (ilane * aux_q_state_and_cost_ncols + idx) * 2 + 0, mask=active, other=0)
    token_int = tl.load(aux_q_state_and_cost_i32 + (ilane * aux_q_state_and_cost_ncols + idx) * 2 + 1, mask=active, other=_INT_MAX)
    keep = active & (token_int < int_cutoff)
    start = tl.load(arc_ne_offsets + state, mask=keep & (state >= 0) & ((state + 1) < arc_offsets_size), other=0)
    end = tl.load(arc_ne_offsets + state + 1, mask=keep & (state >= 0) & ((state + 1) < arc_offsets_size), other=0)
    degree = tl.where(keep, end - start, 0)
    keep_i = tl.where(keep, 1, 0)
    token_prefix = tl.cumsum(keep_i, 0) - keep_i
    degree_prefix = tl.cumsum(degree, 0) - degree

    last = offs == (BLOCK - 1)
    block_tokens = tl.max(tl.where(last, token_prefix + keep_i, 0), 0)
    block_degrees = tl.max(tl.where(last, degree_prefix + degree, 0), 0)
    # Ascend triton miscompiles the leader-mask broadcast atomics used here
    # originally (tl.atomic_add(ptr + offs * 0, scalar, mask=leader & ...)):
    # the mask is dropped in this lowering and every BLOCK lane performs the
    # add, so per-block counters grow by BLOCK * value instead of value.
    # Verified against the CUDA baseline with the kernel-test replay; see
    # PROGRESS_ASCEND.md (cudadecoder masked-atomic functional defects).
    # A 0-d scalar atomic executes exactly once per program - which is what
    # the leader mask was emulating - and is honored on all backends
    # (post_expand_kernel already relies on this form). The scalar `if`
    # conditions replicate the original mask predicates lane-exactly.
    main_q_token_base = 0
    if active_lane:
        main_q_token_base = tl.atomic_add(
            lane_counters_i32 + lane_base + lane_main_q_requested_offset_i32,
            block_tokens,
            sem="relaxed",
        )
    overflow = active_lane & ((main_q_token_base + block_tokens) >= main_q_capacity) & (block_tokens > 0)
    if active_lane & overflow:
        tl.atomic_or(
            lane_counters_i32 + lane_base + lane_q_overflow_offset_i32,
            1,
            sem="relaxed",
        )

    main_q_arc_base = 0
    if active_lane & (~overflow) & (block_tokens > 0):
        main_q_arc_base = tl.atomic_add(
            lane_counters_i32 + lane_base + lane_main_q_narcs_and_end_offset_i32 + 0,
            block_degrees,
            sem="relaxed",
        )
        tl.atomic_max(
            lane_counters_i32 + lane_base + lane_main_q_narcs_and_end_offset_i32 + 1,
            main_q_token_base + block_tokens,
            sem="relaxed",
        )

    write_mask = keep & ~overflow
    main_q_idx = main_q_token_base + token_prefix
    deg_prefix = main_q_arc_base + degree_prefix
    prev_token = tl.load(aux_q_info_i32 + (ilane * aux_q_info_ncols + idx) * 2 + 0, mask=write_mask, other=0)
    arc_idx = tl.load(aux_q_info_i32 + (ilane * aux_q_info_ncols + idx) * 2 + 1, mask=write_mask, other=0)
    tl.store(main_q_arc_offsets + ichannel * main_q_arc_offsets_ncols + main_q_idx, start, mask=write_mask)
    tl.store(main_q_degrees_prefix_sum + ichannel * degrees_prefix_ncols + main_q_idx, deg_prefix, mask=write_mask)
    tl.store(main_q_state_and_cost_i32 + (ichannel * main_q_state_and_cost_ncols + main_q_idx) * 2 + 0, state, mask=write_mask)
    tl.store(main_q_state_and_cost_i32 + (ichannel * main_q_state_and_cost_ncols + main_q_idx) * 2 + 1, token_int, mask=write_mask)
    tl.store(main_q_info_i32 + (ilane * main_q_info_ncols + main_q_idx) * 2 + 0, prev_token, mask=write_mask)
    tl.store(main_q_info_i32 + (ilane * main_q_info_ncols + main_q_idx) * 2 + 1, arc_idx, mask=write_mask)
    tl.store(main_q_acoustic_f32 + ilane * main_q_acoustic_ncols + main_q_idx, 0.0, mask=write_mask)


@kaldi_jit(do_not_specialize=[
    "lane_stride_i32", "lane_channel_to_compute_offset_i32",
    "lane_main_q_local_offset_i32", "lane_main_q_narcs_and_end_offset_i32",
    "lane_aux_q_requested_offset_i32", "lane_aux_q_end_offset_i32",
    "lane_q_overflow_offset_i32", "lane_min_int_cost_offset_i32",
    "lane_int_cutoff_offset_i32", "lane_main_q_global_offset_i32",
    "main_q_state_and_cost_ncols", "degrees_prefix_ncols",
    "main_q_arc_offsets_ncols", "aux_q_state_and_cost_ncols",
    "aux_q_info_ncols", "arc_nextstates_size", "arc_weights_size",
    "pdf_ids_size", "loglikes_ncols", "aux_q_capacity", "q_limit",
    "nlanes", "IS_EMITTING", "BLOCK",
])
def expand_arcs_kernel(
    lane_counters_i32,
    main_q_state_and_cost_i32,
    main_q_degrees_prefix_sum,
    main_q_arc_offsets,
    aux_q_state_and_cost_i32,
    aux_q_info_i32,
    arc_nextstates,
    arc_weights_f32,
    arc_pdf_ilabels,
    loglikes_f32,
    lane_stride_i32,
    lane_channel_to_compute_offset_i32,
    lane_main_q_local_offset_i32,
    lane_main_q_narcs_and_end_offset_i32,
    lane_aux_q_requested_offset_i32,
    lane_aux_q_end_offset_i32,
    lane_q_overflow_offset_i32,
    lane_min_int_cost_offset_i32,
    lane_int_cutoff_offset_i32,
    lane_main_q_global_offset_i32,
    main_q_state_and_cost_ncols,
    degrees_prefix_ncols,
    main_q_arc_offsets_ncols,
    aux_q_state_and_cost_ncols,
    aux_q_info_ncols,
    arc_nextstates_size,
    arc_weights_size,
    pdf_ids_size,
    loglikes_ncols,
    aux_q_capacity,
    q_limit,
    nlanes,
    IS_EMITTING: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_x = tl.program_id(0)
    ilane = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    arc_linear_idx = pid_x * BLOCK + offs
    active_lane = ilane < nlanes
    lane_base = ilane * lane_stride_i32
    ichannel = tl.load(lane_counters_i32 + lane_base + lane_channel_to_compute_offset_i32, mask=active_lane, other=0)
    main_q_offset = tl.load(lane_counters_i32 + lane_base + lane_main_q_local_offset_i32, mask=active_lane, other=0)
    main_q_narcs = tl.load(lane_counters_i32 + lane_base + lane_main_q_narcs_and_end_offset_i32 + 0, mask=active_lane, other=0)
    main_q_end = tl.load(lane_counters_i32 + lane_base + lane_main_q_narcs_and_end_offset_i32 + 1, mask=active_lane, other=0)
    int_cutoff = tl.load(lane_counters_i32 + lane_base + lane_int_cutoff_offset_i32, mask=active_lane, other=_INT_MAX)
    active = active_lane & (arc_linear_idx < main_q_narcs) & (arc_linear_idx < q_limit) & (main_q_end > main_q_offset)

    prefix_ptr = main_q_degrees_prefix_sum + ichannel * degrees_prefix_ncols
    low0 = tl.full((BLOCK,), main_q_offset, tl.int32)
    high0 = tl.full((BLOCK,), main_q_end - 1, tl.int32)
    main_q_idx = _binsearch_prefix_maxle(prefix_ptr, arc_linear_idx, low0, high0, degrees_prefix_ncols)
    state_first_arc_idx = tl.load(prefix_ptr + main_q_idx, mask=active, other=0)
    arc_offset_start = tl.load(main_q_arc_offsets + ichannel * main_q_arc_offsets_ncols + main_q_idx, mask=active, other=0)
    local_arc_index = arc_linear_idx - state_first_arc_idx
    arc_idx = arc_offset_start + local_arc_index
    valid_arc = active & (arc_idx >= 0) & (arc_idx < arc_nextstates_size) & (arc_idx < arc_weights_size)
    arc_next_state = tl.load(arc_nextstates + arc_idx, mask=valid_arc, other=0)
    arc_weight = tl.load(arc_weights_f32 + arc_idx, mask=valid_arc, other=0.0)
    prev_int_cost = tl.load(main_q_state_and_cost_i32 + (ichannel * main_q_state_and_cost_ncols + main_q_idx) * 2 + 1, mask=valid_arc, other=_INT_MAX)
    prev_cost = _ordered_int_to_float(prev_int_cost)
    total = prev_cost + arc_weight
    if IS_EMITTING:
        pdf = tl.load(arc_pdf_ilabels + arc_idx, mask=valid_arc & (arc_idx < pdf_ids_size), other=0)
        acoustic = -tl.load(loglikes_f32 + ilane * loglikes_ncols + pdf, mask=valid_arc & (pdf >= 0) & (pdf < loglikes_ncols), other=0.0)
        total = total + acoustic
    int_total = _float_to_ordered_int(total)
    successor = valid_arc & (int_total < int_cutoff)
    succ_i = tl.where(successor, 1, 0)
    local_prefix = tl.cumsum(succ_i, 0) - succ_i
    block_successors = tl.max(tl.where(offs == (BLOCK - 1), local_prefix + succ_i, 0), 0)
    # Ascend triton drops the mask of a leader-pattern broadcast atomic
    # (tl.atomic_add(ptr + offs * 0, scalar, mask=leader & ...)) and executes
    # every BLOCK lane, so aux_q_requested / aux_q_end grow by
    # BLOCK * block_successors and the resulting overflow suppresses all
    # token stores. Use 0-d scalar atomics (one execution per program, the
    # exact semantics the leader mask emulated; post_expand_kernel already
    # uses this form) with scalar `if` guards replicating the mask
    # predicates. Verified against the CUDA baseline via kernel-test replay.
    aux_q_base_requested = 0
    if active_lane:
        aux_q_base_requested = tl.atomic_add(
            lane_counters_i32 + lane_base + lane_aux_q_requested_offset_i32,
            block_successors,
            sem="relaxed",
        )
    overflow = active_lane & ((aux_q_base_requested + block_successors) >= aux_q_capacity) & (block_successors > 0)
    if active_lane & overflow:
        tl.atomic_or(
            lane_counters_i32 + lane_base + lane_q_overflow_offset_i32,
            2,
            sem="relaxed",
        )
    aux_q_base = 0
    if active_lane & (~overflow) & (block_successors > 0):
        aux_q_base = tl.atomic_add(
            lane_counters_i32 + lane_base + lane_aux_q_end_offset_i32,
            block_successors,
            sem="relaxed",
        )
    block_min = tl.min(tl.where(successor, int_total, _INT_MAX), 0)
    if active_lane & (block_min != _INT_MAX):
        tl.atomic_min(
            lane_counters_i32 + lane_base + lane_min_int_cost_offset_i32,
            block_min,
            sem="relaxed",
        )

    write_mask = successor & ~overflow
    aux_q_idx = aux_q_base + local_prefix
    prev_token_global = tl.load(lane_counters_i32 + lane_base + lane_main_q_global_offset_i32, mask=active_lane, other=0) + main_q_idx
    tl.store(aux_q_state_and_cost_i32 + (ilane * aux_q_state_and_cost_ncols + aux_q_idx) * 2 + 0, arc_next_state, mask=write_mask)
    tl.store(aux_q_state_and_cost_i32 + (ilane * aux_q_state_and_cost_ncols + aux_q_idx) * 2 + 1, int_total, mask=write_mask)
    tl.store(aux_q_info_i32 + (ilane * aux_q_info_ncols + aux_q_idx) * 2 + 0, prev_token_global, mask=write_mask)
    tl.store(aux_q_info_i32 + (ilane * aux_q_info_ncols + aux_q_idx) * 2 + 1, arc_idx, mask=write_mask)


@kaldi_jit(do_not_specialize=[
    "lane_stride_i32", "lane_main_q_narcs_and_end_offset_i32",
    "main_q_state_hash_idx_ncols", "hashmap_ncols", "q_limit", "nlanes", "BLOCK",
])
def clear_hashmap_kernel(
    lane_counters_i32,
    main_q_state_hash_idx,
    hashmap_values_i32,
    hashmap_values_u64,
    lane_stride_i32,
    lane_main_q_narcs_and_end_offset_i32,
    main_q_state_hash_idx_ncols,
    hashmap_ncols,
    q_limit,
    nlanes,
    BLOCK: tl.constexpr,
):
    pid_x = tl.program_id(0)
    ilane = tl.program_id(1)
    idx = pid_x * BLOCK + tl.arange(0, BLOCK)
    lane_base = ilane * lane_stride_i32
    main_q_end = tl.load(
        lane_counters_i32 + lane_base + lane_main_q_narcs_and_end_offset_i32 + 1,
        mask=ilane < nlanes,
        other=0,
    )
    active = (ilane < nlanes) & (idx < main_q_end) & (idx < q_limit)
    encoded = tl.load(
        main_q_state_hash_idx + ilane * main_q_state_hash_idx_ncols + idx,
        mask=active,
        other=0,
    )
    representative = encoded < 0
    hash_idx = tl.where(representative, -(encoded + 1), encoded)
    elem = ilane * hashmap_ncols + hash_idx
    i32_base = elem * _HASHMAP_I32_FIELDS
    u64_base = elem * _HASHMAP_U64_FIELDS
    mask = active & representative
    tl.store(hashmap_values_i32 + i32_base + 0, _HASHMAP_NO_KEY, mask=mask)
    tl.store(hashmap_values_i32 + i32_base + 1, _HASHMAP_NO_COUNT, mask=mask)
    tl.store(hashmap_values_u64 + u64_base + 1, _HASHMAP_NO_MIN_AND_ARG, mask=mask)
