#!/usr/bin/env python3
"""Dispatch tests for cudadecoder/cuda_decoder Triton AOT kernels."""

import ctypes
import struct
import sys
from pathlib import Path

import numpy as np
import torch

try:
    import pytest
    HAS_PYTEST = True
except ImportError:
    HAS_PYTEST = False

ROOT = Path(__file__).parents[5]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parents[1]))

from aot_loader import compile_so, load_lib as _load_lib

CC_PATH = ROOT / "generated/cudadecoder/triton_cuda_decoder.cc"
DEVICE = "cuda"

PASS = 0
FAIL = 0
FAILURES = []
LIB = None


def skip_no_cuda():
    if not torch.cuda.is_available():
        if HAS_PYTEST:
            pytest.skip("CUDA not available")
        print("SKIP: CUDA not available")
        raise SystemExit(0)


def load_lib():
    global LIB
    if LIB is None:
        LIB = _load_lib(compile_so(CC_PATH))
        LIB.triton_decoder_init_hashmap.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        LIB.triton_decoder_init_hashmap.restype = None
        LIB.triton_decoder_initialize_initial_lane.argtypes = [ctypes.c_void_p] * 15 + [
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        LIB.triton_decoder_initialize_initial_lane.restype = None
        LIB.triton_decoder_init_decoding_on_device.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        LIB.triton_decoder_init_decoding_on_device.restype = None
        LIB.triton_decoder_load_channels_state_in_lanes.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        LIB.triton_decoder_load_channels_state_in_lanes.restype = None
        LIB.triton_decoder_save_channels_state_from_lanes.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        LIB.triton_decoder_save_channels_state_from_lanes.restype = None
        LIB.triton_decoder_compute_lane_offsets.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        LIB.triton_decoder_compute_lane_offsets.restype = None
        LIB.triton_decoder_concatenate_lanes_data.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        LIB.triton_decoder_concatenate_lanes_data.restype = None
        LIB.triton_decoder_get_best_cost_step1.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_bool,
            ctypes.c_void_p,
        ]
        LIB.triton_decoder_get_best_cost_step1.restype = None
        LIB.triton_decoder_get_best_cost_step2.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_bool,
            ctypes.c_void_p,
        ]
        LIB.triton_decoder_get_best_cost_step2.restype = None
        LIB.triton_decoder_get_best_cost_step3.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        LIB.triton_decoder_get_best_cost_step3.restype = None
        LIB.triton_decoder_compute_costs_histogram.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_bool,
            ctypes.c_void_p,
        ]
        LIB.triton_decoder_compute_costs_histogram.restype = None
        LIB.triton_decoder_update_beam_using_histogram.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        LIB.triton_decoder_update_beam_using_histogram.restype = None
        LIB.triton_decoder_reset_for_frame_and_estimate_cutoff.restype = None
        LIB.triton_decoder_post_expand.restype = None
        LIB.triton_decoder_post_contract_and_preprocess.restype = None
        LIB.triton_decoder_nonemitting_preprocess_and_contract.restype = None
        LIB.triton_decoder_expand_arcs.restype = None
        LIB.triton_decoder_fill_hashmap_with_main_q.restype = None
        LIB.triton_decoder_emitting_preprocess_step1.restype = None
        LIB.triton_decoder_emitting_preprocess_step2.restype = None
        LIB.triton_decoder_emitting_preprocess_step3.restype = None
        LIB.triton_decoder_emitting_preprocess_step4.restype = None
        LIB.triton_decoder_clear_hashmap.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        LIB.triton_decoder_clear_hashmap.restype = None
    return LIB


def ptr(t):
    return ctypes.c_void_p(t.data_ptr())


def null():
    return ctypes.c_void_p(0)


def float_to_ordered_int(x):
    bits = struct.unpack("i", struct.pack("f", float(x)))[0]
    return bits if bits >= 0 else bits ^ 0x7FFFFFFF


def float_to_bits(x):
    return struct.unpack("i", struct.pack("f", float(x)))[0]


def record(name, ok, detail):
    global PASS, FAIL, FAILURES
    status = "PASS" if ok else "FAIL"
    print(f"  {status}  {name}  {detail}")
    if ok:
        PASS += 1
    else:
        FAIL += 1
        FAILURES.append(f"{name}: {detail}")
    assert ok


def check_tensor_eq(name, got, expected):
    got_cpu = got.detach().cpu()
    if isinstance(expected, torch.Tensor):
        exp = expected.detach().cpu().to(dtype=got_cpu.dtype)
    else:
        exp = torch.tensor(expected, dtype=got_cpu.dtype)
    ok = bool(torch.equal(got_cpu.reshape(-1), exp.reshape(-1)))
    detail = f"got={got_cpu.reshape(-1).tolist()} expected={exp.reshape(-1).tolist()}"
    record(name, ok, detail)


def check_hashmap(name, values, max_nlanes, hashmap_ncols, hashmap_capacity):
    arr64 = values.detach().cpu().numpy()
    arr32 = arr64.view(np.int32).reshape(max_nlanes, hashmap_ncols, 4)
    touched32 = arr32[:, :hashmap_capacity, :]
    touched64 = arr64[:, :hashmap_capacity, :]

    key_ok = bool(np.all(touched32[:, :, 0] == -1))
    count_ok = bool(np.all(touched32[:, :, 1] == 0))
    min_ok = bool(np.all(touched64[:, :, 1] == np.int64(-1)))
    record(name + " key", key_ok, f"bad={np.size(touched32[:, :, 0]) - np.count_nonzero(touched32[:, :, 0] == -1)}")
    record(name + " count", count_ok, f"bad={np.count_nonzero(touched32[:, :, 1] != 0)}")
    record(name + " min_arg", min_ok, f"bad={np.count_nonzero(touched64[:, :, 1] != np.int64(-1))}")


def run_init_hashmap_case(name, max_nlanes, hashmap_ncols, hashmap_capacity):
    skip_no_cuda()
    lib = load_lib()
    values = torch.full(
        (max_nlanes, hashmap_ncols, 2),
        0x123456789ABCDEF,
        device=DEVICE,
        dtype=torch.int64,
    )
    before_tail = values[:, hashmap_capacity:, :].clone() if hashmap_capacity < hashmap_ncols else None
    lib.triton_decoder_init_hashmap(
        ptr(values),
        ctypes.c_int(hashmap_ncols),
        ctypes.c_int(max_nlanes),
        ctypes.c_int(hashmap_capacity),
        null(),
    )
    torch.cuda.synchronize()
    check_hashmap(name, values, max_nlanes, hashmap_ncols, hashmap_capacity)
    if before_tail is not None:
        tail_ok = bool(torch.equal(values[:, hashmap_capacity:, :], before_tail))
        record(name + " untouched_tail", tail_ok, "tail changed" if not tail_ok else "tail intact")


def run_initialize_initial_lane_case(name, default_beam, init_state, init_cost):
    skip_no_cuda()
    lib = load_lib()
    fill = -777
    main_q_narcs_and_end = torch.full((2,), fill, device=DEVICE, dtype=torch.int32)
    scalars = [torch.full((1,), fill, device=DEVICE, dtype=torch.int32) for _ in range(12)]
    aux_q_state_and_cost = torch.full((2,), fill, device=DEVICE, dtype=torch.int32)
    aux_q_info = torch.full((2,), fill, device=DEVICE, dtype=torch.int32)

    lib.triton_decoder_initialize_initial_lane(
        ptr(main_q_narcs_and_end),
        ptr(scalars[0]),  # main_q_requested
        ptr(scalars[1]),  # aux_q_requested
        ptr(scalars[2]),  # aux_q_end
        ptr(scalars[3]),  # post_expand_aux_q_end
        ptr(scalars[4]),  # main_q_n_extra_prev_tokens
        ptr(scalars[5]),  # main_q_n_emitting_tokens
        ptr(scalars[6]),  # main_q_local_offset
        ptr(scalars[7]),  # main_q_global_offset
        ptr(scalars[8]),  # min_int_cost
        ptr(scalars[9]),  # int_beam
        ptr(scalars[10]), # int_cutoff
        ptr(scalars[11]), # prev_arg_min_int_cost
        ptr(aux_q_state_and_cost),
        ptr(aux_q_info),
        ctypes.c_float(default_beam),
        ctypes.c_int(init_state),
        ctypes.c_float(init_cost),
        null(),
    )
    torch.cuda.synchronize()

    int_beam = float_to_ordered_int(default_beam)
    int_init_cost = float_to_ordered_int(init_cost)
    int_cutoff = float_to_ordered_int(np.float32(init_cost) + np.float32(default_beam))

    check_tensor_eq(name + " main_q_narcs_and_end", main_q_narcs_and_end, [0, 0])
    expected_scalars = [
        0,  # main_q_requested
        0,  # aux_q_requested
        0,  # aux_q_end
        1,  # post_expand_aux_q_end
        0,  # main_q_n_extra_prev_tokens
        0,  # main_q_n_emitting_tokens
        0,  # main_q_local_offset
        0,  # main_q_global_offset
        int_init_cost,
        int_beam,
        int_cutoff,
        0,  # prev_arg_min_int_cost
    ]
    for idx, expected in enumerate(expected_scalars):
        check_tensor_eq(f"{name} scalar[{idx}]", scalars[idx], [expected])
    check_tensor_eq(name + " aux_q_state_and_cost", aux_q_state_and_cost, [init_state, int_init_cost])
    check_tensor_eq(name + " aux_q_info", aux_q_info, [-2147483648, -1])


def test_init_hashmap_basic():
    run_init_hashmap_case("init_hashmap basic", 2, 8, 8)


def test_init_hashmap_strided():
    run_init_hashmap_case("init_hashmap strided", 3, 11, 7)


def test_init_hashmap_large_unaligned():
    run_init_hashmap_case("init_hashmap large_unaligned", 5, 263, 257)


def test_initialize_initial_lane_zero_cost():
    run_initialize_initial_lane_case("initialize_initial_lane zero_cost", 12.5, 3, 0.0)


def test_initialize_initial_lane_positive_cost():
    run_initialize_initial_lane_case("initialize_initial_lane positive_cost", 9.75, 17, 1.25)


def run_init_decoding_on_device_case(name, nlanes, init_main_q_end, max_main_q_end):
    skip_no_cuda()
    lib = load_lib()
    num_channels = 5
    init_ichannel = 0
    default_beam = 13.25
    lane_stride = 16
    channel_stride = 16
    lane_channel_to_compute = 0
    ch_prev_main_q_narcs_and_end = 0
    ch_prev_extra = 2
    ch_prev_global = 3
    ch_prev_extra_global = 4
    ch_prev_beam = 5
    main_q_ncols = 9

    lane_counters = torch.full((nlanes, lane_stride), -99, device=DEVICE, dtype=torch.int32)
    target_channels = [1, 3, 4][:nlanes]
    for ilane, ch in enumerate(target_channels):
        lane_counters[ilane, lane_channel_to_compute] = ch

    channel_counters = torch.full((num_channels, channel_stride), -777, device=DEVICE, dtype=torch.int32)
    channel_counters_f32 = channel_counters.view(torch.float32)
    channel_counters[init_ichannel, ch_prev_main_q_narcs_and_end + 0] = 21
    channel_counters[init_ichannel, ch_prev_main_q_narcs_and_end + 1] = init_main_q_end
    channel_counters[init_ichannel, ch_prev_extra] = 6
    channel_counters[init_ichannel, ch_prev_global] = 1234
    channel_counters[init_ichannel, ch_prev_extra_global] = 5678
    channel_counters_f32[init_ichannel, ch_prev_beam] = 99.0

    state_cost = torch.full((num_channels, main_q_ncols, 2), -5, device=DEVICE, dtype=torch.int32)
    degrees = torch.full((num_channels, main_q_ncols), -6, device=DEVICE, dtype=torch.int32)
    arcs = torch.full((num_channels, main_q_ncols), -7, device=DEVICE, dtype=torch.int32)
    src_state = torch.arange(main_q_ncols, device=DEVICE, dtype=torch.int32) + 100
    src_cost = torch.arange(main_q_ncols, device=DEVICE, dtype=torch.int32) + 200
    state_cost[init_ichannel, :, 0] = src_state
    state_cost[init_ichannel, :, 1] = src_cost
    degrees[init_ichannel, :] = torch.arange(main_q_ncols, device=DEVICE, dtype=torch.int32) + 300
    arcs[init_ichannel, :] = torch.arange(main_q_ncols, device=DEVICE, dtype=torch.int32) + 400

    lib.triton_decoder_init_decoding_on_device(
        ptr(lane_counters),
        ctypes.c_int(lane_stride),
        ctypes.c_int(lane_channel_to_compute),
        ptr(channel_counters),
        ptr(channel_counters_f32),
        ctypes.c_int(channel_stride),
        ctypes.c_int(ch_prev_main_q_narcs_and_end),
        ctypes.c_int(ch_prev_extra),
        ctypes.c_int(ch_prev_global),
        ctypes.c_int(ch_prev_extra_global),
        ctypes.c_int(ch_prev_beam),
        ptr(state_cost),
        ptr(degrees),
        ptr(arcs),
        ctypes.c_int(main_q_ncols),
        ctypes.c_int(main_q_ncols),
        ctypes.c_int(main_q_ncols),
        ctypes.c_int(init_ichannel),
        ctypes.c_int(nlanes),
        ctypes.c_float(default_beam),
        ctypes.c_int(max_main_q_end),
        null(),
    )
    torch.cuda.synchronize()

    for ch in target_channels:
        check_tensor_eq(
            f"{name} state_cost ch{ch}",
            state_cost[ch, :init_main_q_end, :],
            torch.stack([src_state[:init_main_q_end], src_cost[:init_main_q_end]], dim=1).cpu().tolist(),
        )
        check_tensor_eq(
            f"{name} degrees ch{ch}",
            degrees[ch, :init_main_q_end],
            (torch.arange(init_main_q_end, dtype=torch.int32) + 300).tolist(),
        )
        check_tensor_eq(
            f"{name} arcs ch{ch}",
            arcs[ch, :init_main_q_end],
            (torch.arange(init_main_q_end, dtype=torch.int32) + 400).tolist(),
        )
        check_tensor_eq(
            f"{name} channel counters ch{ch}",
            channel_counters[ch, :6],
            [21, init_main_q_end, 6, 0, 0, float_to_ordered_int(default_beam)],
        )
        if init_main_q_end < main_q_ncols:
            check_tensor_eq(
                f"{name} untouched tail ch{ch}",
                state_cost[ch, init_main_q_end:, 0],
                [-5] * (main_q_ncols - init_main_q_end),
            )


def test_init_decoding_on_device_basic():
    run_init_decoding_on_device_case("init_decoding_on_device basic", 2, 5, 9)


def test_init_decoding_on_device_partial_grid():
    run_init_decoding_on_device_case("init_decoding_on_device partial_grid", 3, 3, 8)


def test_load_channels_state_in_lanes():
    skip_no_cuda()
    lib = load_lib()
    nlanes = 3
    num_channels = 5
    lane_stride = 20
    channel_stride = 16
    lane_channel = 0
    lane_main_q = 2
    lane_extra = 6
    lane_global = 9
    lane_extra_global = 10
    lane_int_beam = 12
    lane_adaptive = 13
    ch_main_q = 0
    ch_extra = 2
    ch_global = 3
    ch_extra_global = 4
    ch_beam = 5
    adaptive_static = 4

    lane_counters = torch.full((nlanes, lane_stride), -123, device=DEVICE, dtype=torch.int32)
    channel_counters = torch.full((num_channels, channel_stride), -456, device=DEVICE, dtype=torch.int32)
    channel_f32 = channel_counters.view(torch.float32)
    channels = [1, 3, 4]
    beams = [8.5, 13.25, 2.0]
    for ilane, ch in enumerate(channels):
        lane_counters[ilane, lane_channel] = ch
        channel_counters[ch, ch_main_q + 0] = 100 + ch
        channel_counters[ch, ch_main_q + 1] = 200 + ch
        channel_counters[ch, ch_extra] = 300 + ch
        channel_counters[ch, ch_global] = 400 + ch
        channel_counters[ch, ch_extra_global] = 500 + ch
        channel_f32[ch, ch_beam] = beams[ilane]

    lib.triton_decoder_load_channels_state_in_lanes(
        ptr(lane_counters),
        ctypes.c_int(lane_stride),
        ctypes.c_int(lane_channel),
        ctypes.c_int(lane_main_q),
        ctypes.c_int(lane_extra),
        ctypes.c_int(lane_global),
        ctypes.c_int(lane_extra_global),
        ctypes.c_int(lane_int_beam),
        ctypes.c_int(lane_adaptive),
        ptr(channel_counters),
        ptr(channel_f32),
        ctypes.c_int(channel_stride),
        ctypes.c_int(ch_main_q),
        ctypes.c_int(ch_extra),
        ctypes.c_int(ch_global),
        ctypes.c_int(ch_extra_global),
        ctypes.c_int(ch_beam),
        ctypes.c_int(adaptive_static),
        ctypes.c_int(nlanes),
        null(),
    )
    torch.cuda.synchronize()

    for ilane, ch in enumerate(channels):
        beam_i = float_to_ordered_int(beams[ilane])
        check_tensor_eq(
            f"load_channels_state lane{ilane}",
            lane_counters[ilane, :15],
            [
                ch, -123,
                100 + ch, 200 + ch,
                -123, -123,
                300 + ch,
                -123, -123,
                400 + ch,
                500 + ch,
                -123,
                beam_i,
                beam_i,
                adaptive_static,
            ],
        )


def test_save_channels_state_from_lanes():
    skip_no_cuda()
    lib = load_lib()
    nlanes = 3
    num_channels = 5
    lane_stride = 20
    channel_stride = 16
    lane_channel = 0
    lane_main_q = 2
    lane_extra = 6
    lane_global = 9
    lane_extra_global = 10
    lane_int_beam = 12
    ch_main_q = 0
    ch_extra = 2
    ch_global = 3
    ch_extra_global = 4
    ch_beam = 5
    channels = [1, 3, 4]
    beams = [8.5, 13.25, 2.0]

    lane_counters = torch.full((nlanes, lane_stride), -123, device=DEVICE, dtype=torch.int32)
    channel_counters = torch.full((num_channels, channel_stride), -456, device=DEVICE, dtype=torch.int32)
    channel_f32 = channel_counters.view(torch.float32)
    for ilane, ch in enumerate(channels):
        lane_counters[ilane, lane_channel] = ch
        lane_counters[ilane, lane_main_q + 0] = 100 + ilane
        lane_counters[ilane, lane_main_q + 1] = 200 + ilane
        lane_counters[ilane, lane_extra] = 300 + ilane
        lane_counters[ilane, lane_global] = 400 + ilane
        lane_counters[ilane, lane_extra_global] = 500 + ilane
        lane_counters[ilane, lane_int_beam] = float_to_ordered_int(beams[ilane])

    lib.triton_decoder_save_channels_state_from_lanes(
        ptr(lane_counters),
        ctypes.c_int(lane_stride),
        ctypes.c_int(lane_channel),
        ctypes.c_int(lane_main_q),
        ctypes.c_int(lane_extra),
        ctypes.c_int(lane_global),
        ctypes.c_int(lane_extra_global),
        ctypes.c_int(lane_int_beam),
        ptr(channel_counters),
        ptr(channel_f32),
        ctypes.c_int(channel_stride),
        ctypes.c_int(ch_main_q),
        ctypes.c_int(ch_extra),
        ctypes.c_int(ch_global),
        ctypes.c_int(ch_extra_global),
        ctypes.c_int(ch_beam),
        ctypes.c_int(nlanes),
        null(),
    )
    torch.cuda.synchronize()

    for ilane, ch in enumerate(channels):
        check_tensor_eq(
            f"save_channels_state ch{ch}",
            channel_counters[ch, :6],
            [
                100 + ilane,
                200 + ilane,
                300 + ilane,
                400 + ilane,
                500 + ilane,
                float_to_ordered_int(beams[ilane]),
            ],
        )
    check_tensor_eq("save_channels_state untouched ch2", channel_counters[2, :6], [-456] * 6)


def test_compute_lane_offsets():
    skip_no_cuda()
    lib = load_lib()
    nlanes = 5
    lane_stride = 20
    lane_main_q = 2
    lane_extra = 6
    lane_emit = 7
    off_main = 14
    off_emit = 15
    off_extra = 16
    d_lanes = torch.full((nlanes + 1, lane_stride), -9, device=DEVICE, dtype=torch.int32)
    h_lanes = torch.full((nlanes + 1, lane_stride), -8, device=DEVICE, dtype=torch.int32)
    main_q_end = [3, 0, 5, 2, 4]
    emitting = [1, 2, 0, 3, 4]
    extra = [0, 2, 1, 0, 5]
    for i in range(nlanes):
        d_lanes[i, lane_main_q + 1] = main_q_end[i]
        d_lanes[i, lane_emit] = emitting[i]
        d_lanes[i, lane_extra] = extra[i]

    lib.triton_decoder_compute_lane_offsets(
        ptr(d_lanes),
        ptr(h_lanes),
        ctypes.c_int(lane_stride),
        ctypes.c_int(lane_main_q),
        ctypes.c_int(lane_emit),
        ctypes.c_int(lane_extra),
        ctypes.c_int(off_main),
        ctypes.c_int(off_emit),
        ctypes.c_int(off_extra),
        ctypes.c_int(nlanes),
        null(),
    )
    torch.cuda.synchronize()

    def prefix(vals):
        out = [0]
        for v in vals:
            out.append(out[-1] + v)
        return out

    expected_main = prefix(main_q_end)
    expected_emit = prefix(emitting)
    expected_extra = prefix(extra)
    for buf_name, lanes in (("device", d_lanes), ("host", h_lanes)):
        check_tensor_eq(f"compute_lane_offsets {buf_name} main", lanes[:nlanes + 1, off_main], expected_main)
        check_tensor_eq(f"compute_lane_offsets {buf_name} emit", lanes[:nlanes + 1, off_emit], expected_emit)
        check_tensor_eq(f"compute_lane_offsets {buf_name} extra", lanes[:nlanes + 1, off_extra], expected_extra)


def _run_concat_case(name, src, elem_words):
    lib = load_lib()
    nlanes = src.shape[0]
    src_ncols = src.shape[1]
    lengths = [3, 0, 5, 2]
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    lane_offsets = torch.tensor(offsets, device=DEVICE, dtype=torch.int32)
    concat = torch.full((offsets[-1], elem_words), -777, device=DEVICE, dtype=torch.int32)
    src_view = src.reshape(nlanes, src_ncols, elem_words)

    lib.triton_decoder_concatenate_lanes_data(
        ptr(src),
        ptr(concat),
        ptr(lane_offsets),
        ctypes.c_int(src_ncols),
        ctypes.c_int(1),
        ctypes.c_int(nlanes),
        ctypes.c_int(max(lengths)),
        ctypes.c_int(elem_words),
        null(),
    )
    torch.cuda.synchronize()

    expected_parts = []
    for ilane, length in enumerate(lengths):
        if length:
            expected_parts.append(src_view[ilane, :length, :].detach().cpu())
    expected = torch.cat(expected_parts, dim=0).reshape(-1)
    check_tensor_eq(name, concat.reshape(-1), expected)


def test_concatenate_lanes_data_int32():
    skip_no_cuda()
    src = torch.arange(4 * 8, device=DEVICE, dtype=torch.int32).reshape(4, 8)
    _run_concat_case("concatenate_lanes_data int32", src, 1)


def test_concatenate_lanes_data_costtype():
    skip_no_cuda()
    src_f32 = (torch.arange(4 * 8, device=DEVICE, dtype=torch.float32).reshape(4, 8) * 0.25) - 3.0
    _run_concat_case("concatenate_lanes_data costtype", src_f32.view(torch.int32), 1)


def test_concatenate_lanes_data_infotoken():
    skip_no_cuda()
    src = torch.arange(4 * 8 * 2, device=DEVICE, dtype=torch.int32).reshape(4, 8, 2)
    src[:, :, 1] = -src[:, :, 1] - 1
    _run_concat_case("concatenate_lanes_data infotoken", src, 2)


def test_concatenate_lanes_data_float2():
    skip_no_cuda()
    src_f32 = (torch.arange(4 * 8 * 2, device=DEVICE, dtype=torch.float32).reshape(4, 8, 2) * 0.125) + 1.5
    _run_concat_case("concatenate_lanes_data float2", src_f32.view(torch.int32), 2)


def test_get_best_cost_step1_step2():
    skip_no_cuda()
    lib = load_lib()
    nlanes = 2
    nchannels = 4
    lane_stride = 24
    channel_stride = 12
    lane_channel = 0
    lane_min_arg = 16
    lane_n_within = 18
    lane_reached = 19
    ch_main_q = 0
    ch_global = 2
    ch_min_final = 4
    ch_min_no_final = 6
    main_q_ncols = 8
    final_tokens_ncols = 8

    lanes = torch.full((nlanes, lane_stride), -1, device=DEVICE, dtype=torch.int32)
    channels = torch.full((nchannels, channel_stride), 0, device=DEVICE, dtype=torch.int32)
    main_q = torch.zeros((nchannels, main_q_ncols, 2), device=DEVICE, dtype=torch.int32)
    final_costs = torch.zeros((16,), device=DEVICE, dtype=torch.float32)
    final_tokens = torch.full((nlanes, final_tokens_ncols, 2), -99, device=DEVICE, dtype=torch.int32)
    channel_ids = [1, 2]
    costs = [[3.0, 1.0, 5.0, 2.0], [4.0, 2.5, 9.0]]
    states = [[3, 4, 5, 6], [7, 8, 9]]
    final_costs[4] = 0.25
    final_costs[8] = 0.5
    for ilane, ch in enumerate(channel_ids):
        lanes[ilane, lane_channel] = ch
        channels[ch, ch_main_q + 1] = len(costs[ilane])
        channels[ch, ch_global] = 100 * (ilane + 1)
        channels[ch, ch_min_final + 0] = 2147483647
        channels[ch, ch_min_final + 1] = 0
        channels[ch, ch_min_no_final + 0] = 2147483647
        channels[ch, ch_min_no_final + 1] = 0
        for idx, cost in enumerate(costs[ilane]):
            main_q[ch, idx, 0] = states[ilane][idx]
            main_q[ch, idx, 1] = float_to_ordered_int(cost)

    for use_final in (False, True):
        channels[:, ch_min_final + 0] = 2147483647
        channels[:, ch_min_no_final + 0] = 2147483647
        lanes[:, lane_n_within] = -1
        final_tokens.fill_(-99)
        lib.triton_decoder_get_best_cost_step1(
            ptr(lanes),
            ptr(channels),
            ptr(channels.view(torch.int64)),
            ptr(main_q),
            ptr(final_costs),
            ctypes.c_int(lane_stride),
            ctypes.c_int(lane_channel),
            ctypes.c_int(lane_n_within),
            ctypes.c_int(channel_stride),
            ctypes.c_int(ch_main_q),
            ctypes.c_int(ch_min_final),
            ctypes.c_int(ch_min_no_final),
            ctypes.c_int(main_q_ncols),
            ctypes.c_int(final_costs.numel()),
            ctypes.c_float(0.0),
            ctypes.c_int(main_q_ncols),
            ctypes.c_int(nlanes),
            ctypes.c_bool(use_final),
            null(),
        )
        lib.triton_decoder_get_best_cost_step2(
            ptr(lanes),
            ptr(channels),
            ptr(channels.view(torch.int64)),
            ptr(main_q),
            ptr(final_costs),
            ptr(final_tokens),
            ctypes.c_int(lane_stride),
            ctypes.c_int(lane_channel),
            ctypes.c_int(lane_min_arg),
            ctypes.c_int(lane_n_within),
            ctypes.c_int(lane_reached),
            ctypes.c_int(channel_stride),
            ctypes.c_int(ch_main_q),
            ctypes.c_int(ch_global),
            ctypes.c_int(ch_min_final),
            ctypes.c_int(ch_min_no_final),
            ctypes.c_int(main_q_ncols),
            ctypes.c_int(final_tokens_ncols),
            ctypes.c_int(final_costs.numel()),
            ctypes.c_float(2.0),
            ctypes.c_float(0.0),
            ctypes.c_int(main_q_ncols),
            ctypes.c_int(nlanes),
            ctypes.c_bool(use_final),
            null(),
        )
        torch.cuda.synchronize()
        suffix = "final" if use_final else "nofinal"
        if use_final:
            check_tensor_eq(f"get_best_cost step1/2 {suffix} lane0 min", lanes[0, lane_min_arg:lane_min_arg + 2], [float_to_ordered_int(1.25), 101])
            check_tensor_eq(f"get_best_cost step1/2 {suffix} lane0 reached", lanes[0, lane_reached:lane_reached + 1], [1])
            check_tensor_eq(f"get_best_cost step1/2 {suffix} lane0 n", lanes[0, lane_n_within:lane_n_within + 1], [1])
            check_tensor_eq(f"get_best_cost step1/2 {suffix} lane0 token", final_tokens[0, 0], [101, float_to_ordered_int(1.25)])
        else:
            check_tensor_eq(f"get_best_cost step1/2 {suffix} lane0 min", lanes[0, lane_min_arg:lane_min_arg + 2], [float_to_ordered_int(1.0), 101])
            check_tensor_eq(f"get_best_cost step1/2 {suffix} lane0 reached", lanes[0, lane_reached:lane_reached + 1], [0])
            check_tensor_eq(f"get_best_cost step1/2 {suffix} lane0 n", lanes[0, lane_n_within:lane_n_within + 1], [2])
            check_tensor_eq(f"get_best_cost step1/2 {suffix} lane0 tokens", final_tokens[0, :2, 0], [101, 103])


def test_get_best_cost_step3():
    skip_no_cuda()
    lib = load_lib()
    nlanes = 3
    lane_stride = 24
    min_arg = 16
    n_within = 18
    reached = 19
    d_lanes = torch.full((nlanes, lane_stride), -7, device=DEVICE, dtype=torch.int32)
    h_lanes = torch.full((nlanes, lane_stride), -8, device=DEVICE, dtype=torch.int32)
    for i in range(nlanes):
        d_lanes[i, min_arg + 0] = 100 + i
        d_lanes[i, min_arg + 1] = 200 + i
        d_lanes[i, n_within] = 3 + i
        d_lanes[i, reached] = i % 2
    lib.triton_decoder_get_best_cost_step3(
        ptr(d_lanes),
        ptr(h_lanes),
        ctypes.c_int(lane_stride),
        ctypes.c_int(min_arg),
        ctypes.c_int(n_within),
        ctypes.c_int(reached),
        ctypes.c_int(nlanes),
        null(),
    )
    torch.cuda.synchronize()
    for i in range(nlanes):
        check_tensor_eq(
            f"get_best_cost_step3 lane{i}",
            h_lanes[i, [min_arg, min_arg + 1, n_within, reached]],
            [100 + i, 200 + i, 3 + i, i % 2],
        )


def _setup_histogram_case(use_aux_q):
    nlanes = 2
    lane_stride = 24
    offsets = {
        "channel": 0,
        "main_q": 2,
        "post_aux": 5,
        "min_histo": 8,
        "max_histo": 9,
        "bin_width": 10,
        "min_int": 11,
        "int_beam": 12,
        "adaptive": 13,
        "cutoff": 15,
    }
    compute_byte = 73
    lanes = torch.zeros((nlanes, lane_stride), device=DEVICE, dtype=torch.int32)
    lane_u8 = lanes.view(torch.uint8).reshape(nlanes, lane_stride * 4)
    hist = torch.zeros((nlanes, 256), device=DEVICE, dtype=torch.int32)
    main_q = torch.zeros((3, 8, 2), device=DEVICE, dtype=torch.int32)
    aux_q = torch.zeros((nlanes, 8, 2), device=DEVICE, dtype=torch.int32)
    cost_sets = [[-1.0, 0.0, 1.0, 3.9, 10.0, 12.0], [0.1, 0.2, 4.1, 6.1]]
    channels = [1, 2]
    for ilane, costs in enumerate(cost_sets):
        lanes[ilane, offsets["channel"]] = channels[ilane]
        lanes[ilane, offsets["main_q"] + 1] = len(costs)
        lanes[ilane, offsets["post_aux"]] = len(costs)
        lanes[ilane, offsets["min_histo"]] = float_to_bits(0.0)
        lanes[ilane, offsets["max_histo"]] = float_to_bits(10.0)
        lanes[ilane, offsets["bin_width"]] = float_to_bits(2.0)
        if ilane == 1:
            lane_u8[ilane, compute_byte] = 1
        for idx, cost in enumerate(costs):
            if use_aux_q:
                aux_q[ilane, idx, 1] = float_to_ordered_int(cost)
            else:
                main_q[channels[ilane], idx, 1] = float_to_ordered_int(cost)
    return lanes, lane_u8, main_q, aux_q, hist, offsets, compute_byte, cost_sets


def _expected_hist(costs):
    bins = [0] * 256
    for cost in costs:
        extra = cost
        if extra <= 0.0:
            bins[0] += 1
        elif extra < 10.0:
            bins[int(extra // 2.0) + 1] += 1
    return bins


def test_compute_costs_histogram_main_and_aux():
    skip_no_cuda()
    lib = load_lib()
    for use_aux in (False, True):
        lanes, lane_u8, main_q, aux_q, hist, off, compute_byte, cost_sets = _setup_histogram_case(use_aux)
        lib.triton_decoder_compute_costs_histogram(
            ptr(lanes),
            ptr(lane_u8),
            ptr(main_q),
            ptr(aux_q),
            ptr(hist),
            ctypes.c_int(lanes.shape[1]),
            ctypes.c_int(off["channel"]),
            ctypes.c_int(off["post_aux"]),
            ctypes.c_int(off["main_q"]),
            ctypes.c_int(compute_byte),
            ctypes.c_int(off["min_histo"]),
            ctypes.c_int(off["max_histo"]),
            ctypes.c_int(off["bin_width"]),
            ctypes.c_int(main_q.shape[1]),
            ctypes.c_int(aux_q.shape[1]),
            ctypes.c_int(hist.shape[1]),
            ctypes.c_int(3),
            ctypes.c_int(8),
            ctypes.c_int(lanes.shape[0]),
            ctypes.c_bool(use_aux),
            null(),
        )
        torch.cuda.synchronize()
        suffix = "aux" if use_aux else "main"
        check_tensor_eq(f"compute_costs_histogram {suffix} lane0", hist[0, :8], _expected_hist(cost_sets[0])[:8])
        check_tensor_eq(f"compute_costs_histogram {suffix} lane1", hist[1, :8], _expected_hist(cost_sets[1])[:8])
        check_tensor_eq(f"compute_costs_histogram {suffix} flag0", lane_u8[0, compute_byte:compute_byte + 1], [1])


def test_update_beam_using_histogram():
    skip_no_cuda()
    lib = load_lib()
    nlanes = 2
    lane_stride = 24
    compute_byte = 73
    off_min_int = 11
    off_beam = 12
    off_adaptive = 13
    off_cutoff = 15
    off_min_histo = 8
    off_bin_width = 10
    lanes = torch.zeros((nlanes, lane_stride), device=DEVICE, dtype=torch.int32)
    lane_u8 = lanes.view(torch.uint8).reshape(nlanes, lane_stride * 4)
    hist = torch.zeros((nlanes, 256), device=DEVICE, dtype=torch.int32)
    lane_u8[:, compute_byte] = 1
    lanes[:, off_min_int] = float_to_ordered_int(0.0)
    lanes[:, off_min_histo] = float_to_bits(0.0)
    lanes[:, off_bin_width] = float_to_bits(2.0)
    hist[0, 0] = 1
    hist[0, 1] = 2
    hist[1, 0] = 5
    lib.triton_decoder_update_beam_using_histogram(
        ptr(lanes),
        ptr(lane_u8),
        ptr(hist),
        ctypes.c_int(lane_stride),
        ctypes.c_int(compute_byte),
        ctypes.c_int(off_beam),
        ctypes.c_int(off_adaptive),
        ctypes.c_int(off_cutoff),
        ctypes.c_int(off_min_int),
        ctypes.c_int(off_min_histo),
        ctypes.c_int(off_bin_width),
        ctypes.c_int(hist.shape[1]),
        ctypes.c_int(3),
        ctypes.c_int(nlanes),
        null(),
    )
    torch.cuda.synchronize()
    check_tensor_eq("update_beam lane0", lanes[0, [off_beam, off_adaptive, off_cutoff]], [float_to_ordered_int(2.0)] * 3)
    check_tensor_eq("update_beam lane1", lanes[1, [off_beam, off_adaptive, off_cutoff]], [float_to_ordered_int(0.0)] * 3)


def test_reset_for_frame_and_estimate_cutoff():
    skip_no_cuda()
    lib = load_lib()
    nlanes = 2
    nchannels = 4
    lane_stride = 28
    channel_stride = 10
    off_channel = 0
    off_main_q = 2
    off_main_req = 4
    off_aux_req = 5
    off_local = 6
    off_over = 7
    off_min = 8
    off_rel = 9
    off_beam = 10
    off_cutoff = 11
    off_prev_arg = 12
    compute_byte = 73
    ch_min_with_final = 4
    default_beam = 8.0
    recover_rate = 0.5

    lanes = torch.full((nlanes, lane_stride), -33, device=DEVICE, dtype=torch.int32)
    lane_u8 = lanes.view(torch.uint8).reshape(nlanes, lane_stride * 4)
    channels = torch.full((nchannels, channel_stride), -77, device=DEVICE, dtype=torch.int32)
    main_q = torch.zeros((nchannels, 8, 2), device=DEVICE, dtype=torch.int32)
    hist = torch.full((nlanes, 256), 9, device=DEVICE, dtype=torch.int32)
    arc_weights = torch.tensor([0.25, 1.0, 0.5], device=DEVICE, dtype=torch.float32)
    arc_pdf = torch.tensor([0, 1, 0], device=DEVICE, dtype=torch.int32)
    arc_e_offsets = torch.tensor([0, 0, 0, 2, 3], device=DEVICE, dtype=torch.int32)
    loglikes = torch.tensor([[-0.5, -1.25], [0.0, 0.0]], device=DEVICE, dtype=torch.float32)

    lanes[0, off_channel] = 1
    lanes[0, off_beam] = float_to_ordered_int(10.0)
    lanes[0, off_prev_arg] = 1
    lane_u8[0, compute_byte] = 1
    channels[1, ch_min_with_final + 0] = 123
    channels[1, ch_min_with_final + 1] = 456
    main_q[1, 1, 0] = 2
    main_q[1, 1, 1] = float_to_ordered_int(1.5)

    lanes[1, off_channel] = 2
    lanes[1, off_beam] = float_to_ordered_int(4.0)
    lanes[1, off_prev_arg] = 0
    lane_u8[1, compute_byte] = 1
    channels[2, ch_min_with_final + 0] = 789
    channels[2, ch_min_with_final + 1] = 111
    main_q[2, 0, 0] = 1
    main_q[2, 0, 1] = float_to_ordered_int(2.0)

    lib.triton_decoder_reset_for_frame_and_estimate_cutoff(
        ptr(lanes),
        ptr(lane_u8),
        ptr(channels),
        ptr(main_q),
        ptr(arc_weights),
        ptr(arc_pdf),
        ptr(arc_e_offsets),
        ptr(loglikes),
        ptr(hist),
        ctypes.c_int(lane_stride),
        ctypes.c_int(off_channel),
        ctypes.c_int(off_main_q),
        ctypes.c_int(off_main_req),
        ctypes.c_int(off_aux_req),
        ctypes.c_int(off_local),
        ctypes.c_int(off_over),
        ctypes.c_int(off_min),
        ctypes.c_int(off_rel),
        ctypes.c_int(off_beam),
        ctypes.c_int(off_cutoff),
        ctypes.c_int(off_prev_arg),
        ctypes.c_int(compute_byte),
        ctypes.c_int(channel_stride),
        ctypes.c_int(ch_min_with_final),
        ctypes.c_int(main_q.shape[1]),
        ctypes.c_int(hist.shape[1]),
        ctypes.c_int(arc_e_offsets.numel()),
        ctypes.c_int(arc_weights.numel()),
        ctypes.c_int(arc_pdf.numel()),
        ctypes.c_int(loglikes.shape[1]),
        ctypes.c_float(default_beam),
        ctypes.c_float(recover_rate),
        ctypes.c_int(nlanes),
        null(),
    )
    torch.cuda.synchronize()

    lane0_min = np.float32(1.5) + np.float32(0.25) + np.float32(0.5)
    lane0_beam = min(default_beam, 10.0 * recover_rate)
    check_tensor_eq("reset lane0 scalars", lanes[0, [off_over, off_main_req, off_aux_req, off_local, off_min, off_rel, off_beam, off_cutoff]], [
        0,
        0,
        0,
        0,
        float_to_ordered_int(lane0_min),
        2147483647,
        float_to_ordered_int(lane0_beam),
        float_to_ordered_int(np.float32(lane0_min) + np.float32(lane0_beam)),
    ])
    check_tensor_eq("reset lane1 scalars", lanes[1, [off_over, off_main_req, off_aux_req, off_local, off_min, off_rel, off_beam, off_cutoff]], [
        0,
        0,
        0,
        0,
        2147483647,
        2147483647,
        float_to_ordered_int(2.0),
        2147483647,
    ])
    check_tensor_eq("reset compute flags", lane_u8[:, compute_byte], [0, 0])
    check_tensor_eq("reset ch1 min_with_final", channels[1, ch_min_with_final:ch_min_with_final + 2], [2147483647, 456])
    check_tensor_eq("reset ch2 min_with_final", channels[2, ch_min_with_final:ch_min_with_final + 2], [2147483647, 111])
    check_tensor_eq("reset hist lane0", hist[0, :8], [0] * 8)
    check_tensor_eq("reset hist lane1", hist[1, :8], [0] * 8)
    check_tensor_eq("reset hist tail", hist[:, 255], [9, 9])


def _run_post_expand_case(name, is_emitting):
    skip_no_cuda()
    lib = load_lib()
    nlanes = 2
    lane_stride = 32
    off_post_aux = 2
    off_over = 3
    off_aux_end = 4
    off_aux_req = 5
    off_main_q = 6
    off_main_req = 8
    off_main_global = 9
    off_extra_global = 10
    off_extra = 11
    off_local = 12
    off_min = 13
    off_beam = 14
    off_adaptive = 15
    off_cutoff = 17
    off_min_h = 18
    off_max_h = 19
    off_bin = 20
    adaptive_static = 6

    d_lanes = torch.full((nlanes, lane_stride), -1, device=DEVICE, dtype=torch.int32)
    h_lanes = torch.full((nlanes, lane_stride), -2, device=DEVICE, dtype=torch.int32)
    d_lanes[0, off_main_q + 1] = 5
    d_lanes[0, off_extra] = 2
    d_lanes[0, off_aux_end] = 7
    d_lanes[0, off_over] = 3
    d_lanes[0, off_min] = float_to_ordered_int(1.25)
    d_lanes[0, off_beam] = float_to_ordered_int(4.0)
    d_lanes[0, off_main_global] = 100
    d_lanes[0, off_extra_global] = 200

    lib.triton_decoder_post_expand(
        ptr(d_lanes),
        ptr(h_lanes),
        ctypes.c_int(lane_stride),
        ctypes.c_int(off_post_aux),
        ctypes.c_int(off_over),
        ctypes.c_int(off_aux_end),
        ctypes.c_int(off_aux_req),
        ctypes.c_int(off_main_q),
        ctypes.c_int(off_main_req),
        ctypes.c_int(off_main_global),
        ctypes.c_int(off_extra_global),
        ctypes.c_int(off_extra),
        ctypes.c_int(off_local),
        ctypes.c_int(off_min),
        ctypes.c_int(off_beam),
        ctypes.c_int(off_adaptive),
        ctypes.c_int(off_cutoff),
        ctypes.c_int(off_min_h),
        ctypes.c_int(off_max_h),
        ctypes.c_int(off_bin),
        ctypes.c_int(adaptive_static),
        ctypes.c_int(nlanes),
        ctypes.c_bool(is_emitting),
        null(),
    )
    torch.cuda.synchronize()

    beam_i = float_to_ordered_int(4.0)
    cutoff_i = float_to_ordered_int(np.float32(1.25) + np.float32(4.0))
    check_tensor_eq(f"{name} host copy", h_lanes[0, [off_post_aux, off_over]], [7, 3])
    check_tensor_eq(f"{name} base reset", d_lanes[0, [off_post_aux, off_aux_end, off_aux_req, off_adaptive, off_adaptive + 1, off_cutoff]], [7, 0, 0, beam_i, adaptive_static, cutoff_i])
    if is_emitting:
        check_tensor_eq(f"{name} emit fields", d_lanes[0, [off_main_q, off_main_q + 1, off_main_req, off_main_global, off_extra_global, off_min_h, off_max_h, off_bin]], [
            0,
            0,
            0,
            105,
            202,
            float_to_bits(1.25),
            float_to_bits(5.25),
            float_to_bits(np.float32(4.0 / 254.0)),
        ])
    else:
        check_tensor_eq(f"{name} nonemit fields", d_lanes[0, [off_main_q, off_main_q + 1, off_main_req, off_local, off_main_global, off_extra_global]], [
            0,
            5,
            5,
            5,
            100,
            200,
        ])


def test_post_expand_emit():
    _run_post_expand_case("post_expand emit", True)


def test_post_expand_nonemit():
    _run_post_expand_case("post_expand nonemit", False)


def test_post_contract_and_preprocess():
    skip_no_cuda()
    lib = load_lib()
    nlanes = 2
    lane_stride = 24
    off_main_q = 6
    off_over = 8
    off_emit = 9
    d_lanes = torch.full((nlanes, lane_stride), -1, device=DEVICE, dtype=torch.int32)
    h_lanes = torch.full((nlanes, lane_stride), -2, device=DEVICE, dtype=torch.int32)
    d_lanes[0, off_main_q + 0] = 7
    d_lanes[0, off_main_q + 1] = 5
    d_lanes[0, off_over] = 3
    d_lanes[0, off_emit] = 99

    lib.triton_decoder_post_contract_and_preprocess(
        ptr(d_lanes),
        ptr(h_lanes),
        ctypes.c_int(lane_stride),
        ctypes.c_int(off_main_q),
        ctypes.c_int(off_over),
        ctypes.c_int(off_emit),
        ctypes.c_int(nlanes),
        null(),
    )
    torch.cuda.synchronize()

    check_tensor_eq("post_contract host copy", h_lanes[0, [off_main_q, off_main_q + 1, off_over]], [7, 5, 3])
    check_tensor_eq("post_contract emit min", d_lanes[0, off_emit:off_emit + 1], [5])


def test_fill_hashmap_with_main_q():
    skip_no_cuda()
    lib = load_lib()
    nlanes = 1
    nchannels = 2
    lane_stride = 24
    channel_stride = 10
    off_channel = 0
    off_main_q = 2
    off_min = 8
    off_cutoff = 10
    off_prev_arg = 11
    off_global = 12
    ch_min_without = 4
    q_limit = 4
    hashmap_capacity = 7
    hashmap_ncols = 11

    lanes = torch.zeros((nlanes, lane_stride), device=DEVICE, dtype=torch.int32)
    channels = torch.full((nchannels, channel_stride), -1, device=DEVICE, dtype=torch.int32)
    main_q = torch.zeros((nchannels, 8, 2), device=DEVICE, dtype=torch.int32)
    state_hash = torch.full((nlanes, 8), -9, device=DEVICE, dtype=torch.int32)
    local_idx = torch.full((nlanes, 8), -1, device=DEVICE, dtype=torch.int32)
    hashmap = torch.zeros((nlanes, hashmap_ncols, 2), device=DEVICE, dtype=torch.int64)
    hashmap_i32 = hashmap.view(torch.int32)

    lanes[0, off_channel] = 1
    lanes[0, off_main_q + 1] = 3
    lanes[0, off_min] = float_to_ordered_int(1.0)
    lanes[0, off_cutoff] = float_to_ordered_int(4.0)
    lanes[0, off_global] = 100
    main_q[1, 0] = torch.tensor([1, float_to_ordered_int(2.0)], device=DEVICE, dtype=torch.int32)
    main_q[1, 1] = torch.tensor([2, float_to_ordered_int(1.0)], device=DEVICE, dtype=torch.int32)
    main_q[1, 2] = torch.tensor([3, float_to_ordered_int(3.5)], device=DEVICE, dtype=torch.int32)

    lib.triton_decoder_fill_hashmap_with_main_q(
        ptr(lanes),
        ptr(channels),
        ptr(main_q),
        ptr(state_hash),
        ptr(local_idx),
        ptr(hashmap),
        ctypes.c_int(lane_stride),
        ctypes.c_int(off_channel),
        ctypes.c_int(off_main_q),
        ctypes.c_int(off_min),
        ctypes.c_int(off_cutoff),
        ctypes.c_int(off_prev_arg),
        ctypes.c_int(off_global),
        ctypes.c_int(channel_stride),
        ctypes.c_int(ch_min_without),
        ctypes.c_int(main_q.shape[1]),
        ctypes.c_int(state_hash.shape[1]),
        ctypes.c_int(local_idx.shape[1]),
        ctypes.c_int(hashmap_ncols),
        ctypes.c_int(hashmap_capacity),
        ctypes.c_int(q_limit),
        ctypes.c_int(nlanes),
        null(),
    )
    torch.cuda.synchronize()

    check_tensor_eq("fill_hash lane cutoff", lanes[0, [off_cutoff, off_prev_arg]], [float_to_ordered_int(3.0), 1])
    check_tensor_eq("fill_hash local_idx", local_idx[0, :3], [0, 0, 0])
    check_tensor_eq("fill_hash state_hash", state_hash[0, :3], [1, 2, 3])
    check_tensor_eq("fill_hash normalized costs", main_q[1, :3, 1], [
        float_to_ordered_int(1.0),
        float_to_ordered_int(0.0),
        float_to_ordered_int(2.5),
    ])
    check_tensor_eq("fill_hash channel min_without", channels[1, ch_min_without:ch_min_without + 2], [float_to_ordered_int(0.0), 101])
    check_tensor_eq("fill_hash hashmap keys", hashmap_i32[0, [1, 2, 3], 0], [1, 2, 3])
    check_tensor_eq("fill_hash hashmap counts", hashmap_i32[0, [1, 2, 3], 1], [1, 1, 1])


def test_nonemitting_preprocess_and_contract():
    skip_no_cuda()
    lib = load_lib()
    nlanes = 1
    nchannels = 2
    lane_stride = 24
    off_channel = 0
    off_post_aux = 2
    off_cutoff = 3
    off_main_req = 4
    off_main_q = 5
    off_over = 7

    lanes = torch.zeros((nlanes, lane_stride), device=DEVICE, dtype=torch.int32)
    lanes[0, off_channel] = 1
    lanes[0, off_post_aux] = 3
    lanes[0, off_cutoff] = float_to_ordered_int(4.0)
    lanes[0, off_main_req] = 5
    lanes[0, off_main_q + 1] = 5

    main_q = torch.zeros((nchannels, 8, 2), device=DEVICE, dtype=torch.int32)
    deg_prefix = torch.full((nchannels, 8), -1, device=DEVICE, dtype=torch.int32)
    arc_offsets = torch.full((nchannels, 8), -1, device=DEVICE, dtype=torch.int32)
    acoustic = torch.full((nlanes, 8), -1.0, device=DEVICE, dtype=torch.float32)
    main_info = torch.full((nlanes, 8, 2), -1, device=DEVICE, dtype=torch.int32)
    aux_q = torch.zeros((nlanes, 8, 2), device=DEVICE, dtype=torch.int32)
    aux_info = torch.zeros((nlanes, 8, 2), device=DEVICE, dtype=torch.int32)
    arc_ne_offsets = torch.tensor([0, 2, 3, 5, 5], device=DEVICE, dtype=torch.int32)

    aux_q[0, 0] = torch.tensor([0, float_to_ordered_int(2.0)], device=DEVICE, dtype=torch.int32)
    aux_q[0, 1] = torch.tensor([1, float_to_ordered_int(5.0)], device=DEVICE, dtype=torch.int32)
    aux_q[0, 2] = torch.tensor([2, float_to_ordered_int(3.0)], device=DEVICE, dtype=torch.int32)
    aux_info[0, 0] = torch.tensor([50, 7], device=DEVICE, dtype=torch.int32)
    aux_info[0, 1] = torch.tensor([51, 8], device=DEVICE, dtype=torch.int32)
    aux_info[0, 2] = torch.tensor([52, 9], device=DEVICE, dtype=torch.int32)

    lib.triton_decoder_nonemitting_preprocess_and_contract(
        ptr(lanes),
        ptr(main_q),
        ptr(deg_prefix),
        ptr(arc_offsets),
        ptr(acoustic),
        ptr(main_info),
        ptr(aux_q),
        ptr(aux_info),
        ptr(arc_ne_offsets),
        ctypes.c_int(lane_stride),
        ctypes.c_int(off_channel),
        ctypes.c_int(off_post_aux),
        ctypes.c_int(off_cutoff),
        ctypes.c_int(off_main_req),
        ctypes.c_int(off_main_q),
        ctypes.c_int(off_over),
        ctypes.c_int(main_q.shape[1]),
        ctypes.c_int(deg_prefix.shape[1]),
        ctypes.c_int(arc_offsets.shape[1]),
        ctypes.c_int(acoustic.shape[1]),
        ctypes.c_int(main_info.shape[1]),
        ctypes.c_int(aux_q.shape[1]),
        ctypes.c_int(aux_info.shape[1]),
        ctypes.c_int(arc_ne_offsets.numel()),
        ctypes.c_int(main_q.shape[1]),
        ctypes.c_int(8),
        ctypes.c_int(nlanes),
        null(),
    )
    torch.cuda.synchronize()

    check_tensor_eq("nonemit_pre main_q state", main_q[1, 5:7].reshape(-1), [0, float_to_ordered_int(2.0), 2, float_to_ordered_int(3.0)])
    check_tensor_eq("nonemit_pre deg_prefix", deg_prefix[1, 5:7], [0, 2])
    check_tensor_eq("nonemit_pre arc_offsets", arc_offsets[1, 5:7], [0, 3])
    check_tensor_eq("nonemit_pre info", main_info[0, 5:7].reshape(-1), [50, 7, 52, 9])
    check_tensor_eq("nonemit_pre acoustic", acoustic[0, 5:7], [0.0, 0.0])
    check_tensor_eq("nonemit_pre lane", lanes[0, [off_main_req, off_main_q, off_main_q + 1, off_over]], [7, 4, 7, 0])


def test_expand_arcs_nonemit():
    skip_no_cuda()
    lib = load_lib()
    nlanes = 1
    nchannels = 2
    lane_stride = 24
    off_channel = 0
    off_local = 2
    off_main_q = 3
    off_aux_req = 5
    off_aux_end = 6
    off_over = 7
    off_min = 8
    off_cutoff = 9
    off_global = 10

    lanes = torch.zeros((nlanes, lane_stride), device=DEVICE, dtype=torch.int32)
    lanes[0, off_channel] = 1
    lanes[0, off_local] = 0
    lanes[0, off_main_q + 0] = 3
    lanes[0, off_main_q + 1] = 2
    lanes[0, off_min] = 2147483647
    lanes[0, off_cutoff] = float_to_ordered_int(10.0)
    lanes[0, off_global] = 100

    main_q = torch.zeros((nchannels, 8, 2), device=DEVICE, dtype=torch.int32)
    main_q[1, 0] = torch.tensor([10, float_to_ordered_int(1.0)], device=DEVICE, dtype=torch.int32)
    main_q[1, 1] = torch.tensor([20, float_to_ordered_int(2.0)], device=DEVICE, dtype=torch.int32)
    deg_prefix = torch.zeros((nchannels, 8), device=DEVICE, dtype=torch.int32)
    deg_prefix[1, 0] = 0
    deg_prefix[1, 1] = 2
    arc_offsets = torch.zeros((nchannels, 8), device=DEVICE, dtype=torch.int32)
    arc_offsets[1, 0] = 0
    arc_offsets[1, 1] = 2
    aux_q = torch.zeros((nlanes, 8, 2), device=DEVICE, dtype=torch.int32)
    aux_info = torch.zeros((nlanes, 8, 2), device=DEVICE, dtype=torch.int32)
    arc_next = torch.tensor([4, 5, 6], device=DEVICE, dtype=torch.int32)
    arc_w = torch.tensor([0.5, 1.0, 2.0], device=DEVICE, dtype=torch.float32)
    arc_pdf = torch.zeros((3,), device=DEVICE, dtype=torch.int32)
    loglikes = torch.zeros((nlanes, 8), device=DEVICE, dtype=torch.float32)

    lib.triton_decoder_expand_arcs(
        ptr(lanes),
        ptr(main_q),
        ptr(deg_prefix),
        ptr(arc_offsets),
        ptr(aux_q),
        ptr(aux_info),
        ptr(arc_next),
        ptr(arc_w),
        ptr(arc_pdf),
        ptr(loglikes),
        ctypes.c_int(lane_stride),
        ctypes.c_int(off_channel),
        ctypes.c_int(off_local),
        ctypes.c_int(off_main_q),
        ctypes.c_int(off_aux_req),
        ctypes.c_int(off_aux_end),
        ctypes.c_int(off_over),
        ctypes.c_int(off_min),
        ctypes.c_int(off_cutoff),
        ctypes.c_int(off_global),
        ctypes.c_int(main_q.shape[1]),
        ctypes.c_int(deg_prefix.shape[1]),
        ctypes.c_int(arc_offsets.shape[1]),
        ctypes.c_int(aux_q.shape[1]),
        ctypes.c_int(aux_info.shape[1]),
        ctypes.c_int(arc_next.numel()),
        ctypes.c_int(arc_w.numel()),
        ctypes.c_int(arc_pdf.numel()),
        ctypes.c_int(loglikes.shape[1]),
        ctypes.c_int(aux_q.shape[1]),
        ctypes.c_int(8),
        ctypes.c_int(nlanes),
        ctypes.c_bool(False),
        null(),
    )
    torch.cuda.synchronize()

    check_tensor_eq("expand_nonemit aux_q", aux_q[0, :3].reshape(-1), [4, float_to_ordered_int(1.5), 5, float_to_ordered_int(2.0), 6, float_to_ordered_int(4.0)])
    check_tensor_eq("expand_nonemit info", aux_info[0, :3].reshape(-1), [100, 0, 100, 1, 101, 2])
    check_tensor_eq("expand_nonemit lane", lanes[0, [off_aux_req, off_aux_end, off_min, off_over]], [3, 3, float_to_ordered_int(1.5), 0])


def test_expand_arcs_emit():
    skip_no_cuda()
    lib = load_lib()
    nlanes = 1
    nchannels = 2
    lane_stride = 24
    off_channel = 0
    off_local = 2
    off_main_q = 3
    off_aux_req = 5
    off_aux_end = 6
    off_over = 7
    off_min = 8
    off_cutoff = 9
    off_global = 10

    lanes = torch.zeros((nlanes, lane_stride), device=DEVICE, dtype=torch.int32)
    lanes[0, off_channel] = 1
    lanes[0, off_local] = 0
    lanes[0, off_main_q + 0] = 1
    lanes[0, off_main_q + 1] = 1
    lanes[0, off_min] = 2147483647
    lanes[0, off_cutoff] = float_to_ordered_int(10.0)
    lanes[0, off_global] = 200

    main_q = torch.zeros((nchannels, 8, 2), device=DEVICE, dtype=torch.int32)
    main_q[1, 0] = torch.tensor([10, float_to_ordered_int(1.0)], device=DEVICE, dtype=torch.int32)
    deg_prefix = torch.zeros((nchannels, 8), device=DEVICE, dtype=torch.int32)
    arc_offsets = torch.zeros((nchannels, 8), device=DEVICE, dtype=torch.int32)
    aux_q = torch.zeros((nlanes, 8, 2), device=DEVICE, dtype=torch.int32)
    aux_info = torch.zeros((nlanes, 8, 2), device=DEVICE, dtype=torch.int32)
    arc_next = torch.tensor([9], device=DEVICE, dtype=torch.int32)
    arc_w = torch.tensor([0.5], device=DEVICE, dtype=torch.float32)
    arc_pdf = torch.tensor([3], device=DEVICE, dtype=torch.int32)
    loglikes = torch.zeros((nlanes, 8), device=DEVICE, dtype=torch.float32)
    loglikes[0, 3] = -1.25

    lib.triton_decoder_expand_arcs(
        ptr(lanes),
        ptr(main_q),
        ptr(deg_prefix),
        ptr(arc_offsets),
        ptr(aux_q),
        ptr(aux_info),
        ptr(arc_next),
        ptr(arc_w),
        ptr(arc_pdf),
        ptr(loglikes),
        ctypes.c_int(lane_stride),
        ctypes.c_int(off_channel),
        ctypes.c_int(off_local),
        ctypes.c_int(off_main_q),
        ctypes.c_int(off_aux_req),
        ctypes.c_int(off_aux_end),
        ctypes.c_int(off_over),
        ctypes.c_int(off_min),
        ctypes.c_int(off_cutoff),
        ctypes.c_int(off_global),
        ctypes.c_int(main_q.shape[1]),
        ctypes.c_int(deg_prefix.shape[1]),
        ctypes.c_int(arc_offsets.shape[1]),
        ctypes.c_int(aux_q.shape[1]),
        ctypes.c_int(aux_info.shape[1]),
        ctypes.c_int(arc_next.numel()),
        ctypes.c_int(arc_w.numel()),
        ctypes.c_int(arc_pdf.numel()),
        ctypes.c_int(loglikes.shape[1]),
        ctypes.c_int(aux_q.shape[1]),
        ctypes.c_int(8),
        ctypes.c_int(nlanes),
        ctypes.c_bool(True),
        null(),
    )
    torch.cuda.synchronize()

    check_tensor_eq("expand_emit aux_q", aux_q[0, :1].reshape(-1), [9, float_to_ordered_int(2.75)])
    check_tensor_eq("expand_emit info", aux_info[0, :1].reshape(-1), [200, 0])
    check_tensor_eq("expand_emit lane", lanes[0, [off_aux_req, off_aux_end, off_min, off_over]], [1, 1, float_to_ordered_int(2.75), 0])


def test_emitting_preprocess_step1():
    skip_no_cuda()
    lib = load_lib()
    nlanes = 1
    nchannels = 2
    lane_stride = 24
    off_channel = 0
    off_main_q = 2
    off_rel = 9
    off_cutoff = 10
    hashmap_ncols = 11

    lanes = torch.full((nlanes, lane_stride), 0, device=DEVICE, dtype=torch.int32)
    lanes[0, off_channel] = 1
    lanes[0, off_main_q + 1] = 3
    lanes[0, off_cutoff] = float_to_ordered_int(10.0)
    lanes[0, off_rel] = 2147483647

    main_q = torch.zeros((nchannels, 8, 2), device=DEVICE, dtype=torch.int32)
    main_q[1, 0] = torch.tensor([1, float_to_ordered_int(2.0)], device=DEVICE, dtype=torch.int32)
    main_q[1, 1] = torch.tensor([2, float_to_ordered_int(1.0)], device=DEVICE, dtype=torch.int32)
    main_q[1, 2] = torch.tensor([3, float_to_ordered_int(3.0)], device=DEVICE, dtype=torch.int32)
    main_q_arc = torch.full((nchannels, 8), -1, device=DEVICE, dtype=torch.int32)
    deg_prefix = torch.full((nchannels, 8), -1, device=DEVICE, dtype=torch.int32)
    extra_prefix = torch.full((nlanes, 8), -1, device=DEVICE, dtype=torch.int32)
    block_sums = torch.full((nlanes, 8, 2), -1, device=DEVICE, dtype=torch.int32)
    state_hash = torch.tensor([[1, 2, 3, 0, 0, 0, 0, 0]], device=DEVICE, dtype=torch.int32)
    hashmap = torch.zeros((nlanes, hashmap_ncols, 2), device=DEVICE, dtype=torch.int64)
    hashmap_i32 = hashmap.view(torch.int32)
    hashmap_u64 = hashmap
    arc_e_offsets = torch.tensor([0, 0, 2, 3, 3], device=DEVICE, dtype=torch.int32)
    final_costs = torch.zeros((8,), device=DEVICE, dtype=torch.float32)
    final_costs[2] = 0.5
    hashmap_i32[0, 1, 1] = 2
    hashmap_i32[0, 2, 1] = 1
    hashmap_i32[0, 3, 1] = 1
    hashmap_u64[0, 1, 1] = np.int64((np.uint64(float_to_ordered_int(2.0)) << np.uint64(32)) | np.uint64(0))
    hashmap_u64[0, 2, 1] = np.int64((np.uint64(float_to_ordered_int(1.0)) << np.uint64(32)) | np.uint64(1))
    hashmap_u64[0, 3, 1] = np.int64((np.uint64(float_to_ordered_int(3.0)) << np.uint64(32)) | np.uint64(2))

    lib.triton_decoder_emitting_preprocess_step1(
        ptr(lanes),
        ptr(main_q),
        ptr(main_q_arc),
        ptr(deg_prefix),
        ptr(extra_prefix),
        ptr(block_sums),
        ptr(state_hash),
        ptr(hashmap),
        ptr(arc_e_offsets),
        ptr(final_costs),
        ctypes.c_int(lane_stride),
        ctypes.c_int(off_channel),
        ctypes.c_int(off_main_q),
        ctypes.c_int(off_cutoff),
        ctypes.c_int(off_rel),
        ctypes.c_int(main_q.shape[1]),
        ctypes.c_int(main_q_arc.shape[1]),
        ctypes.c_int(deg_prefix.shape[1]),
        ctypes.c_int(extra_prefix.shape[1]),
        ctypes.c_int(block_sums.shape[1]),
        ctypes.c_int(state_hash.shape[1]),
        ctypes.c_int(hashmap_ncols),
        ctypes.c_int(arc_e_offsets.numel()),
        ctypes.c_int(final_costs.numel()),
        ctypes.c_float(0.0),
        ctypes.c_int(8),
        ctypes.c_int(nlanes),
        null(),
    )
    torch.cuda.synchronize()

    check_tensor_eq("emit_step1 arc_offsets", main_q_arc[1, :3], [0, 2, 3])
    check_tensor_eq("emit_step1 deg_prefix", deg_prefix[1, :3], [0, 2, 3])
    check_tensor_eq("emit_step1 extra_prefix", extra_prefix[0, :3], [0, 2, 2])
    check_tensor_eq("emit_step1 state_hash", state_hash[0, :3], [-2, -3, -4])
    check_tensor_eq("emit_step1 block_sum", block_sums[0, 0], [3, 2])
    check_tensor_eq("emit_step1 int_relative", lanes[0, off_rel:off_rel + 1], [float_to_ordered_int(1.5)])


def test_emitting_preprocess_step2():
    skip_no_cuda()
    lib = load_lib()
    nlanes = 1
    lane_stride = 24
    off_main_q = 2
    off_extra = 6
    lanes = torch.zeros((nlanes, lane_stride), device=DEVICE, dtype=torch.int32)
    lanes[0, off_main_q + 1] = 600
    block_sums = torch.zeros((nlanes, 4, 2), device=DEVICE, dtype=torch.int32)
    block_sums[0, 0] = torch.tensor([3, 2], device=DEVICE, dtype=torch.int32)
    block_sums[0, 1] = torch.tensor([4, 1], device=DEVICE, dtype=torch.int32)
    block_sums[0, 2] = torch.tensor([0, 0], device=DEVICE, dtype=torch.int32)

    lib.triton_decoder_emitting_preprocess_step2(
        ptr(lanes),
        ptr(block_sums),
        ctypes.c_int(lane_stride),
        ctypes.c_int(off_main_q),
        ctypes.c_int(off_extra),
        ctypes.c_int(block_sums.shape[1]),
        ctypes.c_int(nlanes),
        null(),
    )
    torch.cuda.synchronize()

    check_tensor_eq("emit_step2 block_sums0", block_sums[0, 0], [0, 0])
    check_tensor_eq("emit_step2 block_sums1", block_sums[0, 1], [3, 2])
    check_tensor_eq("emit_step2 block_sums2", block_sums[0, 2], [7, 3])
    check_tensor_eq("emit_step2 totals", lanes[0, [off_main_q, off_extra]], [7, 3])


def test_emitting_preprocess_step3():
    skip_no_cuda()
    lib = load_lib()
    nlanes = 1
    nchannels = 2
    lane_stride = 24
    off_channel = 0
    off_main_q = 2
    hashmap_ncols = 11

    lanes = torch.zeros((nlanes, lane_stride), device=DEVICE, dtype=torch.int32)
    lanes[0, off_channel] = 1
    lanes[0, off_main_q + 1] = 3
    deg_prefix = torch.tensor([[0] * 8, [0, 2, 3, 0, 0, 0, 0, 0]], device=DEVICE, dtype=torch.int32)
    extra_prefix = torch.tensor([[0, 2, 2, 0, 0, 0, 0, 0]], device=DEVICE, dtype=torch.int32)
    block_sums = torch.zeros((nlanes, 8, 2), device=DEVICE, dtype=torch.int32)
    block_sums[0, 0] = torch.tensor([5, 7], device=DEVICE, dtype=torch.int32)
    state_hash = torch.tensor([[-2, 2, 3, 0, 0, 0, 0, 0]], device=DEVICE, dtype=torch.int32)
    hashmap = torch.zeros((nlanes, hashmap_ncols, 2), device=DEVICE, dtype=torch.int64)
    hashmap[0, 1, 1] = np.int64((np.uint64(float_to_ordered_int(0.0)) << np.uint64(32)) | np.uint64(0))

    lib.triton_decoder_emitting_preprocess_step3(
        ptr(lanes),
        ptr(deg_prefix),
        ptr(extra_prefix),
        ptr(block_sums),
        ptr(state_hash),
        ptr(hashmap),
        ctypes.c_int(lane_stride),
        ctypes.c_int(off_channel),
        ctypes.c_int(off_main_q),
        ctypes.c_int(deg_prefix.shape[1]),
        ctypes.c_int(extra_prefix.shape[1]),
        ctypes.c_int(block_sums.shape[1]),
        ctypes.c_int(state_hash.shape[1]),
        ctypes.c_int(hashmap_ncols),
        ctypes.c_int(8),
        ctypes.c_int(nlanes),
        null(),
    )
    torch.cuda.synchronize()

    check_tensor_eq("emit_step3 deg_prefix", deg_prefix[1, :3], [5, 7, 8])
    check_tensor_eq("emit_step3 hashmap_pack_arg", torch.tensor([int(hashmap[0, 1, 1].cpu().item() & 0xFFFFFFFF)], dtype=torch.int64), [7])


def test_emitting_preprocess_step4():
    skip_no_cuda()
    lib = load_lib()
    nlanes = 1
    nchannels = 2
    lane_stride = 24
    off_channel = 0
    off_main_q = 2
    off_extra_global = 10
    hashmap_ncols = 11

    lanes = torch.zeros((nlanes, lane_stride), device=DEVICE, dtype=torch.int32)
    lanes[0, off_channel] = 1
    lanes[0, off_main_q + 1] = 2
    lanes[0, off_extra_global] = 100
    main_q = torch.zeros((nchannels, 8, 2), device=DEVICE, dtype=torch.int32)
    main_q[1, 0] = torch.tensor([1, float_to_ordered_int(0.0)], device=DEVICE, dtype=torch.int32)
    main_q[1, 1] = torch.tensor([1, float_to_ordered_int(1.0)], device=DEVICE, dtype=torch.int32)
    main_q_info = torch.zeros((nlanes, 8, 2), device=DEVICE, dtype=torch.int32)
    main_q_info[0, 0] = torch.tensor([50, 7], device=DEVICE, dtype=torch.int32)
    main_q_info[0, 1] = torch.tensor([51, 8], device=DEVICE, dtype=torch.int32)
    acoustic = torch.zeros((nlanes, 8), device=DEVICE, dtype=torch.float32)
    acoustic[0, 0] = 0.25
    acoustic[0, 1] = 0.75
    extra_prev = torch.zeros((nlanes, 8, 2), device=DEVICE, dtype=torch.int32)
    extra_cost = torch.zeros((nlanes, 8, 2), device=DEVICE, dtype=torch.float32)
    local_idx = torch.tensor([[0, 1, 0, 0, 0, 0, 0, 0]], device=DEVICE, dtype=torch.int32)
    state_hash = torch.tensor([[-2, 1, 0, 0, 0, 0, 0, 0]], device=DEVICE, dtype=torch.int32)
    hashmap = torch.zeros((nlanes, hashmap_ncols, 2), device=DEVICE, dtype=torch.int64)
    hashmap_i32 = hashmap.view(torch.int32)
    hashmap_i32[0, 1, 1] = 2
    hashmap[0, 1, 1] = np.int64((np.uint64(float_to_ordered_int(0.0)) << np.uint64(32)) | np.uint64(5))

    lib.triton_decoder_emitting_preprocess_step4(
        ptr(lanes),
        ptr(main_q),
        ptr(main_q_info),
        ptr(acoustic),
        ptr(extra_prev),
        ptr(extra_cost),
        ptr(local_idx),
        ptr(state_hash),
        ptr(hashmap),
        ctypes.c_int(lane_stride),
        ctypes.c_int(off_channel),
        ctypes.c_int(off_main_q),
        ctypes.c_int(off_extra_global),
        ctypes.c_int(main_q.shape[1]),
        ctypes.c_int(main_q_info.shape[1]),
        ctypes.c_int(acoustic.shape[1]),
        ctypes.c_int(extra_prev.shape[1]),
        ctypes.c_int(extra_cost.shape[1]),
        ctypes.c_int(local_idx.shape[1]),
        ctypes.c_int(state_hash.shape[1]),
        ctypes.c_int(hashmap_ncols),
        ctypes.c_int(8),
        ctypes.c_int(nlanes),
        null(),
    )
    torch.cuda.synchronize()

    check_tensor_eq("emit_step4 info", main_q_info[0, :2].reshape(-1), [105, -2, 105, -2])
    check_tensor_eq("emit_step4 moved_prev", extra_prev[0, 5:7].reshape(-1), [50, 7, 51, 8])
    check_tensor_eq("emit_step4 moved_cost", extra_cost[0, 5:7].reshape(-1), [0.0, 0.25, 1.0, 0.75])


def test_clear_hashmap():
    skip_no_cuda()
    lib = load_lib()
    nlanes = 2
    lane_stride = 12
    main_q = 2
    state_hash_ncols = 8
    hashmap_ncols = 11
    lanes = torch.zeros((nlanes, lane_stride), device=DEVICE, dtype=torch.int32)
    state_hash = torch.zeros((nlanes, state_hash_ncols), device=DEVICE, dtype=torch.int32)
    values = torch.full((nlanes, hashmap_ncols, 2), 123456789, device=DEVICE, dtype=torch.int64)
    values_i32 = values.view(torch.int32)
    values_u64 = values
    reps = [[2, 5], [1, 7]]
    non_reps = [[3], [4]]
    for ilane in range(nlanes):
        lanes[ilane, main_q + 1] = 4
        for pos, hidx in enumerate(reps[ilane]):
            state_hash[ilane, pos] = -hidx - 1
            values_i32[ilane, hidx, 0] = 900 + hidx
            values_i32[ilane, hidx, 1] = 5
            values_u64[ilane, hidx, 1] = 77
        for j, hidx in enumerate(non_reps[ilane], start=len(reps[ilane])):
            state_hash[ilane, j] = hidx
            values_i32[ilane, hidx, 0] = 800 + hidx
            values_i32[ilane, hidx, 1] = 6
            values_u64[ilane, hidx, 1] = 88
    lib.triton_decoder_clear_hashmap(
        ptr(lanes),
        ptr(state_hash),
        ptr(values),
        ctypes.c_int(lane_stride),
        ctypes.c_int(main_q),
        ctypes.c_int(state_hash_ncols),
        ctypes.c_int(hashmap_ncols),
        ctypes.c_int(state_hash_ncols),
        ctypes.c_int(nlanes),
        null(),
    )
    torch.cuda.synchronize()
    for ilane in range(nlanes):
        for hidx in reps[ilane]:
            check_tensor_eq(f"clear_hashmap lane{ilane} rep{hidx} i32", values_i32[ilane, hidx, :4], [-1, 0, -1, -1])
        for hidx in non_reps[ilane]:
            check_tensor_eq(f"clear_hashmap lane{ilane} nonrep{hidx}", values_i32[ilane, hidx, :2], [800 + hidx, 6])
    check_tensor_eq("clear_hashmap untouched", values_i32[0, 0, :2], [123456789, 0])


def main():
    print("\n[cudadecoder/cuda_decoder: staged AOT launchers]")
    tests = (
        test_init_hashmap_basic,
        test_init_hashmap_strided,
        test_init_hashmap_large_unaligned,
        test_initialize_initial_lane_zero_cost,
        test_initialize_initial_lane_positive_cost,
        test_init_decoding_on_device_basic,
        test_init_decoding_on_device_partial_grid,
        test_load_channels_state_in_lanes,
        test_save_channels_state_from_lanes,
        test_compute_lane_offsets,
        test_concatenate_lanes_data_int32,
        test_concatenate_lanes_data_costtype,
        test_concatenate_lanes_data_infotoken,
        test_concatenate_lanes_data_float2,
        test_get_best_cost_step1_step2,
        test_get_best_cost_step3,
        test_compute_costs_histogram_main_and_aux,
        test_update_beam_using_histogram,
        test_reset_for_frame_and_estimate_cutoff,
        test_post_expand_emit,
        test_post_expand_nonemit,
        test_post_contract_and_preprocess,
        test_nonemitting_preprocess_and_contract,
        test_expand_arcs_nonemit,
        test_expand_arcs_emit,
        test_fill_hashmap_with_main_q,
        test_emitting_preprocess_step1,
        test_emitting_preprocess_step2,
        test_emitting_preprocess_step3,
        test_emitting_preprocess_step4,
        test_clear_hashmap,
    )
    for fn in tests:
        try:
            fn()
        except Exception as e:
            global FAIL
            FAIL += 1
            FAILURES.append(f"{fn.__name__}: {e}")
            print(f"  FAIL  {fn.__name__}: {e}")
    print(f"\nResults: {PASS} passed, {FAIL} failed")
    if FAILURES:
        print("Failed tests:")
        for item in FAILURES:
            print(f"  - {item}")
    raise SystemExit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
