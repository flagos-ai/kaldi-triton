"""
Shared batched_nnet3 kernels for Triton/NPU backends.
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


_ASSIGN_STRIDE: tl.constexpr = 6
_F_ICHANNEL: tl.constexpr = 0
_F_N_FRAMES_IN_CONTEXT: tl.constexpr = 1
_F_N_NEW_FRAMES: tl.constexpr = 2
_F_FEATURES_PTR: tl.constexpr = 3
_F_IVECTORS_PTR: tl.constexpr = 4


@kaldi_jit(do_not_specialize=[
    "batch_size", "input_dim", "ivector_dim", "total_nnet_left_context",
    "d_all_context_frames_channel_stride", "d_all_context_frames_frame_stride",
    "d_batch_with_context_batch_stride", "d_batch_with_context_frame_stride",
    "d_features_frame_stride", "d_batch_ivectors_stride",
])
def build_batch_with_context_kernel_f32(
    d_batch_slot_assignement,
    d_all_context_frames,
    d_batch_with_context,
    d_batch_ivectors,
    batch_size,
    input_dim,
    ivector_dim,
    total_nnet_left_context,
    d_all_context_frames_channel_stride,
    d_all_context_frames_frame_stride,
    d_batch_with_context_batch_stride,
    d_batch_with_context_frame_stride,
    d_features_frame_stride,
    d_batch_ivectors_stride,
    max_frames,
    BLOCK_D: tl.constexpr,
):
    pid_d = tl.program_id(0)
    iframe = tl.program_id(1)
    batch_slot = tl.program_id(2)

    active_slot = batch_slot < batch_size

    base = batch_slot * _ASSIGN_STRIDE
    ichannel = tl.load(
        d_batch_slot_assignement + base + _F_ICHANNEL, mask=active_slot, other=0).to(tl.int32)
    n_frames_already_in_context = tl.load(
        d_batch_slot_assignement + base + _F_N_FRAMES_IN_CONTEXT, mask=active_slot, other=0).to(tl.int32)
    n_new_frames = tl.load(
        d_batch_slot_assignement + base + _F_N_NEW_FRAMES, mask=active_slot, other=0).to(tl.int32)
    d_features_ptr = tl.load(
        d_batch_slot_assignement + base + _F_FEATURES_PTR, mask=active_slot, other=0).to(tl.uint64)
    d_ivectors_ptr = tl.load(
        d_batch_slot_assignement + base + _F_IVECTORS_PTR, mask=active_slot, other=0).to(tl.uint64)

    n_frames_available = n_frames_already_in_context + n_new_frames
    n_left_context_frames_from_frame0 = tl.where(
        n_frames_already_in_context == 0, total_nnet_left_context, 0)
    n_frames_to_set = n_frames_available + n_left_context_frames_from_frame0

    offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    features_ptr = tl.cast(d_features_ptr, tl.pointer_type(tl.float32))
    ivectors_ptr = tl.cast(d_ivectors_ptr, tl.pointer_type(tl.float32))
    ctx_base = d_all_context_frames + ichannel * d_all_context_frames_channel_stride
    out_base = d_batch_with_context + batch_slot * d_batch_with_context_batch_stride

    if active_slot & (iframe < n_frames_to_set):
        if iframe < n_left_context_frames_from_frame0:
            vals = tl.load(features_ptr + offs, mask=offs < input_dim, other=0.0)
        elif iframe < n_left_context_frames_from_frame0 + n_frames_already_in_context:
            src_iframe = iframe - n_left_context_frames_from_frame0
            vals = tl.load(ctx_base + src_iframe * d_all_context_frames_frame_stride + offs, mask=offs < input_dim, other=0.0)
        else:
            src_iframe = iframe - n_left_context_frames_from_frame0 - n_frames_already_in_context
            vals = tl.load(features_ptr + src_iframe * d_features_frame_stride + offs, mask=offs < input_dim, other=0.0)
        tl.store(out_base + iframe * d_batch_with_context_frame_stride + offs, vals, mask=offs < input_dim)

        if ivector_dim > 0 and iframe == 0:
            ivec_vals = tl.load(ivectors_ptr + offs, mask=offs < ivector_dim, other=0.0)
            tl.store(
                d_batch_ivectors + batch_slot * d_batch_ivectors_stride + offs,
                ivec_vals,
                mask=offs < ivector_dim,
            )


@kaldi_jit(do_not_specialize=[
    "batch_size", "input_dim", "ivector_dim", "total_nnet_right_context",
    "d_all_context_frames_channel_stride", "d_all_context_frames_frame_stride",
    "d_batch_with_context_batch_stride", "d_batch_with_context_frame_stride",
    "d_batch_ivectors_stride",
])
def build_batch_with_context_context_flush_kernel_f32(
    d_batch_slot_assignement,
    d_all_context_frames,
    d_batch_with_context,
    d_batch_ivectors,
    batch_size,
    input_dim,
    ivector_dim,
    total_nnet_right_context,
    d_all_context_frames_channel_stride,
    d_all_context_frames_frame_stride,
    d_batch_with_context_batch_stride,
    d_batch_with_context_frame_stride,
    d_batch_ivectors_stride,
    max_frames,
    BLOCK_D: tl.constexpr,
):
    pid_d = tl.program_id(0)
    iframe = tl.program_id(1)
    batch_slot = tl.program_id(2)

    active_slot = batch_slot < batch_size

    base = batch_slot * _ASSIGN_STRIDE
    ichannel = tl.load(
        d_batch_slot_assignement + base + _F_ICHANNEL, mask=active_slot, other=0).to(tl.int32)
    n_frames_in_context = tl.load(
        d_batch_slot_assignement + base + _F_N_FRAMES_IN_CONTEXT, mask=active_slot, other=0).to(tl.int32)
    d_ivectors_ptr = tl.load(
        d_batch_slot_assignement + base + _F_IVECTORS_PTR, mask=active_slot, other=0).to(tl.uint64)

    n_frames_to_set = n_frames_in_context + total_nnet_right_context
    offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    ivectors_ptr = tl.cast(d_ivectors_ptr, tl.pointer_type(tl.float32))
    ctx_base = d_all_context_frames + ichannel * d_all_context_frames_channel_stride
    out_base = d_batch_with_context + batch_slot * d_batch_with_context_batch_stride

    if active_slot & (iframe < n_frames_to_set):
        src_iframe = tl.where(iframe < n_frames_in_context, iframe, n_frames_in_context - 1)
        vals = tl.load(ctx_base + src_iframe * d_all_context_frames_frame_stride + offs, mask=offs < input_dim, other=0.0)
        tl.store(out_base + iframe * d_batch_with_context_frame_stride + offs, vals, mask=offs < input_dim)

        if ivector_dim > 0 and iframe == 0:
            ivec_vals = tl.load(ivectors_ptr + offs, mask=offs < ivector_dim, other=0.0)
            tl.store(
                d_batch_ivectors + batch_slot * d_batch_ivectors_stride + offs,
                ivec_vals,
                mask=offs < ivector_dim,
            )


@kaldi_jit(do_not_specialize=[
    "batch_size", "input_dim", "total_nnet_left_context",
    "total_nnet_right_context", "total_nnet_context",
    "d_all_context_frames_channel_stride", "d_all_context_frames_frame_stride",
    "d_batch_with_context_batch_stride", "d_batch_with_context_frame_stride",
])
def save_context_from_batch_kernel_f32(
    d_batch_slot_assignement,
    d_all_context_frames,
    d_batch_with_context,
    batch_size,
    input_dim,
    total_nnet_left_context,
    total_nnet_right_context,
    total_nnet_context,
    d_all_context_frames_channel_stride,
    d_all_context_frames_frame_stride,
    d_batch_with_context_batch_stride,
    d_batch_with_context_frame_stride,
    max_frames,
    BLOCK_D: tl.constexpr,
):
    pid_d = tl.program_id(0)
    dst_iframe = tl.program_id(1)
    batch_slot = tl.program_id(2)

    active_slot = batch_slot < batch_size

    base = batch_slot * _ASSIGN_STRIDE
    ichannel = tl.load(
        d_batch_slot_assignement + base + _F_ICHANNEL, mask=active_slot, other=0).to(tl.int32)
    n_frames_already_in_context = tl.load(
        d_batch_slot_assignement + base + _F_N_FRAMES_IN_CONTEXT, mask=active_slot, other=0).to(tl.int32)
    n_new_frames = tl.load(
        d_batch_slot_assignement + base + _F_N_NEW_FRAMES, mask=active_slot, other=0).to(tl.int32)

    n_real_frames_available = n_frames_already_in_context + n_new_frames
    total_frames_in_batch_slot = n_real_frames_available + tl.where(
        n_frames_already_in_context == 0, total_nnet_left_context, 0)
    n_to_copy = tl.minimum(total_frames_in_batch_slot, total_nnet_context)
    copy_from_frame = total_frames_in_batch_slot - n_to_copy

    offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    ctx_base = d_all_context_frames + ichannel * d_all_context_frames_channel_stride
    in_base = d_batch_with_context + batch_slot * d_batch_with_context_batch_stride

    if active_slot & (dst_iframe < n_to_copy):
        src_iframe = copy_from_frame + dst_iframe
        vals = tl.load(in_base + src_iframe * d_batch_with_context_frame_stride + offs, mask=offs < input_dim, other=0.0)
        tl.store(ctx_base + dst_iframe * d_all_context_frames_frame_stride + offs, vals, mask=offs < input_dim)


def build_batch_with_context(
    d_batch_slot_assignement,
    d_all_context_frames,
    d_batch_with_context,
    d_batch_ivectors,
    batch_size: int,
    input_dim: int,
    ivector_dim: int,
    total_nnet_left_context: int,
    d_all_context_frames_channel_stride: int,
    d_all_context_frames_frame_stride: int,
    d_batch_with_context_batch_stride: int,
    d_batch_with_context_frame_stride: int,
    d_features_frame_stride: int,
    d_batch_ivectors_stride: int,
    max_frames: int,
    BLOCK_D: int = 128,
):
    grid = (triton.cdiv(max(input_dim, ivector_dim), BLOCK_D), max_frames, batch_size)
    build_batch_with_context_kernel_f32[grid](
        d_batch_slot_assignement,
        d_all_context_frames,
        d_batch_with_context,
        d_batch_ivectors,
        batch_size,
        input_dim,
        ivector_dim,
        total_nnet_left_context,
        d_all_context_frames_channel_stride,
        d_all_context_frames_frame_stride,
        d_batch_with_context_batch_stride,
        d_batch_with_context_frame_stride,
        d_features_frame_stride,
        d_batch_ivectors_stride,
        max_frames,
        BLOCK_D=BLOCK_D,
        num_warps=2,
    )


def build_batch_with_context_context_flush(
    d_batch_slot_assignement,
    d_all_context_frames,
    d_batch_with_context,
    d_batch_ivectors,
    batch_size: int,
    input_dim: int,
    ivector_dim: int,
    total_nnet_right_context: int,
    d_all_context_frames_channel_stride: int,
    d_all_context_frames_frame_stride: int,
    d_batch_with_context_batch_stride: int,
    d_batch_with_context_frame_stride: int,
    d_batch_ivectors_stride: int,
    max_frames: int,
    BLOCK_D: int = 128,
):
    grid = (triton.cdiv(max(input_dim, ivector_dim), BLOCK_D), max_frames, batch_size)
    build_batch_with_context_context_flush_kernel_f32[grid](
        d_batch_slot_assignement,
        d_all_context_frames,
        d_batch_with_context,
        d_batch_ivectors,
        batch_size,
        input_dim,
        ivector_dim,
        total_nnet_right_context,
        d_all_context_frames_channel_stride,
        d_all_context_frames_frame_stride,
        d_batch_with_context_batch_stride,
        d_batch_with_context_frame_stride,
        d_batch_ivectors_stride,
        max_frames,
        BLOCK_D=BLOCK_D,
        num_warps=2,
    )


def save_context_from_batch(
    d_batch_slot_assignement,
    d_all_context_frames,
    d_batch_with_context,
    batch_size: int,
    input_dim: int,
    total_nnet_left_context: int,
    total_nnet_right_context: int,
    total_nnet_context: int,
    d_all_context_frames_channel_stride: int,
    d_all_context_frames_frame_stride: int,
    d_batch_with_context_batch_stride: int,
    d_batch_with_context_frame_stride: int,
    max_frames: int,
    BLOCK_D: int = 128,
):
    grid = (triton.cdiv(input_dim, BLOCK_D), max_frames, batch_size)
    save_context_from_batch_kernel_f32[grid](
        d_batch_slot_assignement,
        d_all_context_frames,
        d_batch_with_context,
        batch_size,
        input_dim,
        total_nnet_left_context,
        total_nnet_right_context,
        total_nnet_context,
        d_all_context_frames_channel_stride,
        d_all_context_frames_frame_stride,
        d_batch_with_context_batch_stride,
        d_batch_with_context_frame_stride,
        max_frames,
        BLOCK_D=BLOCK_D,
        num_warps=2,
    )


# NPU-side callers still import the unsuffixed kernel names.
build_batch_with_context_kernel = build_batch_with_context_kernel_f32
build_batch_with_context_context_flush_kernel = build_batch_with_context_context_flush_kernel_f32
save_context_from_batch_kernel = save_context_from_batch_kernel_f32
