"""
Triton implementations of batched CMVN kernels with LaneDesc ring-buffer stats.

Original CUDA kernels:
  src/cudafeat/feature-online-batched-cmvn-cuda-kernels.cu

Kernels implemented:
  - batched_compute_cmvn_stats_kernel_f32
  - batched_apply_cmvn_kernel_f32

Architecture
------------
  batched_compute_cmvn_stats_kernel_f32
    Grid: (feat_dim, num_lanes) — one program per (feature, lane)
    Sequential loop over frames 0..chunk_size-1 (masked by num_chunk_frames)
    Writes coarsened prefix-sum stats to a ring-buffer indexed by channel.
    Ring-buffer index: SIDX(abs_frame, feat) = feat * num_fragments
                       + (abs_frame // scf) % num_fragments
    Writes at coarsening boundaries and at the last chunk frame (with padding
    for partial fragments, matching the intent of the original CUDA kernel).

  batched_apply_cmvn_kernel_f32
    Grid: (chunk_size, num_lanes) — one program per (local frame, lane)
    Loops over feat_dim in BLOCK_FEAT chunks (vectorized scatter/gather loads).
    Reads coarsened ring-buffer stats and applies windowed mean/var normalization.
    var_norm and mean_norm baked as constexpr (True/True for AOT path).
    No global or speaker smoothing in this path.

LaneDesc layout (7 × int32, 28 bytes per lane — flat int32 array in AOT):
  offset 0: channel
  offset 1: num_chunk_samples
  offset 2: current_sample
  offset 3: num_chunk_frames
  offset 4: current_frame
  offset 5: last
  offset 6: first

Dispatch guard:
  #if defined(HAVE_TRITON_BATCHED_CMVN)
  if (opts_.normalize_variance && opts_.normalize_mean &&
      global_frames == 0 && speaker_frames == 0)

NOTE: This module is completely distinct from the simplified
apply_cmvn_batched_kernel in cmvn.py (which uses stride-batched layout
without LaneDesc or ring-buffer stats).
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


# ---------------------------------------------------------------------------
# LaneDesc field indices
# ---------------------------------------------------------------------------
_LANE_STRIDE: tl.constexpr = 7
_F_CHANNEL:          tl.constexpr = 0
_F_NUM_CHUNK_FRAMES: tl.constexpr = 3
_F_CURRENT_FRAME:    tl.constexpr = 4


# ---------------------------------------------------------------------------
# batched_compute_cmvn_stats_kernel_f32
# ---------------------------------------------------------------------------
#
# Replaces compute_cmvn_stats_kernel in
# feature-online-batched-cmvn-cuda-kernels.cu (line 52).
#
# Original: 1024-thread block using CUB BlockScan<float2,1024> for inclusive
#   prefix sum. Writes coarsened stats to ring buffer.
#
# Triton: One program per (feat, lane), sequential accumulation matching the
#   semantics of the non-batched compute_cmvn_stats_kernel in cmvn.py, but
#   with ring-buffer writes and LaneDesc support.

@kaldi_jit(do_not_specialize=["ldi", "stridei", "lds",
                                "chunk_size", "stats_coarsening_factor",
                                "cmn_window", "num_fragments", "num_lanes"])
def batched_compute_cmvn_stats_kernel_f32(
    lanes_data_ptr,           # const int32_t* flat LaneDesc array [num_lanes * 7]
    in_data_ptr,              # const float*   [num_lanes, chunk_size, ldi]
    ldi,                      # int: row stride of in_data within a lane
    stridei,                  # int: stride between lanes in in_data (chunk_size * ldi)
    stats_data_ptr,           # float*         [num_channels, lds]  ring-buffer stats
    lds,                      # int: row stride of stats_data per channel
                              #      (= feat_dim * num_fragments * 2)
    feat_dim,                 # int: number of feature dimensions
    chunk_size,               # int: maximum chunk size (loop upper bound)
    stats_coarsening_factor,  # int: coarsening factor (scf)
    cmn_window,               # int: CMN window size (unused in compute, kept for documentation)
    num_fragments,            # int: = (chunk_size + cmn_window) / scf
    num_lanes,                # int: total number of lanes (= gridY)
    BLOCK_FRAMES: tl.constexpr,
):
    """
    Compute coarsened prefix-sum stats (sum, sum^2) for one (feat, lane) pair.
    Writes to ring-buffer at coarsening boundaries and at the last chunk frame.

    Grid: (feat_dim, num_lanes).
    One program handles one feature dimension for one lane.
    Sequential over frames 0..chunk_size-1 (masked by num_chunk_frames).
    """
    feat = tl.program_id(0)
    lane = tl.program_id(1)

    # Read LaneDesc fields
    lane_base = lane * _LANE_STRIDE
    channel          = tl.load(lanes_data_ptr + lane_base + _F_CHANNEL)
    num_chunk_frames = tl.load(lanes_data_ptr + lane_base + _F_NUM_CHUNK_FRAMES)
    start_frame      = tl.load(lanes_data_ptr + lane_base + _F_CURRENT_FRAME)

    # Memory base for this lane's input
    in_base = in_data_ptr + lane * stridei

    # Memory base for this channel's stats in the ring buffer
    stats_ch_base = stats_data_ptr + channel * lds

    # Load initial running sum from the ring buffer if this is not the first chunk
    # If start_frame > 0, load from SIDX(start_frame - 1, feat)
    has_prev = (start_frame > 0)
    prev_abs = tl.where(has_prev, start_frame - 1, 0)
    prev_frag = (prev_abs // stats_coarsening_factor) % num_fragments
    prev_sidx = feat * num_fragments + prev_frag
    prev_ptr = stats_ch_base + prev_sidx * 2
    prev_sum    = tl.load(prev_ptr)
    prev_sum_sq = tl.load(prev_ptr + 1)
    running_sum    = tl.where(has_prev, prev_sum, 0.0)
    running_sum_sq = tl.where(has_prev, prev_sum_sq, 0.0)

    # A tiled inclusive scan preserves the ring-buffer semantics while
    # exposing frame parallelism.  Carry each tile total so larger chunks use
    # exactly the same prefix-sum definition on every Triton backend.
    for tile_start in range(0, chunk_size, BLOCK_FRAMES):
        f = tile_start + tl.arange(0, BLOCK_FRAMES)
        is_valid = f < num_chunk_frames
        val = tl.load(in_base + f * ldi + feat, mask=is_valid, other=0.0)
        val_sq = val * val
        prefix_sum = tl.cumsum(val, axis=0) + running_sum
        prefix_sum_sq = tl.cumsum(val_sq, axis=0) + running_sum_sq

        abs_frame = start_frame + f
        is_boundary = (f % stats_coarsening_factor == stats_coarsening_factor - 1)
        is_last = f == num_chunk_frames - 1
        should_write = is_valid & (is_boundary | is_last)

        in_frag = f % stats_coarsening_factor + 1
        not_in_frag = stats_coarsening_factor - in_frag
        is_partial_last = is_last & ~is_boundary
        write_sum = prefix_sum + tl.where(is_partial_last, val * not_in_frag.to(tl.float32), 0.0)
        write_sum_sq = prefix_sum_sq + tl.where(is_partial_last, val_sq * not_in_frag.to(tl.float32), 0.0)

        frag_col = (abs_frame // stats_coarsening_factor) % num_fragments
        sidx = feat * num_fragments + frag_col
        write_ptr = stats_ch_base + sidx * 2
        tl.store(write_ptr, write_sum, mask=should_write)
        tl.store(write_ptr + 1, write_sum_sq, mask=should_write)

        running_sum += tl.sum(val, axis=0)
        running_sum_sq += tl.sum(val_sq, axis=0)


def batched_compute_cmvn_stats(
    lanes_data,       # [num_lanes * 7] int32 cuda
    in_data,          # [num_lanes, chunk_size, ldi] float32 cuda
    stats_data,       # [num_channels, lds] float32 cuda
    feat_dim: int,
    chunk_size: int,
    stats_coarsening_factor: int,
    cmn_window: int,
    num_fragments: int,
    num_lanes: int,
    ldi: int,
    stridei: int,
    lds: int,
):
    grid = (feat_dim, num_lanes)
    batched_compute_cmvn_stats_kernel_f32[grid](
        lanes_data, in_data, ldi, stridei, stats_data, lds,
        feat_dim, chunk_size, stats_coarsening_factor,
        cmn_window, num_fragments, num_lanes,
        BLOCK_FRAMES=128,
    )


# ---------------------------------------------------------------------------
# batched_apply_cmvn_kernel_f32
# ---------------------------------------------------------------------------
#
# Replaces apply_cmvn_kernel in
# feature-online-batched-cmvn-cuda-kernels.cu (line 163).
#
# Original: 2D block (64x8 threads), loops over (frames, features) in a batch.
#   Reads coarsened ring-buffer stats, applies windowed CMVN.
#
# Triton: One program per (local frame, lane). Loops over feat_dim in
#   BLOCK_FEAT chunks (vectorized gather loads for scattered ring-buffer reads).
#   var_norm and mean_norm are baked as constexpr for the AOT path.

@kaldi_jit(do_not_specialize=["ldi", "stridei", "lds", "ldo", "strideo",
                                "cmvn_window", "feat_dim", "chunk_size",
                                "stats_coarsening_factor", "num_fragments",
                                "num_lanes"])
def batched_apply_cmvn_kernel_f32(
    lanes_data_ptr,           # const int32_t* flat LaneDesc array [num_lanes * 7]
    in_data_ptr,              # const float*   [num_lanes, chunk_size, ldi]
    ldi,                      # int: row stride of in_data within a lane
    stridei,                  # int: stride between lanes in in_data
    stats_data_ptr,           # const float*   [num_channels, lds]  ring-buffer stats
    lds,                      # int: row stride of stats_data per channel
    out_data_ptr,             # float*         [num_lanes, chunk_size, ldo]
    ldo,                      # int: row stride of out_data within a lane
    strideo,                  # int: stride between lanes in out_data
    cmvn_window,              # int: CMN window size
    feat_dim,                 # int: feature dimension
    chunk_size,               # int: maximum chunk size
    stats_coarsening_factor,  # int: coarsening factor (scf)
    num_fragments,            # int: ring-buffer fragments per feature
    num_lanes,                # int: total number of lanes (= gridY)
    var_norm: tl.constexpr,   # bool: apply variance normalization (baked True)
    mean_norm: tl.constexpr,  # bool: apply mean normalization (baked True)
    BLOCK_FEAT: tl.constexpr, # int: features per vectorized tile (baked 64)
):
    """
    Apply windowed CMVN for one (local frame, lane) pair.

    Grid: (chunk_size, num_lanes).
    Programs where f >= num_chunk_frames are masked out (no output written).
    Reads coarsened ring-buffer stats for the current and (optionally) the
    windowed-start frame, computes mean/var, normalizes the feature vector.
    """
    f    = tl.program_id(0)   # local frame index in [0, chunk_size)
    lane = tl.program_id(1)

    # Read LaneDesc fields
    lane_base = lane * _LANE_STRIDE
    channel          = tl.load(lanes_data_ptr + lane_base + _F_CHANNEL)
    num_chunk_frames = tl.load(lanes_data_ptr + lane_base + _F_NUM_CHUNK_FRAMES)
    current_frame    = tl.load(lanes_data_ptr + lane_base + _F_CURRENT_FRAME)

    # Guard: frames beyond num_chunk_frames are inactive
    is_active = f < num_chunk_frames

    # Absolute frame index (for ring-buffer and window arithmetic)
    frame = current_frame + f

    # Memory bases
    in_base       = in_data_ptr    + lane * stridei
    out_base      = out_data_ptr   + lane * strideo
    stats_ch_base = stats_data_ptr + channel * lds

    # Scalar ring-buffer column for this frame (same for all features)
    frag_col     = (frame // stats_coarsening_factor) % num_fragments
    window_start = frame - cmvn_window
    old_frag_col = (window_start // stats_coarsening_factor) % num_fragments
    need_subtract = frame >= cmvn_window
    window_length = tl.minimum(frame + 1, cmvn_window).to(tl.float32)

    # Vectorized loop over features in BLOCK_FEAT tiles
    for start in range(0, feat_dim, BLOCK_FEAT):
        c = start + tl.arange(0, BLOCK_FEAT)
        c_mask = (c < feat_dim) & is_active

        # Ring-buffer indices: scattered by feature
        # sidx = c * num_fragments + frag_col  (different for each c)
        sidx     = c * num_fragments + frag_col
        old_sidx = c * num_fragments + old_frag_col

        # Load current coarsened stats for this frame's fragment
        sum_x  = tl.load(stats_ch_base + sidx * 2,     mask=c_mask, other=0.0)
        sum_sq = tl.load(stats_ch_base + sidx * 2 + 1, mask=c_mask, other=0.0)

        # Subtract stats from the start of the CMVN window if full
        if need_subtract:
            old_sum_x  = tl.load(stats_ch_base + old_sidx * 2,     mask=c_mask, other=0.0)
            old_sum_sq = tl.load(stats_ch_base + old_sidx * 2 + 1, mask=c_mask, other=0.0)
            sum_x  = sum_x  - old_sum_x
            sum_sq = sum_sq - old_sum_sq

        mean = sum_x / window_length
        var  = sum_sq / window_length - mean * mean
        var  = tl.maximum(var, 1e-20)

        if not var_norm:
            var = tl.full([BLOCK_FEAT], 1.0, dtype=tl.float32)
        if not mean_norm:
            mean = tl.zeros([BLOCK_FEAT], dtype=tl.float32)

        val = tl.load(in_base + f * ldi + c, mask=c_mask, other=0.0)
        out = (val - mean) / tl.sqrt(var)
        tl.store(out_base + f * ldo + c, out, mask=c_mask)


def batched_apply_cmvn(
    lanes_data,       # [num_lanes * 7] int32 cuda
    in_data,          # [num_lanes, chunk_size, ldi] float32 cuda
    stats_data,       # [num_channels, lds] float32 cuda
    out_data,         # [num_lanes, chunk_size, ldo] float32 cuda
    cmvn_window: int,
    feat_dim: int,
    chunk_size: int,
    stats_coarsening_factor: int,
    num_fragments: int,
    num_lanes: int,
    ldi: int,
    stridei: int,
    lds: int,
    ldo: int,
    strideo: int,
    var_norm: bool = True,
    mean_norm: bool = True,
    BLOCK_FEAT: int = 64,
):
    grid = (chunk_size, num_lanes)
    batched_apply_cmvn_kernel_f32[grid](
        lanes_data, in_data, ldi, stridei,
        stats_data, lds,
        out_data, ldo, strideo,
        cmvn_window, feat_dim, chunk_size,
        stats_coarsening_factor, num_fragments, num_lanes,
        var_norm, mean_norm, BLOCK_FEAT,
    )


def batched_compute_cmvn_stats_npu(lanes_data, in_data, ldi: int, stridei: int, stats_data, lds: int,
                                   feat_dim: int, chunk_size: int, stats_coarsening_factor: int,
                                   cmn_window: int, num_fragments: int, num_lanes: int,
                                   num_channels: int):
    del num_channels
    return batched_compute_cmvn_stats(
        lanes_data.reshape(-1), in_data, stats_data, feat_dim, chunk_size,
        stats_coarsening_factor, cmn_window, num_fragments, num_lanes, ldi, stridei, lds
    )


def batched_apply_cmvn_npu(lanes_data, in_data, ldi: int, stridei: int, stats_data, lds: int,
                           out_data, ldo: int, strideo: int, cmvn_window: int, feat_dim: int,
                           chunk_size: int, stats_coarsening_factor: int, num_fragments: int,
                           num_lanes: int, num_channels: int):
    del num_channels
    return batched_apply_cmvn(
        lanes_data.reshape(-1), in_data, stats_data, out_data, cmvn_window, feat_dim,
        chunk_size, stats_coarsening_factor, num_fragments, num_lanes,
        ldi, stridei, lds, ldo, strideo
    )
