"""
Triton implementations of batched i-vector extraction kernels with LaneDesc support.

Original CUDA kernels:
  src/cudafeat/feature-online-batched-ivector-cuda-kernels.cu

Kernels implemented:
  - batched_square_matrix_kernel_f32
  - batched_zero_invalid_posteriors_kernel_f32
  - batched_splice_features_kernel_f32
  - batched_shift_feats_kernel_f32
  - batched_stash_feats_kernel_f32
  - batched_update_linear_quadratic_kernel_f32
  - batched_compute_linear_term_kernel_f32
  - batched_convert_sp_to_dense_kernel_f32
  - batched_sum_posteriors_kernel_f32
  - batched_initialize_channels_kernel_f32
  - batched_apply_and_update_stash_kernel_f32

Architecture
------------
All kernels operate on batched data indexed by LaneDesc structures.
Each lane represents an independent audio stream with its own channel ID,
frame counts, and validity flags.

LaneDesc layout (7 × int32, 28 bytes per lane — flat int32 array in AOT):
  offset 0: channel
  offset 1: num_chunk_samples
  offset 2: current_sample
  offset 3: num_chunk_frames
  offset 4: current_frame
  offset 5: last
  offset 6: first

Dispatch guard:
  #if defined(HAVE_TRITON_BATCHED_IVECTOR)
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
_F_NUM_CHUNK_SAMPLES: tl.constexpr = 1
_F_CURRENT_SAMPLE:    tl.constexpr = 2
_F_NUM_CHUNK_FRAMES:  tl.constexpr = 3
_F_CURRENT_FRAME:     tl.constexpr = 4
_F_LAST:              tl.constexpr = 5
_F_FIRST:             tl.constexpr = 6


# ---------------------------------------------------------------------------
# batched_square_matrix_kernel_f32
# ---------------------------------------------------------------------------
# Replaces square_batched_matrix_kernel in
# feature-online-batched-ivector-cuda-kernels.cu (line 31).

@kaldi_jit(do_not_specialize=["chunk_frames", "num_cols", "ldf", "stridef", "lds", "strides", "num_lanes"])
def batched_square_matrix_kernel_f32(
    feats_ptr,      # const float* [num_lanes, chunk_frames, ldf]
    ldf,            # int: row stride of feats
    stridef,        # int: stride between lanes in feats
    feats_sq_ptr,   # float* [num_lanes, chunk_frames, lds]
    lds,            # int: row stride of feats_sq
    strides,        # int: stride between lanes in feats_sq
    chunk_frames,   # int: number of frames per chunk
    num_cols,       # int: number of columns
    num_lanes,      # int: number of lanes
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    Computes feats_sq[i,j] = feats[i,j]^2 for all (i,j) in each lane.
    Grid: (cdiv(chunk_frames, BLOCK_M), cdiv(num_cols, BLOCK_N), num_lanes).
    """
    lane = tl.program_id(2)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # Offset to lane
    feats = feats_ptr + lane * stridef
    feats_sq = feats_sq_ptr + lane * strides

    row_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    col_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask = (row_offs[:, None] < chunk_frames) & (col_offs[None, :] < num_cols)

    in_offs = row_offs[:, None] * ldf + col_offs[None, :]
    out_offs = row_offs[:, None] * lds + col_offs[None, :]

    f = tl.load(feats + in_offs, mask=mask, other=0.0)
    tl.store(feats_sq + out_offs, f * f, mask=mask)


def square_batched_matrix(
    feats,          # [num_lanes, chunk_frames, ldf] float32 cuda
    feats_sq,       # [num_lanes, chunk_frames, lds] float32 cuda
    chunk_frames: int,
    num_cols: int,
    ldf: int,
    stridef: int,
    lds: int,
    strides: int,
    num_lanes: int,
    BLOCK_M: int = 32,
    BLOCK_N: int = 32,
):
    grid = (
        (chunk_frames + BLOCK_M - 1) // BLOCK_M,
        (num_cols + BLOCK_N - 1) // BLOCK_N,
        num_lanes,
    )
    batched_square_matrix_kernel_f32[grid](
        feats, ldf, stridef, feats_sq, lds, strides,
        chunk_frames, num_cols, num_lanes,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
    )


# ---------------------------------------------------------------------------
# batched_zero_invalid_posteriors_kernel_f32
# ---------------------------------------------------------------------------
# Replaces zero_invalid_posteriors_kernel in
# feature-online-batched-ivector-cuda-kernels.cu (line 67).

@kaldi_jit(do_not_specialize=["chunk_size", "num_gauss", "ldp", "stridep", "right", "num_lanes"])
def batched_zero_invalid_posteriors_kernel_f32(
    lanes_data_ptr,   # const int32_t* flat LaneDesc array [num_lanes * 7]
    posteriors_ptr,   # float* [num_lanes, chunk_size, ldp]
    ldp,              # int: row stride of posteriors
    stridep,          # int: stride between lanes in posteriors
    chunk_size,       # int: maximum chunk size
    num_gauss,        # int: number of Gaussian components
    right,            # int: right context
    num_lanes,        # int: number of lanes
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    Zero out invalid posterior rows (rows with undefined data).
    Grid: (cdiv(num_gauss, BLOCK_N), cdiv(chunk_size, BLOCK_M), num_lanes).
    """
    lane = tl.program_id(2)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(0)

    # Load LaneDesc fields
    lane_base = lane * _LANE_STRIDE
    num_chunk_frames = tl.load(lanes_data_ptr + lane_base + _F_NUM_CHUNK_FRAMES)
    current_frame = tl.load(lanes_data_ptr + lane_base + _F_CURRENT_FRAME)
    last = tl.load(lanes_data_ptr + lane_base + _F_LAST)

    # Last valid frame for reading
    num_computed_rows = current_frame + num_chunk_frames
    num_computed_rows = tl.where(last == 0, num_computed_rows - right, num_computed_rows)

    # Offset to lane
    posteriors = posteriors_ptr + lane * stridep

    col_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = col_offs < num_gauss
    zero_vec = tl.zeros([BLOCK_N], dtype=tl.float32)

    # NOTE (triton-ascend): a 2-D store whose mask combines the row-boundary
    # mask with the data-dependent invalid_mask drops whole rows of the
    # invalid region nondeterministically on Ascend.  Iterating rows
    # scalar-wise and issuing a 1-D store per row (mask = col_mask & keep)
    # is deterministic on every backend and keeps the grid/ABI identical.
    for r in range(BLOCK_M):
        row = pid_m * BLOCK_M + r
        global_row = current_frame + row - right
        invalid = (global_row < 0) | (global_row >= num_computed_rows)
        keep = (row < chunk_size) & invalid
        tl.store(posteriors + row * ldp + col_offs, zero_vec,
                 mask=col_mask & keep)


def zero_invalid_posteriors(
    lanes_data,     # [num_lanes * 7] int32 cuda
    posteriors,     # [num_lanes, chunk_size, ldp] float32 cuda
    ldp: int,
    stridep: int,
    chunk_size: int,
    num_gauss: int,
    right: int,
    num_lanes: int,
    BLOCK_M: int = 32,
    BLOCK_N: int = 32,
):
    grid = (
        (num_gauss + BLOCK_N - 1) // BLOCK_N,
        (chunk_size + BLOCK_M - 1) // BLOCK_M,
        num_lanes,
    )
    batched_zero_invalid_posteriors_kernel_f32[grid](
        lanes_data, posteriors, ldp, stridep,
        chunk_size, num_gauss, right, num_lanes,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
    )


# ---------------------------------------------------------------------------
# batched_splice_features_kernel_f32
# ---------------------------------------------------------------------------
# Replaces splice_features_batched_kernel in
# feature-online-batched-ivector-cuda-kernels.cu (line 120).
#
# Original: blockIdx.y = lane, blockIdx.x = oframe (output frame index).
#   1D thread block over feat_dim columns.
#   Reads from feats_in (lane-offset) or feats_stash (channel-offset).
#   Produces spliced output: each output row has (left+right+1) * feat_dim elems.
#
# Triton: Grid (num_chunk_frames, num_lanes).
#   One program per (output frame, lane). Sequential loop over splice window
#   positions. Reads from feats_in or feats_stash based on local_frame index.

@kaldi_jit(do_not_specialize=[
    "chunk_size", "feat_dim", "left", "right",
    "ldi", "stridei", "ldst", "stridest", "ldo", "strideo", "num_lanes",
])
def batched_splice_features_kernel_f32(
    lanes_data_ptr,   # const int32_t* flat LaneDesc array [num_lanes * 7]
    feats_in_ptr,     # const float* [num_lanes, chunk_size, ldi]
    ldi,              # int: row stride of feats_in within a lane
    stridei,          # int: stride between lanes in feats_in
    feats_stash_ptr,  # const float* [num_channels, ssize, ldst]
    ldst,             # int: row stride of feats_stash per channel
    stridest,         # int: stride between channels in feats_stash
    feats_out_ptr,    # float* [num_lanes, chunk_size, ldo]  (ldo = size*feat_dim)
    ldo,              # int: row stride of feats_out within a lane
    strideo,          # int: stride between lanes in feats_out
    chunk_size,       # int: maximum chunk size (= num_chunk_frames per chunk)
    feat_dim,         # int: number of feature dimensions
    left,             # int: left context (stash rows = left + right)
    right,            # int: right context
    num_lanes,        # int: number of lanes
    BLOCK_C: tl.constexpr,  # tile width over feat_dim columns
):
    """
    Splice features for one (output-frame, lane) pair.
    Grid: (num_chunk_frames, num_lanes).

    Output row oframe stores (left+right+1) consecutive input rows
    (clamped at boundaries, sourced from stash for negative local indices).
    Invalid output frames (global_frame < 0 or >= num_computed_frames) are zeroed.
    """
    oframe = tl.program_id(0)
    lane   = tl.program_id(1)

    # Load LaneDesc fields
    lane_base        = lane * _LANE_STRIDE
    channel          = tl.load(lanes_data_ptr + lane_base + _F_CHANNEL)
    num_chunk_frames = tl.load(lanes_data_ptr + lane_base + _F_NUM_CHUNK_FRAMES)
    current_frame    = tl.load(lanes_data_ptr + lane_base + _F_CURRENT_FRAME)
    last             = tl.load(lanes_data_ptr + lane_base + _F_LAST)

    # Stash size and window size
    ssize = left + right
    size  = ssize + 1

    # Number of valid frames for reading
    num_valid_frames = current_frame + num_chunk_frames

    # Number of valid frames for writing (remove right context if not last)
    num_computed_frames = tl.where(last == 0, num_valid_frames - right, num_valid_frames)

    # Local and global frame indices (subtract right to delay output)
    local_frame  = oframe - right
    global_frame = current_frame + local_frame

    # Base pointers offset to this lane / channel
    feats_in    = feats_in_ptr  + lane * stridei
    feats_out   = feats_out_ptr + lane * strideo
    feats_stash = feats_stash_ptr + channel * stridest

    # Output row base for this oframe
    out_row_base = feats_out + oframe * ldo

    # Column tile offsets
    c = tl.arange(0, BLOCK_C)

    # Determine if this frame produces valid output
    is_valid_frame = (global_frame >= 0) & (global_frame < num_computed_frames)

    # Iterate over each splice position i in [-left, right]
    for splice_idx in range(size):
        i = splice_idx - left  # i in [-left, ..., right]

        g_in = global_frame + i  # global input frame index
        l_in = local_frame  + i  # local input frame index

        # Clamp at left boundary (global < 0 → use local 0 → mapped below)
        l_in = tl.where(g_in < 0, 0, l_in)

        # Clamp at right boundary (global >= num_valid_frames → last local frame)
        # (Only happens on last chunk per CUDA assert)
        l_in = tl.where(g_in >= num_valid_frames, num_chunk_frames - 1, l_in)

        # If l_in < 0, read from stash (offset l_in by ssize)
        use_stash = l_in < 0
        stash_row = l_in + ssize  # maps [-ssize, -1] → [0, ssize-1]

        # Output column offset: splice_idx * feat_dim + c
        out_col = splice_idx * feat_dim + c
        c_mask  = c < feat_dim

        # Zero-fill guard for invalid frames
        out_mask = c_mask & (oframe < chunk_size)

        # Load from stash or feats_in
        stash_offs = stash_row * ldst + c
        feats_offs = l_in      * ldi  + c

        stash_val = tl.load(feats_stash + stash_offs, mask=c_mask & use_stash, other=0.0)
        feats_val = tl.load(feats_in    + feats_offs, mask=c_mask & ~use_stash, other=0.0)

        val = tl.where(use_stash, stash_val, feats_val)

        # Zero out invalid output frames
        val = tl.where(is_valid_frame, val, tl.zeros([BLOCK_C], dtype=tl.float32))

        tl.store(out_row_base + out_col, val, mask=out_mask)


def splice_features_batched(
    lanes_data,       # [num_lanes * 7] int32 cuda
    feats_in,         # [num_lanes, chunk_size, ldi] float32 cuda
    feats_stash,      # [num_channels, ssize, ldst] float32 cuda
    feats_out,        # [num_lanes, chunk_size, ldo] float32 cuda  (ldo = size*feat_dim)
    chunk_size: int,
    feat_dim: int,
    left: int,
    right: int,
    ldi: int,
    stridei: int,
    ldst: int,
    stridest: int,
    ldo: int,
    strideo: int,
    num_lanes: int,
    BLOCK_C: int = 32,
):
    # Grid: one program per (output frame, lane)
    grid = (chunk_size, num_lanes)
    batched_splice_features_kernel_f32[grid](
        lanes_data,
        feats_in, ldi, stridei,
        feats_stash, ldst, stridest,
        feats_out, ldo, strideo,
        chunk_size, feat_dim, left, right, num_lanes,
        BLOCK_C=BLOCK_C,
    )


# ---------------------------------------------------------------------------
# batched_shift_feats_kernel_f32
# ---------------------------------------------------------------------------
# Replaces shift_feats_kernel in
# feature-online-batched-ivector-cuda-kernels.cu (line 238).
#
# Original: blockIdx.x = lane, threadIdx.y = frame, threadIdx.x = column tile.
#   Uses __syncthreads() to prevent read-write hazards during in-place stash shift.
#   Shifts stash[src_frame] → stash[dst_frame] for each frame in parallel.
#
# Triton: No shared memory or syncthreads needed here — each program handles
#   one (lane, frame) pair independently. The in-place hazard in CUDA arises
#   because many threads share the same stash and must synchronize after reads.
#   In Triton each program reads its own src row, then writes dst row; because
#   Triton programs are independent there is no intra-block hazard, BUT there
#   is an inter-program hazard: program (lane, dst_frame) may write before
#   program (lane, src_frame=dst_frame) reads.
#
#   To be safe we replicate the CUDA pattern: Grid = (num_lanes, ssize),
#   each program reads its source value into a register BEFORE any writes happen
#   across the grid is impossible to guarantee in Triton without barriers.
#
#   Safe strategy: use BLOCK_M columns per program; read-then-write within the
#   same program for a fixed frame. The shift is only needed when
#   num_chunk_frames < ssize; we handle this by launching with ssize programs
#   per lane (one per stash row) and masking inactive ones.

@kaldi_jit(do_not_specialize=[
    "chunk_size", "feat_dim", "ldf", "stridef", "ssize", "lds", "strides", "num_lanes",
])
def batched_shift_feats_kernel_f32(
    lanes_data_ptr,   # const int32_t* flat LaneDesc array [num_lanes * 7]
    src_stash_ptr,    # const float* snapshot of stash before the shift
    ldf,              # int: row stride of the stash snapshot
    stridef,          # int: stride between channels in the snapshot
    stash_ptr,        # float* [num_channels, ssize, lds]
    ssize,            # int: stash size (= left + right)
    lds,              # int: row stride of stash
    strides,          # int: stride between channels in stash
    chunk_size,       # int: maximum chunk size
    feat_dim,         # int: number of feature dimensions
    num_lanes,        # int: number of lanes
    BLOCK_C: tl.constexpr,  # tile width over feat_dim columns
):
    """
    Shift stash rows when num_chunk_frames < ssize.
    Grid: (num_lanes, ssize) — one program per (lane, dst_frame).

    For each destination row dst_frame:
      src_frame = dst_frame + num_chunk_frames
      if src_frame < ssize: stash[dst_frame] = stash[src_frame]

    The CUDA kernel uses __syncthreads() to separate read and write phases
    across all frames. In Triton each program owns one frame; reading into
    a register and then writing is safe because the src_frame > dst_frame
    always (shifting left), so there is no overlap hazard when programs
    execute in any order.
    """
    lane      = tl.program_id(0)
    dst_frame = tl.program_id(1)

    # Load LaneDesc fields
    lane_base        = lane * _LANE_STRIDE
    channel          = tl.load(lanes_data_ptr + lane_base + _F_CHANNEL)
    num_chunk_frames = tl.load(lanes_data_ptr + lane_base + _F_NUM_CHUNK_FRAMES)

    # Only shift when chunk is smaller than stash
    src_frame = dst_frame + num_chunk_frames

    # Offset stash to channel
    # Read from an immutable snapshot.  Independent Triton programs cannot
    # synchronize the in-place left shift: a later destination row may
    # overwrite a source row needed by an earlier destination.  The host
    # wrapper supplies a clone so every row observes the pre-shift state.
    src_stash = src_stash_ptr + channel * stridef
    stash = stash_ptr + channel * strides

    c = tl.arange(0, BLOCK_C)
    c_mask = (c < feat_dim) & (src_frame < ssize)

    val = tl.load(src_stash + src_frame * ldf + c, mask=c_mask, other=0.0)
    tl.store(stash + dst_frame * lds + c, val, mask=c_mask)


def shift_feats(
    lanes_data,   # [num_lanes * 7] int32 cuda
    feats,        # [num_lanes, chunk_size, ldf] float32 cuda  (unused but API-compatible)
    stash,        # [num_channels, ssize, lds] float32 cuda
    chunk_size: int,
    feat_dim: int,
    ldf: int,
    stridef: int,
    ssize: int,
    lds: int,
    strides: int,
    num_lanes: int,
    BLOCK_C: int = 32,
):
    # Grid: (num_lanes, ssize) — one program per (lane, destination stash row)
    grid = (num_lanes, ssize)
    source_stash = stash.clone()
    batched_shift_feats_kernel_f32[grid](
        lanes_data,
        # ``stash`` is [num_channels, ssize, feat_dim] on the JIT path while
        # the C ABI receives a flattened 2-D matrix.  The kernel expects the
        # row stride first and the channel stride second; use the actual
        # tensor strides here instead of deriving them from the outer stride.
        source_stash, source_stash.stride(1), source_stash.stride(0),
        stash, ssize, lds, strides,
        chunk_size, feat_dim, num_lanes,
        BLOCK_C=BLOCK_C,
    )


# ---------------------------------------------------------------------------
# batched_stash_feats_kernel_f32
# ---------------------------------------------------------------------------
# Replaces stash_feats_kernel in
# feature-online-batched-ivector-cuda-kernels.cu (line 284).
#
# Original: blockIdx.y = lane, blockIdx.x = frame (stash destination row).
#   Copies feats[r] → stash[frame] where r = num_chunk_frames - ssize + frame.
#   The native kernel also skips destination rows with frame >=
#   num_chunk_frames; retain that boundary behavior in the common Triton path.
#
# Triton: Grid (ssize, num_lanes), one program per (stash_frame, lane).
#   Column loop over feat_dim with BLOCK_C-wide tiles.

@kaldi_jit(do_not_specialize=[
    "chunk_size", "feat_dim", "ldf", "stridef", "ssize", "lds", "strides", "num_lanes",
])
def batched_stash_feats_kernel_f32(
    lanes_data_ptr,   # const int32_t* flat LaneDesc array [num_lanes * 7]
    feats_ptr,        # const float* [num_lanes, chunk_size, ldf]
    ldf,              # int: row stride of feats within a lane
    stridef,          # int: stride between lanes in feats
    stash_ptr,        # float* [num_channels, ssize, lds]
    ssize,            # int: stash size (= left + right)
    lds,              # int: row stride of stash
    strides,          # int: stride between channels in stash
    chunk_size,       # int: maximum chunk size
    feat_dim,         # int: number of feature dimensions
    num_lanes,        # int: number of lanes
    BLOCK_C: tl.constexpr,  # tile width over feat_dim columns
):
    """
    Copy the last ssize rows of feats into stash.
    Grid: (ssize, num_lanes) — one program per (stash destination row, lane).

    r = num_chunk_frames - ssize + frame
    if 0 <= r < num_chunk_frames: stash[frame] = feats[r]
    """
    frame = tl.program_id(0)
    lane  = tl.program_id(1)

    # Load LaneDesc fields
    lane_base        = lane * _LANE_STRIDE
    channel          = tl.load(lanes_data_ptr + lane_base + _F_CHANNEL)
    num_chunk_frames = tl.load(lanes_data_ptr + lane_base + _F_NUM_CHUNK_FRAMES)

    # Source row in feats
    r = num_chunk_frames - ssize + frame

    # Offset to lane / channel
    feats = feats_ptr + lane * stridef
    stash = stash_ptr + channel * strides

    c      = tl.arange(0, BLOCK_C)
    # ``frame`` is always in [0, ssize) because the wrapper launches exactly
    # ``ssize`` programs along this axis.  Keep the mask identical to the
    # native CUDA contract: only the derived source row is validity-masked.
    # This also keeps the shared kernel and the CUDA baseline semantics in
    # lockstep for partial chunks.
    c_mask = (c < feat_dim) & (r >= 0) & (r < num_chunk_frames)

    val = tl.load(feats + r * ldf + c, mask=c_mask, other=0.0)
    tl.store(stash + frame * lds + c, val, mask=c_mask)


def stash_feats(
    lanes_data,   # [num_lanes * 7] int32 cuda
    feats,        # [num_lanes, chunk_size, ldf] float32 cuda
    stash,        # [num_channels, ssize, lds] float32 cuda
    chunk_size: int,
    feat_dim: int,
    ldf: int,
    stridef: int,
    ssize: int,
    lds: int,
    strides: int,
    num_lanes: int,
    BLOCK_C: int = 32,
):
    """
    Two-phase stash update matching the CUDA stash_feats() host function (line 313):
      Phase 1: shift existing stash rows (shift_feats_kernel)
      Phase 2: copy new rows from feats (stash_feats_kernel)
    """
    # Phase 1: shift stash when num_chunk_frames < ssize
    shift_feats(
        lanes_data, feats, stash,
        chunk_size, feat_dim, ldf, stridef, ssize, lds, strides, num_lanes,
    )
    # Phase 2: copy last ssize rows of feats into stash
    grid = (ssize, num_lanes)
    batched_stash_feats_kernel_f32[grid](
        lanes_data,
        feats, ldf, stridef,
        stash, ssize, lds, strides,
        chunk_size, feat_dim, num_lanes,
        BLOCK_C=BLOCK_C,
    )


# ---------------------------------------------------------------------------
# batched_update_linear_quadratic_kernel_f32
# ---------------------------------------------------------------------------
# Replaces batched_update_linear_and_quadratic_terms_kernel in
# feature-online-batched-ivector-cuda-kernels.cu (line 362).
#
# Original: one CTA per lane (blockIdx.x = lane), 1024 threads.
#   Updates quadratic diagonal and linear[0] with prior scale change.
#   Matches ivector_extractor.cc prior update logic.
#
# Triton: Grid (num_lanes,), one program per lane.
#   Loop over ivector_dim in BLOCK_D tiles for diagonal update.
#   Uses tl.where to handle max_count == 0 branch.

@kaldi_jit(do_not_specialize=[
    "ivector_dim", "prior_offset", "posterior_scale", "max_count",
    "ldq", "strideq", "stridel", "num_lanes",
])
def batched_update_linear_quadratic_kernel_f32(
    lanes_data_ptr,   # const int32_t* flat LaneDesc array [num_lanes * 7]
    quadratic_ptr,    # float* [num_lanes, ivector_dim, ldq]
    ldq,              # int: row stride of quadratic (column dimension)
    strideq,          # int: stride between lanes in quadratic
    linear_ptr,       # float* [num_lanes, ivector_dim]
    stridel,          # int: stride between lanes in linear
    ivector_dim,      # int: ivector dimension
    prior_offset,     # float: prior offset scalar
    posterior_scale,  # float: posterior scale scalar
    max_count,        # int: max count (0 disables prior scale computation)
    num_lanes,        # int: number of lanes
    BLOCK_D: tl.constexpr,  # tile width over ivector_dim
):
    """
    Update quadratic diagonal and linear[0] with prior scale change.
    Grid: (num_lanes,) — one program per lane.

    Matches ivector_extractor.cc:
      old_prior_scale = max(old_num_frames, max_count) / max_count
      new_prior_scale = max(new_num_frames, max_count) / max_count
      prior_scale_change = 1.0 + new_prior_scale - old_prior_scale
    When max_count == 0, prior_scale_change = 1.0 (no prior adjustment).
    """
    lane = tl.program_id(0)

    # Load LaneDesc fields
    lane_base        = lane * _LANE_STRIDE
    num_chunk_frames = tl.load(lanes_data_ptr + lane_base + _F_NUM_CHUNK_FRAMES)
    current_frame    = tl.load(lanes_data_ptr + lane_base + _F_CURRENT_FRAME)

    # Frame counts (old_num_frames is always 0 — linear/quadratic not carried forward)
    old_num_frames = 0.0
    new_num_frames = (current_frame + num_chunk_frames).to(tl.float32) * posterior_scale
    old_num_frames = old_num_frames * posterior_scale

    # Prior scale change (matches CUDA code exactly)
    prior_scale_change = 1.0
    max_count_f = max_count.to(tl.float32)
    has_max_count = max_count != 0
    old_prior_scale = tl.where(has_max_count,
                                tl.maximum(old_num_frames, max_count_f) / max_count_f,
                                1.0)
    new_prior_scale = tl.where(has_max_count,
                                tl.maximum(new_num_frames, max_count_f) / max_count_f,
                                1.0)
    prior_scale_change = tl.where(has_max_count,
                                   1.0 + new_prior_scale - old_prior_scale,
                                   1.0)

    # Offset arrays to this lane
    quadratic = quadratic_ptr + lane * strideq
    linear    = linear_ptr    + lane * stridel

    # Update diagonal: quadratic[i * ldq + i] += prior_scale_change
    for start in range(0, ivector_dim, BLOCK_D):
        i = start + tl.arange(0, BLOCK_D)
        mask = i < ivector_dim
        diag_idx = i * ldq + i
        old_val = tl.load(quadratic + diag_idx, mask=mask, other=0.0)
        tl.store(quadratic + diag_idx, old_val + prior_scale_change, mask=mask)

    # Update linear[0]
    old_lin0 = tl.load(linear)
    tl.store(linear, old_lin0 + prior_offset * prior_scale_change)


def batched_update_linear_and_quadratic_terms(
    lanes_data,       # [num_lanes * 7] int32 cuda
    quadratic,        # [num_lanes, ivector_dim, ldq] float32 cuda
    linear,           # [num_lanes, ivector_dim] float32 cuda
    ivector_dim: int,
    prior_offset: float,
    posterior_scale: float,
    max_count: int,
    ldq: int,
    strideq: int,
    stridel: int,
    num_lanes: int,
    BLOCK_D: int = 128,
):
    grid = (num_lanes,)
    batched_update_linear_quadratic_kernel_f32[grid](
        lanes_data,
        quadratic, ldq, strideq,
        linear, stridel,
        ivector_dim, prior_offset, posterior_scale, max_count, num_lanes,
        BLOCK_D=BLOCK_D,
    )


# ---------------------------------------------------------------------------
# batched_compute_linear_term_kernel_f32
# ---------------------------------------------------------------------------
# Replaces batched_compute_linear_term_kernel in
# feature-online-batched-ivector-cuda-kernels.cu (line 419).
#
# Original: one CTA per Gaussian (blockIdx.x = gid), dim3(128,8) threads.
#   Caches sigma[gid] (feat_dim × ivector_dim) in shared memory, then for
#   each lane accumulates X[lane, gid, :] @ s_A → linear[lane, :] via atomicAdd.
#
# Triton: Grid (num_gauss,), one program per Gaussian.
#   Inner loop over lanes (sequential). Inner-inner loop tiles over ivector_dim.
#   No explicit shared memory — compiler will cache hot sigma rows in registers/L1.
#   Uses tl.atomic_add for multi-Gaussian accumulation into linear.

@kaldi_jit(do_not_specialize=[
    "num_gauss", "feat_dim", "ivector_dim", "lds", "ldx", "stridex", "stridel", "num_lanes",
])
def batched_compute_linear_term_kernel_f32(
    sigma_ptr,        # const float* [num_gauss, feat_dim, lds]  (row-major per Gaussian)
    lds,              # int: row stride of sigma within a Gaussian block
    X_ptr,            # const float* [num_lanes, num_gauss, ldx]
    ldx,              # int: row stride of X (= feat_dim leading dim, one row per Gaussian)
    stridex,          # int: stride between lanes in X
    linear_ptr,       # float* [num_lanes, ivector_dim]
    stridel,          # int: stride between lanes in linear
    num_gauss,        # int: number of Gaussian components
    feat_dim,         # int: feature dimension
    ivector_dim,      # int: ivector dimension
    num_lanes,        # int: number of lanes
    BLOCK_C: tl.constexpr,   # tile width over ivector_dim (columns of sigma / linear)
    BLOCK_R: tl.constexpr,   # tile height over feat_dim  (rows of sigma)
):
    """
    Compute linear term: linear[lane] += X[lane, gid, :] @ sigma[gid].T for each lane.
    Grid: (num_gauss,) — one program per Gaussian.

    For each Gaussian gid:
      s_A = sigma[gid]        shape (feat_dim, ivector_dim)
      for each lane:
        X_vec = X[lane, gid]  shape (feat_dim,)   (one row)
        linear[lane] += X_vec @ s_A               shape (ivector_dim,)
                        using atomicAdd for accumulation.
    """
    gid = tl.program_id(0)

    # Sigma base for this Gaussian: sigma_ptr + gid * feat_dim * lds
    A_base = sigma_ptr + gid * feat_dim * lds

    # Process each lane sequentially (matching original threadIdx.y loop)
    for lane in range(num_lanes):
        # X row for this (lane, gid): X[lane, gid, :]  shape (feat_dim,)
        X_row_base = X_ptr + lane * stridex + gid * ldx
        linear     = linear_ptr + lane * stridel

        # Tile over ivector_dim (columns of sigma / output dimension)
        for c_start in range(0, ivector_dim, BLOCK_C):
            c = c_start + tl.arange(0, BLOCK_C)
            c_mask = c < ivector_dim
            acc = tl.zeros([BLOCK_C], dtype=tl.float32)

            # Inner loop over feat_dim rows in tiles of BLOCK_R
            for r_start in range(0, feat_dim, BLOCK_R):
                r = r_start + tl.arange(0, BLOCK_R)
                r_mask = r < feat_dim

                # Load sigma tile: A[r, c]  shape (BLOCK_R, BLOCK_C)
                A_offs = r[:, None] * lds + c[None, :]
                A_tile = tl.load(A_base + A_offs,
                                  mask=r_mask[:, None] & c_mask[None, :],
                                  other=0.0)

                # Load X_vec tile: X_row[r]  shape (BLOCK_R,)
                x_tile = tl.load(X_row_base + r,
                                  mask=r_mask, other=0.0)

                # Accumulate: sum_r X_row[r] * A[r, c]
                acc += tl.sum(A_tile * x_tile[:, None], axis=0)

            # Atomic accumulate into linear[lane, c]
            tl.atomic_add(linear + c, acc, mask=c_mask)


def batched_compute_linear_term(
    sigma,            # [num_gauss, feat_dim, lds] float32 cuda
    X,                # [num_lanes, num_gauss, ldx] float32 cuda
    linear,           # [num_lanes, ivector_dim] float32 cuda  (pre-zeroed)
    num_gauss: int,
    feat_dim: int,
    ivector_dim: int,
    lds: int,
    ldx: int,
    stridex: int,
    stridel: int,
    num_lanes: int,
    BLOCK_C: int = None,
    BLOCK_R: int = None,
):
    # The public kernel is shared across backends.  For small logical
    # dimensions, a 128x16 tile is mostly masked work; choose a smaller tile
    # by shape while retaining the same algorithm and ABI.
    if BLOCK_C is None:
        BLOCK_C = 16 if ivector_dim <= 32 else 128
    if BLOCK_R is None:
        BLOCK_R = 8 if feat_dim <= 8 else 16

    # Grid: one program per Gaussian
    grid = (num_gauss,)
    batched_compute_linear_term_kernel_f32[grid](
        sigma, lds,
        X, ldx, stridex,
        linear, stridel,
        num_gauss, feat_dim, ivector_dim, num_lanes,
        BLOCK_C=BLOCK_C, BLOCK_R=BLOCK_R,
    )


# ---------------------------------------------------------------------------
# batched_convert_sp_to_dense_kernel_f32
# ---------------------------------------------------------------------------
# Replaces batched_convert_sp_to_dense_kernel in
# feature-online-batched-ivector-cuda-kernels.cu (line 484).
#
# Original: blockIdx.z = lane, 2D grid/block over (n, n).
#   Symmetric packed (SP) format: element (row, col) with row >= col is at
#   index (row*(row+1)/2) + col in the packed array.
#   Output is a full dense n×n matrix (both triangle halves).
#
# Triton: Grid (cdiv(n, BLOCK_M), cdiv(n, BLOCK_N), num_lanes).
#   2D tiled over (i, j) output indices.

@kaldi_jit(do_not_specialize=["n", "strides", "lda", "stridea", "num_lanes"])
def batched_convert_sp_to_dense_kernel_f32(
    lanes_data_ptr,   # const int32_t* flat LaneDesc array [num_lanes * 7] (unused, kept for API)
    A_sp_ptr,         # const float* [num_lanes, n*(n+1)/2] packed SP
    strides,          # int: stride between lanes in A_sp
    A_ptr,            # float* [num_lanes, n, lda] dense output
    lda,              # int: row stride of A
    stridea,          # int: stride between lanes in A
    n,                # int: matrix dimension
    num_lanes,        # int: number of lanes
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    Expand packed symmetric matrix A_sp into dense A.
    Grid: (cdiv(n, BLOCK_N), cdiv(n, BLOCK_M), num_lanes).

    SP indexing: for output (i, j):
      row = max(i, j),  col = min(i, j)
      src_idx = row*(row+1)//2 + col
    """
    lane  = tl.program_id(2)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(0)

    # Offset arrays to this lane
    A_sp = A_sp_ptr + lane * strides
    A    = A_ptr    + lane * stridea

    i = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    j = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask = (i[:, None] < n) & (j[None, :] < n)

    # Determine row/col in packed format
    row = tl.maximum(i[:, None], j[None, :])
    col = tl.minimum(i[:, None], j[None, :])

    src_idx = (row * (row + 1) // 2) + col
    dst_idx = i[:, None] * lda + j[None, :]

    val = tl.load(A_sp + src_idx, mask=mask, other=0.0)
    tl.store(A + dst_idx, val, mask=mask)


def batched_convert_sp_to_dense(
    lanes_data,   # [num_lanes * 7] int32 cuda
    A_sp,         # [num_lanes, n*(n+1)//2] float32 cuda
    A,            # [num_lanes, n, lda] float32 cuda
    n: int,
    strides: int,
    lda: int,
    stridea: int,
    num_lanes: int,
    BLOCK_M: int = 32,
    BLOCK_N: int = 32,
):
    grid = (
        (n + BLOCK_N - 1) // BLOCK_N,
        (n + BLOCK_M - 1) // BLOCK_M,
        num_lanes,
    )
    batched_convert_sp_to_dense_kernel_f32[grid](
        lanes_data,
        A_sp, strides,
        A, lda, stridea,
        n, num_lanes,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
    )


# ---------------------------------------------------------------------------
# batched_sum_posteriors_kernel_f32
# ---------------------------------------------------------------------------
# Replaces batched_sum_posteriors_kernel in
# feature-online-batched-ivector-cuda-kernels.cu (line 528).
#
# Original: blockIdx.y = lane, 1D grid over num_gauss columns.
#   For each column sums all chunk_size rows, scales by post_scale.
#
# Triton: Grid (cdiv(num_gauss, BLOCK_N), num_lanes).
#   One program per (column tile, lane). Sequential loop over rows.

@kaldi_jit(do_not_specialize=[
    "chunk_size", "num_gauss", "ldp", "stridep", "strideg", "post_scale", "num_lanes",
])
def batched_sum_posteriors_kernel_f32(
    lanes_data_ptr,   # const int32_t* flat LaneDesc array [num_lanes * 7] (unused, kept for API)
    posteriors_ptr,   # const float* [num_lanes, chunk_size, ldp]
    ldp,              # int: row stride of posteriors
    stridep,          # int: stride between lanes in posteriors
    gamma_ptr,        # float* [num_lanes, num_gauss]
    strideg,          # int: stride between lanes in gamma
    chunk_size,       # int: number of rows to sum
    num_gauss,        # int: number of Gaussian components
    post_scale,       # float: posterior scale factor
    num_lanes,        # int: number of lanes
    BLOCK_N: tl.constexpr,  # tile width over num_gauss
):
    """
    Sum posteriors over chunk_size rows for each Gaussian column, scaled by post_scale.
    Grid: (cdiv(num_gauss, BLOCK_N), num_lanes).
    """
    pid_n = tl.program_id(0)
    lane  = tl.program_id(1)

    # Offset to lane
    posteriors = posteriors_ptr + lane * stridep
    gamma      = gamma_ptr      + lane * strideg

    col      = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = col < num_gauss

    acc = tl.zeros([BLOCK_N], dtype=tl.float32)

    for row in range(chunk_size):
        val = tl.load(posteriors + row * ldp + col, mask=col_mask, other=0.0)
        acc += val

    tl.store(gamma + col, post_scale * acc, mask=col_mask)


def batched_sum_posteriors(
    lanes_data,   # [num_lanes * 7] int32 cuda
    posteriors,   # [num_lanes, chunk_size, ldp] float32 cuda
    gamma,        # [num_lanes, num_gauss] float32 cuda
    chunk_size: int,
    num_gauss: int,
    ldp: int,
    stridep: int,
    strideg: int,
    post_scale: float,
    num_lanes: int,
    BLOCK_N: int = 128,
):
    grid = (
        (num_gauss + BLOCK_N - 1) // BLOCK_N,
        num_lanes,
    )
    batched_sum_posteriors_kernel_f32[grid](
        lanes_data,
        posteriors, ldp, stridep,
        gamma, strideg,
        chunk_size, num_gauss, post_scale, num_lanes,
        BLOCK_N=BLOCK_N,
    )


# ---------------------------------------------------------------------------
# batched_initialize_channels_kernel_f32
# ---------------------------------------------------------------------------
# Replaces initialize_channels_kernel in
# feature-online-batched-ivector-cuda-kernels.cu (line 564).
#
# Original: blockIdx.x = lane, dim3(32, 8) threads.
#   Only initializes when current_frame == 0 (first chunk).
#   Zeroes gamma[channel] and X[channel].
#
# Triton: Grid (num_lanes,), one program per lane.
#   Column loops over num_gauss and (num_gauss, feat_dim) with tiling.
#   Masked store only when current_frame == 0.

@kaldi_jit(do_not_specialize=[
    "num_gauss", "feat_dim", "strideg", "ldx", "stridex", "num_lanes",
])
def batched_initialize_channels_kernel_f32(
    lanes_data_ptr,   # const int32_t* flat LaneDesc array [num_lanes * 7]
    gamma_ptr,        # float* [num_channels, num_gauss]
    strideg,          # int: stride between channels in gamma
    X_ptr,            # float* [num_channels, num_gauss, ldx]
    ldx,              # int: row stride of X (feat_dim dimension)
    stridex,          # int: stride between channels in X
    num_gauss,        # int: number of Gaussian components
    feat_dim,         # int: feature dimension
    num_lanes,        # int: number of lanes
    BLOCK_N: tl.constexpr,   # tile width over num_gauss (for gamma)
    BLOCK_C: tl.constexpr,   # tile width over feat_dim (for X columns)
):
    """
    Initialize gamma and X stashes to zero for first-chunk lanes.
    Grid: (num_lanes,) — one program per lane.

    Only writes when current_frame == 0 (first chunk for this channel).
    Addresses are offset by channel (not by lane) since these are channel stashes.
    """
    lane = tl.program_id(0)

    # Load LaneDesc fields
    lane_base     = lane * _LANE_STRIDE
    channel       = tl.load(lanes_data_ptr + lane_base + _F_CHANNEL)
    current_frame = tl.load(lanes_data_ptr + lane_base + _F_CURRENT_FRAME)

    is_first = (current_frame == 0)

    # Offset to channel stashes
    gamma = gamma_ptr + channel * strideg
    X     = X_ptr     + channel * stridex

    # Zero gamma[i] for i in [0, num_gauss)
    for g_start in range(0, num_gauss, BLOCK_N):
        gi      = g_start + tl.arange(0, BLOCK_N)
        g_mask  = (gi < num_gauss) & is_first
        tl.store(gamma + gi, tl.zeros([BLOCK_N], dtype=tl.float32), mask=g_mask)

    # Zero X[i, j] for i in [0, num_gauss), j in [0, feat_dim)
    for g_start in range(0, num_gauss, BLOCK_N):
        gi     = g_start + tl.arange(0, BLOCK_N)
        g_mask = (gi < num_gauss) & is_first
        for c_start in range(0, feat_dim, BLOCK_C):
            cj     = c_start + tl.arange(0, BLOCK_C)
            c_mask = cj < feat_dim
            out_idx = gi[:, None] * ldx + cj[None, :]
            tl.store(X + out_idx,
                      tl.zeros([BLOCK_N, BLOCK_C], dtype=tl.float32),
                      mask=g_mask[:, None] & c_mask[None, :])


def batched_initialize_channels(
    lanes_data,   # [num_lanes * 7] int32 cuda
    gamma,        # [num_channels, num_gauss] float32 cuda
    X,            # [num_channels, num_gauss, ldx] float32 cuda
    num_gauss: int,
    feat_dim: int,
    strideg: int,
    ldx: int,
    stridex: int,
    num_lanes: int,
    BLOCK_N: int = 32,
    BLOCK_C: int = 32,
):
    grid = (num_lanes,)
    batched_initialize_channels_kernel_f32[grid](
        lanes_data,
        gamma, strideg,
        X, ldx, stridex,
        num_gauss, feat_dim, num_lanes,
        BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C,
    )


# ---------------------------------------------------------------------------
# batched_apply_and_update_stash_kernel_f32
# ---------------------------------------------------------------------------
# Replaces apply_and_update_stash_kernel in
# feature-online-batched-ivector-cuda-kernels.cu (line 604).
#
# Original: blockIdx.x = lane, dim3(32, 8) threads.
#   val = gamma_stash[i] + gamma[i]; gamma_stash[i] = gamma[i] = val
#   val = X[i,j] + X_stash[i,j];    X[i,j] = X_stash[i,j] = val
#
# Triton: Grid (num_lanes,), one program per lane.
#   Tiled loops over num_gauss (for gamma) and (num_gauss, feat_dim) for X.
#   Both gamma arrays and both X arrays are updated atomically-safe
#   (read-then-write within the same program, no inter-program hazard
#    since each program owns its own lane/channel pair).

@kaldi_jit(do_not_specialize=[
    "num_gauss", "feat_dim", "strideg", "ldx", "stridex", "lds", "strides", "num_lanes",
])
def batched_apply_and_update_stash_kernel_f32(
    lanes_data_ptr,    # const int32_t* flat LaneDesc array [num_lanes * 7]
    gamma_ptr,         # float* [num_lanes, num_gauss]   (per-chunk accumulator)
    gamma_stash_ptr,   # float* [num_channels, num_gauss] (persistent stash)
    strideg,           # int: stride between lanes/channels in both gamma arrays
    X_ptr,             # float* [num_lanes, num_gauss, ldx]
    ldx,               # int: row stride of X (feat_dim)
    stridex,           # int: stride between lanes in X
    X_stash_ptr,       # float* [num_channels, num_gauss, lds]
    lds,               # int: row stride of X_stash
    strides,           # int: stride between channels in X_stash
    num_gauss,         # int: number of Gaussian components
    feat_dim,          # int: feature dimension
    num_lanes,         # int: number of lanes
    BLOCK_N: tl.constexpr,   # tile width over num_gauss (for gamma)
    BLOCK_C: tl.constexpr,   # tile width over feat_dim (for X columns)
):
    """
    Add gamma/X accumulators to their channel stashes, then write back to both.
    Grid: (num_lanes,) — one program per lane.

    val = gamma_stash[i] + gamma[i]
    gamma_stash[i] = gamma[i] = val

    val = X_stash[i,j] + X[i,j]
    X_stash[i,j] = X[i,j] = val
    """
    lane = tl.program_id(0)

    # Load LaneDesc fields
    lane_base = lane * _LANE_STRIDE
    channel   = tl.load(lanes_data_ptr + lane_base + _F_CHANNEL)

    # Offset to lane / channel
    gamma       = gamma_ptr       + lane    * strideg
    X           = X_ptr           + lane    * stridex
    gamma_stash = gamma_stash_ptr + channel * strideg
    X_stash     = X_stash_ptr     + channel * strides

    # Update gamma: val = gamma_stash[i] + gamma[i]; write to both
    for g_start in range(0, num_gauss, BLOCK_N):
        gi     = g_start + tl.arange(0, BLOCK_N)
        g_mask = gi < num_gauss

        g_val   = tl.load(gamma       + gi, mask=g_mask, other=0.0)
        gs_val  = tl.load(gamma_stash + gi, mask=g_mask, other=0.0)
        combined = g_val + gs_val

        tl.store(gamma       + gi, combined, mask=g_mask)
        tl.store(gamma_stash + gi, combined, mask=g_mask)

    # Update X: val = X_stash[i,j] + X[i,j]; write to both
    for g_start in range(0, num_gauss, BLOCK_N):
        gi     = g_start + tl.arange(0, BLOCK_N)
        g_mask = gi < num_gauss
        for c_start in range(0, feat_dim, BLOCK_C):
            cj     = c_start + tl.arange(0, BLOCK_C)
            c_mask = cj < feat_dim

            idx_x  = gi[:, None] * ldx  + cj[None, :]
            idx_xs = gi[:, None] * lds  + cj[None, :]
            mask2  = g_mask[:, None] & c_mask[None, :]

            x_val  = tl.load(X       + idx_x,  mask=mask2, other=0.0)
            xs_val = tl.load(X_stash + idx_xs, mask=mask2, other=0.0)
            combined = x_val + xs_val

            tl.store(X       + idx_x,  combined, mask=mask2)
            tl.store(X_stash + idx_xs, combined, mask=mask2)


def batched_apply_and_update_stash(
    lanes_data,       # [num_lanes * 7] int32 cuda
    gamma,            # [num_lanes, num_gauss] float32 cuda
    gamma_stash,      # [num_channels, num_gauss] float32 cuda
    X,                # [num_lanes, num_gauss, ldx] float32 cuda
    X_stash,          # [num_channels, num_gauss, lds] float32 cuda
    num_gauss: int,
    feat_dim: int,
    strideg: int,
    ldx: int,
    stridex: int,
    lds: int,
    strides: int,
    num_lanes: int,
    BLOCK_N: int = 32,
    BLOCK_C: int = 32,
):
    grid = (num_lanes,)
    batched_apply_and_update_stash_kernel_f32[grid](
        lanes_data,
        gamma, gamma_stash, strideg,
        X, ldx, stridex,
        X_stash, lds, strides,
        num_gauss, feat_dim, num_lanes,
        BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C,
    )
