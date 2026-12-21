"""
Triton implementations of CMVN (Cepstral Mean and Variance Normalization) kernels.

Original CUDA kernels:
  - src/cudafeat/feature-online-cmvn-cuda.cu         (online, non-batched)
  - src/cudafeat/feature-online-batched-cmvn-cuda-kernels.cu  (batched)

Kernels implemented:
  - compute_cmvn_stats_kernel  : incremental prefix-sum stats (sum, sum^2)
  - apply_cmvn_kernel          : apply mean/var normalization with windowing
  - apply_cmvn_batched_kernel  : simplified batched apply (no lane descriptor)
"""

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


# ---------------------------------------------------------------------------
# compute_cmvn_stats_kernel
# ---------------------------------------------------------------------------
#
# The original CUDA kernel uses BlockScan<float2, 1024> to compute an
# inclusive prefix sum (running sum + sum-of-squares) along the frame
# dimension for each feature dimension.
#
# Triton computes each frame tile with a parallel prefix scan and carries the
# tile total into the next tile.  This preserves the inclusive prefix-sum ABI
# while avoiding a scalar loop over every frame for common short/medium
# utterance sizes.  Grid: one program per feature dimension.

@kaldi_jit(do_not_specialize=["num_frames", "feat_dim", "ldd", "lds"])
def compute_cmvn_stats_kernel(
    data_ptr,       # const float* features [num_frames, ldd]
    stats_ptr,      # float* stats [num_frames, lds]  (2 floats per feat: sum, sum2)
    num_frames,     # int
    feat_dim,       # int
    ldd,            # int: row stride of data (in floats)
    lds,            # int: row stride of stats (in floats, must be >= 2*feat_dim)
    BLOCK_FRAMES: tl.constexpr,
):
    """
    Computes running prefix-sum statistics (sum, sum^2) for each feature dim.
    stats[frame, 2*feat] = inclusive prefix sum of data[:frame+1, feat]
    stats[frame, 2*feat+1] = inclusive prefix sum of data[:frame+1, feat]^2

    One program per feature dimension with a tiled parallel prefix scan.
    Mirrors feature-online-cmvn-cuda.cu:52.
    """
    feat = tl.program_id(0)
    running_sum = 0.0
    running_sum2 = 0.0

    for frame_start in range(0, num_frames, BLOCK_FRAMES):
        frames = frame_start + tl.arange(0, BLOCK_FRAMES)
        mask = frames < num_frames
        vals = tl.load(data_ptr + frames * ldd + feat, mask=mask, other=0.0)
        vals_sq = vals * vals
        prefix_sum = tl.cumsum(vals, axis=0) + running_sum
        prefix_sum2 = tl.cumsum(vals_sq, axis=0) + running_sum2
        tl.store(stats_ptr + frames * lds + feat * 2, prefix_sum, mask=mask)
        tl.store(stats_ptr + frames * lds + feat * 2 + 1, prefix_sum2, mask=mask)
        running_sum = running_sum + tl.sum(vals, axis=0)
        running_sum2 = running_sum2 + tl.sum(vals_sq, axis=0)


def compute_cmvn_stats(
    data,       # [num_frames, ldd] float32 cuda
    stats,      # [num_frames, lds] float32 cuda
    num_frames: int,
    feat_dim: int,
    ldd: int,
    lds: int,
):
    compute_cmvn_stats_kernel[(feat_dim,)](
        data, stats, num_frames, feat_dim, ldd, lds,
        BLOCK_FRAMES=256,
    )


# ---------------------------------------------------------------------------
# apply_cmvn_kernel
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["cmvn_window", "num_rows", "num_cols",
                                "global_frames", "speaker_frames",
                                "ldi", "lds", "ldg", "ldss", "ldo"])
def apply_cmvn_kernel(
    feat_in_ptr,        # const float* [num_rows, ldi]
    stats_ptr,          # const float* prefix-sum stats [num_rows, lds]  (2 floats per feat)
    global_stats_ptr,   # const float* global stats [2, ldg] (may be unused)
    speaker_stats_ptr,  # const float* speaker stats [2, ldss] (may be unused)
    feat_out_ptr,       # float* [num_rows, ldo]
    cmvn_window,        # int
    var_norm: tl.constexpr,   # bool
    mean_norm: tl.constexpr,  # bool
    num_rows,           # int: number of frames
    num_cols,           # int: feature dimension
    global_frames,      # int (0 = no global smoothing)
    speaker_frames,     # int (0 = no speaker smoothing)
    ldi,                # int
    lds,                # int
    ldg,                # int: stride for global_stats rows (row 0=sum, row 1=sum2)
    ldss,               # int: stride for speaker_stats rows
    ldo,                # int
    BLOCK: tl.constexpr,
):
    """
    One program per frame. Each program normalizes one frame using windowed
    CMVN statistics. Mirrors feature-online-cmvn-cuda.cu:90.

    Stats layout: stats[frame, 2*c] = sum, stats[frame, 2*c+1] = sum^2
    """
    r = tl.program_id(0)

    for start in range(0, num_cols, BLOCK):
        c_offs = start + tl.arange(0, BLOCK)
        mask = c_offs < num_cols

        # Load prefix-sum stats at frame r
        sum_r  = tl.load(stats_ptr + r * lds + c_offs * 2,     mask=mask, other=0.0)
        sum2_r = tl.load(stats_ptr + r * lds + c_offs * 2 + 1, mask=mask, other=0.0)

        window_length = tl.minimum(r + 1, cmvn_window).to(tl.float32)

        # Subtract stats from start of window if window is full
        if r >= cmvn_window:
            o = r - cmvn_window
            sum_o  = tl.load(stats_ptr + o * lds + c_offs * 2,     mask=mask, other=0.0)
            sum2_o = tl.load(stats_ptr + o * lds + c_offs * 2 + 1, mask=mask, other=0.0)
            sum_r  = sum_r  - sum_o
            sum2_r = sum2_r - sum2_o

        # Smooth with speaker stats
        smooth_frames = cmvn_window - window_length
        if speaker_frames > 0:
            if smooth_frames > 0.0:
                count_from_speaker = tl.minimum(smooth_frames, speaker_frames.to(tl.float32))
                speaker_count = tl.load(speaker_stats_ptr + num_cols)
                if count_from_speaker > 0.0 and speaker_count > 0.0:
                    alpha = count_from_speaker / speaker_count
                    sp_sum  = tl.load(speaker_stats_ptr + c_offs, mask=mask, other=0.0)
                    sp_sum2 = tl.load(speaker_stats_ptr + ldss + c_offs, mask=mask, other=0.0)
                    sum_r  = sum_r  + alpha * sp_sum
                    sum2_r = sum2_r + alpha * sp_sum2
                    window_length = window_length + alpha * speaker_count
                    smooth_frames = cmvn_window - window_length

        # Smooth with global stats
        if global_frames > 0:
            if smooth_frames > 0.0:
                count_from_global = tl.minimum(smooth_frames, global_frames.to(tl.float32))
                global_count = tl.load(global_stats_ptr + num_cols)
                if count_from_global > 0.0 and global_count > 0.0:
                    alpha = count_from_global / global_count
                    gl_sum  = tl.load(global_stats_ptr + c_offs, mask=mask, other=0.0)
                    gl_sum2 = tl.load(global_stats_ptr + ldg + c_offs, mask=mask, other=0.0)
                    sum_r  = sum_r  + alpha * gl_sum
                    sum2_r = sum2_r + alpha * gl_sum2
                    window_length = window_length + alpha * global_count

        mean = sum_r / window_length
        var  = sum2_r / window_length - mean * mean
        var  = tl.maximum(var, 1e-20)

        if not var_norm:
            var = tl.full([BLOCK], 1.0, dtype=tl.float32)
        if not mean_norm:
            mean = tl.zeros([BLOCK], dtype=tl.float32)

        val = tl.load(feat_in_ptr + r * ldi + c_offs, mask=mask, other=0.0)
        out = (val - mean) / tl.sqrt(var)
        tl.store(feat_out_ptr + r * ldo + c_offs, out, mask=mask)


def apply_cmvn(
    feat_in,        # [num_rows, ldi]
    stats,          # [num_rows, lds]  (prefix-sum stats, 2 floats per feature)
    feat_out,       # [num_rows, ldo]
    cmvn_window: int,
    var_norm: bool,
    mean_norm: bool,
    num_rows: int,
    num_cols: int,
    global_stats=None,      # [2, ldg] or None
    speaker_stats=None,     # [2, ldss] or None
    ldi: int = None,
    lds: int = None,
    ldo: int = None,
    ldg: int = 0,
    ldss: int = 0,
    BLOCK: int = 64,
):
    import torch
    if ldi is None:
        ldi = feat_in.stride(0)
    if lds is None:
        lds = stats.stride(0)
    if ldo is None:
        ldo = feat_out.stride(0)

    global_frames = 0
    speaker_frames = 0
    if global_stats is not None:
        global_frames = int(global_stats[0, num_cols].item()) if global_stats.shape[1] > num_cols else 0
        ldg = global_stats.stride(0)
    if speaker_stats is not None:
        speaker_frames = int(speaker_stats[0, num_cols].item()) if speaker_stats.shape[1] > num_cols else 0
        ldss = speaker_stats.stride(0)

    # Use dummy pointers if stats not provided
    _gs = global_stats if global_stats is not None else feat_in
    _ss = speaker_stats if speaker_stats is not None else feat_in

    apply_cmvn_kernel[(num_rows,)](
        feat_in, stats, _gs, _ss, feat_out,
        cmvn_window, var_norm, mean_norm,
        num_rows, num_cols,
        global_frames, speaker_frames,
        ldi, lds, ldg, ldss, ldo,
        BLOCK=BLOCK,
    )


# ---------------------------------------------------------------------------
# Batched CMVN kernels (simplified: no lane descriptors)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["num_frames", "feat_dim", "ldi", "lds",
                                "batch_stride_i", "batch_stride_s"])
def compute_cmvn_stats_batched_kernel(
    in_data_ptr,        # const float* [num_lanes, num_frames, ldi]
    stats_data_ptr,     # float* [num_lanes, num_frames, lds]  (2 floats per feat)
    num_frames,         # int
    feat_dim,           # int
    ldi,                # int: row stride of in_data
    lds,                # int: row stride of stats_data
    batch_stride_i,     # int: stride between batches in in_data (num_frames * ldi)
    batch_stride_s,     # int: stride between batches in stats_data
):
    """
    Batched version of compute_cmvn_stats.
    Grid: (feat_dim, num_lanes)
    """
    feat = tl.program_id(0)
    lane = tl.program_id(1)

    in_base   = in_data_ptr   + lane * batch_stride_i
    stat_base = stats_data_ptr + lane * batch_stride_s

    running_sum  = 0.0
    running_sum2 = 0.0

    for frame in range(num_frames):
        val = tl.load(in_base + frame * ldi + feat)
        running_sum  = running_sum  + val
        running_sum2 = running_sum2 + val * val
        tl.store(stat_base + frame * lds + feat * 2,     running_sum)
        tl.store(stat_base + frame * lds + feat * 2 + 1, running_sum2)


def compute_cmvn_stats_batched(
    in_data,        # [num_lanes, num_frames, ldi] float32 cuda
    stats_data,     # [num_lanes, num_frames, lds] float32 cuda
    num_lanes: int,
    num_frames: int,
    feat_dim: int,
    ldi: int,
    lds: int,
):
    batch_stride_i = num_frames * ldi
    batch_stride_s = num_frames * lds
    grid = (feat_dim, num_lanes)
    compute_cmvn_stats_batched_kernel[grid](
        in_data, stats_data,
        num_frames, feat_dim, ldi, lds,
        batch_stride_i, batch_stride_s,
    )


@kaldi_jit(do_not_specialize=["cmvn_window", "num_lanes", "num_frames", "feat_dim",
                                "ldi", "lds", "ldo",
                                "batch_stride_i", "batch_stride_s", "batch_stride_o"])
def apply_cmvn_batched_kernel(
    in_data_ptr,    # const float* [num_lanes, num_frames, ldi]
    stats_ptr,      # const float* [num_lanes, num_frames, lds]
    out_data_ptr,   # float* [num_lanes, num_frames, ldo]
    cmvn_window,    # int
    var_norm: tl.constexpr,   # bool
    mean_norm: tl.constexpr,  # bool
    num_lanes,      # int: grid size Y (drives gridY, not used in body)
    num_frames,     # int
    feat_dim,       # int
    ldi,            # int
    lds,            # int
    ldo,            # int
    batch_stride_i, # int
    batch_stride_s, # int
    batch_stride_o, # int
    BLOCK: tl.constexpr,
):
    """
    Batched apply_cmvn without speaker/global smoothing.
    Grid: (num_frames, num_lanes)
    """
    frame = tl.program_id(0)
    lane  = tl.program_id(1)

    in_base   = in_data_ptr   + lane * batch_stride_i
    stat_base = stats_ptr     + lane * batch_stride_s
    out_base  = out_data_ptr  + lane * batch_stride_o

    window_length = tl.minimum(frame + 1, cmvn_window).to(tl.float32)

    for start in range(0, feat_dim, BLOCK):
        c = start + tl.arange(0, BLOCK)
        mask = c < feat_dim

        sum_r  = tl.load(stat_base + frame * lds + c * 2,     mask=mask, other=0.0)
        sum2_r = tl.load(stat_base + frame * lds + c * 2 + 1, mask=mask, other=0.0)

        if frame >= cmvn_window:
            o = frame - cmvn_window
            sum_o  = tl.load(stat_base + o * lds + c * 2,     mask=mask, other=0.0)
            sum2_o = tl.load(stat_base + o * lds + c * 2 + 1, mask=mask, other=0.0)
            sum_r  = sum_r  - sum_o
            sum2_r = sum2_r - sum2_o

        mean = sum_r / window_length
        var  = sum2_r / window_length - mean * mean
        var  = tl.maximum(var, 1e-20)

        if not var_norm:
            var = tl.full([BLOCK], 1.0, dtype=tl.float32)
        if not mean_norm:
            mean = tl.zeros([BLOCK], dtype=tl.float32)

        val = tl.load(in_base + frame * ldi + c, mask=mask, other=0.0)
        out = (val - mean) / tl.sqrt(var)
        tl.store(out_base + frame * ldo + c, out, mask=mask)


def apply_cmvn_batched(
    in_data,        # [num_lanes, num_frames, feat_dim] float32 cuda (contiguous)
    stats,          # [num_lanes, num_frames, 2*feat_dim] float32 cuda
    out_data,       # [num_lanes, num_frames, feat_dim] float32 cuda
    cmvn_window: int,
    var_norm: bool,
    mean_norm: bool,
    num_lanes: int,
    num_frames: int,
    feat_dim: int,
    ldi: int = None,
    lds: int = None,
    ldo: int = None,
    BLOCK: int = 64,
):
    if ldi is None:
        ldi = feat_dim
    if lds is None:
        lds = feat_dim * 2
    if ldo is None:
        ldo = feat_dim

    batch_stride_i = num_frames * ldi
    batch_stride_s = num_frames * lds
    batch_stride_o = num_frames * ldo

    grid = (num_frames, num_lanes)
    apply_cmvn_batched_kernel[grid](
        in_data, stats, out_data,
        cmvn_window, var_norm, mean_norm,
        num_lanes, num_frames, feat_dim,
        ldi, lds, ldo,
        batch_stride_i, batch_stride_s, batch_stride_o,
        BLOCK=BLOCK,
    )


def _as_tensor(x):
    if hasattr(x, "tensor") and callable(getattr(x, "tensor")):
        return x.tensor()
    return x


def compute_cmvn_stats_npu(stats, feats, num_frames: int, feat_dim: int):
    stats_t = _as_tensor(stats)
    feats_t = _as_tensor(feats)[:num_frames, :feat_dim]
    stats_t.zero_()
    stats_t[0, :feat_dim] = feats_t.sum(dim=0)
    stats_t[1, :feat_dim] = (feats_t * feats_t).sum(dim=0)
    stats_t[0, feat_dim] = float(num_frames)
    return stats


def apply_cmvn_npu(feats, stats, norm_mean: int, norm_var: int, num_frames: int, feat_dim: int):
    feats_t = _as_tensor(feats)
    stats_t = _as_tensor(stats)
    view = feats_t[:num_frames, :feat_dim]
    count = max(float(stats_t[0, feat_dim].item()), 1.0)
    mean = stats_t[0, :feat_dim] / count
    denom = max(count - 1.0, 1.0)
    var = (stats_t[1, :feat_dim] - count * mean * mean) / denom
    std = torch.sqrt(torch.clamp(var, min=1e-8))
    if norm_mean:
        view.sub_(mean.unsqueeze(0))
    if norm_var:
        view.div_(std.unsqueeze(0))
    return feats


def apply_cmvn_batched_npu(feats, batch_size: int, num_frames: int, feat_dim: int):
    feats_t = _as_tensor(feats)[:batch_size, :num_frames, :feat_dim]
    mean = feats_t.mean(dim=1, keepdim=True)
    std = feats_t.std(dim=1, keepdim=True).clamp(min=1e-8)
    feats_t.sub_(mean).div_(std)
    return feats
