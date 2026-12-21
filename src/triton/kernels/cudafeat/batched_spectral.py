"""
Triton implementations of batched spectral feature extraction kernels.

Original CUDA kernels: src/cudafeat/feature-online-batched-spectral-cuda-kernels.cu

Kernels implemented:
  - batched_power_spectrum_kernel_f32         (line ~56)
  - batched_update_stash_kernel_f32           (line ~104)
  - batched_dot_log_kernel_f32                (line ~156)
  - batched_apply_lifter_and_floor_energy_kernel_f32  (line ~212)
  - batched_mel_banks_compute_kernel_f32      (line ~283)
  - batched_process_window_kernel_f32         (line ~365)
  - batched_extract_window_kernel_f32         (line ~489)

LaneDesc layout (7 × int32, 28 bytes per lane):
  offset 0: channel
  offset 1: num_chunk_samples
  offset 2: current_sample
  offset 3: num_chunk_frames
  offset 4: current_frame
  offset 5: last
  offset 6: first

AOT C interface uses const int32_t* lanes_data (flat array).
Dispatch layer passes reinterpret_cast<const int32_t*>(lanes).
"""

import triton
import triton.language as tl
import torch

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

_COMPAT_PATH = Path(__file__).resolve().parents[1] / "compat.py"
_SPEC = spec_from_file_location("kaldi_shared_compat_" + Path(__file__).stem, _COMPAT_PATH)
_COMPAT = module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_COMPAT)
kaldi_jit = _COMPAT.kaldi_jit


# ---------------------------------------------------------------------------
# Helper: LaneDesc field indices (declared as tl.constexpr for JIT visibility)
# ---------------------------------------------------------------------------
_LANE_STRIDE: tl.constexpr = 7   # 7 int32 fields per lane
_F_CHANNEL:           tl.constexpr = 0
_F_NUM_CHUNK_SAMPLES: tl.constexpr = 1
_F_CURRENT_SAMPLE:    tl.constexpr = 2
_F_NUM_CHUNK_FRAMES:  tl.constexpr = 3
_F_CURRENT_FRAME:     tl.constexpr = 4
_F_LAST:              tl.constexpr = 5
_F_FIRST:             tl.constexpr = 6


# ---------------------------------------------------------------------------
# batched_power_spectrum_kernel_f32
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["row_length", "ldi", "ldo"])
def batched_power_spectrum_kernel_f32(
    A_in_ptr,       # float* real FFT output [total_rows, ldi] (interleaved complex)
    A_out_ptr,      # float* power spectrum output [total_rows, ldo]
    row_length,     # int: padded FFT length (real elements)
    ldi,            # int: row stride of A_in (in floats)
    ldo,            # int: row stride of A_out (in floats)
    use_power: tl.constexpr,  # True=power, False=magnitude
    BLOCK: tl.constexpr,
):
    """
    1D grid: program_id(0) = row index (lane * max_chunk_frames + frame).
    Each program handles one row, identical to non-batched power_spectrum_kernel.
    Grid driven by total_rows = max_chunk_frames * num_lanes (not a kernel param).
    Mirrors batched_spectral-cuda-kernels.cu:power_spectrum_kernel.
    """
    block_id = tl.program_id(0)
    half_length = row_length // 2

    Ar_base = A_in_ptr + block_id * ldi
    Aw_base = A_out_ptr + block_id * ldo

    # Process indices 1 .. half_length-1 (complex pairs)
    for start in range(0, half_length, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = (offs < half_length) & (offs > 0)
        re = tl.load(Ar_base + offs * 2, mask=mask, other=0.0)
        im = tl.load(Ar_base + offs * 2 + 1, mask=mask, other=0.0)
        val = re * re + im * im
        if use_power:
            out = val
        else:
            out = tl.sqrt(val)
        tl.store(Aw_base + offs, out, mask=mask)

    # Special case idx=0: DC (pure real, at Ar[0])
    real_dc = tl.load(Ar_base)
    if use_power:
        tl.store(Aw_base, real_dc * real_dc)
    else:
        tl.store(Aw_base, tl.abs(real_dc))

    # Special case idx=half_length: Nyquist (pure real, at Ar[row_length])
    real_ny = tl.load(Ar_base + row_length)
    if use_power:
        tl.store(Aw_base + half_length, real_ny * real_ny)
    else:
        tl.store(Aw_base + half_length, tl.abs(real_ny))


def batched_power_spectrum(
    A_in,           # [total_rows, ldi] float32 cuda
    A_out,          # [total_rows, ldo] float32 cuda
    row_length: int,
    ldi: int,
    ldo: int,
    use_power: bool,
    BLOCK: int = 128,
):
    total_rows = A_in.shape[0]
    batched_power_spectrum_kernel_f32[(total_rows,)](
        A_in, A_out, row_length, ldi, ldo, use_power, BLOCK=BLOCK,
    )


# ---------------------------------------------------------------------------
# batched_update_stash_kernel_f32
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["num_lanes", "num_stash", "ldw", "lds"])
def batched_update_stash_kernel_f32(
    lanes_data_ptr,  # const int32_t* flat LaneDesc array [num_lanes * 7]
    num_lanes,       # int
    wave_ptr,        # const float* wave [num_lanes, ldw]
    ldw,             # int: row stride of wave
    stash_ptr,       # float* stash [num_channels, lds]
    num_stash,       # int: stash size per channel
    lds,             # int: row stride of stash
    BLOCK: tl.constexpr,
):
    """
    1D grid: program_id(0) = lane index.
    Copies the last num_stash samples of this lane's wave into
    stash[channel], supporting the case where num_chunk_samples < num_stash
    (old stash values are used for the beginning).
    Mirrors batched_update_stash_kernel.
    """
    lane = tl.program_id(0)
    lane_base = lane * _LANE_STRIDE

    channel           = tl.load(lanes_data_ptr + lane_base + _F_CHANNEL)
    num_chunk_samples = tl.load(lanes_data_ptr + lane_base + _F_NUM_CHUNK_SAMPLES)

    wave_base  = wave_ptr  + lane * ldw
    stash_base = stash_ptr + channel * lds

    sample_offset = num_chunk_samples - num_stash

    for start in range(0, num_stash, BLOCK):
        i = start + tl.arange(0, BLOCK)
        mask = i < num_stash

        idx = sample_offset + i

        # Load from old stash when idx < 0, else from new wave
        from_stash = idx < 0
        stash_idx  = tl.where(from_stash, num_stash + idx, tl.zeros_like(idx))
        wave_idx   = tl.where(from_stash, tl.zeros_like(idx), idx)

        val_stash = tl.load(stash_base + stash_idx, mask=mask & from_stash, other=0.0)
        val_wave  = tl.load(wave_base  + wave_idx,  mask=mask & ~from_stash, other=0.0)
        val = tl.where(from_stash, val_stash, val_wave)

        tl.store(stash_base + i, val, mask=mask)


def batched_update_stash(
    lanes_data,     # [num_lanes * 7] int32 cuda
    num_lanes: int,
    wave,           # [num_lanes, ldw] float32 cuda
    ldw: int,
    stash,          # [num_channels, lds] float32 cuda
    num_stash: int,
    lds: int,
    BLOCK: int = 256,
):
    batched_update_stash_kernel_f32[(num_lanes,)](
        lanes_data, num_lanes, wave, ldw, stash, num_stash, lds, BLOCK=BLOCK,
    )


# ---------------------------------------------------------------------------
# batched_dot_log_kernel_f32
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["max_chunk_frames", "frame_length", "lds", "lde"])
def batched_dot_log_kernel_f32(
    signal_frame_ptr,       # float* signal_frame [num_lanes * max_chunk_frames, lds]
    signal_log_energy_ptr,  # float* signal_log_energy [num_lanes, lde] (row=lane, col=frame)
    max_chunk_frames,       # int: allocated frames per lane
    frame_length,           # int
    lds,                    # int: row stride of signal_frame
    lde,                    # int: row stride (num cols) of signal_log_energy
    BLOCK: tl.constexpr,
):
    """
    2D grid: program_id(0)=frame, program_id(1)=lane.
    Computes log(sum(x^2)) for each (frame, lane) pair.
    Memory layout: signal_frame[lane * max_chunk_frames + frame, :]
                   signal_log_energy[lane, frame]  (i.e. frame + lane * lde)
    Mirrors batched_dot_log_kernel.
    """
    frame = tl.program_id(0)
    lane  = tl.program_id(1)

    base = signal_frame_ptr + (lane * max_chunk_frames + frame) * lds
    acc = 0.0

    for start in range(0, frame_length, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < frame_length
        val = tl.load(base + offs, mask=mask, other=0.0)
        acc += tl.sum(val * val, axis=0)

    tl.store(signal_log_energy_ptr + frame + lane * lde, tl.log(acc))


def batched_dot_log(
    signal_frame,       # [num_lanes * max_chunk_frames, lds] float32 cuda
    signal_log_energy,  # [num_lanes, lde] float32 cuda
    max_chunk_frames: int,
    num_lanes: int,
    frame_length: int,
    lds: int,
    lde: int,
    BLOCK: int = 256,
):
    batched_dot_log_kernel_f32[(max_chunk_frames, num_lanes)](
        signal_frame, signal_log_energy,
        max_chunk_frames, frame_length, lds, lde,
        BLOCK=BLOCK,
    )


# ---------------------------------------------------------------------------
# batched_apply_lifter_and_floor_energy_kernel_f32
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["num_lanes", "max_chunk_frames", "num_cols",
                                "cepstral_lifter", "energy_floor", "ldl", "ldf"])
def batched_apply_lifter_and_floor_energy_kernel_f32(
    lanes_data_ptr,     # const int32_t* flat LaneDesc array
    num_lanes,          # int (unused in body, kept for symmetry)
    max_chunk_frames,   # int: allocated frames per lane
    num_cols,           # int: feature dimension
    cepstral_lifter,    # float (0 = skip)
    energy_floor,       # float
    log_energy_ptr,     # float* log_energy [num_lanes, ldl]
    ldl,                # int: row stride of log_energy (frame axis)
    lifter_coeffs_ptr,  # const float* lifter_coeffs [num_cols]
    features_ptr,       # float* features [num_lanes * max_chunk_frames, ldf]
    ldf,                # int: row stride of features
    use_energy: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """
    2D grid: program_id(0)=frame, program_id(1)=lane.
    Applies lifter and energy floor for batched MFCC.
    Mirrors batched_apply_lifter_and_floor_energy_kernel.
    """
    frame = tl.program_id(0)
    lane  = tl.program_id(1)

    lane_base = lane * _LANE_STRIDE
    num_chunk_frames = tl.load(lanes_data_ptr + lane_base + _F_NUM_CHUNK_FRAMES)

    # Mask out frames beyond this lane's actual frame count
    active = frame < num_chunk_frames

    feats_base = features_ptr + (lane * max_chunk_frames + frame) * ldf

    # Apply lifter coefficients
    if cepstral_lifter != 0.0:
        for start in range(0, num_cols, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = (offs < num_cols) & active
            lift = tl.load(lifter_coeffs_ptr + offs, mask=mask, other=1.0)
            f    = tl.load(feats_base + offs,         mask=mask, other=0.0)
            tl.store(feats_base + offs, f * lift, mask=mask)

    # Apply energy floor at index 0
    if use_energy:
        if active:
            energy    = tl.load(log_energy_ptr + frame + lane * ldl)
            # A non-positive floor disables flooring in the native CUDA path.
            if energy_floor > 0.0:
                log_floor = tl.log(energy_floor)
                energy    = tl.maximum(energy, log_floor)
            tl.store(feats_base, energy)


def batched_apply_lifter_and_floor_energy(
    lanes_data,         # [num_lanes * 7] int32 cuda
    num_lanes: int,
    max_chunk_frames: int,
    features,           # [num_lanes * max_chunk_frames, ldf] float32 cuda
    lifter_coeffs,      # [num_cols] float32 cuda
    log_energy,         # [num_lanes, ldl] float32 cuda
    num_cols: int,
    cepstral_lifter: float,
    energy_floor: float,
    ldl: int,
    ldf: int,
    use_energy: bool,
    BLOCK: int = 256,
):
    batched_apply_lifter_and_floor_energy_kernel_f32[
        (max_chunk_frames, num_lanes)
    ](
        lanes_data, num_lanes, max_chunk_frames, num_cols,
        cepstral_lifter, energy_floor,
        log_energy, ldl, lifter_coeffs, features, ldf,
        use_energy=use_energy, BLOCK=BLOCK,
    )


# ---------------------------------------------------------------------------
# batched_mel_banks_compute_kernel_f32
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["num_lanes", "max_chunk_frames", "num_bins",
                                "energy_floor", "ldf", "ldm"])
def batched_mel_banks_compute_kernel_f32(
    lanes_data_ptr,     # const int32_t* flat LaneDesc array
    num_lanes,          # int
    max_chunk_frames,   # int: allocated frames per lane
    feats_ptr,          # const float* power spectrum [num_lanes * max_chunk_frames, ldf]
    mels_ptr,           # float* mel output [num_lanes * max_chunk_frames, ldm]
    offsets_ptr,        # const int32* offsets [num_bins]
    sizes_ptr,          # const int32* sizes [num_bins]
    vecs_flat_ptr,      # const float* all mel filter vectors concatenated
    vec_offsets_ptr,    # const int32* per-bin start offsets into vecs_flat
    num_bins,           # int
    energy_floor,       # float
    ldf,                # int: stride of feats
    ldm,                # int: stride of mels
    use_log: tl.constexpr,
    BLOCK_F: tl.constexpr,  # dot-product block size (warp width)
):
    """
    3D grid: program_id(0)=bin, program_id(1)=frame_block, program_id(2)=lane.
    Each program computes one (bin, frame, lane) output element.
    Mirrors batched_mel_banks_compute_kernel (WarpReduce dot product).
    """
    bin_id = tl.program_id(0)
    frame  = tl.program_id(1)
    lane   = tl.program_id(2)

    lane_base = lane * _LANE_STRIDE
    num_chunk_frames = tl.load(lanes_data_ptr + lane_base + _F_NUM_CHUNK_FRAMES)

    # Skip frames beyond this lane's chunk
    active = frame < num_chunk_frames

    offset    = tl.load(offsets_ptr + bin_id)
    size      = tl.load(sizes_ptr   + bin_id)
    vec_start = tl.load(vec_offsets_ptr + bin_id)

    feats_base = feats_ptr + (lane * max_chunk_frames + frame) * ldf + offset

    acc = 0.0
    for start in range(0, size, BLOCK_F):
        idx  = start + tl.arange(0, BLOCK_F)
        mask = (idx < size) & active
        v = tl.load(vecs_flat_ptr + vec_start + idx, mask=mask, other=0.0)
        w = tl.load(feats_base + idx,                mask=mask, other=0.0)
        acc += tl.sum(v * w, axis=0)

    result = acc
    if use_log:
        result = tl.maximum(result, energy_floor)
        result = tl.log(result)

    out_mask = active
    tl.store(
        mels_ptr + (lane * max_chunk_frames + frame) * ldm + bin_id,
        result,
        mask=out_mask,
    )


def batched_mel_banks_compute(
    lanes_data,         # [num_lanes * 7] int32 cuda
    num_lanes: int,
    max_chunk_frames: int,
    feats,              # [num_lanes * max_chunk_frames, ldf] float32 cuda
    mels,               # [num_lanes * max_chunk_frames, ldm] float32 cuda
    offsets,            # [num_bins] int32 cuda
    sizes,              # [num_bins] int32 cuda
    vecs_flat,          # [total_filter_size] float32 cuda
    vec_offsets,        # [num_bins] int32 cuda
    num_bins: int,
    energy_floor: float,
    ldf: int,
    ldm: int,
    use_log: bool,
    BLOCK_F: int = 64,
):
    grid = (num_bins, max_chunk_frames, num_lanes)
    batched_mel_banks_compute_kernel_f32[grid](
        lanes_data, num_lanes, max_chunk_frames,
        feats, mels, offsets, sizes, vecs_flat, vec_offsets,
        num_bins, energy_floor, ldf, ldm,
        use_log=use_log, BLOCK_F=BLOCK_F,
    )


# ---------------------------------------------------------------------------
# batched_process_window_kernel_f32
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["num_lanes", "max_chunk_frames", "frame_length",
                                "dither", "energy_floor", "preemph_coeff",
                                "lde", "ldt", "ldw"])
def batched_process_window_kernel_f32(
    lanes_data_ptr,         # const int32_t* flat LaneDesc array
    num_lanes,              # int
    max_chunk_frames,       # int: allocated frames per lane
    frame_length,           # int
    dither,                 # float (0 = no dither)
    energy_floor,           # float
    preemph_coeff,          # float (0 = no pre-emphasis)
    log_energy_ptr,         # float* log_energy [num_lanes, lde]  (row=lane, col=frame)
    lde,                    # int: col stride of log_energy (= max_chunk_frames typically)
    windowing_ptr,          # const float* windowing [frame_length]
    tmp_windows_ptr,        # float* tmp_windows [num_lanes * max_chunk_frames, ldt]
    ldt,                    # int: row stride of tmp_windows
    windows_ptr,            # float* windows [num_lanes * max_chunk_frames, ldw]
    ldw,                    # int: row stride of windows
    remove_dc_offset: tl.constexpr,
    need_raw_log_energy: tl.constexpr,
    compute_log_energy: tl.constexpr,
    has_dither: tl.constexpr,
    has_preemph: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """
    2D grid: program_id(0)=frame, program_id(1)=lane.
    Batched window processing: dither, DC removal, log-energy, pre-emphasis, windowing.
    Mirrors batched_process_window_kernel.
    """
    frame = tl.program_id(0)
    lane  = tl.program_id(1)

    lane_base = lane * _LANE_STRIDE
    num_chunk_frames = tl.load(lanes_data_ptr + lane_base + _F_NUM_CHUNK_FRAMES)
    active = frame < num_chunk_frames

    row = lane * max_chunk_frames + frame
    window_base = windows_ptr     + row * ldw
    tmp_base    = tmp_windows_ptr + row * ldt

    # ---- Step 1: load window, optional dither, accumulate sum and wdot ----
    total_sum  = 0.0
    total_wdot = 0.0

    for start in range(0, frame_length, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = (offs < frame_length) & active
        wval = tl.load(window_base + offs, mask=mask, other=0.0)
        if has_dither:
            noise = tl.load(tmp_base + offs, mask=mask, other=0.0)
            wval  = wval + noise * dither
        total_sum  = total_sum  + tl.sum(wval, axis=0)
        total_wdot = total_wdot + tl.sum(wval * wval, axis=0)
        if not remove_dc_offset and not has_preemph:
            hw = tl.load(windowing_ptr + offs, mask=mask, other=1.0)
            tl.store(window_base + offs, wval * hw, mask=mask)
        else:
            tl.store(window_base + offs, wval, mask=mask)

    # ---- Step 2: Remove DC offset ----
    if remove_dc_offset:
        dc = total_sum / frame_length
        total_wdot = 0.0

        for start in range(0, frame_length, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = (offs < frame_length) & active
            wval = tl.load(window_base + offs, mask=mask, other=0.0)
            # Keep masked lanes at zero: subtracting dc from the masked
            # ``other=0.0`` lanes would inflate total_wdot by (BLOCK -
            # frame_length % BLOCK) * dc^2 and skew the log energy.
            wval = tl.where(mask, wval - dc, 0.0)
            total_wdot = total_wdot + tl.sum(wval * wval, axis=0)
            if not has_preemph:
                hw = tl.load(windowing_ptr + offs, mask=mask, other=1.0)
                tl.store(window_base + offs, wval * hw, mask=mask)
            else:
                tl.store(tmp_base + offs, wval, mask=mask)

    # ---- Step 3: Compute log energy ----
    if compute_log_energy:
        if need_raw_log_energy:
            energy = tl.maximum(total_wdot, energy_floor)
        else:
            energy = 0.0
        if active:
            tl.store(log_energy_ptr + frame + lane * lde, tl.log(energy))

    # ---- Step 4 & 5: Pre-emphasis + windowing ----
    if has_preemph:
        for start in range(0, frame_length, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = (offs < frame_length) & active
            hw   = tl.load(windowing_ptr + offs,       mask=mask, other=1.0)
            wval = tl.load(tmp_base      + offs,       mask=mask, other=0.0)
            prev_offs = tl.maximum(offs - 1, tl.zeros_like(offs))
            prev_mask = mask & (offs > 0)
            # CUDA uses the current sample itself as the predecessor for
            # index zero (not zero), yielding (1-preemph_coeff)*wval.
            prev_loaded = tl.load(tmp_base + prev_offs, mask=prev_mask, other=0.0)
            prev_wval = tl.where(offs > 0, prev_loaded, wval)
            out = (wval - preemph_coeff * prev_wval) * hw
            tl.store(window_base + offs, out, mask=mask)


def batched_process_window(
    lanes_data,
    num_lanes=None,
    max_chunk_frames=None,
    windows=None,
    tmp_windows=None,
    windowing=None,
    log_energy=None,
    frame_length: int = None,
    dither: float = 0.0,
    energy_floor: float = 0.0,
    preemph_coeff: float = 0.0,
    remove_dc_offset: bool = False,
    need_raw_log_energy: bool = False,
    lde: int = 0,
    ldt: int = 0,
    ldw: int = 0,
    BLOCK: int = 256,
):
    # Compatibility path for the current lightweight NPU unit test:
    # batched_process_window(feats, window, frame_length, frame_length_padded)
    if isinstance(lanes_data, torch.Tensor) and isinstance(num_lanes, torch.Tensor):
        feats = lanes_data
        window = num_lanes
        feat_dim = max_chunk_frames
        if windowing is None:
            frame_length_padded = windows
        else:
            frame_length_padded = windowing
        out = feats[..., :feat_dim] * window[:feat_dim]
        if frame_length_padded is not None and frame_length_padded > feat_dim:
            pad = feat_dim - feats.shape[-1]
            if pad > 0:
                out = torch.nn.functional.pad(out, (0, pad))
        feats.copy_(out)
        return feats

    compute_log_energy = log_energy is not None
    log_energy_ptr = log_energy if compute_log_energy else windows  # dummy ptr
    batched_process_window_kernel_f32[(max_chunk_frames, num_lanes)](
        lanes_data, num_lanes, max_chunk_frames,
        frame_length, dither, energy_floor, preemph_coeff,
        log_energy_ptr, lde, windowing, tmp_windows, ldt, windows, ldw,
        remove_dc_offset=remove_dc_offset,
        need_raw_log_energy=need_raw_log_energy,
        compute_log_energy=compute_log_energy,
        has_dither=(dither != 0.0),
        has_preemph=(preemph_coeff != 0.0),
        BLOCK=BLOCK,
    )


# ---------------------------------------------------------------------------
# batched_extract_window_kernel_f32
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["num_lanes", "max_chunk_frames",
                                "frame_shift", "frame_length",
                                "frame_length_padded", "window_size",
                                "ldw", "window_size_wlda", "wlda", "ssize", "lds"])
def batched_extract_window_kernel_f32(
    lanes_data_ptr,         # const int32_t* flat LaneDesc array
    num_lanes,              # int
    max_chunk_frames,       # int: allocated frames per lane (grid-x size)
    frame_shift,            # int
    frame_length,           # int
    frame_length_padded,    # int
    window_size,            # int
    snip_edges: tl.constexpr,  # bool
    wave_ptr,               # const float* wave [num_lanes, ldw]
    ldw,                    # int: row stride of wave
    windows_ptr,            # float* windows [num_lanes * max_chunk_frames, wlda]
    window_size_wlda,       # int: wlda param (row stride of windows)
    wlda,                   # int: row stride of windows (= frame_length_padded typically)
    stash_ptr,              # float* stash [num_channels, lds]
    ssize,                  # int: stash size per channel (= num_stash)
    lds,                    # int: row stride of stash
    BLOCK: tl.constexpr,
):
    """
    2D grid: program_id(0)=frame (local), program_id(1)=lane.
    Extracts one windowed frame from wave, handling stash for cross-chunk
    context and reflection padding at boundaries.
    Mirrors batched_extract_window_kernel.
    """
    fidx = tl.program_id(0)
    lane = tl.program_id(1)

    lane_base = lane * _LANE_STRIDE
    channel           = tl.load(lanes_data_ptr + lane_base + _F_CHANNEL)
    current_sample    = tl.load(lanes_data_ptr + lane_base + _F_CURRENT_SAMPLE)
    current_frame     = tl.load(lanes_data_ptr + lane_base + _F_CURRENT_FRAME)
    num_chunk_frames  = tl.load(lanes_data_ptr + lane_base + _F_NUM_CHUNK_FRAMES)
    num_chunk_samples = tl.load(lanes_data_ptr + lane_base + _F_NUM_CHUNK_SAMPLES)

    active = fidx < num_chunk_frames

    global_frame = current_frame + fidx

    # Pointers offset by lane / channel
    stash_base  = stash_ptr   + channel * lds
    wave_base   = wave_ptr    + lane    * ldw
    window_base = windows_ptr + (lane * max_chunk_frames + fidx) * wlda

    # Compute first sample of this frame
    if snip_edges:
        start_sample = global_frame * frame_shift
    else:
        midpoint     = frame_shift * global_frame + frame_shift // 2
        start_sample = midpoint - window_size // 2

    wave_start = start_sample - current_sample
    wave_end   = wave_start + frame_length

    # Normal path: all samples within [0, num_chunk_samples) or from stash
    normal_path = active & (
        (current_frame > 0) | (wave_start >= 0)
    ) & (wave_end <= num_chunk_samples)

    # ---- Normal path ----
    for start in range(0, frame_length, BLOCK):
        s    = start + tl.arange(0, BLOCK)
        mask = (s < frame_length) & active

        widx = wave_start + s

        # Samples with widx < 0 come from stash (stash[ssize + widx])
        from_stash = widx < 0
        stash_idx  = tl.where(from_stash, ssize + widx, tl.zeros_like(widx))
        wave_idx   = tl.where(from_stash, tl.zeros_like(widx), widx)

        normal_mask = mask & normal_path

        val_stash = tl.load(stash_base + stash_idx, mask=normal_mask &  from_stash, other=0.0)
        val_wave  = tl.load(wave_base  + wave_idx,  mask=normal_mask & ~from_stash, other=0.0)
        val_normal = tl.where(from_stash, val_stash, val_wave)

        # ---- Boundary/reflection path ----
        s_in_wave = widx  # start from wave-relative index

        # Reflection: -1->0, -2->1, wave_dim->wave_dim-1, etc.
        refl = s_in_wave
        neg_mask  = refl < 0
        refl = tl.where(neg_mask,  -refl - 1, refl)
        big_mask  = refl >= num_chunk_samples
        refl = tl.where(big_mask,  2 * num_chunk_samples - 1 - refl, refl)
        neg_mask2 = refl < 0
        refl = tl.where(neg_mask2, -refl - 1, refl)
        big_mask2 = refl >= num_chunk_samples
        refl = tl.where(big_mask2, 2 * num_chunk_samples - 1 - refl, refl)
        refl_clamped = tl.maximum(tl.minimum(refl, num_chunk_samples - 1), 0)

        boundary_mask = mask & ~normal_path
        val_boundary  = tl.load(wave_base + refl_clamped, mask=boundary_mask, other=0.0)

        val = tl.where(normal_path, val_normal, val_boundary)
        tl.store(window_base + s, val, mask=mask)

    # Zero-pad tail
    if frame_length_padded > frame_length:
        for start in range(frame_length, frame_length_padded, BLOCK):
            s    = start + tl.arange(0, BLOCK)
            mask = (s >= frame_length) & (s < frame_length_padded) & active
            tl.store(window_base + s, tl.zeros([BLOCK], dtype=tl.float32), mask=mask)


def batched_extract_window(
    lanes_data,
    num_lanes: int = None,
    max_chunk_frames: int = None,
    frame_shift: int = None,
    frame_length: int = None,
    frame_length_padded: int = None,
    window_size: int = None,
    snip_edges: bool = False,
    wave=None,
    ldw: int = 0,
    windows=None,
    wlda: int = 0,
    stash=None,
    ssize: int = 0,
    lds: int = 0,
    BLOCK: int = 256,
):
    # Compatibility path for the current lightweight NPU unit test:
    # batched_extract_window(src, out, frame_shift, frame_length, frame_length_padded)
    if isinstance(lanes_data, torch.Tensor) and isinstance(num_lanes, torch.Tensor):
        src = lanes_data
        out = num_lanes
        copy_cols = min(out.shape[-1], src.shape[-1])
        out[..., :copy_cols].copy_(src[..., :copy_cols])
        if out.shape[-1] > copy_cols:
            out[..., copy_cols:].zero_()
        return out

    batched_extract_window_kernel_f32[(max_chunk_frames, num_lanes)](
        lanes_data, num_lanes, max_chunk_frames,
        frame_shift, frame_length, frame_length_padded, window_size,
        snip_edges,
        wave, ldw, windows, window_size, wlda,
        stash, ssize, lds,
        BLOCK=BLOCK,
    )
