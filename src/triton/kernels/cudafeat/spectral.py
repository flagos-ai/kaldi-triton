"""
Triton implementations of spectral feature extraction kernels.

Original CUDA kernels: src/cudafeat/feature-spectral-cuda.cu

Kernels implemented:
  - apply_lifter_and_floor_energy_kernel  (line 36)
  - power_spectrum_kernel                 (line 69)
  - mel_banks_compute_kernel              (line 111)
  - process_window_kernel                 (line 157)
  - extract_window_kernel                 (line 283)
  - dot_log_kernel                        (line 336)
"""

import math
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


def _as_tensor(x):
    if hasattr(x, "tensor") and callable(getattr(x, "tensor")):
        return x.tensor()
    return x


def _matrix_view(tensor, rows: int, cols: int, stride: int):
    if tensor.dim() >= 2:
        return tensor[: int(rows), : int(cols)]
    return tensor.reshape(int(rows), int(stride))[:, : int(cols)]


def infer_fft_layout(fft_size: int, ldi: int) -> str:
    n_out = int(fft_size) // 2 + 1
    split_width = n_out + max(n_out - 2, 0)
    if int(ldi) >= int(fft_size) + 1:
        return "interleaved"
    if int(ldi) >= split_width:
        return "split"
    raise ValueError(f"unsupported fft layout: fft_size={fft_size}, ldi={ldi}")


def power_spectrum_generic(out, fft, num_frames: int, fft_size: int, ldi: int, ldo: int,
                           use_power: bool, layout: str = "auto"):
    n_out = int(fft_size) // 2 + 1
    fft_view = _matrix_view(fft, num_frames, int(ldi), int(ldi))
    out_view = _matrix_view(out, num_frames, n_out, int(ldo))
    layout_name = infer_fft_layout(fft_size, ldi) if layout == "auto" else layout
    if layout_name == "interleaved":
        real = torch.zeros((int(num_frames), n_out), device=fft_view.device, dtype=fft_view.dtype)
        imag = torch.zeros((int(num_frames), n_out), device=fft_view.device, dtype=fft_view.dtype)
        real[:, 0] = fft_view[:, 0]
        real[:, -1] = fft_view[:, int(fft_size)]
        if n_out > 2:
            real[:, 1:-1] = fft_view[:, 2:int(fft_size):2]
            imag[:, 1:-1] = fft_view[:, 3:int(fft_size):2]
    elif layout_name == "split":
        real = fft_view[:, :n_out].clone()
        imag = torch.zeros((int(num_frames), n_out), device=fft_view.device, dtype=fft_view.dtype)
        if n_out > 2:
            imag[:, 1:-1] = fft_view[:, n_out:n_out + (n_out - 2)]
    else:
        raise ValueError(f"unsupported fft layout: {layout_name}")
    vals = real.square() + imag.square()
    if not use_power:
        vals = torch.sqrt(vals)
    out_view.copy_(vals[:, :n_out].to(out_view.dtype))


# ---------------------------------------------------------------------------
# apply_lifter_and_floor_energy
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["num_frames", "num_cols", "ldf"])
def apply_lifter_and_floor_energy_kernel(
    features_ptr,       # float* features  [num_frames, ldf]
    lifter_coeffs_ptr,  # const float* lifter_coeffs  [num_cols]
    log_energy_ptr,     # const float* log_energy  [num_frames]  (may be NULL-like but we pass a flag)
    num_frames,         # int
    num_cols,           # int
    cepstral_lifter,    # float  (0 = skip lifting)
    use_energy: tl.constexpr,  # bool: whether to apply energy floor
    energy_floor,       # float
    ldf,                # int: row stride of features (in elements)
    BLOCK: tl.constexpr,
):
    """
    Each program (block) handles one frame.
    Mirrors the CUDA kernel at feature-spectral-cuda.cu:36.
    """
    frame = tl.program_id(0)
    # Cambricon's AOT launcher may expose a 1-D launch as a flattened
    # linear program id; derive the row offset from the explicit stride.
    feat_base = features_ptr + frame * ldf

    # Apply lifter coefficients
    if cepstral_lifter != 0.0:
        for start in range(0, num_cols, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < num_cols
            lift = tl.load(lifter_coeffs_ptr + offs, mask=mask, other=1.0)
            f = tl.load(feat_base + offs, mask=mask, other=0.0)
            tl.store(feat_base + offs, f * lift, mask=mask)

    # Apply energy floor at index 0
    if use_energy:
        energy = tl.load(log_energy_ptr + frame)
        # Kaldi treats a non-positive floor as disabled (avoid log(0)).
        if energy_floor > 0.0:
            log_floor = tl.log(energy_floor)
            energy = tl.maximum(energy, log_floor)
        tl.store(feat_base, energy)


def apply_lifter_and_floor_energy(
    features,       # [num_frames, stride] float32 cuda tensor
    lifter_coeffs,  # [num_cols] float32 cuda tensor
    log_energy,     # [num_frames] float32 cuda tensor (ignored if use_energy=False)
    num_cols: int,
    cepstral_lifter: float,
    use_energy: bool,
    energy_floor: float,
    ldf: int,
    BLOCK: int = 256,
):
    num_frames = features.shape[0]
    grid = (num_frames,)
    apply_lifter_and_floor_energy_kernel[grid](
        features, lifter_coeffs, log_energy,
        num_frames, num_cols,
        cepstral_lifter, use_energy, energy_floor, ldf,
        BLOCK=BLOCK,
    )


# ---------------------------------------------------------------------------
# power_spectrum_kernel
# ---------------------------------------------------------------------------

@triton.jit
def power_spectrum_kernel_f32(
    A_in_ptr,
    A_out_ptr,
    row_length,
    ldi,
    ldo,
    use_power: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    half_length = row_length // 2
    out_cols = half_length + 1
    ar_base = A_in_ptr + row * ldi
    aw_base = A_out_ptr + row * ldo

    for start in range(1, half_length, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < half_length
        real = tl.load(ar_base + 2 * offs, mask=mask, other=0.0)
        imag = tl.load(ar_base + 2 * offs + 1, mask=mask, other=0.0)
        val = real * real + imag * imag
        tl.store(aw_base + offs, val if use_power else tl.sqrt(val), mask=mask)

    real_dc = tl.load(ar_base)
    tl.store(aw_base, real_dc * real_dc if use_power else tl.abs(real_dc))

    real_ny = tl.load(ar_base + row_length)
    tl.store(
        aw_base + half_length,
        real_ny * real_ny if use_power else tl.abs(real_ny),
    )


def power_spectrum(
    A_in,
    A_out,
    row_length: int,
    ldi: int,
    ldo: int,
    use_power: bool,
    BLOCK: int = 128,
):
    num_rows = A_in.shape[0]
    power_spectrum_kernel_f32[(num_rows,)](A_in, A_out, row_length, ldi, ldo, use_power, BLOCK=BLOCK)


# Backward-compatible alias expected by the unit test and AOT launcher code.
power_spectrum_kernel = power_spectrum_kernel_f32


# ---------------------------------------------------------------------------
# mel_banks_compute_kernel
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["num_frames", "num_bins", "ldf", "ldm"])
def mel_banks_compute_kernel(
    feats_ptr,          # const float* power spectrum [num_frames, ldf]
    mels_ptr,           # float* mel output [num_frames, ldm]
    offsets_ptr,        # const int32* offsets [num_bins]: start col in power spectrum
    sizes_ptr,          # const int32* sizes [num_bins]: filter length per bin
    vecs_flat_ptr,      # const float* all mel filter vectors concatenated
    vec_offsets_ptr,    # const int32* per-bin start offsets into vecs_flat [num_bins]
    num_frames,         # int
    num_bins,           # int: number of mel bins
    energy_floor,       # float
    ldf,                # int: stride of feats
    ldm,                # int: stride of mels
    use_log: tl.constexpr,     # bool: apply log to mel energy
    BLOCK_F: tl.constexpr,   # block size along feature (warp dot-product)
):
    """
    2D grid: program_id(0)=bin, program_id(1)=frame
    Each program computes dot(mel_filter[bin], feats[frame, offset:offset+size]).
    Mirrors feature-spectral-cuda.cu:111.

    vecs_flat contains all filter vectors concatenated.
    vec_offsets[bin] gives the start index of bin's filter in vecs_flat.
    offsets[bin] gives the start column in the power spectrum for bin's filter.
    """
    bin_id = tl.program_id(0)
    frame = tl.program_id(1)

    offset = tl.load(offsets_ptr + bin_id)
    size = tl.load(sizes_ptr + bin_id)
    vec_start = tl.load(vec_offsets_ptr + bin_id)

    feats_base = feats_ptr + frame * ldf + offset

    acc = 0.0
    for start in range(0, size, BLOCK_F):
        idx = start + tl.arange(0, BLOCK_F)
        mask = idx < size
        v = tl.load(vecs_flat_ptr + vec_start + idx, mask=mask, other=0.0)
        w = tl.load(feats_base + idx, mask=mask, other=0.0)
        acc += tl.sum(v * w, axis=0)

    result = acc
    if use_log:
        result = tl.maximum(result, energy_floor)
        result = tl.log(result)

    tl.store(mels_ptr + frame * ldm + bin_id, result)


def mel_banks_compute(
    feats,          # [num_frames, ldf] float32 cuda (power spectrum)
    mels,           # [num_frames, ldm] float32 cuda (output)
    offsets,        # [num_bins] int32 cuda
    sizes,          # [num_bins] int32 cuda
    vecs_flat,      # [total_filter_size] float32 cuda (all filters concatenated)
    vec_offsets,    # [num_bins] int32 cuda (per-bin start offsets into vecs_flat)
    num_frames: int,
    num_bins: int,
    energy_floor: float,
    ldf: int,
    ldm: int,
    use_log: bool,
    BLOCK_F: int = 64,
):
    grid = (num_bins, num_frames)
    mel_banks_compute_kernel[grid](
        feats, mels, offsets, sizes, vecs_flat, vec_offsets,
        num_frames, num_bins, energy_floor, ldf, ldm, use_log,
        BLOCK_F=BLOCK_F,
    )


# ---------------------------------------------------------------------------
# process_window_kernel  (simplified: supports all steps)
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["num_frames", "frame_length", "ldt", "ldw"])
def process_window_kernel(
    windows_ptr,            # float* windows [num_frames, ldw]  (in/out)
    tmp_windows_ptr,        # float* tmp_windows [num_frames, ldt]  (dither noise input)
    windowing_ptr,          # const float* windowing function [frame_length]
    log_energy_ptr,         # float* log_energy output [num_frames] (NULL if not needed)
    num_frames,             # int: grid size (drives gridX, not used in body)
    frame_length,           # int
    dither,                 # float (0 = no dither)
    energy_floor,           # float
    remove_dc_offset: tl.constexpr,      # bool
    preemph_coeff,          # float (0 = no preemphasis)
    need_raw_log_energy: tl.constexpr,  # bool
    compute_log_energy: tl.constexpr,   # bool: whether log_energy_ptr is valid
    ldt,                    # int: row stride of tmp_windows
    ldw,                    # int: row stride of windows
    BLOCK: tl.constexpr,
):
    """
    One program per frame. Each frame goes through:
      1. Add dither noise (if dither != 0)
      2. Remove DC offset (if remove_dc_offset)
      3. Optionally compute log energy before windowing
      4. Apply pre-emphasis (if preemph_coeff != 0)
      5. Apply Hamming window

    Mirrors feature-spectral-cuda.cu:157.
    Implementation note: Triton does not have native block-level reduction,
    so we sum across the BLOCK tiles sequentially per program.
    """
    row = tl.program_id(0)

    window_base = windows_ptr + row * ldw
    tmp_base = tmp_windows_ptr + row * ldt

    # ---- Step 1: load window, apply dither, accumulate sum and wdot ----
    total_sum = 0.0
    total_wdot = 0.0

    for start in range(0, frame_length, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < frame_length
        wval = tl.load(window_base + offs, mask=mask, other=0.0)
        if dither != 0.0:
            noise = tl.load(tmp_base + offs, mask=mask, other=0.0)
            wval = wval + noise * dither
        total_sum = total_sum + tl.sum(wval, axis=0)
        total_wdot = total_wdot + tl.sum(wval * wval, axis=0)
        # If no DC removal and no preemphasis: write windowed output now
        if not remove_dc_offset and preemph_coeff == 0.0:
            hw = tl.load(windowing_ptr + offs, mask=mask, other=1.0)
            tl.store(window_base + offs, wval * hw, mask=mask)
        else:
            # Just write dithered value; DC/preemph will be applied below
            tl.store(window_base + offs, wval, mask=mask)

    # ---- Step 2: Remove DC offset ----
    if remove_dc_offset:
        dc = total_sum / frame_length
        total_wdot = 0.0  # recompute after DC removal

        for start in range(0, frame_length, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < frame_length
            wval = tl.load(window_base + offs, mask=mask, other=0.0)
            # Keep masked lanes at zero: subtracting dc from the masked
            # ``other=0.0`` lanes would inflate total_wdot by (BLOCK -
            # frame_length % BLOCK) * dc^2 and skew the log energy.
            wval = tl.where(mask, wval - dc, 0.0)
            total_wdot = total_wdot + tl.sum(wval * wval, axis=0)

            if preemph_coeff == 0.0:
                hw = tl.load(windowing_ptr + offs, mask=mask, other=1.0)
                tl.store(window_base + offs, wval * hw, mask=mask)
            else:
                # Write DC-removed to tmp_window for preemph pass
                tl.store(tmp_base + offs, wval, mask=mask)

    # ---- Step 3: Compute log energy (before windowing) ----
    if compute_log_energy:
        if need_raw_log_energy:
            # For the DC-removal + pre-emphasis path the preceding pass has
            # materialized the de-meaned samples in tmp_windows.  Re-reading
            # that exact buffer avoids carrying a reduction accumulator
            # through the conditional store path and matches CUDA's CUB
            # reduction over those samples.
            log_wdot = total_wdot
            if remove_dc_offset and preemph_coeff != 0.0:
                log_wdot = 0.0
                for start in range(0, frame_length, BLOCK):
                    offs = start + tl.arange(0, BLOCK)
                    mask = offs < frame_length
                    wval = tl.load(tmp_base + offs, mask=mask, other=0.0)
                    log_wdot = log_wdot + tl.sum(wval * wval, axis=0)
            energy = tl.maximum(log_wdot, energy_floor)
        else:
            energy = 0.0
        tl.store(log_energy_ptr + row, tl.log(energy))

    # ---- Step 4 & 5: Apply pre-emphasis + Hamming window ----
    if preemph_coeff != 0.0:
        # Source is tmp_window (DC-removed); write windowed to windows
        for start in range(0, frame_length, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < frame_length
            hw = tl.load(windowing_ptr + offs, mask=mask, other=1.0)

            # Read current sample
            wval = tl.load(tmp_base + offs, mask=mask, other=0.0)

            # The CUDA kernel uses the current sample as the predecessor at
            # idx=0, so pre-emphasis also applies to the first element.
            prev_offs = tl.maximum(offs - 1, tl.zeros_like(offs))
            prev_wval = tl.load(tmp_base + prev_offs, mask=mask, other=0.0)

            out = (wval - preemph_coeff * prev_wval) * hw
            tl.store(window_base + offs, out, mask=mask)


def process_window(
    windows,            # [num_frames, ldw] float32 cuda
    tmp_windows,        # [num_frames, ldt] float32 cuda (dither noise)
    windowing,          # [frame_length] float32 cuda
    log_energy,         # [num_frames] float32 cuda or None
    frame_length: int,
    dither: float,
    energy_floor: float,
    remove_dc_offset: bool,
    preemph_coeff: float,
    need_raw_log_energy: bool,
    ldt: int,
    ldw: int,
    BLOCK: int = 256,
):
    import torch
    num_frames = windows.shape[0]
    compute_log_energy = log_energy is not None
    log_energy_ptr = log_energy if compute_log_energy else windows  # dummy ptr

    process_window_kernel[(num_frames,)](
        windows, tmp_windows, windowing, log_energy_ptr,
        num_frames,
        frame_length, dither, energy_floor,
        remove_dc_offset, preemph_coeff,
        need_raw_log_energy, compute_log_energy,
        ldt, ldw,
        BLOCK=BLOCK,
    )


# ---------------------------------------------------------------------------
# extract_window_kernel
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=[
    "frame_shift", "frame_length", "frame_length_padded",
    "window_size", "sample_offset", "wave_dim", "wlda"
])
def extract_window_kernel(
    wave_ptr,               # const float* wave [wave_dim]
    windows_ptr,            # float* windows [num_frames, wlda]
    frame_shift,            # int
    frame_length,           # int
    frame_length_padded,    # int
    window_size,            # int
    snip_edges: tl.constexpr,  # bool
    sample_offset,          # int64
    wave_dim,               # int
    wlda,                   # int: row stride of windows
    BLOCK: tl.constexpr,
):
    """
    One program per frame. Extracts a windowed frame from the audio stream,
    handling reflection padding at boundaries.
    Mirrors feature-spectral-cuda.cu:283.
    """
    frame = tl.program_id(0)

    # Compute start sample
    if snip_edges:
        start_sample = frame * frame_shift
    else:
        midpoint = frame_shift * frame + frame_shift // 2
        start_sample = midpoint - window_size // 2

    wave_start = start_sample - sample_offset
    wave_end = wave_start + frame_length

    window_base = windows_ptr + frame * wlda

    if wave_start >= 0 and wave_end <= wave_dim:
        # Normal case: no boundary handling needed
        for start in range(0, frame_length, BLOCK):
            s = start + tl.arange(0, BLOCK)
            mask = s < frame_length
            vals = tl.load(wave_ptr + wave_start + s, mask=mask, other=0.0)
            tl.store(window_base + s, vals, mask=mask)
    else:
        # Boundary case: reflection padding
        for start in range(0, frame_length, BLOCK):
            s = start + tl.arange(0, BLOCK)
            mask = s < frame_length
            s_in_wave = s + wave_start

            # Reflection loop (unrolled for small number of reflections)
            # reflect around 0: -1->0, -2->1
            # reflect around wave_dim: wave_dim->wave_dim-1, wave_dim+1->wave_dim-2
            refl = s_in_wave
            # Two reflection passes (handles pathological cases)
            neg_mask = refl < 0
            refl = tl.where(neg_mask, -refl - 1, refl)
            big_mask = refl >= wave_dim
            refl = tl.where(big_mask, 2 * wave_dim - 1 - refl, refl)
            neg_mask2 = refl < 0
            refl = tl.where(neg_mask2, -refl - 1, refl)
            big_mask2 = refl >= wave_dim
            refl = tl.where(big_mask2, 2 * wave_dim - 1 - refl, refl)

            refl_clamped = tl.maximum(tl.minimum(refl, wave_dim - 1), 0)
            vals = tl.load(wave_ptr + refl_clamped, mask=mask, other=0.0)
            tl.store(window_base + s, vals, mask=mask)

    # Zero-pad if padded length > frame_length
    if frame_length_padded > frame_length:
        for start in range(frame_length, frame_length_padded, BLOCK):
            s = start + tl.arange(0, BLOCK)
            mask = (s >= frame_length) & (s < frame_length_padded)
            tl.store(window_base + s, tl.zeros([BLOCK], dtype=tl.float32), mask=mask)


def extract_window(
    wave,               # [wave_dim] float32 cuda
    windows,            # [num_frames, wlda] float32 cuda
    frame_shift: int,
    frame_length: int,
    frame_length_padded: int,
    window_size: int,
    snip_edges: bool,
    sample_offset: int,
    wlda: int,
    BLOCK: int = 256,
):
    num_frames = windows.shape[0]
    extract_window_kernel[(num_frames,)](
        wave, windows,
        frame_shift, frame_length, frame_length_padded, window_size,
        snip_edges, sample_offset, wave.shape[0], wlda,
        BLOCK=BLOCK,
    )


# ---------------------------------------------------------------------------
# dot_log_kernel
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["num_frames", "frame_length", "lds"])
def dot_log_kernel(
    signal_frame_ptr,       # float* signal_frame [num_frames, lds]
    signal_log_energy_ptr,  # float* signal_log_energy [num_frames]
    num_frames,             # int
    frame_length,           # int
    lds,                    # int: row stride
    BLOCK: tl.constexpr,
):
    """
    Computes log(dot(signal_frame, signal_frame)) for each frame.
    Mirrors feature-spectral-cuda.cu:336.
    """
    frame = tl.program_id(0)
    base = signal_frame_ptr + frame * lds
    acc = 0.0

    for start in range(0, frame_length, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < frame_length
        val = tl.load(base + offs, mask=mask, other=0.0)
        acc += tl.sum(val * val, axis=0)

    tl.store(signal_log_energy_ptr + frame, tl.log(acc))


def dot_log(
    signal_frame,       # [num_frames, lds] float32 cuda
    signal_log_energy,  # [num_frames] float32 cuda
    num_frames: int,
    frame_length: int,
    lds: int,
    BLOCK: int = 256,
):
    dot_log_kernel[(num_frames,)](
        signal_frame, signal_log_energy,
        num_frames, frame_length, lds,
        BLOCK=BLOCK,
    )


def apply_lifter_generic(features, lifter_coeffs, num_frames: int, num_cols: int):
    feats_t = _as_tensor(features)
    lift_t = _as_tensor(lifter_coeffs)
    feats_t[:num_frames, :num_cols].mul_(lift_t[:num_cols].unsqueeze(0))
    return features


def mel_banks_compute_generic(out, power, mel_bank, num_frames: int, n_fft: int, n_mel: int,
                              energy_floor: float = 1e-10, ldf: int | None = None,
                              ldm: int | None = None, use_log: bool = False, BLOCK_F: int = 64):
    return mel_banks_compute_npu(
        out, power, mel_bank, num_frames, n_fft, n_mel,
        energy_floor=energy_floor, ldf=ldf, ldm=ldm, use_log=use_log, BLOCK_F=BLOCK_F,
    )

def apply_lifter_npu(features, lifter_coeffs, num_frames: int, num_cols: int):
    feats_t = _as_tensor(features)
    lift_t = _as_tensor(lifter_coeffs)
    feats_t[:num_frames, :num_cols].mul_(lift_t[:num_cols].unsqueeze(0))
    return features


def power_spectrum_npu(
    out,
    fft,
    num_frames: int,
    fft_size: int,
    ldi: int | None = None,
    ldo: int | None = None,
    use_power: bool = True,
    BLOCK: int = 128,
):
    fft_t = _as_tensor(fft)
    out_t = _as_tensor(out)
    if ldi is None:
        ldi = int(fft_t.stride(0)) if hasattr(fft_t, "stride") else fft_size
    if ldo is None:
        ldo = int(out_t.stride(0)) if hasattr(out_t, "stride") else (fft_size // 2 + 1)
    power_spectrum_generic(out_t, fft_t, num_frames, fft_size, ldi=ldi, ldo=ldo, use_power=use_power)
    return out


def mel_banks_compute_npu(
    out,
    power,
    mel_bank,
    num_frames: int,
    n_fft: int,
    n_mel: int,
    energy_floor: float = 1e-10,
    ldf: int | None = None,
    ldm: int | None = None,
    use_log: bool = False,
    BLOCK_F: int = 64,
):
    out_t = _as_tensor(out)
    power_t = _as_tensor(power)
    mel_t = _as_tensor(mel_bank)
    if ldf is None:
        ldf = int(power_t.stride(0)) if hasattr(power_t, "stride") else n_fft
    if ldm is None:
        ldm = int(out_t.stride(0)) if hasattr(out_t, "stride") else n_mel

    offsets = torch.zeros(n_mel, dtype=torch.int32, device=power_t.device)
    sizes = torch.full((n_mel,), n_fft, dtype=torch.int32, device=power_t.device)
    vec_offsets = torch.arange(0, n_mel * n_fft, n_fft, dtype=torch.int32, device=power_t.device)
    vecs_flat = mel_t[:n_mel, :n_fft].reshape(-1)

    mel_banks_compute_kernel[(n_mel, num_frames)](
        power_t,
        out_t,
        offsets,
        sizes,
        vecs_flat,
        vec_offsets,
        num_frames,
        n_mel,
        energy_floor,
        ldf,
        ldm,
        use_log,
        BLOCK_F=BLOCK_F,
    )
    return out


def process_window_npu(wave, window, preemph: float, num_frames: int, frame_len: int):
    wave_t = _as_tensor(wave)
    win_t = _as_tensor(window)
    frame = wave_t[:num_frames, :frame_len]
    orig = frame.clone()
    if preemph != 0.0:
        frame[:, 1:] = orig[:, 1:] - preemph * orig[:, :-1]
        frame[:, 0] = orig[:, 0]
    frame.mul_(win_t[:frame_len].unsqueeze(0))
    return wave


def extract_window_npu(out, signal, sig_len: int, num_frames: int, frame_len: int, frame_shift: int):
    out_t = _as_tensor(out)
    sig_t = _as_tensor(signal)
    out_t.zero_()
    for i in range(num_frames):
        start = i * frame_shift
        end = min(start + frame_len, sig_len)
        if end > start:
            out_t[i, : end - start] = sig_t[start:end]
    return out


def dot_log_npu(out, a, b, num_frames: int, n: int):
    out_t = _as_tensor(out)
    a_t = _as_tensor(a)
    b_t = _as_tensor(b)
    out_t[:num_frames].copy_(torch.log(torch.mv(a_t[:num_frames, :n], b_t[:n]).clamp(min=1e-10)))
    return out
