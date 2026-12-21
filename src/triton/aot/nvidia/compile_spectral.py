#!/usr/bin/env python3
"""
AOT compiler for spectral feature extraction Triton kernels.

Original CUDA file: src/cudafeat/feature-spectral-cuda.cu

Generated files in generated/cudafeat/:
  triton_apply_lifter_and_floor_energy_f32_ptx.h
  triton_power_spectrum_f32_ptx.h
  triton_mel_banks_compute_f32_ptx.h
  triton_process_window_f32_ptx.h
  triton_extract_window_f32_ptx.h
  triton_dot_log_f32_ptx.h
  triton_spectral.h       - combined C header
  triton_spectral.cc      - CUDA Driver API launcher

Constexpr choices baked in at compile time:
  apply_lifter_and_floor_energy : use_energy=True,  BLOCK=256
  power_spectrum                : use_power=True,   BLOCK=128
  mel_banks_compute             : use_log=True,     BLOCK_F=64
  process_window                : remove_dc_offset=True, need_raw_log_energy=True,
                                  compute_log_energy=True, BLOCK=256
  extract_window                : snip_edges=True,  BLOCK=256
  dot_log                       : BLOCK=256

C function signatures:
  void triton_apply_lifter_and_floor_energy_f32(
      float* features, const float* lifter_coeffs, const float* log_energy,
      int num_frames, int num_cols, float cepstral_lifter,
      float energy_floor, int ldf, CUstream stream);

  void triton_power_spectrum_f32(
      float* A_in, float* A_out,
      int num_rows, int row_length, int ldi, int ldo,
      CUstream stream);

  void triton_mel_banks_compute_f32(
      const float* feats, float* mels,
      const int* offsets, const int* sizes, const float* vecs_flat,
      const int* vec_offsets,
      int num_frames, int num_bins, float energy_floor, int ldf, int ldm,
      CUstream stream);

  void triton_process_window_f32(
      float* windows, float* tmp_windows, const float* windowing,
      float* log_energy, int num_frames, int frame_length,
      float dither, float energy_floor, float preemph_coeff,
      int ldt, int ldw, CUstream stream);

  void triton_extract_window_f32(
      const float* wave, float* windows,
      int num_frames, int frame_shift, int frame_length,
      int frame_length_padded, int window_size,
      int sample_offset, int wave_dim, int wlda,
      CUstream stream);

  void triton_dot_log_f32(
      float* signal_frame, float* signal_log_energy,
      int num_frames, int frame_length, int lds,
      CUstream stream);

Usage:
  python aot/compile_spectral.py [--sm SM]
"""

import argparse
import sys
import re
from pathlib import Path

TRITON_ROOT = Path(__file__).resolve().parents[2]
ROOT = TRITON_ROOT
sys.path.insert(0, str(TRITON_ROOT))

import torch

OUTPUT_DIR = ROOT / "generated" / "cudafeat"


def extract_ptx(jit_fn):
    compiled = None
    for _, dev_cache in jit_fn.cache.items():
        for _, binary in dev_cache.items():
            compiled = binary
            break
        if compiled:
            break
    if compiled is None:
        raise RuntimeError("Kernel not in cache.")
    ptx = compiled.asm.get("ptx")
    if ptx is None:
        raise RuntimeError("No PTX.")
    matches = re.findall(r'\.visible\s+\.entry\s+(\w+)', ptx)
    if not matches:
        matches = re.findall(r'\.entry\s+(\w+)', ptx)
    kname = matches[0]
    num_warps = getattr(getattr(compiled, 'metadata', None), 'num_warps', 4)
    return ptx, kname, num_warps * 32


def write_ptx_h(out_path, macro, kname, ptx, sm, nthreads):
    esc = ptx.replace("\\", "\\\\").replace('"', '\\"').replace("\n", '\\n"\n    "')
    parts = macro.replace("TRITON_", "").split("_")
    var = "k" + "".join(w.title() for w in parts) + "PTX"
    out_path.write_text(f"""\
// AUTO-GENERATED -- DO NOT EDIT
// sm={sm}, threads_per_block={nthreads}
#pragma once

#define {macro}_KERNEL_NAME  "{kname}"
#define {macro}_SM           {sm}
#define {macro}_NUM_THREADS  {nthreads}

static const char* {var} =
    "{esc}";
""")
    print(f"[AOT] Written: {out_path}")


def ptx_var(macro_suffix):
    return "k" + "".join(w.title() for w in macro_suffix.split("_")) + "PTX"


# ---------------------------------------------------------------------------
# Launcher generators
# ---------------------------------------------------------------------------

def launcher_apply_lifter(fn, ptx_v, kname_macro, nthreads):
    """apply_lifter_and_floor_energy: 3 ptrs + 5 scalars. Grid: (num_frames,)."""
    return f"""\
static CUmodule   g_{fn}_module   = nullptr;
static CUfunction g_{fn}_function = nullptr;
static std::once_flag g_{fn}_once;

extern "C" void {fn}_init(void) {{
  std::call_once(g_{fn}_once, []() {{
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_{fn}_module, {ptx_v}));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_{fn}_function, g_{fn}_module,
                                      {kname_macro}));
  }});
}}

extern "C" void {fn}(
    float* features, const float* lifter_coeffs, const float* log_energy,
    int num_frames, int num_cols,
    float cepstral_lifter, float energy_floor, int ldf,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&features;
  void* _a1 = (void*)&lifter_coeffs;
  void* _a2 = (void*)&log_energy;
  void* _a3 = (void*)&num_frames;
  void* _a4 = (void*)&num_cols;
  void* _a5 = (void*)&cepstral_lifter;
  void* _a6 = (void*)&energy_floor;
  void* _a7 = (void*)&ldf;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7}};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)num_frames, 1, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def launcher_power_spectrum(fn, ptx_v, kname_macro, nthreads):
    """power_spectrum: 2 ptrs + 3 ints. Grid: (num_rows,). num_rows NOT a PTX param."""
    return f"""\
static CUmodule   g_{fn}_module   = nullptr;
static CUfunction g_{fn}_function = nullptr;
static std::once_flag g_{fn}_once;

extern "C" void {fn}_init(void) {{
  std::call_once(g_{fn}_once, []() {{
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_{fn}_module, {ptx_v}));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_{fn}_function, g_{fn}_module,
                                      {kname_macro}));
  }});
}}

extern "C" void {fn}(
    float* A_in, float* A_out,
    int num_rows, int row_length, int ldi, int ldo,
    CUstream stream)
{{
  {fn}_init();
  /* num_rows drives gridX; it is NOT a PTX kernel parameter */
  void* _a0 = (void*)&A_in;
  void* _a1 = (void*)&A_out;
  void* _a2 = (void*)&row_length;
  void* _a3 = (void*)&ldi;
  void* _a4 = (void*)&ldo;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4}};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)num_rows, 1, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def launcher_mel_banks(fn, ptx_v, kname_macro, nthreads):
    """mel_banks_compute: 6 ptrs + 5 scalars. Grid: (num_bins, num_frames).
    vec_offsets_ptr added to fix the vecs_flat per-bin offset bug."""
    return f"""\
static CUmodule   g_{fn}_module   = nullptr;
static CUfunction g_{fn}_function = nullptr;
static std::once_flag g_{fn}_once;

extern "C" void {fn}_init(void) {{
  std::call_once(g_{fn}_once, []() {{
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_{fn}_module, {ptx_v}));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_{fn}_function, g_{fn}_module,
                                      {kname_macro}));
  }});
}}

extern "C" void {fn}(
    const float* feats, float* mels,
    const int* offsets, const int* sizes, const float* vecs_flat,
    const int* vec_offsets,
    int num_frames, int num_bins, float energy_floor,
    int ldf, int ldm,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&feats;
  void* _a1 = (void*)&mels;
  void* _a2 = (void*)&offsets;
  void* _a3 = (void*)&sizes;
  void* _a4 = (void*)&vecs_flat;
  void* _a5 = (void*)&vec_offsets;
  void* _a6 = (void*)&num_frames;
  void* _a7 = (void*)&num_bins;
  void* _a8 = (void*)&energy_floor;
  void* _a9 = (void*)&ldf;
  void* _a10 = (void*)&ldm;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7, _a8, _a9, _a10}};
  /* Grid: num_bins × num_frames */
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)num_bins, (unsigned)num_frames, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def launcher_process_window(fn, ptx_v, kname_macro, nthreads):
    """process_window: 4 ptrs + 7 scalars (incl num_frames). Grid: (num_frames,)."""
    return f"""\
static CUmodule   g_{fn}_module   = nullptr;
static CUfunction g_{fn}_function = nullptr;
static std::once_flag g_{fn}_once;

extern "C" void {fn}_init(void) {{
  std::call_once(g_{fn}_once, []() {{
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_{fn}_module, {ptx_v}));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_{fn}_function, g_{fn}_module,
                                      {kname_macro}));
  }});
}}

extern "C" void {fn}(
    float* windows, float* tmp_windows,
    const float* windowing, float* log_energy,
    int num_frames, int frame_length,
    float dither, float energy_floor, float preemph_coeff,
    int ldt, int ldw,
    CUstream stream)
{{
  {fn}_init();
  /* num_frames drives gridX; it is NOT a PTX kernel parameter */
  void* _a0 = (void*)&windows;
  void* _a1 = (void*)&tmp_windows;
  void* _a2 = (void*)&windowing;
  void* _a3 = (void*)&log_energy;
  void* _a4 = (void*)&frame_length;
  void* _a5 = (void*)&dither;
  void* _a6 = (void*)&energy_floor;
  void* _a7 = (void*)&preemph_coeff;
  void* _a8 = (void*)&ldt;
  void* _a9 = (void*)&ldw;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7, _a8, _a9}};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)num_frames, 1, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def launcher_extract_window(fn, ptx_v, kname_macro, nthreads):
    """extract_window: 2 ptrs + 7 ints. Grid: (num_frames,). num_frames NOT a PTX param."""
    return f"""\
static CUmodule   g_{fn}_module   = nullptr;
static CUfunction g_{fn}_function = nullptr;
static std::once_flag g_{fn}_once;

extern "C" void {fn}_init(void) {{
  std::call_once(g_{fn}_once, []() {{
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_{fn}_module, {ptx_v}));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_{fn}_function, g_{fn}_module,
                                      {kname_macro}));
  }});
}}

extern "C" void {fn}(
    const float* wave, float* windows,
    int num_frames, int frame_shift, int frame_length,
    int frame_length_padded, int window_size,
    int sample_offset, int wave_dim, int wlda,
    CUstream stream)
{{
  {fn}_init();
  /* num_frames drives gridX; it is NOT a PTX kernel parameter */
  void* _a0 = (void*)&wave;
  void* _a1 = (void*)&windows;
  void* _a2 = (void*)&frame_shift;
  void* _a3 = (void*)&frame_length;
  void* _a4 = (void*)&frame_length_padded;
  void* _a5 = (void*)&window_size;
  void* _a6 = (void*)&sample_offset;
  void* _a7 = (void*)&wave_dim;
  void* _a8 = (void*)&wlda;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7, _a8}};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)num_frames, 1, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def launcher_dot_log(fn, ptx_v, kname_macro, nthreads):
    """dot_log: 2 ptrs + 3 ints. Grid: (num_frames,). num_frames IS a PTX param."""
    return f"""\
static CUmodule   g_{fn}_module   = nullptr;
static CUfunction g_{fn}_function = nullptr;
static std::once_flag g_{fn}_once;

extern "C" void {fn}_init(void) {{
  std::call_once(g_{fn}_once, []() {{
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_{fn}_module, {ptx_v}));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_{fn}_function, g_{fn}_module,
                                      {kname_macro}));
  }});
}}

extern "C" void {fn}(
    float* signal_frame, float* signal_log_energy,
    int num_frames, int frame_length, int lds,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&signal_frame;
  void* _a1 = (void*)&signal_log_energy;
  void* _a2 = (void*)&num_frames;
  void* _a3 = (void*)&frame_length;
  void* _a4 = (void*)&lds;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4}};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)num_frames, 1, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sm", type=int, default=None)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available."); sys.exit(1)

    major, minor = torch.cuda.get_device_capability()
    sm = args.sm or (major * 10 + minor)
    print(f"[AOT] Target: sm_{sm}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    from kernels.cudafeat.spectral import (
        apply_lifter_and_floor_energy_kernel,
        power_spectrum_kernel,
        mel_banks_compute_kernel,
        process_window_kernel,
        extract_window_kernel,
        dot_log_kernel,
    )

    # ---- apply_lifter_and_floor_energy (use_energy=True, BLOCK=256) ----
    num_frames, num_cols = 64, 40
    ldf = num_cols
    features      = torch.randn(num_frames, ldf, device="cuda", dtype=torch.float32)
    lifter_coeffs = torch.randn(num_cols, device="cuda", dtype=torch.float32)
    log_energy    = torch.randn(num_frames, device="cuda", dtype=torch.float32)
    apply_lifter_and_floor_energy_kernel[(num_frames,)](
        features, lifter_coeffs, log_energy,
        num_frames, num_cols,
        0.0,   # cepstral_lifter
        True,  # use_energy  (constexpr)
        1e-6,  # energy_floor
        ldf,
        BLOCK=256)
    torch.cuda.synchronize()
    ptx_al, kname_al, nth_al = extract_ptx(apply_lifter_and_floor_energy_kernel)
    print(f"[AOT] apply_lifter_and_floor_energy: kernel={kname_al}, threads={nth_al}")

    # ---- power_spectrum (use_power=True, BLOCK=128) ----
    num_rows   = 64
    row_length = 256
    ldi = row_length + 2   # cuFFT R2C interleaved
    ldo = row_length // 2 + 1
    A_in  = torch.randn(num_rows, ldi, device="cuda", dtype=torch.float32)
    A_out = torch.zeros(num_rows, ldo, device="cuda", dtype=torch.float32)
    power_spectrum_kernel[(num_rows,)](
        A_in, A_out, row_length, ldi, ldo,
        True,  # use_power  (constexpr)
        BLOCK=128)
    torch.cuda.synchronize()
    ptx_ps, kname_ps, nth_ps = extract_ptx(power_spectrum_kernel)
    print(f"[AOT] power_spectrum: kernel={kname_ps}, threads={nth_ps}")

    # ---- mel_banks_compute (use_log=True, BLOCK_F=64) ----
    num_bins  = 23
    bin_size  = 10
    ldf_mel   = 129
    ldm       = num_bins
    vecs_flat = torch.randn(num_bins * bin_size, device="cuda", dtype=torch.float32)
    offsets_t = torch.zeros(num_bins, device="cuda", dtype=torch.int32)
    sizes_t   = torch.full((num_bins,), bin_size, device="cuda", dtype=torch.int32)
    feats_t   = torch.randn(num_frames, ldf_mel, device="cuda", dtype=torch.float32)
    mels_t    = torch.zeros(num_frames, num_bins, device="cuda", dtype=torch.float32)
    # vec_offsets: cumulative sum of sizes (exclusive prefix sum)
    vec_offsets_np = [i * bin_size for i in range(num_bins)]
    vec_offsets_t  = torch.tensor(vec_offsets_np, device="cuda", dtype=torch.int32)
    mel_banks_compute_kernel[(num_bins, num_frames)](
        feats_t, mels_t, offsets_t, sizes_t, vecs_flat, vec_offsets_t,
        num_frames, num_bins, 1e-6,
        ldf_mel, ldm,
        True,   # use_log  (constexpr)
        BLOCK_F=64)
    torch.cuda.synchronize()
    ptx_mb, kname_mb, nth_mb = extract_ptx(mel_banks_compute_kernel)
    print(f"[AOT] mel_banks_compute: kernel={kname_mb}, threads={nth_mb}")

    # ---- process_window (remove_dc_offset=True, need_raw_log_energy=True,
    #                      compute_log_energy=True, BLOCK=256) ----
    frame_length = 400
    ldt = 402
    ldw = 400
    windows_t    = torch.randn(num_frames, ldw, device="cuda", dtype=torch.float32)
    tmp_windows  = torch.randn(num_frames, ldt, device="cuda", dtype=torch.float32)
    windowing_t  = torch.randn(frame_length, device="cuda", dtype=torch.float32)
    log_energy_t = torch.zeros(num_frames, device="cuda", dtype=torch.float32)
    process_window_kernel[(num_frames,)](
        windows_t, tmp_windows, windowing_t, log_energy_t,
        num_frames, frame_length, 0.0, 1e-6,
        True,  # remove_dc_offset      (constexpr)
        0.0,   # preemph_coeff
        True,  # need_raw_log_energy   (constexpr)
        True,  # compute_log_energy    (constexpr)
        ldt, ldw,
        BLOCK=256)
    torch.cuda.synchronize()
    ptx_pw, kname_pw, nth_pw = extract_ptx(process_window_kernel)
    print(f"[AOT] process_window: kernel={kname_pw}, threads={nth_pw}")

    # ---- extract_window (snip_edges=True, BLOCK=256) ----
    wave_dim             = 20000
    frame_shift          = 160
    frame_length_padded  = 512
    window_size          = frame_length
    wlda                 = frame_length_padded
    wave_t    = torch.randn(wave_dim, device="cuda", dtype=torch.float32)
    windows_e = torch.zeros(num_frames, wlda, device="cuda", dtype=torch.float32)
    extract_window_kernel[(num_frames,)](
        wave_t, windows_e,
        frame_shift, frame_length, frame_length_padded, window_size,
        True,  # snip_edges  (constexpr)
        0,     # sample_offset
        wave_dim, wlda,
        BLOCK=256)
    torch.cuda.synchronize()
    ptx_ew, kname_ew, nth_ew = extract_ptx(extract_window_kernel)
    print(f"[AOT] extract_window: kernel={kname_ew}, threads={nth_ew}")

    # ---- dot_log (BLOCK=256) ----
    lds = frame_length
    signal_frame      = torch.randn(num_frames, lds, device="cuda", dtype=torch.float32)
    signal_log_energy = torch.zeros(num_frames, device="cuda", dtype=torch.float32)
    dot_log_kernel[(num_frames,)](
        signal_frame, signal_log_energy,
        num_frames, frame_length, lds,
        BLOCK=256)
    torch.cuda.synchronize()
    ptx_dl, kname_dl, nth_dl = extract_ptx(dot_log_kernel)
    print(f"[AOT] dot_log: kernel={kname_dl}, threads={nth_dl}")

    # ---- Write PTX headers ----
    write_ptx_h(OUTPUT_DIR / "triton_apply_lifter_and_floor_energy_f32_ptx.h",
                "TRITON_APPLY_LIFTER_AND_FLOOR_ENERGY_F32",
                kname_al, ptx_al, sm, nth_al)
    write_ptx_h(OUTPUT_DIR / "triton_power_spectrum_f32_ptx.h",
                "TRITON_POWER_SPECTRUM_F32",
                kname_ps, ptx_ps, sm, nth_ps)
    write_ptx_h(OUTPUT_DIR / "triton_mel_banks_compute_f32_ptx.h",
                "TRITON_MEL_BANKS_COMPUTE_F32",
                kname_mb, ptx_mb, sm, nth_mb)
    write_ptx_h(OUTPUT_DIR / "triton_process_window_f32_ptx.h",
                "TRITON_PROCESS_WINDOW_F32",
                kname_pw, ptx_pw, sm, nth_pw)
    write_ptx_h(OUTPUT_DIR / "triton_extract_window_f32_ptx.h",
                "TRITON_EXTRACT_WINDOW_F32",
                kname_ew, ptx_ew, sm, nth_ew)
    write_ptx_h(OUTPUT_DIR / "triton_dot_log_f32_ptx.h",
                "TRITON_DOT_LOG_F32",
                kname_dl, ptx_dl, sm, nth_dl)

    # ---- Combined C header ----
    (OUTPUT_DIR / "triton_spectral.h").write_text("""\
// AUTO-GENERATED -- DO NOT EDIT
// C/C++ callable interface for Triton spectral feature kernels.
//
// Constexpr choices baked in:
//   apply_lifter_and_floor_energy : use_energy=true,  BLOCK=256
//   power_spectrum                : use_power=true,   BLOCK=128
//   mel_banks_compute             : use_log=true,     BLOCK_F=64
//   process_window                : remove_dc_offset=true, need_raw_log_energy=true,
//                                   compute_log_energy=true, BLOCK=256
//   extract_window                : snip_edges=true,  BLOCK=256
//   dot_log                       : BLOCK=256
//
#pragma once

// Platform-neutral CUstream: NVIDIA uses the real type from <cuda.h>;
// on other platforms (Ascend etc.) the launchers treat it as an opaque
// handle and the linker pulls in the platform-specific triton_*.so.
#if defined(HAVE_CUDA) && HAVE_CUDA == 1
#include <cuda.h>
#else
#ifndef CUstream
typedef void* CUstream;
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

void triton_apply_lifter_and_floor_energy_f32_init(void);
void triton_apply_lifter_and_floor_energy_f32(
    float* features, const float* lifter_coeffs, const float* log_energy,
    int num_frames, int num_cols,
    float cepstral_lifter, float energy_floor, int ldf,
    CUstream stream);

void triton_power_spectrum_f32_init(void);
void triton_power_spectrum_f32(
    float* A_in, float* A_out,
    int num_rows, int row_length, int ldi, int ldo,
    CUstream stream);

void triton_mel_banks_compute_f32_init(void);
void triton_mel_banks_compute_f32(
    const float* feats, float* mels,
    const int* offsets, const int* sizes, const float* vecs_flat,
    const int* vec_offsets,
    int num_frames, int num_bins, float energy_floor,
    int ldf, int ldm,
    CUstream stream);

void triton_process_window_f32_init(void);
void triton_process_window_f32(
    float* windows, float* tmp_windows,
    const float* windowing, float* log_energy,
    int num_frames, int frame_length,
    float dither, float energy_floor, float preemph_coeff,
    int ldt, int ldw,
    CUstream stream);

void triton_extract_window_f32_init(void);
void triton_extract_window_f32(
    const float* wave, float* windows,
    int num_frames, int frame_shift, int frame_length,
    int frame_length_padded, int window_size,
    int sample_offset, int wave_dim, int wlda,
    CUstream stream);

void triton_dot_log_f32_init(void);
void triton_dot_log_f32(
    float* signal_frame, float* signal_log_energy,
    int num_frames, int frame_length, int lds,
    CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif
""")
    print(f"[AOT] Written: {OUTPUT_DIR}/triton_spectral.h")

    # ---- Combined .cc launcher ----
    al_var  = ptx_var("APPLY_LIFTER_AND_FLOOR_ENERGY_F32")
    ps_var  = ptx_var("POWER_SPECTRUM_F32")
    mb_var  = ptx_var("MEL_BANKS_COMPUTE_F32")
    pw_var  = ptx_var("PROCESS_WINDOW_F32")
    ew_var  = ptx_var("EXTRACT_WINDOW_F32")
    dl_var  = ptx_var("DOT_LOG_F32")

    cc_content = f"""\
// AUTO-GENERATED -- DO NOT EDIT
#include "triton_spectral.h"
#include "triton_apply_lifter_and_floor_energy_f32_ptx.h"
#include "triton_power_spectrum_f32_ptx.h"
#include "triton_mel_banks_compute_f32_ptx.h"
#include "triton_process_window_f32_ptx.h"
#include "triton_extract_window_f32_ptx.h"
#include "triton_dot_log_f32_ptx.h"

#include <cuda.h>
#include <cstdio>
#include <mutex>

#define _TRI_CU_CHECK(call) \\
  do {{ CUresult _r = (call); \\
    if (_r != CUDA_SUCCESS) {{ \\
      const char* _e = nullptr; cuGetErrorString(_r, &_e); \\
      fprintf(stderr, "[triton] CUDA error %d: %s at %s:%d\\n", \\
              (int)_r, _e ? _e : "?", __FILE__, __LINE__); abort(); }} \\
  }} while (0)

{launcher_apply_lifter("triton_apply_lifter_and_floor_energy_f32", al_var,
                       "TRITON_APPLY_LIFTER_AND_FLOOR_ENERGY_F32_KERNEL_NAME", nth_al)}

{launcher_power_spectrum("triton_power_spectrum_f32", ps_var,
                         "TRITON_POWER_SPECTRUM_F32_KERNEL_NAME", nth_ps)}

{launcher_mel_banks("triton_mel_banks_compute_f32", mb_var,
                    "TRITON_MEL_BANKS_COMPUTE_F32_KERNEL_NAME", nth_mb)}

{launcher_process_window("triton_process_window_f32", pw_var,
                         "TRITON_PROCESS_WINDOW_F32_KERNEL_NAME", nth_pw)}

{launcher_extract_window("triton_extract_window_f32", ew_var,
                         "TRITON_EXTRACT_WINDOW_F32_KERNEL_NAME", nth_ew)}

{launcher_dot_log("triton_dot_log_f32", dl_var,
                  "TRITON_DOT_LOG_F32_KERNEL_NAME", nth_dl)}
"""
    (OUTPUT_DIR / "triton_spectral.cc").write_text(cc_content)
    print(f"[AOT] Written: {OUTPUT_DIR}/triton_spectral.cc")
    print("\n[AOT] Done.")


if __name__ == "__main__":
    main()
