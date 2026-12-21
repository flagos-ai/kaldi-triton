#!/usr/bin/env python3
"""
AOT compiler for batched spectral feature extraction Triton kernels.

Original CUDA file: src/cudafeat/feature-online-batched-spectral-cuda-kernels.cu

Generated files in generated/cudafeat/:
  triton_batched_power_spectrum_f32_ptx.h
  triton_batched_update_stash_f32_ptx.h
  triton_batched_dot_log_f32_ptx.h
  triton_batched_apply_lifter_and_floor_energy_f32_ptx.h
  triton_batched_mel_banks_compute_f32_ptx.h
  triton_batched_process_window_f32_ptx.h
  triton_batched_extract_window_f32_ptx.h
  triton_batched_spectral.h     - combined C header
  triton_batched_spectral.cc    - CUDA Driver API launcher

Constexpr choices baked in:
  batched_power_spectrum               : use_power=True,  BLOCK=128
  batched_update_stash                 : BLOCK=256
  batched_dot_log                      : BLOCK=256
  batched_apply_lifter_and_floor_energy: use_energy=True, BLOCK=256
  batched_mel_banks_compute            : use_log=True,    BLOCK_F=64
  batched_process_window               : remove_dc_offset=True, need_raw_log_energy=True,
                                         compute_log_energy=True, has_dither=False,
                                         has_preemph=True, BLOCK=256
  batched_extract_window               : snip_edges=True, BLOCK=256

C function signatures:
  void triton_batched_power_spectrum_f32(
      float* A_in, float* A_out,
      int total_rows, int row_length, int ldi, int ldo,
      CUstream stream);

  void triton_batched_update_stash_f32(
      const int32_t* lanes_data, int num_lanes,
      const float* wave, int ldw,
      float* stash, int num_stash, int lds,
      CUstream stream);

  void triton_batched_dot_log_f32(
      float* signal_frame, float* signal_log_energy,
      int max_chunk_frames, int num_lanes,
      int frame_length, int lds, int lde,
      CUstream stream);

  void triton_batched_apply_lifter_and_floor_energy_f32(
      const int32_t* lanes_data, int num_lanes, int max_chunk_frames,
      int num_cols, float cepstral_lifter, float energy_floor,
      float* log_energy, int ldl,
      const float* lifter_coeffs, float* features, int ldf,
      CUstream stream);

  void triton_batched_mel_banks_compute_f32(
      const int32_t* lanes_data, int num_lanes, int max_chunk_frames,
      const float* feats, float* mels,
      const int* offsets, const int* sizes,
      const float* vecs_flat, const int* vec_offsets,
      int num_bins, float energy_floor, int ldf, int ldm,
      CUstream stream);

  void triton_batched_process_window_f32(
      const int32_t* lanes_data, int num_lanes, int max_chunk_frames,
      int frame_length, float dither, float energy_floor, float preemph_coeff,
      float* log_energy, int lde,
      const float* windowing, float* tmp_windows, int ldt,
      float* windows, int ldw,
      CUstream stream);

  void triton_batched_extract_window_f32(
      const int32_t* lanes_data, int num_lanes, int max_chunk_frames,
      int frame_shift, int frame_length, int frame_length_padded, int window_size,
      const float* wave, int ldw,
      float* windows, int wlda,
      float* stash, int ssize, int lds,
      CUstream stream);

Usage:
  python aot/compile_batched_spectral.py [--sm SM]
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

def launcher_power_spectrum(fn, ptx_v, kname_macro, nthreads):
    """power_spectrum: 2 ptrs + 4 ints. Grid: (total_rows,). total_rows NOT a PTX param."""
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
    int total_rows, int row_length, int ldi, int ldo,
    CUstream stream)
{{
  {fn}_init();
  /* total_rows drives gridX; it is NOT a PTX kernel parameter */
  void* _a0 = (void*)&A_in;
  void* _a1 = (void*)&A_out;
  void* _a2 = (void*)&row_length;
  void* _a3 = (void*)&ldi;
  void* _a4 = (void*)&ldo;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4}};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)total_rows, 1, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def launcher_update_stash(fn, ptx_v, kname_macro, nthreads):
    """update_stash: 2 ptrs + 5 scalars (lanes_data, num_lanes, wave, ldw, stash, num_stash, lds).
    Grid: (num_lanes,). num_lanes is a PTX param."""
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
    const int32_t* lanes_data, int num_lanes,
    const float* wave, int ldw,
    float* stash, int num_stash, int lds,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&lanes_data;
  void* _a1 = (void*)&num_lanes;
  void* _a2 = (void*)&wave;
  void* _a3 = (void*)&ldw;
  void* _a4 = (void*)&stash;
  void* _a5 = (void*)&num_stash;
  void* _a6 = (void*)&lds;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6}};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)num_lanes, 1, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def launcher_dot_log(fn, ptx_v, kname_macro, nthreads):
    """dot_log: 2 ptrs + 5 scalars. Grid: (max_chunk_frames, num_lanes).
    Both max_chunk_frames and num_lanes are PTX params."""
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
    int max_chunk_frames, int num_lanes,
    int frame_length, int lds, int lde,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&signal_frame;
  void* _a1 = (void*)&signal_log_energy;
  void* _a2 = (void*)&max_chunk_frames;
  void* _a3 = (void*)&frame_length;
  void* _a4 = (void*)&lds;
  void* _a5 = (void*)&lde;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5}};
  /* Grid: max_chunk_frames x num_lanes */
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)max_chunk_frames, (unsigned)num_lanes, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def launcher_apply_lifter(fn, ptx_v, kname_macro, nthreads):
    """apply_lifter: 3 ptrs + 8 scalars. Grid: (max_chunk_frames, num_lanes).
    Both are NOT PTX params — they only drive the grid.
    PTX params: lanes_data, num_lanes, max_chunk_frames, num_cols,
                cepstral_lifter, energy_floor, log_energy, ldl, lifter_coeffs,
                features, ldf."""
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
    const int32_t* lanes_data, int num_lanes, int max_chunk_frames,
    int num_cols, float cepstral_lifter, float energy_floor,
    float* log_energy, int ldl,
    const float* lifter_coeffs, float* features, int ldf,
    CUstream stream)
{{
  {fn}_init();
  void* _a0  = (void*)&lanes_data;
  void* _a1  = (void*)&num_lanes;
  void* _a2  = (void*)&max_chunk_frames;
  void* _a3  = (void*)&num_cols;
  void* _a4  = (void*)&cepstral_lifter;
  void* _a5  = (void*)&energy_floor;
  void* _a6  = (void*)&log_energy;
  void* _a7  = (void*)&ldl;
  void* _a8  = (void*)&lifter_coeffs;
  void* _a9  = (void*)&features;
  void* _a10 = (void*)&ldf;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7, _a8, _a9, _a10}};
  /* Grid: max_chunk_frames x num_lanes */
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)max_chunk_frames, (unsigned)num_lanes, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def launcher_mel_banks(fn, ptx_v, kname_macro, nthreads):
    """mel_banks_compute: 5 ptrs + 8 scalars. Grid: (num_bins, max_chunk_frames, num_lanes)."""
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
    const int32_t* lanes_data, int num_lanes, int max_chunk_frames,
    const float* feats, float* mels,
    const int* offsets, const int* sizes,
    const float* vecs_flat, const int* vec_offsets,
    int num_bins, float energy_floor, int ldf, int ldm,
    CUstream stream)
{{
  {fn}_init();
  void* _a0  = (void*)&lanes_data;
  void* _a1  = (void*)&num_lanes;
  void* _a2  = (void*)&max_chunk_frames;
  void* _a3  = (void*)&feats;
  void* _a4  = (void*)&mels;
  void* _a5  = (void*)&offsets;
  void* _a6  = (void*)&sizes;
  void* _a7  = (void*)&vecs_flat;
  void* _a8  = (void*)&vec_offsets;
  void* _a9  = (void*)&num_bins;
  void* _a10 = (void*)&energy_floor;
  void* _a11 = (void*)&ldf;
  void* _a12 = (void*)&ldm;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7, _a8, _a9, _a10, _a11, _a12}};
  /* Grid: num_bins x max_chunk_frames x num_lanes */
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)num_bins, (unsigned)max_chunk_frames, (unsigned)num_lanes,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def launcher_process_window(fn, ptx_v, kname_macro, nthreads):
    """process_window: 4 ptrs + 10 scalars. Grid: (max_chunk_frames, num_lanes)."""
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
    const int32_t* lanes_data, int num_lanes, int max_chunk_frames,
    int frame_length, float dither, float energy_floor, float preemph_coeff,
    float* log_energy, int lde,
    const float* windowing, float* tmp_windows, int ldt,
    float* windows, int ldw,
    CUstream stream)
{{
  {fn}_init();
  void* _a0  = (void*)&lanes_data;
  void* _a1  = (void*)&num_lanes;
  void* _a2  = (void*)&max_chunk_frames;
  void* _a3  = (void*)&frame_length;
  void* _a4  = (void*)&dither;
  void* _a5  = (void*)&energy_floor;
  void* _a6  = (void*)&preemph_coeff;
  void* _a7  = (void*)&log_energy;
  void* _a8  = (void*)&lde;
  void* _a9  = (void*)&windowing;
  void* _a10 = (void*)&tmp_windows;
  void* _a11 = (void*)&ldt;
  void* _a12 = (void*)&windows;
  void* _a13 = (void*)&ldw;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7, _a8, _a9, _a10, _a11, _a12, _a13}};
  /* Grid: max_chunk_frames x num_lanes */
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)max_chunk_frames, (unsigned)num_lanes, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def launcher_extract_window(fn, ptx_v, kname_macro, nthreads):
    """extract_window: 3 ptrs + 11 scalars. Grid: (max_chunk_frames, num_lanes)."""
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
    const int32_t* lanes_data, int num_lanes, int max_chunk_frames,
    int frame_shift, int frame_length, int frame_length_padded, int window_size,
    const float* wave, int ldw,
    float* windows, int wlda,
    float* stash, int ssize, int lds,
    CUstream stream)
{{
  {fn}_init();
  void* _a0  = (void*)&lanes_data;
  void* _a1  = (void*)&num_lanes;
  void* _a2  = (void*)&max_chunk_frames;
  void* _a3  = (void*)&frame_shift;
  void* _a4  = (void*)&frame_length;
  void* _a5  = (void*)&frame_length_padded;
  void* _a6  = (void*)&window_size;
  void* _a7  = (void*)&wave;
  void* _a8  = (void*)&ldw;
  void* _a9  = (void*)&windows;
  void* _a10 = (void*)&wlda;  /* window_size_wlda — same value as wlda */
  void* _a11 = (void*)&wlda;  /* wlda */
  void* _a12 = (void*)&stash;
  void* _a13 = (void*)&ssize;
  void* _a14 = (void*)&lds;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7, _a8, _a9, _a10, _a11, _a12, _a13, _a14}};
  /* Grid: max_chunk_frames x num_lanes */
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)max_chunk_frames, (unsigned)num_lanes, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def clear_jit_cache(jit_fn):
    if hasattr(jit_fn, "cache"):
        jit_fn.cache.clear()


def power_variant_name(use_power: bool) -> str:
    return f"triton_batched_power_spectrum_f32_use_power_{int(use_power)}"


def mel_variant_name(use_log: bool) -> str:
    return f"triton_batched_mel_banks_compute_f32_use_log_{int(use_log)}"


def extract_variant_name(snip_edges: bool) -> str:
    return f"triton_batched_extract_window_f32_snip_{int(snip_edges)}"


def process_window_variant_name(remove_dc_offset: bool,
                                need_raw_log_energy: bool,
                                compute_log_energy: bool,
                                has_dither: bool,
                                has_preemph: bool) -> str:
    return (
        "triton_batched_process_window_f32_"
        f"rd_{int(remove_dc_offset)}_"
        f"nr_{int(need_raw_log_energy)}_"
        f"cl_{int(compute_log_energy)}_"
        f"d_{int(has_dither)}_"
        f"p_{int(has_preemph)}"
    )


def compile_variant_ptx(jit_fn, grid, *args, **kwargs):
    clear_jit_cache(jit_fn)
    jit_fn[grid](*args, **kwargs)
    torch.cuda.synchronize()
    return extract_ptx(jit_fn)


def dispatch_bool_family(public_fn, false_fn, true_fn, signature, call_args,
                         flag_name):
    return f"""\
extern "C" void {public_fn}({signature}, bool {flag_name}, CUstream stream) {{
  if ({flag_name}) {{
    {true_fn}({call_args}, stream);
  }} else {{
    {false_fn}({call_args}, stream);
  }}
}}"""


def dispatch_process_window(public_fn, variant_map, signature, call_args):
    lines = [f"extern \"C\" void {public_fn}({signature}, bool remove_dc_offset, bool need_raw_log_energy, bool compute_log_energy, bool has_dither, bool has_preemph, CUstream stream) {{",
             "  if (remove_dc_offset && need_raw_log_energy && compute_log_energy && has_dither && has_preemph) {"]
    key = (True, True, True, True, True)
    if key in variant_map:
        lines.append(f"    {variant_map[key]}({call_args}, stream);")
    lines.append("  }")
    keys = sorted(variant_map.keys(), key=lambda k: tuple(int(v) for v in k))
    for k in keys:
        if k == key:
            continue
        cond = " && ".join([
            f"{name}" if val else f"!{name}"
            for name, val in zip(
                ["remove_dc_offset", "need_raw_log_energy", "compute_log_energy",
                 "has_dither", "has_preemph"], k)
        ])
        lines.append(f"  else if ({cond}) {{")
        lines.append(f"    {variant_map[k]}({call_args}, stream);")
        lines.append("  }")
    lines.append("  else {")
    lines.append("    fprintf(stderr, \"[triton] unsupported batched_process_window flag combination\\n\");")
    lines.append("    abort();")
    lines.append("  }")
    lines.append("}")
    return "\n".join(lines)


def init_all_variants(public_fn, variant_names):
    calls = "\n".join(f"  {name}_init();" for name in variant_names)
    return f"""\
extern "C" void {public_fn}_init(void) {{
{calls}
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

    from kernels.cudafeat.batched_spectral import (
        batched_power_spectrum_kernel_f32,
        batched_update_stash_kernel_f32,
        batched_dot_log_kernel_f32,
        batched_apply_lifter_and_floor_energy_kernel_f32,
        batched_mel_banks_compute_kernel_f32,
        batched_process_window_kernel_f32,
        batched_extract_window_kernel_f32,
    )

    # ---- Compile all constexpr variants ----
    total_rows = 8   # 2 lanes * 4 frames
    row_length = 256
    ldi = row_length + 2
    ldo = row_length // 2 + 1

    num_lanes = 2
    num_lanes_small = 2
    max_chunk_frames = 4
    num_stash = 64
    num_channels = 4
    ldw_stash = 128
    lds_stash = num_stash
    lanes_int32 = torch.zeros(num_lanes * 7, device="cuda", dtype=torch.int32)
    lanes_int32[0:7] = torch.tensor([0, 128, 0, 4, 0, 0, 1], dtype=torch.int32)
    lanes_int32[7:14] = torch.tensor([1, 128, 0, 4, 0, 0, 1], dtype=torch.int32)
    wave_stash = torch.randn(num_lanes, ldw_stash, device="cuda", dtype=torch.float32)
    stash_buf = torch.zeros(num_channels, lds_stash, device="cuda", dtype=torch.float32)

    frame_length_dl = 400
    lds_dl = frame_length_dl
    lde_dl = max_chunk_frames
    signal_frame = torch.randn(num_lanes * max_chunk_frames, lds_dl,
                               device="cuda", dtype=torch.float32)
    log_energy_dl = torch.zeros(num_lanes, lde_dl, device="cuda", dtype=torch.float32)

    num_cols = 40
    ldf_al = num_cols
    ldl_al = max_chunk_frames
    features_al = torch.randn(num_lanes * max_chunk_frames, ldf_al,
                              device="cuda", dtype=torch.float32)
    lifter_coeffs_al = torch.randn(num_cols, device="cuda", dtype=torch.float32)
    log_energy_al = torch.randn(num_lanes, ldl_al, device="cuda", dtype=torch.float32)

    num_bins = 23
    bin_size = 10
    ldf_mel = 129
    ldm_mel = num_bins
    vecs_flat_mb = torch.randn(num_bins * bin_size, device="cuda", dtype=torch.float32)
    offsets_mb = torch.zeros(num_bins, device="cuda", dtype=torch.int32)
    sizes_mb = torch.full((num_bins,), bin_size, device="cuda", dtype=torch.int32)
    vec_offsets_mb = torch.tensor([i * bin_size for i in range(num_bins)],
                                  device="cuda", dtype=torch.int32)
    feats_mb = torch.randn(num_lanes * max_chunk_frames, ldf_mel,
                            device="cuda", dtype=torch.float32)
    mels_mb = torch.zeros(num_lanes * max_chunk_frames, num_bins,
                          device="cuda", dtype=torch.float32)

    frame_length_pw = 400
    ldt_pw = 402
    ldw_pw = 400
    lde_pw = max_chunk_frames
    windows_pw_base = torch.randn(num_lanes * max_chunk_frames, ldw_pw,
                                  device="cuda", dtype=torch.float32)
    tmp_windows_pw_base = torch.randn(num_lanes * max_chunk_frames, ldt_pw,
                                      device="cuda", dtype=torch.float32)
    windowing_pw = torch.randn(frame_length_pw, device="cuda", dtype=torch.float32)
    log_energy_pw_base = torch.zeros(num_lanes, lde_pw, device="cuda", dtype=torch.float32)

    frame_shift_ew = 160
    frame_length_ew = 400
    frame_length_padded_ew = 512
    window_size_ew = frame_length_ew
    wave_len_ew = 10000
    ldw_ew = wave_len_ew
    wlda_ew = frame_length_padded_ew
    ssize_ew = 200
    lds_ew = ssize_ew
    num_channels_ew = 4
    wave_ew = torch.randn(num_lanes, ldw_ew, device="cuda", dtype=torch.float32)
    windows_ew = torch.zeros(num_lanes * max_chunk_frames, wlda_ew,
                             device="cuda", dtype=torch.float32)
    stash_ew = torch.zeros(num_channels_ew, lds_ew, device="cuda", dtype=torch.float32)

    power_variants = []
    for use_power in (False, True):
        A_in = torch.randn(total_rows, ldi, device="cuda", dtype=torch.float32)
        A_out = torch.zeros(total_rows, ldo, device="cuda", dtype=torch.float32)
        ptx_ps, kname_ps, nth_ps = compile_variant_ptx(
            batched_power_spectrum_kernel_f32, (total_rows,),
            A_in, A_out, row_length, ldi, ldo, use_power, BLOCK=128)
        variant_name = power_variant_name(use_power)
        variant_macro = variant_name.upper()
        write_ptx_h(OUTPUT_DIR / f"{variant_name}_ptx.h", variant_macro,
                    kname_ps, ptx_ps, sm, nth_ps)
        power_variants.append({
            "name": variant_name,
            "macro": variant_macro,
            "ptx_symbol": ptx_var(variant_macro.replace("TRITON_", "")),
            "kname_macro": f"{variant_macro}_KERNEL_NAME",
            "nthreads": nth_ps,
        })
        print(f"[AOT] batched_power_spectrum[{int(use_power)}]: kernel={kname_ps}, threads={nth_ps}")

    update_variant = []
    ptx_us, kname_us, nth_us = compile_variant_ptx(
        batched_update_stash_kernel_f32, (num_lanes,),
        lanes_int32, num_lanes, wave_stash, ldw_stash,
        stash_buf, num_stash, lds_stash, BLOCK=256)
    write_ptx_h(OUTPUT_DIR / "triton_batched_update_stash_f32_ptx.h",
                "TRITON_BATCHED_UPDATE_STASH_F32",
                kname_us, ptx_us, sm, nth_us)
    print(f"[AOT] batched_update_stash: kernel={kname_us}, threads={nth_us}")

    ptx_dl, kname_dl, nth_dl = compile_variant_ptx(
        batched_dot_log_kernel_f32, (max_chunk_frames, num_lanes),
        signal_frame, log_energy_dl,
        max_chunk_frames, frame_length_dl, lds_dl, lde_dl, BLOCK=1)
    write_ptx_h(OUTPUT_DIR / "triton_batched_dot_log_f32_ptx.h",
                "TRITON_BATCHED_DOT_LOG_F32",
                kname_dl, ptx_dl, sm, nth_dl)
    print(f"[AOT] batched_dot_log: kernel={kname_dl}, threads={nth_dl}")

    apply_variants = []
    for use_energy in (False, True):
        features = features_al.clone()
        log_energy = log_energy_al.clone()
        ptx_al, kname_al, nth_al = compile_variant_ptx(
            batched_apply_lifter_and_floor_energy_kernel_f32,
            (max_chunk_frames, num_lanes),
            lanes_int32, num_lanes, max_chunk_frames, num_cols,
            22.0, 1e-6, log_energy, ldl_al, lifter_coeffs_al, features, ldf_al,
            use_energy=use_energy, BLOCK=1)
        variant_name = f"triton_batched_apply_lifter_and_floor_energy_f32_use_energy_{int(use_energy)}"
        variant_macro = variant_name.upper()
        write_ptx_h(OUTPUT_DIR / f"{variant_name}_ptx.h", variant_macro,
                    kname_al, ptx_al, sm, nth_al)
        apply_variants.append({
            "name": variant_name,
            "macro": variant_macro,
            "ptx_symbol": ptx_var(variant_macro.replace("TRITON_", "")),
            "kname_macro": f"{variant_macro}_KERNEL_NAME",
            "nthreads": nth_al,
        })
        print(f"[AOT] batched_apply_lifter[{int(use_energy)}]: kernel={kname_al}, threads={nth_al}")

    mel_variants = []
    for use_log in (False, True):
        feats = feats_mb.clone()
        mels = mels_mb.clone()
        ptx_mb, kname_mb, nth_mb = compile_variant_ptx(
            batched_mel_banks_compute_kernel_f32,
            (num_bins, max_chunk_frames, num_lanes),
            lanes_int32, num_lanes, max_chunk_frames,
            feats, mels, offsets_mb, sizes_mb, vecs_flat_mb, vec_offsets_mb,
            num_bins, 1e-6, ldf_mel, ldm_mel,
            use_log=use_log, BLOCK_F=32)
        variant_name = mel_variant_name(use_log)
        variant_macro = variant_name.upper()
        write_ptx_h(OUTPUT_DIR / f"{variant_name}_ptx.h", variant_macro,
                    kname_mb, ptx_mb, sm, nth_mb)
        mel_variants.append({
            "name": variant_name,
            "macro": variant_macro,
            "ptx_symbol": ptx_var(variant_macro.replace("TRITON_", "")),
            "kname_macro": f"{variant_macro}_KERNEL_NAME",
            "nthreads": nth_mb,
        })
        print(f"[AOT] batched_mel_banks_compute[{int(use_log)}]: kernel={kname_mb}, threads={nth_mb}")

    process_variants = {}
    for remove_dc_offset in (False, True):
        for need_raw_log_energy in (False, True):
            for compute_log_energy in (False, True):
                for has_dither in (False, True):
                    for has_preemph in (False, True):
                        windows = windows_pw_base.clone()
                        tmp_windows = tmp_windows_pw_base.clone()
                        log_energy = log_energy_pw_base.clone()
                        dither = 0.1 if has_dither else 0.0
                        preemph_coeff = 0.97 if has_preemph else 0.0
                        ptx_pw, kname_pw, nth_pw = compile_variant_ptx(
                            batched_process_window_kernel_f32,
                            (max_chunk_frames, num_lanes),
                            lanes_int32, num_lanes, max_chunk_frames,
                            frame_length_pw, dither, 1e-6, preemph_coeff,
                            log_energy, lde_pw, windowing_pw,
                            tmp_windows, ldt_pw, windows, ldw_pw,
                            remove_dc_offset=remove_dc_offset,
                            need_raw_log_energy=need_raw_log_energy,
                            compute_log_energy=compute_log_energy,
                            has_dither=has_dither,
                            has_preemph=has_preemph,
                            BLOCK=1)
                        variant_name = process_window_variant_name(
                            remove_dc_offset, need_raw_log_energy,
                            compute_log_energy, has_dither, has_preemph)
                        variant_macro = variant_name.upper()
                        write_ptx_h(OUTPUT_DIR / f"{variant_name}_ptx.h", variant_macro,
                                    kname_pw, ptx_pw, sm, nth_pw)
                        process_variants[(remove_dc_offset, need_raw_log_energy,
                                          compute_log_energy, has_dither, has_preemph)] = {
                            "name": variant_name,
                            "macro": variant_macro,
                            "ptx_symbol": ptx_var(variant_macro.replace("TRITON_", "")),
                            "kname_macro": f"{variant_macro}_KERNEL_NAME",
                            "nthreads": nth_pw,
                        }
                        print(
                            "[AOT] batched_process_window"
                            f"[rd={int(remove_dc_offset)} nr={int(need_raw_log_energy)}"
                            f" cl={int(compute_log_energy)} d={int(has_dither)} p={int(has_preemph)}]"
                            f": kernel={kname_pw}, threads={nth_pw}"
                        )

    extract_variants = []
    for snip_edges in (False, True):
        wave = wave_ew.clone()
        windows = windows_ew.clone()
        stash = stash_ew.clone()
        ptx_ew, kname_ew, nth_ew = compile_variant_ptx(
            batched_extract_window_kernel_f32,
            (max_chunk_frames, num_lanes),
            lanes_int32, num_lanes, max_chunk_frames,
            frame_shift_ew, frame_length_ew, frame_length_padded_ew, window_size_ew,
            snip_edges, wave, ldw_ew, windows, window_size_ew, wlda_ew,
            stash, ssize_ew, lds_ew, BLOCK=256)
        variant_name = extract_variant_name(snip_edges)
        variant_macro = variant_name.upper()
        write_ptx_h(OUTPUT_DIR / f"{variant_name}_ptx.h", variant_macro,
                    kname_ew, ptx_ew, sm, nth_ew)
        extract_variants.append({
            "name": variant_name,
            "macro": variant_macro,
            "ptx_symbol": ptx_var(variant_macro.replace("TRITON_", "")),
            "kname_macro": f"{variant_macro}_KERNEL_NAME",
            "nthreads": nth_ew,
        })
        print(f"[AOT] batched_extract_window[{int(snip_edges)}]: kernel={kname_ew}, threads={nth_ew}")

    # ---- Combined C header ----
    (OUTPUT_DIR / "triton_batched_spectral.h").write_text("""\
// AUTO-GENERATED -- DO NOT EDIT
// C/C++ callable interface for Triton batched spectral feature kernels.
//
// Constexpr choices baked in:
//   batched_power_spectrum               : use_power={true,false}, BLOCK=128
//   batched_update_stash                 : BLOCK=256
//   batched_dot_log                      : BLOCK=256
//   batched_apply_lifter_and_floor_energy: use_energy={true,false}, BLOCK=256
//   batched_mel_banks_compute            : use_log={true,false}, BLOCK_F=64
//   batched_process_window               : all 16 combinations of
//                                          remove_dc_offset,
//                                          need_raw_log_energy,
//                                          compute_log_energy,
//                                          has_dither,
//                                          has_preemph,
//                                          BLOCK=256
//   batched_extract_window               : snip_edges={true,false}, BLOCK=256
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
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void triton_batched_power_spectrum_f32_init(void);
void triton_batched_power_spectrum_f32(
    float* A_in, float* A_out,
    int total_rows, int row_length, int ldi, int ldo,
    bool use_power,
    CUstream stream);

void triton_batched_update_stash_f32_init(void);
void triton_batched_update_stash_f32(
    const int32_t* lanes_data, int num_lanes,
    const float* wave, int ldw,
    float* stash, int num_stash, int lds,
    CUstream stream);

void triton_batched_dot_log_f32_init(void);
void triton_batched_dot_log_f32(
    float* signal_frame, float* signal_log_energy,
    int max_chunk_frames, int num_lanes,
    int frame_length, int lds, int lde,
    CUstream stream);

void triton_batched_apply_lifter_and_floor_energy_f32_init(void);
void triton_batched_apply_lifter_and_floor_energy_f32(
    const int32_t* lanes_data, int num_lanes, int max_chunk_frames,
    int num_cols, float cepstral_lifter, float energy_floor,
    float* log_energy, int ldl,
    const float* lifter_coeffs, float* features, int ldf,
    bool use_energy,
    CUstream stream);

void triton_batched_mel_banks_compute_f32_init(void);
void triton_batched_mel_banks_compute_f32(
    const int32_t* lanes_data, int num_lanes, int max_chunk_frames,
    const float* feats, float* mels,
    const int* offsets, const int* sizes,
    const float* vecs_flat, const int* vec_offsets,
    int num_bins, float energy_floor, int ldf, int ldm,
    bool use_log,
    CUstream stream);

void triton_batched_process_window_f32_init(void);
void triton_batched_process_window_f32(
    const int32_t* lanes_data, int num_lanes, int max_chunk_frames,
    int frame_length, float dither, float energy_floor, float preemph_coeff,
    float* log_energy, int lde,
    const float* windowing, float* tmp_windows, int ldt,
    float* windows, int ldw,
    bool remove_dc_offset, bool need_raw_log_energy,
    bool compute_log_energy, bool has_dither, bool has_preemph,
    CUstream stream);

void triton_batched_extract_window_f32_init(void);
void triton_batched_extract_window_f32(
    const int32_t* lanes_data, int num_lanes, int max_chunk_frames,
    int frame_shift, int frame_length, int frame_length_padded, int window_size,
    const float* wave, int ldw,
    float* windows, int wlda,
    float* stash, int ssize, int lds,
    bool snip_edges,
    CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif
""")
    print(f"[AOT] Written: {OUTPUT_DIR}/triton_batched_spectral.h")

    # ---- Combined .cc launcher ----
    include_files = (
        [f"{v['name']}_ptx.h" for v in power_variants] +
        ["triton_batched_update_stash_f32_ptx.h",
         "triton_batched_dot_log_f32_ptx.h"] +
        [f"{v['name']}_ptx.h" for v in apply_variants] +
        [f"{v['name']}_ptx.h" for v in mel_variants] +
        [f"{v['name']}_ptx.h" for v in process_variants.values()] +
        [f"{v['name']}_ptx.h" for v in extract_variants]
    )
    include_block = "\n".join(f'#include "{name}"' for name in include_files)

    cc_parts = [
        "// AUTO-GENERATED -- DO NOT EDIT",
        include_block,
        "",
        "#include <cuda.h>",
        "#include <cstdio>",
        "#include <cstdlib>",
        "#include <mutex>",
        "",
        "#define _TRI_CU_CHECK(call) \\",
        "  do { CUresult _r = (call); \\",
        "    if (_r != CUDA_SUCCESS) { \\",
        "      const char* _e = nullptr; cuGetErrorString(_r, &_e); \\",
        "      fprintf(stderr, \"[triton] CUDA error %d: %s at %s:%d\\n\", \\",
        "              (int)_r, _e ? _e : \"?\", __FILE__, __LINE__); abort(); } \\",
        "  } while (0)",
        "",
    ]

    for v in power_variants:
        cc_parts.append(
            launcher_power_spectrum(v["name"], v["ptx_symbol"], v["kname_macro"], v["nthreads"]))
        cc_parts.append("")
    cc_parts.append(launcher_update_stash("triton_batched_update_stash_f32",
                                          ptx_var("BATCHED_UPDATE_STASH_F32"),
                                          "TRITON_BATCHED_UPDATE_STASH_F32_KERNEL_NAME",
                                          nth_us))
    cc_parts.append("")
    cc_parts.append(launcher_dot_log("triton_batched_dot_log_f32",
                                     ptx_var("BATCHED_DOT_LOG_F32"),
                                     "TRITON_BATCHED_DOT_LOG_F32_KERNEL_NAME",
                                     nth_dl))
    cc_parts.append("")
    for v in apply_variants:
        cc_parts.append(
            launcher_apply_lifter(v["name"], v["ptx_symbol"], v["kname_macro"], v["nthreads"]))
        cc_parts.append("")
    for v in mel_variants:
        cc_parts.append(
            launcher_mel_banks(v["name"], v["ptx_symbol"], v["kname_macro"], v["nthreads"]))
        cc_parts.append("")
    for v in process_variants.values():
        cc_parts.append(
            launcher_process_window(v["name"], v["ptx_symbol"], v["kname_macro"], v["nthreads"]))
        cc_parts.append("")
    for v in extract_variants:
        cc_parts.append(
            launcher_extract_window(v["name"], v["ptx_symbol"], v["kname_macro"], v["nthreads"]))
        cc_parts.append("")

    cc_parts.append(init_all_variants(
        "triton_batched_power_spectrum_f32",
        [v["name"] for v in power_variants]))
    cc_parts.append("")
    cc_parts.append(init_all_variants(
        "triton_batched_apply_lifter_and_floor_energy_f32",
        [v["name"] for v in apply_variants]))
    cc_parts.append("")
    cc_parts.append(init_all_variants(
        "triton_batched_mel_banks_compute_f32",
        [v["name"] for v in mel_variants]))
    cc_parts.append("")
    cc_parts.append(init_all_variants(
        "triton_batched_process_window_f32",
        [v["name"] for v in process_variants.values()]))
    cc_parts.append("")
    cc_parts.append(init_all_variants(
        "triton_batched_extract_window_f32",
        [v["name"] for v in extract_variants]))
    cc_parts.append("")

    cc_parts.append(dispatch_bool_family(
        "triton_batched_power_spectrum_f32",
        power_variants[0]["name"], power_variants[1]["name"],
        "float* A_in, float* A_out, int total_rows, int row_length, int ldi, int ldo",
        "A_in, A_out, total_rows, row_length, ldi, ldo",
        "use_power"))
    cc_parts.append("")
    cc_parts.append(dispatch_bool_family(
        "triton_batched_apply_lifter_and_floor_energy_f32",
        apply_variants[0]["name"], apply_variants[1]["name"],
        "const int32_t* lanes_data, int num_lanes, int max_chunk_frames, int num_cols, float cepstral_lifter, float energy_floor, float* log_energy, int ldl, const float* lifter_coeffs, float* features, int ldf",
        "lanes_data, num_lanes, max_chunk_frames, num_cols, cepstral_lifter, energy_floor, log_energy, ldl, lifter_coeffs, features, ldf",
        "use_energy"))
    cc_parts.append("")
    cc_parts.append(dispatch_bool_family(
        "triton_batched_mel_banks_compute_f32",
        mel_variants[0]["name"], mel_variants[1]["name"],
        "const int32_t* lanes_data, int num_lanes, int max_chunk_frames, const float* feats, float* mels, const int* offsets, const int* sizes, const float* vecs_flat, const int* vec_offsets, int num_bins, float energy_floor, int ldf, int ldm",
        "lanes_data, num_lanes, max_chunk_frames, feats, mels, offsets, sizes, vecs_flat, vec_offsets, num_bins, energy_floor, ldf, ldm",
        "use_log"))
    cc_parts.append("")
    cc_parts.append(dispatch_bool_family(
        "triton_batched_extract_window_f32",
        extract_variants[0]["name"], extract_variants[1]["name"],
        "const int32_t* lanes_data, int num_lanes, int max_chunk_frames, int frame_shift, int frame_length, int frame_length_padded, int window_size, const float* wave, int ldw, float* windows, int wlda, float* stash, int ssize, int lds",
        "lanes_data, num_lanes, max_chunk_frames, frame_shift, frame_length, frame_length_padded, window_size, wave, ldw, windows, wlda, stash, ssize, lds",
        "snip_edges"))
    cc_parts.append("")
    cc_parts.append(dispatch_process_window(
        "triton_batched_process_window_f32",
        {k: v["name"] for k, v in process_variants.items()},
        "const int32_t* lanes_data, int num_lanes, int max_chunk_frames, int frame_length, float dither, float energy_floor, float preemph_coeff, float* log_energy, int lde, const float* windowing, float* tmp_windows, int ldt, float* windows, int ldw",
        "lanes_data, num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, windowing, tmp_windows, ldt, windows, ldw"))
    cc_parts.append("")

    cc_content = "\n".join(cc_parts) + "\n"
    (OUTPUT_DIR / "triton_batched_spectral.cc").write_text(cc_content)
    print(f"[AOT] Written: {OUTPUT_DIR}/triton_batched_spectral.cc")
    print("\n[AOT] Done.")


if __name__ == "__main__":
    main()
