#!/usr/bin/env python3
"""
AOT compiler for batched CMVN Triton kernels (LaneDesc ring-buffer).

Original CUDA file: src/cudafeat/feature-online-batched-cmvn-cuda-kernels.cu

Generated files in generated/cudafeat/:
  triton_batched_compute_cmvn_stats_f32_ptx.h
  triton_batched_apply_cmvn_f32_ptx.h
  triton_batched_cmvn.h     - combined C header
  triton_batched_cmvn.cc    - CUDA Driver API launcher

Constexpr choices baked in:
  batched_compute_cmvn_stats: (no constexpr params)
  batched_apply_cmvn        : var_norm=True, mean_norm=True, BLOCK_FEAT=64

C function signatures:
  void triton_batched_compute_cmvn_stats_f32(
      const int32_t* lanes_data,
      const float* in_data, int ldi, int stridei,
      float* stats_data, int lds,
      int feat_dim, int chunk_size, int stats_coarsening_factor,
      int cmn_window, int num_fragments, int num_lanes,
      CUstream stream);

  void triton_batched_apply_cmvn_f32(
      const int32_t* lanes_data,
      const float* in_data, int ldi, int stridei,
      const float* stats_data, int lds,
      float* out_data, int ldo, int strideo,
      int cmvn_window, int feat_dim, int chunk_size,
      int stats_coarsening_factor, int num_fragments, int num_lanes,
      CUstream stream);

Usage:
  python aot/compile_batched_cmvn.py [--sm SM]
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

def launcher_compute_cmvn_stats(fn, ptx_v, kname_macro, nthreads):
    """
    compute_cmvn_stats: Grid=(feat_dim, num_lanes).
    PTX params: lanes_data_ptr, in_data_ptr, ldi, stridei, stats_data_ptr, lds,
                feat_dim, chunk_size, stats_coarsening_factor, cmn_window,
                num_fragments, num_lanes.
    """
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
    const int32_t* lanes_data,
    const float* in_data, int ldi, int stridei,
    float* stats_data, int lds,
    int feat_dim, int chunk_size, int stats_coarsening_factor,
    int cmn_window, int num_fragments, int num_lanes,
    CUstream stream)
{{
  {fn}_init();
  void* _a0  = (void*)&lanes_data;
  void* _a1  = (void*)&in_data;
  void* _a2  = (void*)&ldi;
  void* _a3  = (void*)&stridei;
  void* _a4  = (void*)&stats_data;
  void* _a5  = (void*)&lds;
  void* _a6  = (void*)&feat_dim;
  void* _a7  = (void*)&chunk_size;
  void* _a8  = (void*)&stats_coarsening_factor;
  void* _a9  = (void*)&cmn_window;
  void* _a10 = (void*)&num_fragments;
  void* _a11 = (void*)&num_lanes;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7, _a8, _a9, _a10, _a11}};
  /* Grid: feat_dim x num_lanes */
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)feat_dim, (unsigned)num_lanes, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def launcher_apply_cmvn(fn, ptx_v, kname_macro, nthreads):
    """
    apply_cmvn: Grid=(chunk_size, num_lanes).
    PTX params: lanes_data_ptr, in_data_ptr, ldi, stridei, stats_data_ptr, lds,
                out_data_ptr, ldo, strideo, cmvn_window, feat_dim, chunk_size,
                stats_coarsening_factor, num_fragments, num_lanes.
    (var_norm, mean_norm, BLOCK_FEAT are constexpr — not in PTX)
    """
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
    const int32_t* lanes_data,
    const float* in_data, int ldi, int stridei,
    const float* stats_data, int lds,
    float* out_data, int ldo, int strideo,
    int cmvn_window, int feat_dim, int chunk_size,
    int stats_coarsening_factor, int num_fragments, int num_lanes,
    CUstream stream)
{{
  {fn}_init();
  void* _a0  = (void*)&lanes_data;
  void* _a1  = (void*)&in_data;
  void* _a2  = (void*)&ldi;
  void* _a3  = (void*)&stridei;
  void* _a4  = (void*)&stats_data;
  void* _a5  = (void*)&lds;
  void* _a6  = (void*)&out_data;
  void* _a7  = (void*)&ldo;
  void* _a8  = (void*)&strideo;
  void* _a9  = (void*)&cmvn_window;
  void* _a10 = (void*)&feat_dim;
  void* _a11 = (void*)&chunk_size;
  void* _a12 = (void*)&stats_coarsening_factor;
  void* _a13 = (void*)&num_fragments;
  void* _a14 = (void*)&num_lanes;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7, _a8, _a9, _a10, _a11, _a12, _a13, _a14}};
  /* Grid: chunk_size x num_lanes */
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)chunk_size, (unsigned)num_lanes, 1,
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

    from kernels.cudafeat.batched_cmvn import (
        batched_compute_cmvn_stats_kernel_f32,
        batched_apply_cmvn_kernel_f32,
    )

    # ---- batched_compute_cmvn_stats (no constexpr) ----
    feat_dim_cs  = 8
    chunk_size_cs = 16
    scf_cs       = 4
    cmn_window_cs = 8
    num_frags_cs = (chunk_size_cs + cmn_window_cs) // scf_cs  # 6
    num_lanes_cs = 2
    num_channels_cs = 2
    ldi_cs   = feat_dim_cs
    stridei_cs = chunk_size_cs * ldi_cs
    lds_cs   = feat_dim_cs * num_frags_cs * 2

    lanes_cs = torch.zeros(num_lanes_cs * 7, dtype=torch.int32, device="cuda")
    lanes_cs[0:7]  = torch.tensor([0, 0, 0, chunk_size_cs, 0, 0, 0], dtype=torch.int32)
    lanes_cs[7:14] = torch.tensor([1, 0, 0, chunk_size_cs, 0, 0, 0], dtype=torch.int32)

    in_cs    = torch.randn(num_lanes_cs, chunk_size_cs, ldi_cs, device="cuda")
    stats_cs = torch.zeros(num_channels_cs * lds_cs, device="cuda")

    batched_compute_cmvn_stats_kernel_f32[(feat_dim_cs, num_lanes_cs)](
        lanes_cs, in_cs.reshape(-1).contiguous(), ldi_cs, stridei_cs,
        stats_cs, lds_cs,
        feat_dim_cs, chunk_size_cs, scf_cs, cmn_window_cs, num_frags_cs, num_lanes_cs,
        BLOCK_FRAMES=128,
    )
    torch.cuda.synchronize()
    ptx_cs, kname_cs, nth_cs = extract_ptx(batched_compute_cmvn_stats_kernel_f32)
    print(f"[AOT] batched_compute_cmvn_stats: kernel={kname_cs}, threads={nth_cs}")

    # ---- batched_apply_cmvn (var_norm=True, mean_norm=True, BLOCK_FEAT=64) ----
    feat_dim_ac  = 64
    chunk_size_ac = 16
    scf_ac       = 4
    cmvn_window_ac = 8
    num_frags_ac = (chunk_size_ac + cmvn_window_ac) // scf_ac  # 6
    num_lanes_ac = 2
    num_channels_ac = 2
    ldi_ac   = feat_dim_ac
    ldo_ac   = feat_dim_ac
    stridei_ac = chunk_size_ac * ldi_ac
    strideo_ac = chunk_size_ac * ldo_ac
    lds_ac   = feat_dim_ac * num_frags_ac * 2

    lanes_ac = torch.zeros(num_lanes_ac * 7, dtype=torch.int32, device="cuda")
    lanes_ac[0:7]  = torch.tensor([0, 0, 0, chunk_size_ac, 0, 0, 0], dtype=torch.int32)
    lanes_ac[7:14] = torch.tensor([1, 0, 0, chunk_size_ac, 0, 0, 0], dtype=torch.int32)

    in_ac    = torch.randn(num_lanes_ac, chunk_size_ac, feat_dim_ac, device="cuda")
    stats_ac = torch.randn(num_channels_ac * lds_ac, device="cuda")
    out_ac   = torch.zeros_like(in_ac)

    batched_apply_cmvn_kernel_f32[(chunk_size_ac, num_lanes_ac)](
        lanes_ac, in_ac.reshape(-1).contiguous(), ldi_ac, stridei_ac,
        stats_ac, lds_ac,
        out_ac.reshape(-1), ldo_ac, strideo_ac,
        cmvn_window_ac, feat_dim_ac, chunk_size_ac, scf_ac, num_frags_ac, num_lanes_ac,
        True, True, BLOCK_FEAT=64,
    )
    torch.cuda.synchronize()
    ptx_ac, kname_ac, nth_ac = extract_ptx(batched_apply_cmvn_kernel_f32)
    print(f"[AOT] batched_apply_cmvn: kernel={kname_ac}, threads={nth_ac}")

    # ---- Write PTX headers ----
    write_ptx_h(OUTPUT_DIR / "triton_batched_compute_cmvn_stats_f32_ptx.h",
                "TRITON_BATCHED_COMPUTE_CMVN_STATS_F32",
                kname_cs, ptx_cs, sm, nth_cs)
    write_ptx_h(OUTPUT_DIR / "triton_batched_apply_cmvn_f32_ptx.h",
                "TRITON_BATCHED_APPLY_CMVN_F32",
                kname_ac, ptx_ac, sm, nth_ac)

    # ---- Combined C header ----
    (OUTPUT_DIR / "triton_batched_cmvn.h").write_text("""\
// AUTO-GENERATED -- DO NOT EDIT
// C/C++ callable interface for Triton batched CMVN kernels.
//
// Constexpr choices baked in:
//   batched_compute_cmvn_stats: (no constexpr params)
//   batched_apply_cmvn        : var_norm=true, mean_norm=true, BLOCK_FEAT=64
//
// LaneDesc is passed as const int32_t* (flat int32 array, 7 ints per lane):
//   [lane*7+0] = channel
//   [lane*7+1] = num_chunk_samples  (unused by these kernels)
//   [lane*7+2] = current_sample     (unused by these kernels)
//   [lane*7+3] = num_chunk_frames
//   [lane*7+4] = current_frame
//   [lane*7+5] = last               (unused by these kernels)
//   [lane*7+6] = first              (unused by these kernels)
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
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void triton_batched_compute_cmvn_stats_f32_init(void);
void triton_batched_compute_cmvn_stats_f32(
    const int32_t* lanes_data,
    const float* in_data, int ldi, int stridei,
    float* stats_data, int lds,
    int feat_dim, int chunk_size, int stats_coarsening_factor,
    int cmn_window, int num_fragments, int num_lanes,
    CUstream stream);

void triton_batched_apply_cmvn_f32_init(void);
void triton_batched_apply_cmvn_f32(
    const int32_t* lanes_data,
    const float* in_data, int ldi, int stridei,
    const float* stats_data, int lds,
    float* out_data, int ldo, int strideo,
    int cmvn_window, int feat_dim, int chunk_size,
    int stats_coarsening_factor, int num_fragments, int num_lanes,
    CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif
""")
    print(f"[AOT] Written: {OUTPUT_DIR}/triton_batched_cmvn.h")

    # ---- Combined .cc launcher ----
    cs_var = ptx_var("BATCHED_COMPUTE_CMVN_STATS_F32")
    ac_var = ptx_var("BATCHED_APPLY_CMVN_F32")

    cc_content = f"""\
// AUTO-GENERATED -- DO NOT EDIT
#include "triton_batched_cmvn.h"
#include "triton_batched_compute_cmvn_stats_f32_ptx.h"
#include "triton_batched_apply_cmvn_f32_ptx.h"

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

{launcher_compute_cmvn_stats("triton_batched_compute_cmvn_stats_f32", cs_var,
                              "TRITON_BATCHED_COMPUTE_CMVN_STATS_F32_KERNEL_NAME", nth_cs)}

{launcher_apply_cmvn("triton_batched_apply_cmvn_f32", ac_var,
                     "TRITON_BATCHED_APPLY_CMVN_F32_KERNEL_NAME", nth_ac)}
"""
    (OUTPUT_DIR / "triton_batched_cmvn.cc").write_text(cc_content)
    print(f"[AOT] Written: {OUTPUT_DIR}/triton_batched_cmvn.cc")
    print("\n[AOT] Done.")


if __name__ == "__main__":
    main()
