#!/usr/bin/env python3
"""
AOT compiler for CMVN (Cepstral Mean and Variance Normalization) Triton kernels.

Generated files in generated/cudafeat/:
  triton_compute_cmvn_stats_f32_ptx.h
  triton_apply_cmvn_f32_ptx.h
  triton_apply_cmvn_batched_f32_ptx.h
  triton_cmvn.h       - combined C header
  triton_cmvn.cc      - CUDA Driver API launcher

C function signatures:
  void triton_compute_cmvn_stats_f32(const float* data, float* stats,
                                      int num_frames, int feat_dim,
                                      int ldd, int lds,
                                      CUstream stream);
  void triton_apply_cmvn_f32(const float* feat_in, const float* stats,
                               const float* global_stats,
                               const float* speaker_stats,
                               float* feat_out,
                               int cmvn_window, int var_norm, int mean_norm,
                               int num_rows, int num_cols,
                               int global_frames, int speaker_frames,
                               int ldi, int lds, int ldg, int ldss, int ldo,
                               CUstream stream);
  void triton_apply_cmvn_batched_f32(const float* in_data, const float* stats,
                                      float* out_data,
                                      int cmvn_window,
                                      int num_lanes, int num_frames, int feat_dim,
                                      int ldi, int lds, int ldo,
                                      int batch_stride_i, int batch_stride_s,
                                      int batch_stride_o,
                                      CUstream stream);

Note:
  apply_cmvn kernels compiled with var_norm=1, mean_norm=1.
  Dispatch must ensure normalize_variance=true AND normalize_mean=true.
  global_stats/speaker_stats pointers are safe to pass as dummy (e.g. feat_in)
  when global_frames=0 / speaker_frames=0 — the kernel never dereferences them.

Usage:
  python aot/compile_cmvn.py [--sm SM]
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

BLOCK = 64   # BLOCK constexpr for apply_cmvn kernels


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


def launcher_stats(fn, ptx_v, kname_macro, nthreads):
    """compute_cmvn_stats: 2 ptrs + 4 ints. Grid: (feat_dim,)."""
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
    const float* data, float* stats,
    int num_frames, int feat_dim,
    int ldd, int lds,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&data;
  void* _a1 = (void*)&stats;
  void* _a2 = (void*)&num_frames;
  void* _a3 = (void*)&feat_dim;
  void* _a4 = (void*)&ldd;
  void* _a5 = (void*)&lds;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5}};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)feat_dim, 1, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def launcher_apply(fn, ptx_v, kname_macro, nthreads):
    """apply_cmvn: 5 ptrs + 10 ints (var_norm/mean_norm are tl.constexpr, not in PTX). Grid: (num_rows,)."""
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
    const float* feat_in, const float* stats,
    const float* global_stats, const float* speaker_stats,
    float* feat_out,
    int cmvn_window,
    int num_rows, int num_cols,
    int global_frames, int speaker_frames,
    int ldi, int lds, int ldg, int ldss, int ldo,
    CUstream stream)
{{
  {fn}_init();
  void* _a0  = (void*)&feat_in;
  void* _a1  = (void*)&stats;
  void* _a2  = (void*)&global_stats;
  void* _a3  = (void*)&speaker_stats;
  void* _a4  = (void*)&feat_out;
  void* _a5  = (void*)&cmvn_window;
  void* _a6  = (void*)&num_rows;
  void* _a7  = (void*)&num_cols;
  void* _a8  = (void*)&global_frames;
  void* _a9  = (void*)&speaker_frames;
  void* _a10 = (void*)&ldi;
  void* _a11 = (void*)&lds;
  void* _a12 = (void*)&ldg;
  void* _a13 = (void*)&ldss;
  void* _a14 = (void*)&ldo;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5,
                    _a6, _a7, _a8, _a9, _a10, _a11, _a12, _a13, _a14}};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)num_rows, 1, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def launcher_apply_batched(fn, ptx_v, kname_macro, nthreads):
    """apply_cmvn_batched: 3 ptrs + 10 ints (incl num_lanes).
    var_norm=1, mean_norm=1 baked in as tl.constexpr. Grid: (num_frames, num_lanes)."""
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
    const float* in_data, const float* stats, float* out_data,
    int cmvn_window,
    int num_lanes, int num_frames, int feat_dim,
    int ldi, int lds, int ldo,
    int batch_stride_i, int batch_stride_s, int batch_stride_o,
    CUstream stream)
{{
  {fn}_init();
  void* _a0  = (void*)&in_data;
  void* _a1  = (void*)&stats;
  void* _a2  = (void*)&out_data;
  void* _a3  = (void*)&cmvn_window;
  void* _a4  = (void*)&num_lanes;
  void* _a5  = (void*)&num_frames;
  void* _a6  = (void*)&feat_dim;
  void* _a7  = (void*)&ldi;
  void* _a8  = (void*)&lds;
  void* _a9  = (void*)&ldo;
  void* _a10 = (void*)&batch_stride_i;
  void* _a11 = (void*)&batch_stride_s;
  void* _a12 = (void*)&batch_stride_o;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6,
                    _a7, _a8, _a9, _a10, _a11, _a12}};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)num_frames, (unsigned)num_lanes, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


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

    from kernels.cudafeat.cmvn import (
        compute_cmvn_stats_kernel,
        apply_cmvn_kernel,
        apply_cmvn_batched_kernel,
    )

    num_frames = 64
    feat_dim   = 40
    ldd = feat_dim
    lds = feat_dim * 2  # 2 floats per feature: sum + sum^2
    data  = torch.randn(num_frames, feat_dim, device="cuda", dtype=torch.float32)
    stats = torch.zeros(num_frames, feat_dim * 2, device="cuda", dtype=torch.float32)

    # ---- warm up compute_cmvn_stats ----
    compute_cmvn_stats_kernel[(feat_dim,)](
        data, stats, num_frames, feat_dim, ldd, lds,
        BLOCK_FRAMES=256)
    torch.cuda.synchronize()
    ptx_cs, kname_cs, nthreads_cs = extract_ptx(compute_cmvn_stats_kernel)
    print(f"[AOT] compute_cmvn_stats: kernel={kname_cs}, threads={nthreads_cs}")

    # ---- warm up apply_cmvn (var_norm=1, mean_norm=1, no global/speaker smoothing) ----
    # data serves as safe dummy for global/speaker stats (never accessed when frames==0)
    feat_out = torch.zeros_like(data)
    cmvn_window = 600
    apply_cmvn_kernel[(num_frames,)](
        data, stats, data, data, feat_out,
        cmvn_window, 1, 1,
        num_frames, feat_dim,
        0, 0,
        ldd, lds, ldd, ldd, ldd,
        BLOCK=BLOCK)
    torch.cuda.synchronize()
    ptx_ac, kname_ac, nthreads_ac = extract_ptx(apply_cmvn_kernel)
    print(f"[AOT] apply_cmvn:         kernel={kname_ac}, threads={nthreads_ac}")

    # ---- warm up apply_cmvn_batched (var_norm=1, mean_norm=1) ----
    num_lanes      = 4
    batch_stride_i = num_frames * ldd
    batch_stride_s = num_frames * lds
    batch_stride_o = num_frames * ldd
    in_data_b  = torch.randn(num_lanes * num_frames, feat_dim,
                              device="cuda", dtype=torch.float32)
    stats_b    = torch.zeros(num_lanes * num_frames, feat_dim * 2,
                              device="cuda", dtype=torch.float32)
    out_data_b = torch.zeros(num_lanes * num_frames, feat_dim,
                              device="cuda", dtype=torch.float32)
    apply_cmvn_batched_kernel[(num_frames, num_lanes)](
        in_data_b, stats_b, out_data_b,
        cmvn_window, 1, 1,    # var_norm=1, mean_norm=1 (constexpr baked in)
        num_lanes, num_frames, feat_dim,
        ldd, lds, ldd,
        batch_stride_i, batch_stride_s, batch_stride_o,
        BLOCK=BLOCK)
    torch.cuda.synchronize()
    ptx_acb, kname_acb, nthreads_acb = extract_ptx(apply_cmvn_batched_kernel)
    print(f"[AOT] apply_cmvn_batched: kernel={kname_acb}, threads={nthreads_acb}")

    # ---- Write PTX headers ----
    write_ptx_h(OUTPUT_DIR / "triton_compute_cmvn_stats_f32_ptx.h",
                "TRITON_COMPUTE_CMVN_STATS_F32", kname_cs, ptx_cs, sm, nthreads_cs)
    write_ptx_h(OUTPUT_DIR / "triton_apply_cmvn_f32_ptx.h",
                "TRITON_APPLY_CMVN_F32", kname_ac, ptx_ac, sm, nthreads_ac)
    write_ptx_h(OUTPUT_DIR / "triton_apply_cmvn_batched_f32_ptx.h",
                "TRITON_APPLY_CMVN_BATCHED_F32", kname_acb, ptx_acb, sm, nthreads_acb)

    # ---- Combined C header ----
    (OUTPUT_DIR / "triton_cmvn.h").write_text("""\
// AUTO-GENERATED -- DO NOT EDIT
// C/C++ callable interface for Triton CMVN kernels.
// apply_cmvn kernels compiled with var_norm=1, mean_norm=1.
// Dispatch must ensure normalize_variance=true AND normalize_mean=true.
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

void triton_compute_cmvn_stats_f32_init(void);
void triton_compute_cmvn_stats_f32(const float* data, float* stats,
                                    int num_frames, int feat_dim,
                                    int ldd, int lds,
                                    CUstream stream);

void triton_apply_cmvn_f32_init(void);
void triton_apply_cmvn_f32(const float* feat_in, const float* stats,
                             const float* global_stats,
                             const float* speaker_stats,
                             float* feat_out,
                             int cmvn_window,
                             int num_rows, int num_cols,
                             int global_frames, int speaker_frames,
                             int ldi, int lds, int ldg, int ldss, int ldo,
                             CUstream stream);

void triton_apply_cmvn_batched_f32_init(void);
void triton_apply_cmvn_batched_f32(const float* in_data, const float* stats,
                                    float* out_data,
                                    int cmvn_window,
                                    int num_lanes, int num_frames, int feat_dim,
                                    int ldi, int lds, int ldo,
                                    int batch_stride_i, int batch_stride_s,
                                    int batch_stride_o,
                                    CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif
""")
    print(f"[AOT] Written: {OUTPUT_DIR}/triton_cmvn.h")

    # ---- Combined .cc launcher ----
    cs_var  = ptx_var("COMPUTE_CMVN_STATS_F32")
    ac_var  = ptx_var("APPLY_CMVN_F32")
    acb_var = ptx_var("APPLY_CMVN_BATCHED_F32")

    cc_content = f"""\
// AUTO-GENERATED -- DO NOT EDIT
#include "triton_cmvn.h"
#include "triton_compute_cmvn_stats_f32_ptx.h"
#include "triton_apply_cmvn_f32_ptx.h"
#include "triton_apply_cmvn_batched_f32_ptx.h"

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

{launcher_stats("triton_compute_cmvn_stats_f32", cs_var,
               "TRITON_COMPUTE_CMVN_STATS_F32_KERNEL_NAME", nthreads_cs)}

{launcher_apply("triton_apply_cmvn_f32", ac_var,
               "TRITON_APPLY_CMVN_F32_KERNEL_NAME", nthreads_ac)}

{launcher_apply_batched("triton_apply_cmvn_batched_f32", acb_var,
                        "TRITON_APPLY_CMVN_BATCHED_F32_KERNEL_NAME", nthreads_acb)}
"""
    (OUTPUT_DIR / "triton_cmvn.cc").write_text(cc_content)
    print(f"[AOT] Written: {OUTPUT_DIR}/triton_cmvn.cc")
    print("\n[AOT] Done.")


if __name__ == "__main__":
    main()
