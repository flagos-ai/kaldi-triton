#!/usr/bin/env python3
"""
AOT compiler for softmax / log-softmax / diff-softmax / normalize-per-row
Triton kernels.

Generated files in generated/cudamatrix/:
  triton_softmax_f32_ptx.h
  triton_log_softmax_f32_ptx.h
  triton_diff_softmax_f32_ptx.h
  triton_diff_log_softmax_f32_ptx.h
  triton_normalize_per_row_f32_ptx.h
  triton_softmax.h       - combined C header
  triton_softmax.cc      - CUDA Driver API launcher

C function signatures:
  void triton_softmax_f32(float* out, const float* inp,
                          int rows, int cols,
                          int in_stride, int out_stride,
                          CUstream stream);
  void triton_log_softmax_f32(float* out, const float* inp,
                              int rows, int cols,
                              int in_stride, int out_stride,
                              CUstream stream);
  void triton_diff_softmax_f32(float* out, const float* value,
                               const float* diff,
                               int rows, int cols,
                               int val_stride, int diff_stride, int out_stride,
                               CUstream stream);
  void triton_diff_log_softmax_f32(float* in_deriv,
                                   const float* out_value,
                                   const float* out_deriv,
                                   int rows, int cols,
                                   int outval_stride, int outderiv_stride,
                                   int inderiv_stride,
                                   CUstream stream);
  void triton_normalize_per_row_f32(float* out, const float* inp,
                                    int rows, int cols,
                                    int in_stride, int out_stride,
                                    float target_rms, int add_log_stddev,
                                    CUstream stream);

Usage:
  python aot/compile_softmax.py [--sm SM]
"""

import argparse
import sys
import re
from pathlib import Path

TRITON_ROOT = Path(__file__).resolve().parents[2]
ROOT = TRITON_ROOT
sys.path.insert(0, str(TRITON_ROOT))

import torch

OUTPUT_DIR = ROOT / "generated" / "cudamatrix"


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
    return ptx, kname, num_warps * 32, int(compiled.metadata.shared)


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

    from kernels.cudamatrix.softmax_norm import (
        softmax_kernel_f32, log_softmax_kernel_f32,
        diff_softmax_kernel_f32, diff_log_softmax_kernel_f32,
        normalize_per_row_kernel_f32,
    )

    rows, cols = 64, 64
    inp  = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
    out  = torch.zeros_like(inp)
    diff = torch.randn(rows, cols, device="cuda", dtype=torch.float32)

    # warm up softmax
    softmax_kernel_f32[(rows,)](out, inp, rows, cols, cols, cols, BLOCK_N=64)
    torch.cuda.synchronize()
    ptx_s, kname_s, nthreads_s, shared_s = extract_ptx(softmax_kernel_f32)
    print(f"[AOT] softmax: kernel={kname_s}, threads={nthreads_s}, shared={shared_s}")

    # warm up log_softmax
    log_softmax_kernel_f32[(rows,)](out, inp, rows, cols, cols, cols, BLOCK_N=64)
    torch.cuda.synchronize()
    ptx_ls, kname_ls, nthreads_ls, shared_ls = extract_ptx(log_softmax_kernel_f32)
    print(f"[AOT] log_softmax: kernel={kname_ls}, threads={nthreads_ls}, shared={shared_ls}")

    # warm up diff_softmax
    diff_softmax_kernel_f32[(rows,)](out, inp, diff, rows, cols,
                                     cols, cols, cols, BLOCK_N=64)
    torch.cuda.synchronize()
    ptx_ds, kname_ds, nthreads_ds, shared_ds = extract_ptx(diff_softmax_kernel_f32)
    print(f"[AOT] diff_softmax: kernel={kname_ds}, threads={nthreads_ds}, shared={shared_ds}")

    # warm up diff_log_softmax
    diff_log_softmax_kernel_f32[(rows,)](out, inp, diff, rows, cols,
                                         cols, cols, cols, BLOCK_N=64)
    torch.cuda.synchronize()
    ptx_dls, kname_dls, nthreads_dls, shared_dls = extract_ptx(diff_log_softmax_kernel_f32)
    print(f"[AOT] diff_log_softmax: kernel={kname_dls}, threads={nthreads_dls}, shared={shared_dls}")

    # warm up normalize_per_row
    normalize_per_row_kernel_f32[(rows,)](out, inp, rows, cols, cols, cols,
                                           1.0, 0, BLOCK_N=64)
    torch.cuda.synchronize()
    ptx_npr, kname_npr, nthreads_npr, shared_npr = extract_ptx(normalize_per_row_kernel_f32)
    print(f"[AOT] normalize_per_row: kernel={kname_npr}, threads={nthreads_npr}, shared={shared_npr}")

    write_ptx_h(OUTPUT_DIR / "triton_softmax_f32_ptx.h",
                "TRITON_SOFTMAX_F32", kname_s, ptx_s, sm, nthreads_s)
    write_ptx_h(OUTPUT_DIR / "triton_log_softmax_f32_ptx.h",
                "TRITON_LOG_SOFTMAX_F32", kname_ls, ptx_ls, sm, nthreads_ls)
    write_ptx_h(OUTPUT_DIR / "triton_diff_softmax_f32_ptx.h",
                "TRITON_DIFF_SOFTMAX_F32", kname_ds, ptx_ds, sm, nthreads_ds)
    write_ptx_h(OUTPUT_DIR / "triton_diff_log_softmax_f32_ptx.h",
                "TRITON_DIFF_LOG_SOFTMAX_F32", kname_dls, ptx_dls, sm, nthreads_dls)
    write_ptx_h(OUTPUT_DIR / "triton_normalize_per_row_f32_ptx.h",
                "TRITON_NORMALIZE_PER_ROW_F32", kname_npr, ptx_npr, sm, nthreads_npr)

    # --- Combined header ---
    (OUTPUT_DIR / "triton_softmax.h").write_text("""\
// AUTO-GENERATED -- DO NOT EDIT
// C/C++ callable interface for Triton softmax kernels.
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

void triton_softmax_f32_init(void);
void triton_softmax_f32(float* out, const float* inp,
                        int rows, int cols,
                        int in_stride, int out_stride,
                        CUstream stream);

void triton_log_softmax_f32_init(void);
void triton_log_softmax_f32(float* out, const float* inp,
                            int rows, int cols,
                            int in_stride, int out_stride,
                            CUstream stream);

void triton_diff_softmax_f32_init(void);
void triton_diff_softmax_f32(float* out, const float* value,
                             const float* diff,
                             int rows, int cols,
                             int val_stride, int diff_stride, int out_stride,
                             CUstream stream);

void triton_diff_log_softmax_f32_init(void);
void triton_diff_log_softmax_f32(float* in_deriv,
                                  const float* out_value,
                                  const float* out_deriv,
                                  int rows, int cols,
                                  int outval_stride, int outderiv_stride,
                                  int inderiv_stride,
                                  CUstream stream);

void triton_normalize_per_row_f32_init(void);
void triton_normalize_per_row_f32(float* out, const float* inp,
                                   int rows, int cols,
                                   int in_stride, int out_stride,
                                   float target_rms, int add_log_stddev,
                                   CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif
""")
    print(f"[AOT] Written: {OUTPUT_DIR}/triton_softmax.h")

    # --- Combined launcher ---
    def launcher(fn, ptx_var, kname_macro, nthreads, shared):
        return f"""\
static CUmodule   g_{fn}_module   = nullptr;
static CUfunction g_{fn}_function = nullptr;
static std::once_flag g_{fn}_once;

extern "C" void {fn}_init(void) {{
  std::call_once(g_{fn}_once, []() {{
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_{fn}_module, {ptx_var}));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_{fn}_function, g_{fn}_module,
                                      {kname_macro}));
  }});
}}

extern "C" void {fn}(
    float* out, const float* inp,
    int rows, int cols,
    int in_stride, int out_stride,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&out;
  void* _a1 = (void*)&inp;
  void* _a2 = (void*)&rows;
  void* _a3 = (void*)&cols;
  void* _a4 = (void*)&in_stride;
  void* _a5 = (void*)&out_stride;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5}};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)rows, 1, 1,
    {nthreads}, 1, 1, {shared}, stream, _args, nullptr));
}}"""

    def ptx_var(macro_suffix):
        return "k" + "".join(w.title() for w in macro_suffix.split("_")) + "PTX"

    def launcher3(fn, ptx_v, kname_macro, nthreads, shared):
        """Launcher for diff_softmax: 3 ptrs + 5 ints."""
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
    float* out, const float* value, const float* diff,
    int rows, int cols,
    int val_stride, int diff_stride, int out_stride,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&out;
  void* _a1 = (void*)&value;
  void* _a2 = (void*)&diff;
  void* _a3 = (void*)&rows;
  void* _a4 = (void*)&cols;
  void* _a5 = (void*)&val_stride;
  void* _a6 = (void*)&diff_stride;
  void* _a7 = (void*)&out_stride;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7}};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)rows, 1, 1,
    {nthreads}, 1, 1, {shared}, stream, _args, nullptr));
}}"""

    def launcher_dls(fn, ptx_v, kname_macro, nthreads, shared):
        """Launcher for diff_log_softmax: 3 ptrs + 5 ints."""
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
    float* in_deriv, const float* out_value, const float* out_deriv,
    int rows, int cols,
    int outval_stride, int outderiv_stride, int inderiv_stride,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&in_deriv;
  void* _a1 = (void*)&out_value;
  void* _a2 = (void*)&out_deriv;
  void* _a3 = (void*)&rows;
  void* _a4 = (void*)&cols;
  void* _a5 = (void*)&outval_stride;
  void* _a6 = (void*)&outderiv_stride;
  void* _a7 = (void*)&inderiv_stride;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7}};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)rows, 1, 1,
    {nthreads}, 1, 1, {shared}, stream, _args, nullptr));
}}"""

    def launcher_npr(fn, ptx_v, kname_macro, nthreads, shared):
        """Launcher for normalize_per_row: 2 ptrs + 4 ints + 1 float + 1 int."""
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
    float* out, const float* inp,
    int rows, int cols,
    int in_stride, int out_stride,
    float target_rms, int add_log_stddev,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&out;
  void* _a1 = (void*)&inp;
  void* _a2 = (void*)&rows;
  void* _a3 = (void*)&cols;
  void* _a4 = (void*)&in_stride;
  void* _a5 = (void*)&out_stride;
  void* _a6 = (void*)&target_rms;
  void* _a7 = (void*)&add_log_stddev;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7}};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)rows, 1, 1,
    {nthreads}, 1, 1, {shared}, stream, _args, nullptr));
}}"""

    sfx_var   = ptx_var("SOFTMAX_F32")
    lsfx_var  = ptx_var("LOG_SOFTMAX_F32")
    ds_var    = ptx_var("DIFF_SOFTMAX_F32")
    dls_var   = ptx_var("DIFF_LOG_SOFTMAX_F32")
    npr_var   = ptx_var("NORMALIZE_PER_ROW_F32")

    cc_content = f"""\
// AUTO-GENERATED -- DO NOT EDIT
#include "triton_softmax.h"
#include "triton_softmax_f32_ptx.h"
#include "triton_log_softmax_f32_ptx.h"
#include "triton_diff_softmax_f32_ptx.h"
#include "triton_diff_log_softmax_f32_ptx.h"
#include "triton_normalize_per_row_f32_ptx.h"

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

{launcher("triton_softmax_f32", sfx_var,
          "TRITON_SOFTMAX_F32_KERNEL_NAME", nthreads_s, shared_s)}

{launcher("triton_log_softmax_f32", lsfx_var,
          "TRITON_LOG_SOFTMAX_F32_KERNEL_NAME", nthreads_ls, shared_ls)}

{launcher3("triton_diff_softmax_f32", ds_var,
           "TRITON_DIFF_SOFTMAX_F32_KERNEL_NAME", nthreads_ds, shared_ds)}

{launcher_dls("triton_diff_log_softmax_f32", dls_var,
              "TRITON_DIFF_LOG_SOFTMAX_F32_KERNEL_NAME", nthreads_dls, shared_dls)}

{launcher_npr("triton_normalize_per_row_f32", npr_var,
              "TRITON_NORMALIZE_PER_ROW_F32_KERNEL_NAME", nthreads_npr, shared_npr)}
"""
    (OUTPUT_DIR / "triton_softmax.cc").write_text(cc_content)
    print(f"[AOT] Written: {OUTPUT_DIR}/triton_softmax.cc")
    print("\n[AOT] Done.")


if __name__ == "__main__":
    main()
