#!/usr/bin/env python3
"""
AOT compiler for gradient Triton kernels (A4).

Generated files in generated/cudamatrix/:
  triton_diff_group_pnorm_f32_ptx.h     - PTX for diff_group_pnorm
  triton_diff_normalize_per_row_f32_ptx.h - PTX for diff_normalize_per_row
  triton_grad_ops.h                      - combined C header
  triton_grad_ops.cc                     - CUDA Driver API launcher

C function signatures:
  void triton_diff_group_pnorm_f32(
      float* id, const float* iv, const float* ov, const float* od,
      int rows, int cols,
      int id_stride, int iv_stride, int ov_stride, int od_stride,
      int group_size, float power,
      CUstream stream);

  void triton_diff_normalize_per_row_f32(
      float* id, const float* iv, const float* od,
      int rows, int cols,
      int id_stride, int iv_stride, int od_stride,
      float target_rms, int add_log_stddev, int in_place,
      CUstream stream);

Usage:
  python aot/compile_grad_ops.py [--sm SM]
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

# Tile sizes (must match values used in unit/integration tests)
BLOCK_M_GP = 16   # diff_group_pnorm: tile rows
BLOCK_N_GP = 16   # diff_group_pnorm: tile cols
BLOCK_N_NR = 256  # diff_normalize_per_row: 1-D block covers one full row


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
    shared_mem = getattr(getattr(compiled, 'metadata', None), 'shared', 0)
    return ptx, kname, num_warps * 32, shared_mem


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
    """'DIFF_GROUP_PNORM_F32' -> 'kDiffGroupPnormF32PTX'"""
    return "k" + "".join(w.title() for w in macro_suffix.split("_")) + "PTX"


# ---------------------------------------------------------------------------
# Launcher code generators
# ---------------------------------------------------------------------------

def launcher_diff_group_pnorm(fn, ptx_v, kname_macro, nthreads, shared_mem):
    """
    diff_group_pnorm: 4 ptrs + 6 ints + 1 float + 2 ints (strides) + group_size.
    Grid: (cdiv(cols, BLOCK_N), cdiv(rows, BLOCK_M), 1)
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
    float* id, const float* iv, const float* ov, const float* od,
    int rows, int cols,
    int id_stride, int iv_stride, int ov_stride, int od_stride,
    int group_size, float power,
    CUstream stream)
{{
  {fn}_init();
  void* _a0  = (void*)&id;
  void* _a1  = (void*)&iv;
  void* _a2  = (void*)&ov;
  void* _a3  = (void*)&od;
  void* _a4  = (void*)&rows;
  void* _a5  = (void*)&cols;
  void* _a6  = (void*)&id_stride;
  void* _a7  = (void*)&iv_stride;
  void* _a8  = (void*)&ov_stride;
  void* _a9  = (void*)&od_stride;
  void* _a10 = (void*)&group_size;
  void* _a11 = (void*)&power;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5,
                   _a6, _a7, _a8, _a9, _a10, _a11}};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)((cols + {BLOCK_N_GP - 1}) / {BLOCK_N_GP}),
    (unsigned)((rows + {BLOCK_M_GP - 1}) / {BLOCK_M_GP}), 1,
    {nthreads}, 1, 1, {shared_mem}, stream, _args, nullptr));
}}"""


def launcher_diff_normalize_per_row(fn, ptx_v, kname_macro, nthreads, shared_mem):
    """
    diff_normalize_per_row: 3 ptrs + 5 ints + 1 float + 2 ints (flags).
    Grid: (rows, 1, 1)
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
    float* id, const float* iv, const float* od,
    int rows, int cols,
    int id_stride, int iv_stride, int od_stride,
    float target_rms, int add_log_stddev, int in_place,
    CUstream stream)
{{
  {fn}_init();
  void* _a0  = (void*)&id;
  void* _a1  = (void*)&iv;
  void* _a2  = (void*)&od;
  void* _a3  = (void*)&rows;
  void* _a4  = (void*)&cols;
  void* _a5  = (void*)&id_stride;
  void* _a6  = (void*)&iv_stride;
  void* _a7  = (void*)&od_stride;
  void* _a8  = (void*)&target_rms;
  void* _a9  = (void*)&add_log_stddev;
  void* _a10 = (void*)&in_place;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5,
                   _a6, _a7, _a8, _a9, _a10}};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)rows, 1, 1,
    {nthreads}, 1, 1, {shared_mem}, stream, _args, nullptr));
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

    from kernels.cudamatrix.grad_ops import (
        diff_group_pnorm_kernel_f32,
        diff_normalize_per_row_kernel_f32,
    )

    # ---- warm up diff_group_pnorm ----
    rows_gp, cols_gp, gs = 16, 16, 4
    num_groups = cols_gp // gs
    iv_gp  = torch.randn(rows_gp, cols_gp, device="cuda", dtype=torch.float32)
    ov_gp  = torch.zeros(rows_gp, num_groups, device="cuda", dtype=torch.float32)
    od_gp  = torch.randn(rows_gp, num_groups, device="cuda", dtype=torch.float32)
    id_gp  = torch.zeros_like(iv_gp)
    grid_gp = (
        (cols_gp + BLOCK_N_GP - 1) // BLOCK_N_GP,
        (rows_gp + BLOCK_M_GP - 1) // BLOCK_M_GP,
    )
    diff_group_pnorm_kernel_f32[grid_gp](
        id_gp, iv_gp, ov_gp, od_gp,
        rows_gp, cols_gp,
        id_gp.stride(0), iv_gp.stride(0), ov_gp.stride(0), od_gp.stride(0),
        gs, 2.0,
        BLOCK_M=BLOCK_M_GP, BLOCK_N=BLOCK_N_GP,
    )
    torch.cuda.synchronize()
    ptx_gp, kname_gp, nthreads_gp, shared_gp = extract_ptx(diff_group_pnorm_kernel_f32)
    print(f"[AOT] diff_group_pnorm:        kernel={kname_gp}, threads={nthreads_gp}, shared={shared_gp}")

    # ---- warm up diff_normalize_per_row ----
    rows_nr, cols_nr = 8, 256
    iv_nr   = torch.randn(rows_nr, cols_nr, device="cuda", dtype=torch.float32)
    od_nr   = torch.randn(rows_nr, cols_nr, device="cuda", dtype=torch.float32)
    id_nr   = torch.randn(rows_nr, cols_nr, device="cuda", dtype=torch.float32)
    grid_nr = (rows_nr,)
    diff_normalize_per_row_kernel_f32[grid_nr](
        id_nr, iv_nr, od_nr,
        rows_nr, cols_nr,
        id_nr.stride(0), iv_nr.stride(0), od_nr.stride(0),
        1.0, 0, 0,
        BLOCK_N=BLOCK_N_NR,
    )
    torch.cuda.synchronize()
    ptx_nr, kname_nr, nthreads_nr, shared_nr = extract_ptx(diff_normalize_per_row_kernel_f32)
    print(f"[AOT] diff_normalize_per_row:  kernel={kname_nr}, threads={nthreads_nr}, shared={shared_nr}")

    # ---- Write PTX headers ----
    write_ptx_h(OUTPUT_DIR / "triton_diff_group_pnorm_f32_ptx.h",
                "TRITON_DIFF_GROUP_PNORM_F32",
                kname_gp, ptx_gp, sm, nthreads_gp)
    write_ptx_h(OUTPUT_DIR / "triton_diff_normalize_per_row_f32_ptx.h",
                "TRITON_DIFF_NORMALIZE_PER_ROW_F32",
                kname_nr, ptx_nr, sm, nthreads_nr)

    # ---- Combined C header ----
    (OUTPUT_DIR / "triton_grad_ops.h").write_text("""\
// AUTO-GENERATED -- DO NOT EDIT
// C/C++ callable interface for Triton grad_ops kernels (A4).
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

void triton_diff_group_pnorm_f32_init(void);
void triton_diff_group_pnorm_f32(
    float* id, const float* iv, const float* ov, const float* od,
    int rows, int cols,
    int id_stride, int iv_stride, int ov_stride, int od_stride,
    int group_size, float power,
    CUstream stream);

void triton_diff_normalize_per_row_f32_init(void);
void triton_diff_normalize_per_row_f32(
    float* id, const float* iv, const float* od,
    int rows, int cols,
    int id_stride, int iv_stride, int od_stride,
    float target_rms, int add_log_stddev, int in_place,
    CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif
""")
    print(f"[AOT] Written: {OUTPUT_DIR}/triton_grad_ops.h")

    # ---- Combined .cc launcher ----
    gp_var = ptx_var("DIFF_GROUP_PNORM_F32")
    nr_var = ptx_var("DIFF_NORMALIZE_PER_ROW_F32")

    cc_content = f"""\
// AUTO-GENERATED -- DO NOT EDIT
#include "triton_grad_ops.h"
#include "triton_diff_group_pnorm_f32_ptx.h"
#include "triton_diff_normalize_per_row_f32_ptx.h"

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

{launcher_diff_group_pnorm("triton_diff_group_pnorm_f32", gp_var,
                            "TRITON_DIFF_GROUP_PNORM_F32_KERNEL_NAME", nthreads_gp, shared_gp)}

{launcher_diff_normalize_per_row("triton_diff_normalize_per_row_f32", nr_var,
                                  "TRITON_DIFF_NORMALIZE_PER_ROW_F32_KERNEL_NAME", nthreads_nr, shared_nr)}
"""
    (OUTPUT_DIR / "triton_grad_ops.cc").write_text(cc_content)
    print(f"[AOT] Written: {OUTPUT_DIR}/triton_grad_ops.cc")
    print("\n[AOT] Done.")


if __name__ == "__main__":
    main()
