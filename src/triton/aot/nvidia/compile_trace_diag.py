#!/usr/bin/env python3
"""
AOT compiler for trace and diagonal Triton kernels.

Generated files in generated/cudamatrix/:
  triton_trace_mat_mat_trans_f32_ptx.h
  triton_trace_mat_mat_f32_ptx.h
  triton_add_diag_mat_mat_MNT_f32_ptx.h
  triton_add_diag_mat_mat_MTN_f32_ptx.h
  triton_add_diag_mat_mat_MN_f32_ptx.h
  triton_set_diag_f32_ptx.h
  triton_set_diag_packed_f32_ptx.h
  triton_add_diag_packed_f32_ptx.h
  triton_scale_diag_packed_f32_ptx.h
  triton_vec_copy_diag_from_packed_f32_ptx.h
  triton_trace_diag.h       - combined C header
  triton_trace_diag.cc      - CUDA Driver API launchers

C function signatures:
  void triton_trace_mat_mat_trans_f32(float* result, const float* A,
                                       const float* B,
                                       int rows, int cols,
                                       int A_stride, int B_stride,
                                       CUstream stream);
  void triton_trace_mat_mat_f32(float* result, const float* A,
                                 const float* B,
                                 int A_rows, int A_cols,
                                 int A_stride, int B_stride,
                                 CUstream stream);
  void triton_add_diag_mat_mat_MNT_f32(float* v, const float* M,
                                        const float* N,
                                        float alpha, float beta,
                                        int rows, int cols,
                                        int M_stride, int N_stride,
                                        CUstream stream);
  void triton_add_diag_mat_mat_MTN_f32(float* v, const float* M,
                                        const float* N,
                                        float alpha, float beta,
                                        int cols, int rows,
                                        int M_stride, int N_stride,
                                        CUstream stream);
  void triton_add_diag_mat_mat_MN_f32(float* v, const float* M,
                                       const float* N,
                                       float alpha, float beta,
                                       int cols, int rows,
                                       int M_stride, int N_stride,
                                       CUstream stream);
  void triton_set_diag_f32(float* mat, float value,
                            int rows, int cols, int stride,
                            CUstream stream);
  void triton_set_diag_packed_f32(float* mat, float value,
                                   int dim, CUstream stream);
  void triton_add_diag_packed_f32(float* mat, float value,
                                   int dim, CUstream stream);
  void triton_scale_diag_packed_f32(float* mat, float value,
                                     int dim, CUstream stream);
  void triton_vec_copy_diag_from_packed_f32(float* dst, const float* src,
                                             int dim, CUstream stream);

Usage:
  python aot/compile_trace_diag.py [--sm SM]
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

# Fixed tile sizes used at AOT compile time (constexpr in JIT).
BLOCK_M   = 16
BLOCK_N   = 16
BLOCK_K   = 128
BLOCK_D   = 64   # for 1-D diagonal kernels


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
    meta = getattr(compiled, 'metadata', None)
    num_warps = getattr(meta, 'num_warps', 4)
    shared = getattr(meta, 'shared', 0)
    return ptx, kname, num_warps * 32, shared


def write_ptx_h(out_path, macro, kname, ptx, sm, nthreads, shared):
    esc = ptx.replace("\\", "\\\\").replace('"', '\\"').replace("\n", '\\n"\n    "')
    parts = macro.replace("TRITON_", "").split("_")
    var = "k" + "".join(w.title() for w in parts) + "PTX"
    out_path.write_text(f"""\
// AUTO-GENERATED -- DO NOT EDIT
// sm={sm}, threads_per_block={nthreads}, shared={shared}
#pragma once

#define {macro}_KERNEL_NAME  "{kname}"
#define {macro}_SM           {sm}
#define {macro}_NUM_THREADS  {nthreads}
#define {macro}_SHARED       {shared}

static const char* {var} =
    "{esc}";
""")
    print(f"[AOT] Written: {out_path}")


def ptx_var(macro_suffix):
    """Convert TRACE_MAT_MAT_TRANS_F32 -> kTraceMatMatTransF32PTX"""
    return "k" + "".join(w.title() for w in macro_suffix.split("_")) + "PTX"


def launcher_2d(fn, ptx_v, kname_macro, nthreads, shared_macro, params_c,
                args_list, grid_x_expr, grid_y_expr):
    """2-D grid launcher (trace kernels)."""
    param_decls = "\n    ".join(p + "," for p in params_c[:-1]) + "\n    " + params_c[-1]
    args_body = "\n  ".join(
        f"void* _a{i} = (void*)&{a};" for i, a in enumerate(args_list)
    )
    args_arr = ", ".join(f"_a{i}" for i in range(len(args_list)))
    return f"""\
static CUmodule   g_{fn}_module   = nullptr;
static CUfunction g_{fn}_function = nullptr;
static std::once_flag g_{fn}_once;

extern "C" void {fn}_init(void) {{
  std::call_once(g_{fn}_once, []() {{
    _TRI_TD_CU_CHECK(cuInit(0));
    _TRI_TD_CU_CHECK(cuModuleLoadData(&g_{fn}_module, {ptx_v}));
    _TRI_TD_CU_CHECK(cuModuleGetFunction(&g_{fn}_function, g_{fn}_module,
                                         {kname_macro}));
  }});
}}

extern "C" void {fn}(
    {param_decls})
{{
  {fn}_init();
  {args_body}
  void* _args[] = {{{args_arr}}};
  unsigned _gx = (unsigned)({grid_x_expr});
  unsigned _gy = (unsigned)({grid_y_expr});
  _TRI_TD_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    _gx, _gy, 1,
    {nthreads}, 1, 1, {shared_macro}, stream, _args, nullptr));
}}"""


def launcher_1d(fn, ptx_v, kname_macro, nthreads, shared_macro, params_c,
                args_list, grid_expr):
    """1-D grid launcher."""
    param_decls = "\n    ".join(p + "," for p in params_c[:-1]) + "\n    " + params_c[-1]
    args_body = "\n  ".join(
        f"void* _a{i} = (void*)&{a};" for i, a in enumerate(args_list)
    )
    args_arr = ", ".join(f"_a{i}" for i in range(len(args_list)))
    return f"""\
static CUmodule   g_{fn}_module   = nullptr;
static CUfunction g_{fn}_function = nullptr;
static std::once_flag g_{fn}_once;

extern "C" void {fn}_init(void) {{
  std::call_once(g_{fn}_once, []() {{
    _TRI_TD_CU_CHECK(cuInit(0));
    _TRI_TD_CU_CHECK(cuModuleLoadData(&g_{fn}_module, {ptx_v}));
    _TRI_TD_CU_CHECK(cuModuleGetFunction(&g_{fn}_function, g_{fn}_module,
                                         {kname_macro}));
  }});
}}

extern "C" void {fn}(
    {param_decls})
{{
  {fn}_init();
  {args_body}
  void* _args[] = {{{args_arr}}};
  _TRI_TD_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)({grid_expr}), 1, 1,
    {nthreads}, 1, 1, {shared_macro}, stream, _args, nullptr));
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

    from kernels.cudamatrix.trace_and_diag import (
        trace_mat_mat_trans_kernel_f32,
        trace_mat_mat_kernel_f32,
        add_diag_mat_mat_MNT_kernel_f32,
        add_diag_mat_mat_MTN_kernel_f32,
        add_diag_mat_mat_MN_kernel_f32,
        set_diag_kernel_f32,
        set_diag_packed_kernel_f32,
        add_diag_packed_kernel_f32,
        scale_diag_packed_kernel_f32,
        vec_copy_diag_from_packed_kernel_f32,
    )

    rows, cols = 64, 64
    dim = 64
    A = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
    B = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
    result = torch.zeros(1, device="cuda", dtype=torch.float32)
    v = torch.zeros(rows, device="cuda", dtype=torch.float32)
    mat = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
    packed = torch.randn(dim * (dim + 1) // 2, device="cuda", dtype=torch.float32)
    dst = torch.zeros(dim, device="cuda", dtype=torch.float32)

    grid_2d = ((rows + BLOCK_M - 1) // BLOCK_M,
               (cols + BLOCK_N - 1) // BLOCK_N)

    # trace_mat_mat_trans
    trace_mat_mat_trans_kernel_f32[grid_2d](
        result, A, B, rows, cols, cols, cols,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    torch.cuda.synchronize()
    ptx_tmt, kname_tmt, nth_tmt, shd_tmt = extract_ptx(trace_mat_mat_trans_kernel_f32)
    print(f"[AOT] trace_mat_mat_trans: kernel={kname_tmt}, threads={nth_tmt}, shared={shd_tmt}")

    # trace_mat_mat
    partial = torch.empty(grid_2d[0] * grid_2d[1], device="cuda", dtype=torch.float32)
    trace_mat_mat_kernel_f32[grid_2d](
        partial, A, B, rows, cols, cols, cols,
        BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_N, PARTIAL_COLS=grid_2d[1])
    torch.cuda.synchronize()
    ptx_tm, kname_tm, nth_tm, shd_tm = extract_ptx(trace_mat_mat_kernel_f32)
    print(f"[AOT] trace_mat_mat: kernel={kname_tm}, threads={nth_tm}, shared={shd_tm}")

    # add_diag_mat_mat_MNT
    add_diag_mat_mat_MNT_kernel_f32[(rows,)](
        v, A, B, 1.0, 0.0, rows, cols, cols, cols, BLOCK_K=BLOCK_K)
    torch.cuda.synchronize()
    ptx_mnt, kname_mnt, nth_mnt, shd_mnt = extract_ptx(add_diag_mat_mat_MNT_kernel_f32)
    print(f"[AOT] add_diag_mat_mat_MNT: kernel={kname_mnt}, threads={nth_mnt}, shared={shd_mnt}")

    # add_diag_mat_mat_MTN
    v2 = torch.zeros(cols, device="cuda", dtype=torch.float32)
    add_diag_mat_mat_MTN_kernel_f32[(cols,)](
        v2, A, B, 1.0, 0.0, cols, rows, cols, cols, BLOCK_K=BLOCK_K)
    torch.cuda.synchronize()
    ptx_mtn, kname_mtn, nth_mtn, shd_mtn = extract_ptx(add_diag_mat_mat_MTN_kernel_f32)
    print(f"[AOT] add_diag_mat_mat_MTN: kernel={kname_mtn}, threads={nth_mtn}, shared={shd_mtn}")

    # add_diag_mat_mat_MN
    add_diag_mat_mat_MN_kernel_f32[(cols,)](
        v2, A, B, 1.0, 0.0, cols, rows, cols, cols, BLOCK_K=BLOCK_K)
    torch.cuda.synchronize()
    ptx_mn, kname_mn, nth_mn, shd_mn = extract_ptx(add_diag_mat_mat_MN_kernel_f32)
    print(f"[AOT] add_diag_mat_mat_MN: kernel={kname_mn}, threads={nth_mn}, shared={shd_mn}")

    # set_diag
    min_dim = min(rows, cols)
    g_diag = ((min_dim + BLOCK_D - 1) // BLOCK_D,)
    set_diag_kernel_f32[g_diag](mat, 1.0, rows, cols, cols, BLOCK=BLOCK_D)
    torch.cuda.synchronize()
    ptx_sd, kname_sd, nth_sd, shd_sd = extract_ptx(set_diag_kernel_f32)
    print(f"[AOT] set_diag: kernel={kname_sd}, threads={nth_sd}, shared={shd_sd}")

    # set_diag_packed
    g_packed = ((dim + BLOCK_D - 1) // BLOCK_D,)
    set_diag_packed_kernel_f32[g_packed](packed, 1.0, dim, BLOCK=BLOCK_D)
    torch.cuda.synchronize()
    ptx_sdp, kname_sdp, nth_sdp, shd_sdp = extract_ptx(set_diag_packed_kernel_f32)
    print(f"[AOT] set_diag_packed: kernel={kname_sdp}, threads={nth_sdp}, shared={shd_sdp}")

    # add_diag_packed
    add_diag_packed_kernel_f32[g_packed](packed, 0.1, dim, BLOCK=BLOCK_D)
    torch.cuda.synchronize()
    ptx_adp, kname_adp, nth_adp, shd_adp = extract_ptx(add_diag_packed_kernel_f32)
    print(f"[AOT] add_diag_packed: kernel={kname_adp}, threads={nth_adp}, shared={shd_adp}")

    # scale_diag_packed
    scale_diag_packed_kernel_f32[g_packed](packed, 2.0, dim, BLOCK=BLOCK_D)
    torch.cuda.synchronize()
    ptx_scldp, kname_scldp, nth_scldp, shd_scldp = extract_ptx(scale_diag_packed_kernel_f32)
    print(f"[AOT] scale_diag_packed: kernel={kname_scldp}, threads={nth_scldp}, shared={shd_scldp}")

    # vec_copy_diag_from_packed
    vec_copy_diag_from_packed_kernel_f32[g_packed](dst, packed, dim, BLOCK=BLOCK_D)
    torch.cuda.synchronize()
    ptx_vcd, kname_vcd, nth_vcd, shd_vcd = extract_ptx(vec_copy_diag_from_packed_kernel_f32)
    print(f"[AOT] vec_copy_diag_from_packed: kernel={kname_vcd}, threads={nth_vcd}, shared={shd_vcd}")

    # --- PTX headers ---
    write_ptx_h(OUTPUT_DIR / "triton_trace_mat_mat_trans_f32_ptx.h",
                "TRITON_TRACE_MAT_MAT_TRANS_F32", kname_tmt, ptx_tmt, sm, nth_tmt, shd_tmt)
    write_ptx_h(OUTPUT_DIR / "triton_trace_mat_mat_f32_ptx.h",
                "TRITON_TRACE_MAT_MAT_F32", kname_tm, ptx_tm, sm, nth_tm, shd_tm)
    write_ptx_h(OUTPUT_DIR / "triton_add_diag_mat_mat_MNT_f32_ptx.h",
                "TRITON_ADD_DIAG_MAT_MAT_MNT_F32", kname_mnt, ptx_mnt, sm, nth_mnt, shd_mnt)
    write_ptx_h(OUTPUT_DIR / "triton_add_diag_mat_mat_MTN_f32_ptx.h",
                "TRITON_ADD_DIAG_MAT_MAT_MTN_F32", kname_mtn, ptx_mtn, sm, nth_mtn, shd_mtn)
    write_ptx_h(OUTPUT_DIR / "triton_add_diag_mat_mat_MN_f32_ptx.h",
                "TRITON_ADD_DIAG_MAT_MAT_MN_F32", kname_mn, ptx_mn, sm, nth_mn, shd_mn)
    write_ptx_h(OUTPUT_DIR / "triton_set_diag_f32_ptx.h",
                "TRITON_SET_DIAG_F32", kname_sd, ptx_sd, sm, nth_sd, shd_sd)
    write_ptx_h(OUTPUT_DIR / "triton_set_diag_packed_f32_ptx.h",
                "TRITON_SET_DIAG_PACKED_F32", kname_sdp, ptx_sdp, sm, nth_sdp, shd_sdp)
    write_ptx_h(OUTPUT_DIR / "triton_add_diag_packed_f32_ptx.h",
                "TRITON_ADD_DIAG_PACKED_F32", kname_adp, ptx_adp, sm, nth_adp, shd_adp)
    write_ptx_h(OUTPUT_DIR / "triton_scale_diag_packed_f32_ptx.h",
                "TRITON_SCALE_DIAG_PACKED_F32", kname_scldp, ptx_scldp, sm, nth_scldp, shd_scldp)
    write_ptx_h(OUTPUT_DIR / "triton_vec_copy_diag_from_packed_f32_ptx.h",
                "TRITON_VEC_COPY_DIAG_FROM_PACKED_F32", kname_vcd, ptx_vcd, sm, nth_vcd, shd_vcd)

    # --- Combined header (static, does not depend on PTX) ---
    # The .h is already committed as a static file; this regenerates it for
    # consistency when the compile script is run.
    _write_header(OUTPUT_DIR)

    # --- Combined launcher (.cc) ---
    _write_cc(OUTPUT_DIR,
              kname_tmt, nth_tmt, kname_tm, nth_tm,
              kname_mnt, nth_mnt, kname_mtn, nth_mtn, kname_mn, nth_mn,
              kname_sd, nth_sd, kname_sdp, nth_sdp,
              kname_adp, nth_adp, kname_scldp, nth_scldp,
              kname_vcd, nth_vcd)

    print("\n[AOT] Done.")


def _write_header(out_dir):
    (out_dir / "triton_trace_diag.h").write_text("""\
// AUTO-GENERATED by aot/compile_trace_diag.py -- DO NOT EDIT
// C/C++ callable interface for Triton trace and diagonal kernels.
//
// Corresponds to CUDA kernels in src/cudamatrix/cu-kernels.cu:
//   _trace_mat_mat_trans_atomic, _trace_mat_mat,
//   _add_diag_mat_mat_MNT, _add_diag_mat_mat_MTN, _add_diag_mat_mat_MN,
//   _set_diag, _set_diag_packed, _add_diag_packed, _scale_diag_packed,
//   _vec_copy_diag_from_packed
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

void triton_trace_mat_mat_trans_f32_init(void);
/**
 * result[0] += sum_ij A[i,j]*B[i,j]  (= tr(A B^T))
 * CALLER MUST pre-initialise result[0] = 0.0f before calling.
 * Equivalent to cudaF_trace_mat_mat_trans.
 */
void triton_trace_mat_mat_trans_f32(
    float* result, const float* A, const float* B,
    int rows, int cols, int A_stride, int B_stride,
    CUstream stream);

void triton_trace_mat_mat_f32_init(void);
/**
 * result[0] += tr(A * B) = sum_i sum_k A[i,k]*B[k,i]
 * CALLER MUST pre-initialise result[0] = 0.0f before calling.
 * Equivalent to cudaF_trace_mat_mat (single-element atomic variant).
 */
void triton_trace_mat_mat_f32(
    float* result, const float* A, const float* B,
    int A_rows, int A_cols, int A_stride, int B_stride,
    CUstream stream);

void triton_add_diag_mat_mat_MNT_f32_init(void);
/** v[i] = alpha * dot(M[i,:], N[i,:]) + beta*v[i]
 *  Equivalent to cudaF_add_diag_mat_mat_MNT. */
void triton_add_diag_mat_mat_MNT_f32(
    float* v, const float* M, const float* N,
    float alpha, float beta,
    int rows, int cols, int M_stride, int N_stride,
    CUstream stream);

void triton_add_diag_mat_mat_MTN_f32_init(void);
/** v[j] = alpha * dot(M[:,j], N[:,j]) + beta*v[j]
 *  Equivalent to cudaF_add_diag_mat_mat_MTN. */
void triton_add_diag_mat_mat_MTN_f32(
    float* v, const float* M, const float* N,
    float alpha, float beta,
    int cols, int rows, int M_stride, int N_stride,
    CUstream stream);

void triton_add_diag_mat_mat_MN_f32_init(void);
/** v[j] = alpha * sum_i M[i,j]*N[i,j] + beta*v[j]
 *  Equivalent to cudaF_add_diag_mat_mat_MN. */
void triton_add_diag_mat_mat_MN_f32(
    float* v, const float* M, const float* N,
    float alpha, float beta,
    int cols, int rows, int M_stride, int N_stride,
    CUstream stream);

void triton_set_diag_f32_init(void);
/** mat[i,i] = value for i < min(rows,cols). Equivalent to cudaF_set_diag. */
void triton_set_diag_f32(
    float* mat, float value,
    int rows, int cols, int stride,
    CUstream stream);

void triton_set_diag_packed_f32_init(void);
/** packed[(i+1)*(i+2)/2-1] = value. Equivalent to cudaF_set_diag_packed. */
void triton_set_diag_packed_f32(
    float* mat, float value, int dim, CUstream stream);

void triton_add_diag_packed_f32_init(void);
/** packed[(i+1)*(i+2)/2-1] += value. Equivalent to cudaF_add_diag_packed. */
void triton_add_diag_packed_f32(
    float* mat, float value, int dim, CUstream stream);

void triton_scale_diag_packed_f32_init(void);
/** packed[(i+1)*(i+2)/2-1] *= value.  (ScaleDiag on CuSpMatrix) */
void triton_scale_diag_packed_f32(
    float* mat, float value, int dim, CUstream stream);

void triton_vec_copy_diag_from_packed_f32_init(void);
/** dst[i] = src[(i+1)*(i+2)/2-1]. Equivalent to cudaF_vec_copy_diag_from_packed. */
void triton_vec_copy_diag_from_packed_f32(
    float* dst, const float* src, int dim, CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif
""")
    print(f"[AOT] Written: {out_dir}/triton_trace_diag.h")


def _write_cc(out_dir,
              kname_tmt, nth_tmt, kname_tm, nth_tm,
              kname_mnt, nth_mnt, kname_mtn, nth_mtn, kname_mn, nth_mn,
              kname_sd, nth_sd, kname_sdp, nth_sdp,
              kname_adp, nth_adp, kname_scldp, nth_scldp,
              kname_vcd, nth_vcd):

    v_tmt   = ptx_var("TRACE_MAT_MAT_TRANS_F32")
    v_tm    = ptx_var("TRACE_MAT_MAT_F32")
    v_mnt   = ptx_var("ADD_DIAG_MAT_MAT_MNT_F32")
    v_mtn   = ptx_var("ADD_DIAG_MAT_MAT_MTN_F32")
    v_mn    = ptx_var("ADD_DIAG_MAT_MAT_MN_F32")
    v_sd    = ptx_var("SET_DIAG_F32")
    v_sdp   = ptx_var("SET_DIAG_PACKED_F32")
    v_adp   = ptx_var("ADD_DIAG_PACKED_F32")
    v_scldp = ptx_var("SCALE_DIAG_PACKED_F32")
    v_vcd   = ptx_var("VEC_COPY_DIAG_FROM_PACKED_F32")

    preamble = f"""\
// AUTO-GENERATED by aot/compile_trace_diag.py -- DO NOT EDIT
// Combined CUDA Driver API launchers for Triton trace/diagonal kernels.
#if HAVE_CUDA
#include "triton_trace_diag.h"
#include "triton_trace_mat_mat_trans_f32_ptx.h"
#include "triton_trace_mat_mat_f32_ptx.h"
#include "triton_add_diag_mat_mat_MNT_f32_ptx.h"
#include "triton_add_diag_mat_mat_MTN_f32_ptx.h"
#include "triton_add_diag_mat_mat_MN_f32_ptx.h"
#include "triton_set_diag_f32_ptx.h"
#include "triton_set_diag_packed_f32_ptx.h"
#include "triton_add_diag_packed_f32_ptx.h"
#include "triton_scale_diag_packed_f32_ptx.h"
#include "triton_vec_copy_diag_from_packed_f32_ptx.h"

#include <cuda.h>
#include <cstdio>
#include <mutex>

#define _TRI_TD_CU_CHECK(call) \\
  do {{ CUresult _r = (call); \\
    if (_r != CUDA_SUCCESS) {{ \\
      const char* _e = nullptr; cuGetErrorString(_r, &_e); \\
      fprintf(stderr, "[triton_trace_diag] CUDA error %d: %s at %s:%d\\n", \\
              (int)_r, _e ? _e : "?", __FILE__, __LINE__); abort(); }} \\
  }} while (0)

"""

    # 1. trace_mat_mat_trans  (2D grid: gx=(rows+15)/16, gy=(cols+15)/16)
    l_tmt = launcher_2d(
        "triton_trace_mat_mat_trans_f32",
        v_tmt, "TRITON_TRACE_MAT_MAT_TRANS_F32_KERNEL_NAME", nth_tmt,
        "TRITON_TRACE_MAT_MAT_TRANS_F32_SHARED",
        params_c=["float* result", "const float* A", "const float* B",
                  "int rows", "int cols", "int A_stride", "int B_stride",
                  "CUstream stream"],
        args_list=["result", "A", "B", "rows", "cols", "A_stride", "B_stride"],
        grid_x_expr=f"(rows + {BLOCK_M - 1}) / {BLOCK_M}",
        grid_y_expr=f"(cols + {BLOCK_N - 1}) / {BLOCK_N}",
    )

    # 2. trace_mat_mat  (2D grid)
    l_tm = launcher_2d(
        "triton_trace_mat_mat_f32",
        v_tm, "TRITON_TRACE_MAT_MAT_F32_KERNEL_NAME", nth_tm,
        "TRITON_TRACE_MAT_MAT_F32_SHARED",
        params_c=["float* result", "const float* A", "const float* B",
                  "int A_rows", "int A_cols", "int A_stride", "int B_stride",
                  "CUstream stream"],
        args_list=["result", "A", "B", "A_rows", "A_cols", "A_stride", "B_stride"],
        grid_x_expr=f"(A_rows + {BLOCK_M - 1}) / {BLOCK_M}",
        grid_y_expr=f"(A_cols + {BLOCK_N - 1}) / {BLOCK_N}",
    )

    # 3. add_diag_mat_mat_MNT  (1D grid: rows)
    l_mnt = launcher_1d(
        "triton_add_diag_mat_mat_MNT_f32",
        v_mnt, "TRITON_ADD_DIAG_MAT_MAT_MNT_F32_KERNEL_NAME", nth_mnt,
        "TRITON_ADD_DIAG_MAT_MAT_MNT_F32_SHARED",
        params_c=["float* v", "const float* M", "const float* N",
                  "float alpha", "float beta",
                  "int rows", "int cols", "int M_stride", "int N_stride",
                  "CUstream stream"],
        args_list=["v", "M", "N", "alpha", "beta", "rows", "cols",
                   "M_stride", "N_stride"],
        grid_expr="rows",
    )

    # 4. add_diag_mat_mat_MTN  (1D grid: cols)
    l_mtn = launcher_1d(
        "triton_add_diag_mat_mat_MTN_f32",
        v_mtn, "TRITON_ADD_DIAG_MAT_MAT_MTN_F32_KERNEL_NAME", nth_mtn,
        "TRITON_ADD_DIAG_MAT_MAT_MTN_F32_SHARED",
        params_c=["float* v", "const float* M", "const float* N",
                  "float alpha", "float beta",
                  "int cols", "int rows", "int M_stride", "int N_stride",
                  "CUstream stream"],
        args_list=["v", "M", "N", "alpha", "beta", "cols", "rows",
                   "M_stride", "N_stride"],
        grid_expr="cols",
    )

    # 5. add_diag_mat_mat_MN  (1D grid: cols)
    l_mn = launcher_1d(
        "triton_add_diag_mat_mat_MN_f32",
        v_mn, "TRITON_ADD_DIAG_MAT_MAT_MN_F32_KERNEL_NAME", nth_mn,
        "TRITON_ADD_DIAG_MAT_MAT_MN_F32_SHARED",
        params_c=["float* v", "const float* M", "const float* N",
                  "float alpha", "float beta",
                  "int cols", "int rows", "int M_stride", "int N_stride",
                  "CUstream stream"],
        args_list=["v", "M", "N", "alpha", "beta", "cols", "rows",
                   "M_stride", "N_stride"],
        grid_expr="cols",
    )

    # 6. set_diag  (1D grid: (min(rows,cols)+BLOCK-1)/BLOCK)
    l_sd = launcher_1d(
        "triton_set_diag_f32",
        v_sd, "TRITON_SET_DIAG_F32_KERNEL_NAME", nth_sd,
        "TRITON_SET_DIAG_F32_SHARED",
        params_c=["float* mat", "float value",
                  "int rows", "int cols", "int stride",
                  "CUstream stream"],
        args_list=["mat", "value", "rows", "cols", "stride"],
        grid_expr=f"((rows < cols ? rows : cols) + {BLOCK_D - 1}) / {BLOCK_D}",
    )

    # 7. set_diag_packed  (1D grid)
    l_sdp = launcher_1d(
        "triton_set_diag_packed_f32",
        v_sdp, "TRITON_SET_DIAG_PACKED_F32_KERNEL_NAME", nth_sdp,
        "TRITON_SET_DIAG_PACKED_F32_SHARED",
        params_c=["float* mat", "float value", "int dim", "CUstream stream"],
        args_list=["mat", "value", "dim"],
        grid_expr=f"(dim + {BLOCK_D - 1}) / {BLOCK_D}",
    )

    # 8. add_diag_packed  (1D grid)
    l_adp = launcher_1d(
        "triton_add_diag_packed_f32",
        v_adp, "TRITON_ADD_DIAG_PACKED_F32_KERNEL_NAME", nth_adp,
        "TRITON_ADD_DIAG_PACKED_F32_SHARED",
        params_c=["float* mat", "float value", "int dim", "CUstream stream"],
        args_list=["mat", "value", "dim"],
        grid_expr=f"(dim + {BLOCK_D - 1}) / {BLOCK_D}",
    )

    # 9. scale_diag_packed  (1D grid)
    l_scldp = launcher_1d(
        "triton_scale_diag_packed_f32",
        v_scldp, "TRITON_SCALE_DIAG_PACKED_F32_KERNEL_NAME", nth_scldp,
        "TRITON_SCALE_DIAG_PACKED_F32_SHARED",
        params_c=["float* mat", "float value", "int dim", "CUstream stream"],
        args_list=["mat", "value", "dim"],
        grid_expr=f"(dim + {BLOCK_D - 1}) / {BLOCK_D}",
    )

    # 10. vec_copy_diag_from_packed  (1D grid)
    l_vcd = launcher_1d(
        "triton_vec_copy_diag_from_packed_f32",
        v_vcd, "TRITON_VEC_COPY_DIAG_FROM_PACKED_F32_KERNEL_NAME", nth_vcd,
        "TRITON_VEC_COPY_DIAG_FROM_PACKED_F32_SHARED",
        params_c=["float* dst", "const float* src", "int dim", "CUstream stream"],
        args_list=["dst", "src", "dim"],
        grid_expr=f"(dim + {BLOCK_D - 1}) / {BLOCK_D}",
    )

    cc_content = (preamble
                  + l_tmt + "\n\n"
                  + l_tm + "\n\n"
                  + l_mnt + "\n\n"
                  + l_mtn + "\n\n"
                  + l_mn + "\n\n"
                  + l_sd + "\n\n"
                  + l_sdp + "\n\n"
                  + l_adp + "\n\n"
                  + l_scldp + "\n\n"
                  + l_vcd + "\n"
                  + "#endif  // HAVE_CUDA\n")
    (out_dir / "triton_trace_diag.cc").write_text(cc_content)
    print(f"[AOT] Written: {out_dir}/triton_trace_diag.cc")


if __name__ == "__main__":
    main()
