#!/usr/bin/env python3
"""
AOT compiler for LSTM Triton kernels (A5).

Generated files in generated/cudamatrix/:
  triton_lstm_nonlinearity_f32_ptx.h
  triton_lstm_nonlinearity_f64_ptx.h
  triton_diff_lstm_nonlinearity_f32_ptx.h
  triton_diff_lstm_nonlinearity_f64_ptx.h
  triton_lstm.h
  triton_lstm.cc

Usage:
  python aot/compile_lstm.py [--sm SM]
"""

import argparse
import re
import sys
from pathlib import Path

TRITON_ROOT = Path(__file__).resolve().parents[2]
ROOT = TRITON_ROOT
sys.path.insert(0, str(TRITON_ROOT))

import torch

OUTPUT_DIR = ROOT / "generated" / "cudamatrix"

FWD_BLOCK_M = 1
FWD_BLOCK_N = 16
BWD_BLOCK_M = 1
BWD_BLOCK_N = 16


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
    matches = re.findall(r"\.visible\s+\.entry\s+(\w+)", ptx)
    if not matches:
      matches = re.findall(r"\.entry\s+(\w+)", ptx)
    if not matches:
      raise RuntimeError("Cannot determine kernel name from PTX.")
    kname = matches[0]
    num_warps = getattr(getattr(compiled, "metadata", None), "num_warps", 4)
    shared_mem = getattr(getattr(compiled, "metadata", None), "shared", 0)
    return ptx, kname, num_warps * 32, shared_mem


def write_ptx_h(out_path, macro, kname, ptx, sm, nthreads, shared_mem):
    esc = ptx.replace("\\", "\\\\").replace('"', '\\"').replace("\n", '\\n"\n    "')
    parts = macro.replace("TRITON_", "").split("_")
    var = "k" + "".join(w.title() for w in parts) + "PTX"
    out_path.write_text(f"""\
// AUTO-GENERATED -- DO NOT EDIT
// sm={sm}, threads_per_block={nthreads}, shared_mem={shared_mem}
#pragma once

#define {macro}_KERNEL_NAME   "{kname}"
#define {macro}_SM            {sm}
#define {macro}_NUM_THREADS   {nthreads}
#define {macro}_SHARED_MEM    {shared_mem}

static const char* {var} =
    "{esc}";
""")
    print(f"[AOT] Written: {out_path}")


def _header_text():
    return """\
// AUTO-GENERATED -- DO NOT EDIT
// C/C++ callable interface for Triton LSTM kernels (A5).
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

void triton_lstm_nonlinearity_f32_init(void);
void triton_lstm_nonlinearity_f32(
    const float* in, int in_stride,
    const float* params, int params_stride,
    int out_stride, int cell_dim,
    int have_dropout_mask, int num_rows,
    float* out, CUstream stream);

void triton_lstm_nonlinearity_f64_init(void);
void triton_lstm_nonlinearity_f64(
    const double* in, int in_stride,
    const double* params, int params_stride,
    int out_stride, int cell_dim,
    int have_dropout_mask, int num_rows,
    double* out, CUstream stream);

void triton_diff_lstm_nonlinearity_f32_init(void);
void triton_diff_lstm_nonlinearity_f32(
    int cell_dim, int have_dropout_mask, int num_rows,
    const float* input, int input_stride,
    const float* params, int params_stride,
    const float* output_deriv, int output_deriv_stride,
    const double* deriv_sum_in, int deriv_sum_in_stride,
    const float* self_repair_config, double count,
    float* input_deriv, int input_deriv_stride,
    float* params_deriv, int params_deriv_stride,
    double* value_sum_out, int value_sum_out_stride,
    double* deriv_sum_out, int deriv_sum_out_stride,
    float* self_repair_sum_out, int self_repair_sum_out_stride,
    CUstream stream);

void triton_diff_lstm_nonlinearity_f64_init(void);
void triton_diff_lstm_nonlinearity_f64(
    int cell_dim, int have_dropout_mask, int num_rows,
    const double* input, int input_stride,
    const double* params, int params_stride,
    const double* output_deriv, int output_deriv_stride,
    const double* deriv_sum_in, int deriv_sum_in_stride,
    const double* self_repair_config, double count,
    double* input_deriv, int input_deriv_stride,
    double* params_deriv, int params_deriv_stride,
    double* value_sum_out, int value_sum_out_stride,
    double* deriv_sum_out, int deriv_sum_out_stride,
    double* self_repair_sum_out, int self_repair_sum_out_stride,
    CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif
"""


def _source_text():
    return f"""\
// AUTO-GENERATED -- DO NOT EDIT
#include "triton_lstm.h"
#include "triton_lstm_nonlinearity_f32_ptx.h"
#include "triton_lstm_nonlinearity_f64_ptx.h"
#include "triton_diff_lstm_nonlinearity_f32_ptx.h"
#include "triton_diff_lstm_nonlinearity_f64_ptx.h"

#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <mutex>

#define _TRI_CU_CHECK(call) \\
  do {{ CUresult _r = (call); \\
    if (_r != CUDA_SUCCESS) {{ \\
      const char* _e = nullptr; cuGetErrorString(_r, &_e); \\
      fprintf(stderr, "[triton] CUDA error %d: %s at %s:%d\\n", \\
              (int)_r, _e ? _e : "?", __FILE__, __LINE__); abort(); }} \\
  }} while (0)

namespace {{

CUdeviceptr AllocBytes(size_t bytes) {{
  if (bytes == 0) return 0;
  CUdeviceptr ptr = 0;
  _TRI_CU_CHECK(cuMemAlloc(&ptr, bytes));
  return ptr;
}}

void FreeIfAllocated(CUdeviceptr ptr) {{
  if (ptr != 0) _TRI_CU_CHECK(cuMemFree(ptr));
}}

void ZeroBytes(CUdeviceptr ptr, size_t bytes, CUstream stream) {{
  if (ptr == 0 || bytes == 0) return;
  _TRI_CU_CHECK(cuMemsetD8Async(ptr, 0, bytes, stream));
}}

}}  // namespace

static CUmodule   g_triton_lstm_nonlinearity_f32_module   = nullptr;
static CUfunction g_triton_lstm_nonlinearity_f32_function = nullptr;
static std::once_flag g_triton_lstm_nonlinearity_f32_once;

extern "C" void triton_lstm_nonlinearity_f32_init(void) {{
  std::call_once(g_triton_lstm_nonlinearity_f32_once, []() {{
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_triton_lstm_nonlinearity_f32_module, kLstmNonlinearityF32PTX));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_triton_lstm_nonlinearity_f32_function,
                                      g_triton_lstm_nonlinearity_f32_module,
                                      TRITON_LSTM_NONLINEARITY_F32_KERNEL_NAME));
  }});
}}

extern "C" void triton_lstm_nonlinearity_f32(
    const float* in, int in_stride,
    const float* params, int params_stride,
    int out_stride, int cell_dim,
    int have_dropout_mask, int num_rows,
    float* out, CUstream stream) {{
  triton_lstm_nonlinearity_f32_init();
  void* _a0 = (void*)&in;
  void* _a1 = (void*)&params;
  void* _a2 = (void*)&out;
  void* _a3 = (void*)&num_rows;
  void* _a4 = (void*)&cell_dim;
  void* _a5 = (void*)&in_stride;
  void* _a6 = (void*)&params_stride;
  void* _a7 = (void*)&out_stride;
  void* _a8 = (void*)&have_dropout_mask;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7, _a8}};
  _TRI_CU_CHECK(cuLaunchKernel(
      g_triton_lstm_nonlinearity_f32_function,
      (unsigned)((num_rows + {FWD_BLOCK_M - 1}) / {FWD_BLOCK_M}),
      (unsigned)((cell_dim + {FWD_BLOCK_N - 1}) / {FWD_BLOCK_N}), 1,
      TRITON_LSTM_NONLINEARITY_F32_NUM_THREADS, 1, 1, TRITON_LSTM_NONLINEARITY_F32_SHARED_MEM, stream, _args, nullptr));
}}

static CUmodule   g_triton_lstm_nonlinearity_f64_module   = nullptr;
static CUfunction g_triton_lstm_nonlinearity_f64_function = nullptr;
static std::once_flag g_triton_lstm_nonlinearity_f64_once;

extern "C" void triton_lstm_nonlinearity_f64_init(void) {{
  std::call_once(g_triton_lstm_nonlinearity_f64_once, []() {{
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_triton_lstm_nonlinearity_f64_module, kLstmNonlinearityF64PTX));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_triton_lstm_nonlinearity_f64_function,
                                      g_triton_lstm_nonlinearity_f64_module,
                                      TRITON_LSTM_NONLINEARITY_F64_KERNEL_NAME));
  }});
}}

extern "C" void triton_lstm_nonlinearity_f64(
    const double* in, int in_stride,
    const double* params, int params_stride,
    int out_stride, int cell_dim,
    int have_dropout_mask, int num_rows,
    double* out, CUstream stream) {{
  triton_lstm_nonlinearity_f64_init();
  void* _a0 = (void*)&in;
  void* _a1 = (void*)&params;
  void* _a2 = (void*)&out;
  void* _a3 = (void*)&num_rows;
  void* _a4 = (void*)&cell_dim;
  void* _a5 = (void*)&in_stride;
  void* _a6 = (void*)&params_stride;
  void* _a7 = (void*)&out_stride;
  void* _a8 = (void*)&have_dropout_mask;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7, _a8}};
  _TRI_CU_CHECK(cuLaunchKernel(
      g_triton_lstm_nonlinearity_f64_function,
      (unsigned)((num_rows + {FWD_BLOCK_M - 1}) / {FWD_BLOCK_M}),
      (unsigned)((cell_dim + {FWD_BLOCK_N - 1}) / {FWD_BLOCK_N}), 1,
      TRITON_LSTM_NONLINEARITY_F64_NUM_THREADS, 1, 1, TRITON_LSTM_NONLINEARITY_F64_SHARED_MEM, stream, _args, nullptr));
}}

static CUmodule   g_triton_diff_lstm_nonlinearity_f32_module   = nullptr;
static CUfunction g_triton_diff_lstm_nonlinearity_f32_function = nullptr;
static std::once_flag g_triton_diff_lstm_nonlinearity_f32_once;

extern "C" void triton_diff_lstm_nonlinearity_f32_init(void) {{
  std::call_once(g_triton_diff_lstm_nonlinearity_f32_once, []() {{
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_triton_diff_lstm_nonlinearity_f32_module, kDiffLstmNonlinearityF32PTX));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_triton_diff_lstm_nonlinearity_f32_function,
                                      g_triton_diff_lstm_nonlinearity_f32_module,
                                      TRITON_DIFF_LSTM_NONLINEARITY_F32_KERNEL_NAME));
  }});
}}

extern "C" void triton_diff_lstm_nonlinearity_f32(
    int cell_dim, int have_dropout_mask, int num_rows,
    const float* input, int input_stride,
    const float* params, int params_stride,
    const float* output_deriv, int output_deriv_stride,
    const double* deriv_sum_in, int deriv_sum_in_stride,
    const float* self_repair_config, double count,
    float* input_deriv, int input_deriv_stride,
    float* params_deriv, int params_deriv_stride,
    double* value_sum_out, int value_sum_out_stride,
    double* deriv_sum_out, int deriv_sum_out_stride,
    float* self_repair_sum_out, int self_repair_sum_out_stride,
    CUstream stream) {{
  triton_diff_lstm_nonlinearity_f32_init();

  const int input_cols = 5 * cell_dim + (have_dropout_mask ? 3 : 0);

  CUdeviceptr tmp_input_deriv = 0;
  CUdeviceptr tmp_params_deriv = 0;
  CUdeviceptr tmp_value_sum_out = 0;
  CUdeviceptr tmp_deriv_sum_out = 0;
  CUdeviceptr tmp_self_repair_sum_out = 0;

  float* input_deriv_arg = input_deriv;
  float* params_deriv_arg = params_deriv;
  double* value_sum_out_arg = value_sum_out;
  double* deriv_sum_out_arg = deriv_sum_out;
  float* self_repair_sum_out_arg = self_repair_sum_out;

  int input_deriv_stride_arg = input_deriv_stride;
  int params_deriv_stride_arg = params_deriv_stride;
  int value_sum_out_stride_arg = value_sum_out_stride;
  int deriv_sum_out_stride_arg = deriv_sum_out_stride;
  int self_repair_sum_out_stride_arg = self_repair_sum_out_stride;

  if (input_deriv_arg == nullptr) {{
    input_deriv_stride_arg = input_cols;
    tmp_input_deriv = AllocBytes(sizeof(float) * (size_t)num_rows * input_deriv_stride_arg);
    input_deriv_arg = reinterpret_cast<float*>(tmp_input_deriv);
  }}

  if (params_deriv_arg == nullptr) {{
    params_deriv_stride_arg = cell_dim;
    tmp_params_deriv = AllocBytes(sizeof(float) * (size_t)3 * params_deriv_stride_arg);
    params_deriv_arg = reinterpret_cast<float*>(tmp_params_deriv);
  }}
  ZeroBytes(reinterpret_cast<CUdeviceptr>(params_deriv_arg),
            sizeof(float) * (size_t)3 * params_deriv_stride_arg, stream);

  if (value_sum_out_arg == nullptr) {{
    value_sum_out_stride_arg = cell_dim;
    tmp_value_sum_out = AllocBytes(sizeof(double) * (size_t)5 * value_sum_out_stride_arg);
    value_sum_out_arg = reinterpret_cast<double*>(tmp_value_sum_out);
    ZeroBytes(tmp_value_sum_out, sizeof(double) * (size_t)5 * value_sum_out_stride_arg, stream);
  }}

  if (deriv_sum_out_arg == nullptr) {{
    deriv_sum_out_stride_arg = cell_dim;
    tmp_deriv_sum_out = AllocBytes(sizeof(double) * (size_t)5 * deriv_sum_out_stride_arg);
    deriv_sum_out_arg = reinterpret_cast<double*>(tmp_deriv_sum_out);
    ZeroBytes(tmp_deriv_sum_out, sizeof(double) * (size_t)5 * deriv_sum_out_stride_arg, stream);
  }}

  if (self_repair_sum_out_arg == nullptr) {{
    self_repair_sum_out_stride_arg = cell_dim;
    tmp_self_repair_sum_out = AllocBytes(sizeof(float) * (size_t)5 * self_repair_sum_out_stride_arg);
    self_repair_sum_out_arg = reinterpret_cast<float*>(tmp_self_repair_sum_out);
  }}

  void* _a0 = (void*)&input;
  void* _a1 = (void*)&params;
  void* _a2 = (void*)&output_deriv;
  void* _a3 = (void*)&deriv_sum_in;
  void* _a4 = (void*)&self_repair_config;
  void* _a5 = (void*)&input_deriv_arg;
  void* _a6 = (void*)&params_deriv_arg;
  void* _a7 = (void*)&value_sum_out_arg;
  void* _a8 = (void*)&deriv_sum_out_arg;
  void* _a9 = (void*)&self_repair_sum_out_arg;
  void* _a10 = (void*)&cell_dim;
  void* _a11 = (void*)&have_dropout_mask;
  void* _a12 = (void*)&num_rows;
  void* _a13 = (void*)&input_stride;
  void* _a14 = (void*)&params_stride;
  void* _a15 = (void*)&output_deriv_stride;
  void* _a16 = (void*)&deriv_sum_in_stride;
  void* _a17 = (void*)&input_deriv_stride_arg;
  void* _a18 = (void*)&params_deriv_stride_arg;
  void* _a19 = (void*)&value_sum_out_stride_arg;
  void* _a20 = (void*)&deriv_sum_out_stride_arg;
  void* _a21 = (void*)&self_repair_sum_out_stride_arg;
  const float count_f32 = static_cast<float>(count);
  void* _a22 = (void*)&count_f32;
  void* _args[] = {{
      _a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7, _a8, _a9, _a10,
      _a11, _a12, _a13, _a14, _a15, _a16, _a17, _a18, _a19, _a20, _a21, _a22
  }};
  _TRI_CU_CHECK(cuLaunchKernel(
      g_triton_diff_lstm_nonlinearity_f32_function,
      (unsigned)((cell_dim + {BWD_BLOCK_N - 1}) / {BWD_BLOCK_N}),
      (unsigned)((num_rows + {BWD_BLOCK_M - 1}) / {BWD_BLOCK_M}), 1,
      TRITON_DIFF_LSTM_NONLINEARITY_F32_NUM_THREADS, 1, 1, TRITON_DIFF_LSTM_NONLINEARITY_F32_SHARED_MEM, stream, _args, nullptr));

  // The normal public path supplies every output buffer.  Do not force a
  // host/device round trip there: callers (including the common L1 event
  // harness) own the stream-completion boundary.  The legacy NULL-output
  // fallback owns temporary allocations, so it must complete before freeing
  // them to preserve that API's lifetime contract.
  if (tmp_input_deriv != 0 || tmp_params_deriv != 0 ||
      tmp_value_sum_out != 0 || tmp_deriv_sum_out != 0 ||
      tmp_self_repair_sum_out != 0) {{
    _TRI_CU_CHECK(cuStreamSynchronize(stream));
    FreeIfAllocated(tmp_input_deriv);
    FreeIfAllocated(tmp_params_deriv);
    FreeIfAllocated(tmp_value_sum_out);
    FreeIfAllocated(tmp_deriv_sum_out);
    FreeIfAllocated(tmp_self_repair_sum_out);
  }}
}}

static CUmodule   g_triton_diff_lstm_nonlinearity_f64_module   = nullptr;
static CUfunction g_triton_diff_lstm_nonlinearity_f64_function = nullptr;
static std::once_flag g_triton_diff_lstm_nonlinearity_f64_once;

extern "C" void triton_diff_lstm_nonlinearity_f64_init(void) {{
  std::call_once(g_triton_diff_lstm_nonlinearity_f64_once, []() {{
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_triton_diff_lstm_nonlinearity_f64_module, kDiffLstmNonlinearityF64PTX));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_triton_diff_lstm_nonlinearity_f64_function,
                                      g_triton_diff_lstm_nonlinearity_f64_module,
                                      TRITON_DIFF_LSTM_NONLINEARITY_F64_KERNEL_NAME));
  }});
}}

extern "C" void triton_diff_lstm_nonlinearity_f64(
    int cell_dim, int have_dropout_mask, int num_rows,
    const double* input, int input_stride,
    const double* params, int params_stride,
    const double* output_deriv, int output_deriv_stride,
    const double* deriv_sum_in, int deriv_sum_in_stride,
    const double* self_repair_config, double count,
    double* input_deriv, int input_deriv_stride,
    double* params_deriv, int params_deriv_stride,
    double* value_sum_out, int value_sum_out_stride,
    double* deriv_sum_out, int deriv_sum_out_stride,
    double* self_repair_sum_out, int self_repair_sum_out_stride,
    CUstream stream) {{
  triton_diff_lstm_nonlinearity_f64_init();

  const int input_cols = 5 * cell_dim + (have_dropout_mask ? 3 : 0);

  CUdeviceptr tmp_input_deriv = 0;
  CUdeviceptr tmp_params_deriv = 0;
  CUdeviceptr tmp_value_sum_out = 0;
  CUdeviceptr tmp_deriv_sum_out = 0;
  CUdeviceptr tmp_self_repair_sum_out = 0;

  double* input_deriv_arg = input_deriv;
  double* params_deriv_arg = params_deriv;
  double* value_sum_out_arg = value_sum_out;
  double* deriv_sum_out_arg = deriv_sum_out;
  double* self_repair_sum_out_arg = self_repair_sum_out;

  int input_deriv_stride_arg = input_deriv_stride;
  int params_deriv_stride_arg = params_deriv_stride;
  int value_sum_out_stride_arg = value_sum_out_stride;
  int deriv_sum_out_stride_arg = deriv_sum_out_stride;
  int self_repair_sum_out_stride_arg = self_repair_sum_out_stride;

  if (input_deriv_arg == nullptr) {{
    input_deriv_stride_arg = input_cols;
    tmp_input_deriv = AllocBytes(sizeof(double) * (size_t)num_rows * input_deriv_stride_arg);
    input_deriv_arg = reinterpret_cast<double*>(tmp_input_deriv);
  }}

  if (params_deriv_arg == nullptr) {{
    params_deriv_stride_arg = cell_dim;
    tmp_params_deriv = AllocBytes(sizeof(double) * (size_t)3 * params_deriv_stride_arg);
    params_deriv_arg = reinterpret_cast<double*>(tmp_params_deriv);
  }}
  ZeroBytes(reinterpret_cast<CUdeviceptr>(params_deriv_arg),
            sizeof(double) * (size_t)3 * params_deriv_stride_arg, stream);

  if (value_sum_out_arg == nullptr) {{
    value_sum_out_stride_arg = cell_dim;
    tmp_value_sum_out = AllocBytes(sizeof(double) * (size_t)5 * value_sum_out_stride_arg);
    value_sum_out_arg = reinterpret_cast<double*>(tmp_value_sum_out);
    ZeroBytes(tmp_value_sum_out, sizeof(double) * (size_t)5 * value_sum_out_stride_arg, stream);
  }}

  if (deriv_sum_out_arg == nullptr) {{
    deriv_sum_out_stride_arg = cell_dim;
    tmp_deriv_sum_out = AllocBytes(sizeof(double) * (size_t)5 * deriv_sum_out_stride_arg);
    deriv_sum_out_arg = reinterpret_cast<double*>(tmp_deriv_sum_out);
    ZeroBytes(tmp_deriv_sum_out, sizeof(double) * (size_t)5 * deriv_sum_out_stride_arg, stream);
  }}

  if (self_repair_sum_out_arg == nullptr) {{
    self_repair_sum_out_stride_arg = cell_dim;
    tmp_self_repair_sum_out = AllocBytes(sizeof(double) * (size_t)5 * self_repair_sum_out_stride_arg);
    self_repair_sum_out_arg = reinterpret_cast<double*>(tmp_self_repair_sum_out);
  }}

  const float count_f32 = static_cast<float>(count);
  void* _a0 = (void*)&input;
  void* _a1 = (void*)&params;
  void* _a2 = (void*)&output_deriv;
  void* _a3 = (void*)&deriv_sum_in;
  void* _a4 = (void*)&self_repair_config;
  void* _a5 = (void*)&input_deriv_arg;
  void* _a6 = (void*)&params_deriv_arg;
  void* _a7 = (void*)&value_sum_out_arg;
  void* _a8 = (void*)&deriv_sum_out_arg;
  void* _a9 = (void*)&self_repair_sum_out_arg;
  void* _a10 = (void*)&cell_dim;
  void* _a11 = (void*)&have_dropout_mask;
  void* _a12 = (void*)&num_rows;
  void* _a13 = (void*)&input_stride;
  void* _a14 = (void*)&params_stride;
  void* _a15 = (void*)&output_deriv_stride;
  void* _a16 = (void*)&deriv_sum_in_stride;
  void* _a17 = (void*)&input_deriv_stride_arg;
  void* _a18 = (void*)&params_deriv_stride_arg;
  void* _a19 = (void*)&value_sum_out_stride_arg;
  void* _a20 = (void*)&deriv_sum_out_stride_arg;
  void* _a21 = (void*)&self_repair_sum_out_stride_arg;
  void* _a22 = (void*)&count_f32;
  void* _args[] = {{
      _a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7, _a8, _a9, _a10,
      _a11, _a12, _a13, _a14, _a15, _a16, _a17, _a18, _a19, _a20, _a21, _a22
  }};
  _TRI_CU_CHECK(cuLaunchKernel(
      g_triton_diff_lstm_nonlinearity_f64_function,
      (unsigned)((cell_dim + {BWD_BLOCK_N - 1}) / {BWD_BLOCK_N}),
      (unsigned)((num_rows + {BWD_BLOCK_M - 1}) / {BWD_BLOCK_M}), 1,
      TRITON_DIFF_LSTM_NONLINEARITY_F64_NUM_THREADS, 1, 1, TRITON_DIFF_LSTM_NONLINEARITY_F64_SHARED_MEM, stream, _args, nullptr));

  // See the float launcher above.  All caller-provided buffers keep this
  // path asynchronous; only the temporary-buffer compatibility fallback
  // synchronizes before freeing memory it owns.
  if (tmp_input_deriv != 0 || tmp_params_deriv != 0 ||
      tmp_value_sum_out != 0 || tmp_deriv_sum_out != 0 ||
      tmp_self_repair_sum_out != 0) {{
    _TRI_CU_CHECK(cuStreamSynchronize(stream));
    FreeIfAllocated(tmp_input_deriv);
    FreeIfAllocated(tmp_params_deriv);
    FreeIfAllocated(tmp_value_sum_out);
    FreeIfAllocated(tmp_deriv_sum_out);
    FreeIfAllocated(tmp_self_repair_sum_out);
  }}
}}
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sm", type=int, default=None)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available.")
        sys.exit(1)

    major, minor = torch.cuda.get_device_capability()
    sm = args.sm or (major * 10 + minor)
    print(f"[AOT] Target: sm_{sm}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    from kernels.cudamatrix.lstm import (
        diff_lstm_nonlinearity_kernel_f32,
        diff_lstm_nonlinearity_kernel_f64,
        lstm_nonlinearity_kernel_f32,
        lstm_nonlinearity_kernel_f64,
    )

    rows = 8
    cell_dim = 32
    dropout_dim = 3
    input_tensor = torch.randn(rows, 5 * cell_dim + dropout_dim, device="cuda", dtype=torch.float32)
    params_tensor = torch.randn(3, cell_dim, device="cuda", dtype=torch.float32)
    output_tensor = torch.empty(rows, 2 * cell_dim, device="cuda", dtype=torch.float32)
    grid_fwd = (
        (rows + FWD_BLOCK_M - 1) // FWD_BLOCK_M,
        (cell_dim + FWD_BLOCK_N - 1) // FWD_BLOCK_N,
    )
    lstm_nonlinearity_kernel_f32[grid_fwd](
        input_tensor,
        params_tensor,
        output_tensor,
        rows,
        cell_dim,
        input_tensor.stride(0),
        params_tensor.stride(0),
        output_tensor.stride(0),
        1,
        BLOCK_M=FWD_BLOCK_M,
        BLOCK_N=FWD_BLOCK_N,
    )
    torch.cuda.synchronize()
    ptx_fwd, kname_fwd, nthreads_fwd, shared_fwd = extract_ptx(lstm_nonlinearity_kernel_f32)
    print(f"[AOT] lstm_nonlinearity:       kernel={kname_fwd}, threads={nthreads_fwd}, shared={shared_fwd}")

    input_tensor_f64 = input_tensor.to(dtype=torch.float64)
    params_tensor_f64 = params_tensor.to(dtype=torch.float64)
    output_tensor_f64 = torch.empty(rows, 2 * cell_dim, device="cuda", dtype=torch.float64)
    lstm_nonlinearity_kernel_f64[grid_fwd](
        input_tensor_f64,
        params_tensor_f64,
        output_tensor_f64,
        rows,
        cell_dim,
        input_tensor_f64.stride(0),
        params_tensor_f64.stride(0),
        output_tensor_f64.stride(0),
        1,
        BLOCK_M=FWD_BLOCK_M,
        BLOCK_N=FWD_BLOCK_N,
    )
    torch.cuda.synchronize()
    ptx_fwd_f64, kname_fwd_f64, nthreads_fwd_f64, shared_fwd_f64 = extract_ptx(lstm_nonlinearity_kernel_f64)
    print(f"[AOT] lstm_nonlinearity_f64:   kernel={kname_fwd_f64}, threads={nthreads_fwd_f64}, shared={shared_fwd_f64}")

    output_deriv_tensor = torch.randn(rows, 2 * cell_dim, device="cuda", dtype=torch.float32)
    deriv_sum_in_tensor = torch.randn(5, cell_dim, device="cuda", dtype=torch.float64)
    self_repair_config_tensor = torch.randn(10, device="cuda", dtype=torch.float32)
    input_deriv_tensor = torch.empty_like(input_tensor)
    params_deriv_tensor = torch.zeros_like(params_tensor)
    value_sum_out_tensor = torch.zeros((5, cell_dim), device="cuda", dtype=torch.float64)
    deriv_sum_out_tensor = torch.zeros((5, cell_dim), device="cuda", dtype=torch.float64)
    self_repair_sum_out_tensor = torch.empty((5, cell_dim), device="cuda", dtype=torch.float32)
    grid_bwd = (
        (cell_dim + BWD_BLOCK_N - 1) // BWD_BLOCK_N,
        (rows + BWD_BLOCK_M - 1) // BWD_BLOCK_M,
    )
    diff_lstm_nonlinearity_kernel_f32[grid_bwd](
        input_tensor,
        params_tensor,
        output_deriv_tensor,
        deriv_sum_in_tensor,
        self_repair_config_tensor,
        input_deriv_tensor,
        params_deriv_tensor,
        value_sum_out_tensor,
        deriv_sum_out_tensor,
        self_repair_sum_out_tensor,
        cell_dim,
        1,
        rows,
        input_tensor.stride(0),
        params_tensor.stride(0),
        output_deriv_tensor.stride(0),
        deriv_sum_in_tensor.stride(0),
        input_deriv_tensor.stride(0),
        params_deriv_tensor.stride(0),
        value_sum_out_tensor.stride(0),
        deriv_sum_out_tensor.stride(0),
        self_repair_sum_out_tensor.stride(0),
        1.0,
        BLOCK_M=BWD_BLOCK_M,
        BLOCK_N=BWD_BLOCK_N,
    )
    torch.cuda.synchronize()
    ptx_bwd, kname_bwd, nthreads_bwd, shared_bwd = extract_ptx(diff_lstm_nonlinearity_kernel_f32)
    print(f"[AOT] diff_lstm_nonlinearity:  kernel={kname_bwd}, threads={nthreads_bwd}, shared={shared_bwd}")

    output_deriv_tensor_f64 = output_deriv_tensor.to(dtype=torch.float64)
    deriv_sum_in_tensor_f64 = deriv_sum_in_tensor.to(dtype=torch.float64)
    self_repair_config_tensor_f64 = self_repair_config_tensor.to(dtype=torch.float64)
    input_deriv_tensor_f64 = torch.empty_like(input_tensor_f64)
    params_deriv_tensor_f64 = torch.zeros_like(params_tensor_f64)
    value_sum_out_tensor_f64 = torch.zeros((5, cell_dim), device="cuda", dtype=torch.float64)
    deriv_sum_out_tensor_f64 = torch.zeros((5, cell_dim), device="cuda", dtype=torch.float64)
    self_repair_sum_out_tensor_f64 = torch.empty((5, cell_dim), device="cuda", dtype=torch.float64)
    diff_lstm_nonlinearity_kernel_f64[grid_bwd](
        input_tensor_f64,
        params_tensor_f64,
        output_deriv_tensor_f64,
        deriv_sum_in_tensor_f64,
        self_repair_config_tensor_f64,
        input_deriv_tensor_f64,
        params_deriv_tensor_f64,
        value_sum_out_tensor_f64,
        deriv_sum_out_tensor_f64,
        self_repair_sum_out_tensor_f64,
        cell_dim,
        1,
        rows,
        input_tensor_f64.stride(0),
        params_tensor_f64.stride(0),
        output_deriv_tensor_f64.stride(0),
        deriv_sum_in_tensor_f64.stride(0),
        input_deriv_tensor_f64.stride(0),
        params_deriv_tensor_f64.stride(0),
        value_sum_out_tensor_f64.stride(0),
        deriv_sum_out_tensor_f64.stride(0),
        self_repair_sum_out_tensor_f64.stride(0),
        1.0,
        BLOCK_M=BWD_BLOCK_M,
        BLOCK_N=BWD_BLOCK_N,
    )
    torch.cuda.synchronize()
    ptx_bwd_f64, kname_bwd_f64, nthreads_bwd_f64, shared_bwd_f64 = extract_ptx(diff_lstm_nonlinearity_kernel_f64)
    print(f"[AOT] diff_lstm_nonlinearity_f64: kernel={kname_bwd_f64}, threads={nthreads_bwd_f64}, shared={shared_bwd_f64}")

    write_ptx_h(
        OUTPUT_DIR / "triton_lstm_nonlinearity_f32_ptx.h",
        "TRITON_LSTM_NONLINEARITY_F32",
        kname_fwd,
        ptx_fwd,
        sm,
        nthreads_fwd,
        shared_fwd,
    )
    write_ptx_h(
        OUTPUT_DIR / "triton_lstm_nonlinearity_f64_ptx.h",
        "TRITON_LSTM_NONLINEARITY_F64",
        kname_fwd_f64,
        ptx_fwd_f64,
        sm,
        nthreads_fwd_f64,
        shared_fwd_f64,
    )
    write_ptx_h(
        OUTPUT_DIR / "triton_diff_lstm_nonlinearity_f32_ptx.h",
        "TRITON_DIFF_LSTM_NONLINEARITY_F32",
        kname_bwd,
        ptx_bwd,
        sm,
        nthreads_bwd,
        shared_bwd,
    )
    write_ptx_h(
        OUTPUT_DIR / "triton_diff_lstm_nonlinearity_f64_ptx.h",
        "TRITON_DIFF_LSTM_NONLINEARITY_F64",
        kname_bwd_f64,
        ptx_bwd_f64,
        sm,
        nthreads_bwd_f64,
        shared_bwd_f64,
    )
    (OUTPUT_DIR / "triton_lstm.h").write_text(_header_text())
    (OUTPUT_DIR / "triton_lstm.cc").write_text(_source_text())
    print(f"[AOT] Written: {OUTPUT_DIR / 'triton_lstm.h'}")
    print(f"[AOT] Written: {OUTPUT_DIR / 'triton_lstm.cc'}")


if __name__ == "__main__":
    main()
