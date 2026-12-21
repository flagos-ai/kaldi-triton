#!/usr/bin/env python3
"""
AOT compiler for cudadecoder/batched_nnet3 Triton kernels.

Generates:
  generated/cudadecoder/triton_build_batch_with_context_f32_ptx.h
  generated/cudadecoder/triton_build_batch_with_context_context_flush_f32_ptx.h
  generated/cudadecoder/triton_save_context_from_batch_f32_ptx.h
  generated/cudadecoder/triton_batched_nnet3.h
  generated/cudadecoder/triton_batched_nnet3.cc
"""

import argparse
import re
import sys
from pathlib import Path

TRITON_ROOT = Path(__file__).resolve().parents[2]
ROOT = TRITON_ROOT
sys.path.insert(0, str(TRITON_ROOT))

import torch

from kernels.cudadecoder.batched_nnet3 import (
    build_batch_with_context_kernel_f32,
    build_batch_with_context_context_flush_kernel_f32,
    save_context_from_batch_kernel_f32,
)

OUTPUT_DIR = ROOT / "generated" / "cudadecoder"


def extract_ptx(jit_fn):
    compiled = None
    for _, dev_cache in jit_fn.cache.items():
        for _, binary in dev_cache.items():
            compiled = binary
            break
        if compiled:
            break
    if compiled is None:
        raise RuntimeError("Kernel not found in Triton cache.")
    ptx = compiled.asm.get("ptx")
    if ptx is None:
        raise RuntimeError("No PTX in compiled kernel.")
    matches = re.findall(r"\.visible\s+\.entry\s+(\w+)", ptx)
    if not matches:
        matches = re.findall(r"\.entry\s+(\w+)", ptx)
    if not matches:
        raise RuntimeError("Failed to extract PTX entry name.")
    kname = matches[0]
    num_warps = getattr(getattr(compiled, "metadata", None), "num_warps", 4)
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


def ptx_var(name):
    return "k" + "".join(w.title() for w in name.split("_")) + "PTX"


def emit_header():
    header = """\
// AUTO-GENERATED -- DO NOT EDIT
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
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

void triton_build_batch_with_context_f32_init(void);
void triton_build_batch_with_context_f32(
    const int64_t* d_batch_slot_assignement,
    const float* d_all_context_frames,
    float* d_batch_with_context,
    float* d_batch_ivectors,
    int batch_size,
    int input_dim,
    int ivector_dim,
    int total_nnet_left_context,
    int d_all_context_frames_channel_stride,
    int d_all_context_frames_frame_stride,
    int d_batch_with_context_batch_stride,
    int d_batch_with_context_frame_stride,
    int d_features_frame_stride,
    int d_batch_ivectors_stride,
    CUstream stream);

void triton_build_batch_with_context_context_flush_f32_init(void);
void triton_build_batch_with_context_context_flush_f32(
    const int64_t* d_batch_slot_assignement,
    const float* d_all_context_frames,
    float* d_batch_with_context,
    float* d_batch_ivectors,
    int batch_size,
    int input_dim,
    int ivector_dim,
    int total_nnet_right_context,
    int d_all_context_frames_channel_stride,
    int d_all_context_frames_frame_stride,
    int d_batch_with_context_batch_stride,
    int d_batch_with_context_frame_stride,
    int d_batch_ivectors_stride,
    CUstream stream);

void triton_save_context_from_batch_f32_init(void);
void triton_save_context_from_batch_f32(
    const int64_t* d_batch_slot_assignement,
    float* d_all_context_frames,
    const float* d_batch_with_context,
    int batch_size,
    int input_dim,
    int total_nnet_left_context,
    int total_nnet_right_context,
    int total_nnet_context,
    int d_all_context_frames_channel_stride,
    int d_all_context_frames_frame_stride,
    int d_batch_with_context_batch_stride,
    int d_batch_with_context_frame_stride,
    CUstream stream);

#ifdef __cplusplus
}
#endif
"""
    (OUTPUT_DIR / "triton_batched_nnet3.h").write_text(header)


def emit_cc():
    cc = f"""\
// AUTO-GENERATED -- DO NOT EDIT
#include "triton_build_batch_with_context_f32_ptx.h"
#include "triton_build_batch_with_context_context_flush_f32_ptx.h"
#include "triton_save_context_from_batch_f32_ptx.h"
#include "triton_batched_nnet3.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>

#define _TRI_CU_CHECK(call) \\
  do {{ CUresult _r = (call); \\
    if (_r != CUDA_SUCCESS) {{ \\
      const char* _e = nullptr; cuGetErrorString(_r, &_e); \\
      fprintf(stderr, "[triton] CUDA Driver error %d: %s at %s:%d\\n", \\
              (int)_r, _e ? _e : "?", __FILE__, __LINE__); abort(); }} \\
  }} while (0)

static CUmodule g_triton_build_batch_with_context_f32_module = nullptr;
static CUfunction g_triton_build_batch_with_context_f32_function = nullptr;
static std::once_flag g_triton_build_batch_with_context_f32_once;

extern "C" void triton_build_batch_with_context_f32_init(void) {{
  std::call_once(g_triton_build_batch_with_context_f32_once, []() {{
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_build_batch_with_context_f32_module,
        {ptx_var("build_batch_with_context_f32")}));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_build_batch_with_context_f32_function,
        g_triton_build_batch_with_context_f32_module,
        TRITON_BUILD_BATCH_WITH_CONTEXT_F32_KERNEL_NAME));
  }});
}}

extern "C" void triton_build_batch_with_context_f32(
    const int64_t* d_batch_slot_assignement,
    const float* d_all_context_frames,
    float* d_batch_with_context,
    float* d_batch_ivectors,
    int batch_size,
    int input_dim,
    int ivector_dim,
    int total_nnet_left_context,
    int d_all_context_frames_channel_stride,
    int d_all_context_frames_frame_stride,
    int d_batch_with_context_batch_stride,
    int d_batch_with_context_frame_stride,
    int d_features_frame_stride,
    int d_batch_ivectors_stride,
    CUstream stream) {{
  triton_build_batch_with_context_f32_init();
  int max_frames = batch_size == 0 ? 0 : d_batch_with_context_batch_stride / d_batch_with_context_frame_stride;
  int max_dim = input_dim > ivector_dim ? input_dim : ivector_dim;
  unsigned gx = (unsigned)((max_dim + 127) / 128);
  unsigned gy = (unsigned)max_frames;
  unsigned gz = (unsigned)batch_size;
  void* _a0 = (void*)&d_batch_slot_assignement;
  void* _a1 = (void*)&d_all_context_frames;
  void* _a2 = (void*)&d_batch_with_context;
  void* _a3 = (void*)&d_batch_ivectors;
  void* _a4 = (void*)&batch_size;
  void* _a5 = (void*)&input_dim;
  void* _a6 = (void*)&ivector_dim;
  void* _a7 = (void*)&total_nnet_left_context;
  void* _a8 = (void*)&d_all_context_frames_channel_stride;
  void* _a9 = (void*)&d_all_context_frames_frame_stride;
  void* _a10 = (void*)&d_batch_with_context_batch_stride;
  void* _a11 = (void*)&d_batch_with_context_frame_stride;
  void* _a12 = (void*)&d_features_frame_stride;
  void* _a13 = (void*)&d_batch_ivectors_stride;
  void* _a14 = (void*)&max_frames;
  void* _args[] = {{_a0,_a1,_a2,_a3,_a4,_a5,_a6,_a7,_a8,_a9,_a10,_a11,_a12,_a13,_a14}};
  _TRI_CU_CHECK(cuLaunchKernel(
      g_triton_build_batch_with_context_f32_function,
      gx, gy, gz,
      TRITON_BUILD_BATCH_WITH_CONTEXT_F32_NUM_THREADS, 1, 1,
      0, stream, _args, nullptr));
}}

static CUmodule g_triton_build_batch_with_context_context_flush_f32_module = nullptr;
static CUfunction g_triton_build_batch_with_context_context_flush_f32_function = nullptr;
static std::once_flag g_triton_build_batch_with_context_context_flush_f32_once;

extern "C" void triton_build_batch_with_context_context_flush_f32_init(void) {{
  std::call_once(g_triton_build_batch_with_context_context_flush_f32_once, []() {{
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_build_batch_with_context_context_flush_f32_module,
        {ptx_var("build_batch_with_context_context_flush_f32")}));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_build_batch_with_context_context_flush_f32_function,
        g_triton_build_batch_with_context_context_flush_f32_module,
        TRITON_BUILD_BATCH_WITH_CONTEXT_CONTEXT_FLUSH_F32_KERNEL_NAME));
  }});
}}

extern "C" void triton_build_batch_with_context_context_flush_f32(
    const int64_t* d_batch_slot_assignement,
    const float* d_all_context_frames,
    float* d_batch_with_context,
    float* d_batch_ivectors,
    int batch_size,
    int input_dim,
    int ivector_dim,
    int total_nnet_right_context,
    int d_all_context_frames_channel_stride,
    int d_all_context_frames_frame_stride,
    int d_batch_with_context_batch_stride,
    int d_batch_with_context_frame_stride,
    int d_batch_ivectors_stride,
    CUstream stream) {{
  triton_build_batch_with_context_context_flush_f32_init();
  int max_frames = batch_size == 0 ? 0 : d_batch_with_context_batch_stride / d_batch_with_context_frame_stride;
  int max_dim = input_dim > ivector_dim ? input_dim : ivector_dim;
  unsigned gx = (unsigned)((max_dim + 127) / 128);
  unsigned gy = (unsigned)max_frames;
  unsigned gz = (unsigned)batch_size;
  void* _a0 = (void*)&d_batch_slot_assignement;
  void* _a1 = (void*)&d_all_context_frames;
  void* _a2 = (void*)&d_batch_with_context;
  void* _a3 = (void*)&d_batch_ivectors;
  void* _a4 = (void*)&batch_size;
  void* _a5 = (void*)&input_dim;
  void* _a6 = (void*)&ivector_dim;
  void* _a7 = (void*)&total_nnet_right_context;
  void* _a8 = (void*)&d_all_context_frames_channel_stride;
  void* _a9 = (void*)&d_all_context_frames_frame_stride;
  void* _a10 = (void*)&d_batch_with_context_batch_stride;
  void* _a11 = (void*)&d_batch_with_context_frame_stride;
  void* _a12 = (void*)&d_batch_ivectors_stride;
  void* _a13 = (void*)&max_frames;
  void* _args[] = {{_a0,_a1,_a2,_a3,_a4,_a5,_a6,_a7,_a8,_a9,_a10,_a11,_a12,_a13}};
  _TRI_CU_CHECK(cuLaunchKernel(
      g_triton_build_batch_with_context_context_flush_f32_function,
      gx, gy, gz,
      TRITON_BUILD_BATCH_WITH_CONTEXT_CONTEXT_FLUSH_F32_NUM_THREADS, 1, 1,
      0, stream, _args, nullptr));
}}

static CUmodule g_triton_save_context_from_batch_f32_module = nullptr;
static CUfunction g_triton_save_context_from_batch_f32_function = nullptr;
static std::once_flag g_triton_save_context_from_batch_f32_once;

extern "C" void triton_save_context_from_batch_f32_init(void) {{
  std::call_once(g_triton_save_context_from_batch_f32_once, []() {{
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(
        &g_triton_save_context_from_batch_f32_module,
        {ptx_var("save_context_from_batch_f32")}));
    _TRI_CU_CHECK(cuModuleGetFunction(
        &g_triton_save_context_from_batch_f32_function,
        g_triton_save_context_from_batch_f32_module,
        TRITON_SAVE_CONTEXT_FROM_BATCH_F32_KERNEL_NAME));
  }});
}}

extern "C" void triton_save_context_from_batch_f32(
    const int64_t* d_batch_slot_assignement,
    float* d_all_context_frames,
    const float* d_batch_with_context,
    int batch_size,
    int input_dim,
    int total_nnet_left_context,
    int total_nnet_right_context,
    int total_nnet_context,
    int d_all_context_frames_channel_stride,
    int d_all_context_frames_frame_stride,
    int d_batch_with_context_batch_stride,
    int d_batch_with_context_frame_stride,
    CUstream stream) {{
  triton_save_context_from_batch_f32_init();
  int max_frames = total_nnet_context;
  unsigned gx = (unsigned)((input_dim + 127) / 128);
  unsigned gy = (unsigned)max_frames;
  unsigned gz = (unsigned)batch_size;
  void* _a0 = (void*)&d_batch_slot_assignement;
  void* _a1 = (void*)&d_all_context_frames;
  void* _a2 = (void*)&d_batch_with_context;
  void* _a3 = (void*)&batch_size;
  void* _a4 = (void*)&input_dim;
  void* _a5 = (void*)&total_nnet_left_context;
  void* _a6 = (void*)&total_nnet_right_context;
  void* _a7 = (void*)&total_nnet_context;
  void* _a8 = (void*)&d_all_context_frames_channel_stride;
  void* _a9 = (void*)&d_all_context_frames_frame_stride;
  void* _a10 = (void*)&d_batch_with_context_batch_stride;
  void* _a11 = (void*)&d_batch_with_context_frame_stride;
  void* _a12 = (void*)&max_frames;
  void* _args[] = {{_a0,_a1,_a2,_a3,_a4,_a5,_a6,_a7,_a8,_a9,_a10,_a11,_a12}};
  _TRI_CU_CHECK(cuLaunchKernel(
      g_triton_save_context_from_batch_f32_function,
      gx, gy, gz,
      TRITON_SAVE_CONTEXT_FROM_BATCH_F32_NUM_THREADS, 1, 1,
      0, stream, _args, nullptr));
}}
"""
    (OUTPUT_DIR / "triton_batched_nnet3.cc").write_text(cc)


def _make_assignments(feature_ptr, ivector_ptr, ichannel, n_ctx, n_new, device):
    data = torch.tensor(
        [ichannel, n_ctx, n_new, feature_ptr, ivector_ptr, 0],
        dtype=torch.int64,
        device=device,
    )
    return data


def warmup_and_emit(sm: int):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    input_dim = 64
    ivector_dim = 32
    batch_size = 2
    total_left = 4
    total_right = 3
    total_context = total_left + total_right
    max_frames = 16

    ctx = torch.randn(batch_size * total_context, input_dim, device=device, dtype=torch.float32)
    out = torch.zeros(batch_size * max_frames, input_dim, device=device, dtype=torch.float32)
    ivecs = torch.zeros(batch_size, ivector_dim, device=device, dtype=torch.float32)
    feats = torch.randn(batch_size * 8, input_dim, device=device, dtype=torch.float32)
    slot0_ivec = torch.randn(ivector_dim, device=device, dtype=torch.float32)
    slot1_ivec = torch.randn(ivector_dim, device=device, dtype=torch.float32)
    assign = torch.cat([
        _make_assignments(feats.data_ptr(), slot0_ivec.data_ptr(), 0, 0, 5, device),
        _make_assignments((feats[8:]).data_ptr(), slot1_ivec.data_ptr(), 1, 3, 4, device),
    ])
    assign_flush = torch.cat([
        _make_assignments(feats.data_ptr(), slot0_ivec.data_ptr(), 0, 5, 0, device),
        _make_assignments((feats[8:]).data_ptr(), slot1_ivec.data_ptr(), 1, 4, 0, device),
    ])

    grid = (1, max_frames, batch_size)
    build_batch_with_context_kernel_f32[grid](
        assign, ctx, out, ivecs,
        batch_size, input_dim, ivector_dim, total_left,
        total_context * input_dim, input_dim,
        max_frames * input_dim, input_dim,
        input_dim, ivector_dim,
        max_frames,
        BLOCK_D=128,
    )
    torch.cuda.synchronize()

    ptx, kname, nth = extract_ptx(build_batch_with_context_kernel_f32)
    write_ptx_h(
        OUTPUT_DIR / "triton_build_batch_with_context_f32_ptx.h",
        "TRITON_BUILD_BATCH_WITH_CONTEXT_F32",
        kname, ptx, sm, nth,
    )

    flush_out = torch.zeros_like(out)
    build_batch_with_context_context_flush_kernel_f32[grid](
        assign_flush, ctx, flush_out, ivecs,
        batch_size, input_dim, ivector_dim, total_right,
        total_context * input_dim, input_dim,
        max_frames * input_dim, input_dim,
        ivector_dim,
        max_frames,
        BLOCK_D=128,
    )
    torch.cuda.synchronize()

    ptx, kname, nth = extract_ptx(build_batch_with_context_context_flush_kernel_f32)
    write_ptx_h(
        OUTPUT_DIR / "triton_build_batch_with_context_context_flush_f32_ptx.h",
        "TRITON_BUILD_BATCH_WITH_CONTEXT_CONTEXT_FLUSH_F32",
        kname, ptx, sm, nth,
    )

    save_context_from_batch_kernel_f32[grid](
        assign_flush, ctx, out,
        batch_size, input_dim, total_left, total_right, total_context,
        total_context * input_dim, input_dim,
        max_frames * input_dim, input_dim,
        max_frames,
        BLOCK_D=128,
    )
    torch.cuda.synchronize()

    ptx, kname, nth = extract_ptx(save_context_from_batch_kernel_f32)
    write_ptx_h(
        OUTPUT_DIR / "triton_save_context_from_batch_f32_ptx.h",
        "TRITON_SAVE_CONTEXT_FROM_BATCH_F32",
        kname, ptx, sm, nth,
    )

    emit_header()
    emit_cc()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sm", type=int, default=None)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    major, minor = torch.cuda.get_device_capability()
    sm = args.sm or (major * 10 + minor)
    warmup_and_emit(sm)
    print(f"[AOT] Generated batched_nnet3 launchers in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
