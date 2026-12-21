#!/usr/bin/env python3
"""
AOT (Ahead-of-Time) compiler for Chain HMM Triton kernels.

Generates:
  - generated/chain/triton_chain_hmm_ptx.h   : embedded PTX strings
  - generated/chain/triton_chain_hmm.h        : C callable header
  - generated/chain/triton_chain_hmm.cc       : CUDA Driver API launchers

Kernels compiled:
  chain_hmm_forward_kernel   (forward HMM, one time step)
  chain_hmm_backward_kernel  (backward HMM + deriv accumulation)
  penalize_out_of_range_kernel

Usage:
  python aot/compile_chain.py [--sm SM] [--block-s BS]

The generated C function signatures:
  void triton_chain_hmm_forward_f32(
      const int* bt_first, const int* bt_second,
      const int* trans_hmm_state, const int* trans_pdf_id, const float* trans_prob,
      int num_sequences, int num_hmm_states,
      const float* probs, int prob_stride,
      const float* prev_alpha, float* this_alpha,
      CUstream stream);

  void triton_chain_hmm_backward_f32(
      const int* ft_first, const int* ft_second,
      const int* trans_hmm_state, const int* trans_pdf_id, const float* trans_prob,
      int num_sequences, int num_hmm_states,
      const float* probs, int prob_stride,
      const float* this_alpha, const float* next_beta,
      float* this_beta,
      float* log_prob_deriv, int log_prob_deriv_stride,
      CUstream stream);

  void triton_penalize_out_of_range_f32(
      const float* in_data, int rows, int cols, int in_stride,
      float limit, float scale,
      float* out_deriv, int out_stride,
      CUstream stream);
"""

import argparse
import os
import re
import sys
from pathlib import Path

TRITON_ROOT = Path(__file__).resolve().parents[2]
ROOT = TRITON_ROOT
sys.path.insert(0, str(TRITON_ROOT))

import torch
import triton

OUTPUT_DIR = ROOT / "generated" / "chain"


def get_kernel_ptx(kernel_fn, dummy_launch_fn, block_s: int, sm: int):
    """
    Compile a Triton kernel via a dummy launch and extract its PTX.

    Returns (ptx, kernel_name, num_threads).
    """
    dummy_launch_fn(block_s)
    torch.cuda.synchronize()

    compiled_kernel = None
    for device_id, device_cache in kernel_fn.cache.items():
        for key, binary in device_cache.items():
            compiled_kernel = binary
            break
        if compiled_kernel:
            break

    if compiled_kernel is None:
        raise RuntimeError(
            f"Could not find compiled kernel '{kernel_fn.__name__}' in Triton cache."
        )

    ptx = None
    if hasattr(compiled_kernel, "asm") and "ptx" in compiled_kernel.asm:
        ptx = compiled_kernel.asm["ptx"]

    if ptx is None:
        raise RuntimeError(
            f"Could not extract PTX from '{kernel_fn.__name__}'. "
            f"Available attrs: {dir(compiled_kernel)}"
        )

    matches = re.findall(r"\.visible\s+\.entry\s+(\w+)", ptx)
    if not matches:
        matches = re.findall(r"\.entry\s+(\w+)", ptx)
    if not matches:
        raise RuntimeError(f"Could not find entry name in PTX for {kernel_fn.__name__}")
    kernel_name = matches[0]

    num_warps = 4
    if hasattr(compiled_kernel, "metadata"):
        md = compiled_kernel.metadata
        if hasattr(md, "num_warps"):
            num_warps = md.num_warps
    num_threads = num_warps * 32

    print(f"[AOT] {kernel_fn.__name__}: PTX {len(ptx)} bytes, "
          f"entry={kernel_name}, threads={num_threads}")
    return ptx, kernel_name, num_threads


def compile_all(block_s: int, sm: int):
    """Compile all three chain HMM kernels and return their (ptx, name, threads) tuples."""
    from kernels.chain.chain_hmm import (
        chain_hmm_forward_kernel,
        chain_hmm_backward_kernel,
        penalize_out_of_range_kernel,
    )

    num_seq = 16
    num_hmm = 8
    num_trans = 32
    num_pdf = 10
    prob_stride = 16

    # ---- Forward ----
    bt_first  = torch.zeros(num_hmm, dtype=torch.int32, device="cuda")
    bt_second = torch.full((num_hmm,), num_trans, dtype=torch.int32, device="cuda")
    trans_hmm = torch.zeros(num_trans, dtype=torch.int32, device="cuda")
    trans_pdf = torch.zeros(num_trans, dtype=torch.int32, device="cuda")
    trans_p   = torch.ones(num_trans, dtype=torch.float32, device="cuda")
    probs     = torch.ones(num_pdf * prob_stride, dtype=torch.float32, device="cuda")
    prev_alpha = torch.ones((num_hmm + 1) * num_seq, dtype=torch.float32, device="cuda")
    this_alpha = torch.zeros(num_hmm * num_seq, dtype=torch.float32, device="cuda")
    next_beta  = torch.ones(num_hmm * num_seq,  dtype=torch.float32, device="cuda")
    this_beta  = torch.zeros(num_hmm * num_seq, dtype=torch.float32, device="cuda")
    log_deriv  = torch.zeros(num_pdf * prob_stride, dtype=torch.float32, device="cuda")

    grid_s = (num_seq + block_s - 1) // block_s

    def launch_forward(bs):
        chain_hmm_forward_kernel[(grid_s, num_hmm)](
            bt_first, bt_second,
            trans_hmm, trans_pdf, trans_p,
            num_seq, num_hmm,
            probs, prob_stride,
            prev_alpha, this_alpha,
            BLOCK_S=bs,
        )

    def launch_backward(bs):
        chain_hmm_backward_kernel[(grid_s, num_hmm)](
            bt_first, bt_second,
            trans_hmm, trans_pdf, trans_p,
            num_seq, num_hmm,
            probs, prob_stride,
            prev_alpha,  # reuse as this_alpha (same shape)
            next_beta, this_beta,
            log_deriv, prob_stride,
            BLOCK_S=bs,
        )

    rows, cols = 8, 16
    in_stride  = 16
    out_stride = 16
    in_data  = torch.randn(rows * in_stride,  dtype=torch.float32, device="cuda")
    out_data = torch.randn(rows * out_stride, dtype=torch.float32, device="cuda")

    def launch_penalize(bs):
        penalize_out_of_range_kernel[
            ((rows + 15) // 16, (cols + 7) // 8)
        ](
            in_data, rows, cols, in_stride,
            10.0, 1.0,
            out_data, out_stride,
            BLOCK_M=16, BLOCK_N=8,
        )

    fwd_ptx,  fwd_name,  fwd_threads  = get_kernel_ptx(chain_hmm_forward_kernel,   launch_forward,  block_s, sm)
    bwd_ptx,  bwd_name,  bwd_threads  = get_kernel_ptx(chain_hmm_backward_kernel,  launch_backward, block_s, sm)
    pen_ptx,  pen_name,  pen_threads  = get_kernel_ptx(penalize_out_of_range_kernel, launch_penalize, 16, sm)

    return (
        (fwd_ptx, fwd_name, fwd_threads),
        (bwd_ptx, bwd_name, bwd_threads),
        (pen_ptx, pen_name, pen_threads),
    )


def write_ptx_header(fwd, bwd, pen, block_s: int, sm: int):
    fwd_ptx, fwd_name, fwd_threads = fwd
    bwd_ptx, bwd_name, bwd_threads = bwd
    pen_ptx, pen_name, pen_threads = pen

    def escape(ptx):
        return ptx.replace("\\", "\\\\").replace('"', '\\"').replace("\n", '\\n"\n    "')

    out_path = OUTPUT_DIR / "triton_chain_hmm_ptx.h"
    content = f"""\
// AUTO-GENERATED by aot/compile_chain.py -- DO NOT EDIT
// sm={sm}, BLOCK_S={block_s}
#pragma once

// ---- Forward ----
#define TRITON_CHAIN_HMM_FORWARD_KERNEL_NAME  "{fwd_name}"
#define TRITON_CHAIN_HMM_FORWARD_BLOCK_S      {block_s}
#define TRITON_CHAIN_HMM_FORWARD_SM           {sm}
#define TRITON_CHAIN_HMM_FORWARD_NUM_THREADS  {fwd_threads}

static const char* kTritonChainHmmForwardPTX =
    "{escape(fwd_ptx)}";

// ---- Backward ----
#define TRITON_CHAIN_HMM_BACKWARD_KERNEL_NAME  "{bwd_name}"
#define TRITON_CHAIN_HMM_BACKWARD_BLOCK_S      {block_s}
#define TRITON_CHAIN_HMM_BACKWARD_SM           {sm}
#define TRITON_CHAIN_HMM_BACKWARD_NUM_THREADS  {bwd_threads}

static const char* kTritonChainHmmBackwardPTX =
    "{escape(bwd_ptx)}";

// ---- Penalize out of range ----
#define TRITON_PENALIZE_OOR_KERNEL_NAME    "{pen_name}"
#define TRITON_PENALIZE_OOR_BLOCK_M        16
#define TRITON_PENALIZE_OOR_BLOCK_N        8
#define TRITON_PENALIZE_OOR_SM             {sm}
#define TRITON_PENALIZE_OOR_NUM_THREADS    {pen_threads}

static const char* kTritonPenalizeOorPTX =
    "{escape(pen_ptx)}";
"""
    out_path.write_text(content)
    print(f"[AOT] Written PTX header: {out_path}")


def write_c_header():
    out_path = OUTPUT_DIR / "triton_chain_hmm.h"
    content = """\
// AUTO-GENERATED by aot/compile_chain.py -- DO NOT EDIT
// C/C++ callable interface for the Triton Chain HMM kernels.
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

/**
 * One step of the HMM forward algorithm (chain/LF-MMI denominator).
 *
 * this_alpha[h, s] = sum_{t in backward_transitions[h]} (
 *     prev_alpha[trans_hmm_state[t], s] * trans_prob[t] * probs[trans_pdf_id[t], s]
 * ) / prev_alpha[num_hmm_states, s]
 *
 * Equivalent to: cuda_chain_hmm_forward (chain/chain-kernels.cu)
 */
void triton_chain_hmm_forward_f32(
    const int*   bt_first,           // int32[num_hmm_states] -- transition range start
    const int*   bt_second,          // int32[num_hmm_states] -- transition range end
    const int*   trans_hmm_state,    // int32[num_transitions]
    const int*   trans_pdf_id,       // int32[num_transitions]
    const float* trans_prob,         // float32[num_transitions]
    int          num_sequences,
    int          num_hmm_states,
    const float* probs,              // float32[num_pdf * prob_stride]
    int          prob_stride,
    const float* prev_alpha,         // float32[(num_hmm_states+1) * num_sequences]
    float*       this_alpha,         // float32[num_hmm_states * num_sequences] -- output
    CUstream     stream);

/**
 * One step of the HMM backward algorithm + occupation posterior accumulation.
 *
 * Equivalent to: cuda_chain_hmm_backward (chain/chain-kernels.cu)
 */
void triton_chain_hmm_backward_f32(
    const int*   ft_first,
    const int*   ft_second,
    const int*   trans_hmm_state,
    const int*   trans_pdf_id,
    const float* trans_prob,
    int          num_sequences,
    int          num_hmm_states,
    const float* probs,
    int          prob_stride,
    const float* this_alpha,         // float32[(num_hmm_states+1) * num_sequences]
    const float* next_beta,          // float32[num_hmm_states * num_sequences]
    float*       this_beta,          // float32[num_hmm_states * num_sequences] -- output
    float*       log_prob_deriv,     // float32[num_pdf * log_prob_deriv_stride] -- accumulated
    int          log_prob_deriv_stride,
    CUstream     stream);

/**
 * Penalty derivative for out-of-range values.
 *
 * out_deriv[i, j] -= scale * (val - limit)  if val >  limit
 * out_deriv[i, j] -= scale * (val + limit)  if val < -limit
 *
 * Equivalent to: cuda_penalize_out_of_range (chain/chain-kernels.cu)
 */
void triton_penalize_out_of_range_f32(
    const float* in_data,
    int          rows,
    int          cols,
    int          in_stride,
    float        limit,
    float        scale,
    float*       out_deriv,
    int          out_stride,
    CUstream     stream);

#ifdef __cplusplus
}  // extern "C"
#endif

"""
    out_path.write_text(content)
    print(f"[AOT] Written C header: {out_path}")


def write_cc_launcher(fwd, bwd, pen, block_s: int):
    fwd_ptx, fwd_name, fwd_threads = fwd
    bwd_ptx, bwd_name, bwd_threads = bwd
    pen_ptx, pen_name, pen_threads = pen

    out_path = OUTPUT_DIR / "triton_chain_hmm.cc"
    content = f"""\
// AUTO-GENERATED by aot/compile_chain.py -- DO NOT EDIT
// CUDA Driver API launchers for Chain HMM Triton kernels.

#if HAVE_CUDA
#include "triton_chain_hmm.h"
#include "triton_chain_hmm_ptx.h"

#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#define TRITON_CU_CHECK(call)                                               \\
  do {{                                                                      \\
    CUresult _res = (call);                                                 \\
    if (_res != CUDA_SUCCESS) {{                                             \\
      const char* _err_str = nullptr;                                       \\
      cuGetErrorString(_res, &_err_str);                                    \\
      fprintf(stderr,                                                       \\
              "[triton_chain] CUDA Driver error %d: %s\\n  at %s:%d\\n",   \\
              (int)_res, _err_str ? _err_str : "unknown",                   \\
              __FILE__, __LINE__);                                           \\
      abort();                                                              \\
    }}                                                                       \\
  }} while (0)

// ---------------------------------------------------------------------------
// Module state
// ---------------------------------------------------------------------------

static CUmodule   g_fwd_module   = nullptr;
static CUfunction g_fwd_function = nullptr;
static CUmodule   g_bwd_module   = nullptr;
static CUfunction g_bwd_function = nullptr;
static CUmodule   g_pen_module   = nullptr;
static CUfunction g_pen_function = nullptr;

static std::once_flag g_fwd_once;
static std::once_flag g_bwd_once;
static std::once_flag g_pen_once;

// ---------------------------------------------------------------------------
// Forward init + launch
// ---------------------------------------------------------------------------

static void triton_chain_hmm_forward_f32_init() {{
  std::call_once(g_fwd_once, []() {{
    TRITON_CU_CHECK(cuInit(0));
    TRITON_CU_CHECK(cuModuleLoadData(&g_fwd_module, kTritonChainHmmForwardPTX));
    TRITON_CU_CHECK(cuModuleGetFunction(&g_fwd_function, g_fwd_module,
                                        TRITON_CHAIN_HMM_FORWARD_KERNEL_NAME));
  }});
}}

extern "C" void triton_chain_hmm_forward_f32(
    const int*   bt_first,
    const int*   bt_second,
    const int*   trans_hmm_state,
    const int*   trans_pdf_id,
    const float* trans_prob,
    int          num_sequences,
    int          num_hmm_states,
    const float* probs,
    int          prob_stride,
    const float* prev_alpha,
    float*       this_alpha,
    CUstream     stream)
{{
  triton_chain_hmm_forward_f32_init();

  const int BLOCK_S   = TRITON_CHAIN_HMM_FORWARD_BLOCK_S;
  unsigned int grid_s = (unsigned int)((num_sequences + BLOCK_S - 1) / BLOCK_S);
  unsigned int grid_h = (unsigned int)num_hmm_states;

  void* args[] = {{
    (void*)&bt_first, (void*)&bt_second,
    (void*)&trans_hmm_state, (void*)&trans_pdf_id, (void*)&trans_prob,
    &num_sequences, &num_hmm_states,
    (void*)&probs, &prob_stride,
    (void*)&prev_alpha, &this_alpha,
  }};

  TRITON_CU_CHECK(cuLaunchKernel(
    g_fwd_function,
    grid_s, grid_h, 1,
    TRITON_CHAIN_HMM_FORWARD_NUM_THREADS, 1, 1,
    0, stream, args, nullptr));
}}

// ---------------------------------------------------------------------------
// Backward init + launch
// ---------------------------------------------------------------------------

static void triton_chain_hmm_backward_f32_init() {{
  std::call_once(g_bwd_once, []() {{
    TRITON_CU_CHECK(cuInit(0));
    TRITON_CU_CHECK(cuModuleLoadData(&g_bwd_module, kTritonChainHmmBackwardPTX));
    TRITON_CU_CHECK(cuModuleGetFunction(&g_bwd_function, g_bwd_module,
                                        TRITON_CHAIN_HMM_BACKWARD_KERNEL_NAME));
  }});
}}

extern "C" void triton_chain_hmm_backward_f32(
    const int*   ft_first,
    const int*   ft_second,
    const int*   trans_hmm_state,
    const int*   trans_pdf_id,
    const float* trans_prob,
    int          num_sequences,
    int          num_hmm_states,
    const float* probs,
    int          prob_stride,
    const float* this_alpha,
    const float* next_beta,
    float*       this_beta,
    float*       log_prob_deriv,
    int          log_prob_deriv_stride,
    CUstream     stream)
{{
  triton_chain_hmm_backward_f32_init();

  const int BLOCK_S   = TRITON_CHAIN_HMM_BACKWARD_BLOCK_S;
  unsigned int grid_s = (unsigned int)((num_sequences + BLOCK_S - 1) / BLOCK_S);
  unsigned int grid_h = (unsigned int)num_hmm_states;

  void* args[] = {{
    (void*)&ft_first, (void*)&ft_second,
    (void*)&trans_hmm_state, (void*)&trans_pdf_id, (void*)&trans_prob,
    &num_sequences, &num_hmm_states,
    (void*)&probs, &prob_stride,
    (void*)&this_alpha, (void*)&next_beta, &this_beta,
    &log_prob_deriv, &log_prob_deriv_stride,
  }};

  TRITON_CU_CHECK(cuLaunchKernel(
    g_bwd_function,
    grid_s, grid_h, 1,
    TRITON_CHAIN_HMM_BACKWARD_NUM_THREADS, 1, 1,
    0, stream, args, nullptr));
}}

// ---------------------------------------------------------------------------
// Penalize out-of-range init + launch
// ---------------------------------------------------------------------------

static void triton_penalize_out_of_range_f32_init() {{
  std::call_once(g_pen_once, []() {{
    TRITON_CU_CHECK(cuInit(0));
    TRITON_CU_CHECK(cuModuleLoadData(&g_pen_module, kTritonPenalizeOorPTX));
    TRITON_CU_CHECK(cuModuleGetFunction(&g_pen_function, g_pen_module,
                                        TRITON_PENALIZE_OOR_KERNEL_NAME));
  }});
}}

extern "C" void triton_penalize_out_of_range_f32(
    const float* in_data,
    int          rows,
    int          cols,
    int          in_stride,
    float        limit,
    float        scale,
    float*       out_deriv,
    int          out_stride,
    CUstream     stream)
{{
  triton_penalize_out_of_range_f32_init();

  unsigned int grid_x = (unsigned int)((rows + TRITON_PENALIZE_OOR_BLOCK_M - 1)
                                        / TRITON_PENALIZE_OOR_BLOCK_M);
  unsigned int grid_y = (unsigned int)((cols + TRITON_PENALIZE_OOR_BLOCK_N - 1)
                                        / TRITON_PENALIZE_OOR_BLOCK_N);

  void* args[] = {{
    (void*)&in_data, &rows, &cols, &in_stride,
    &limit, &scale,
    &out_deriv, &out_stride,
  }};

  TRITON_CU_CHECK(cuLaunchKernel(
    g_pen_function,
    grid_x, grid_y, 1,
    TRITON_PENALIZE_OOR_NUM_THREADS, 1, 1,
    0, stream, args, nullptr));
}}

#endif  // HAVE_CUDA
"""
    out_path.write_text(content)
    print(f"[AOT] Written C++ launcher: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="AOT compile Chain HMM Triton kernels")
    parser.add_argument("--sm", type=int, default=None,
                        help="Target SM version (e.g. 80 for A100). Auto-detected if omitted.")
    parser.add_argument("--block-s", type=int, default=32,
                        help="BLOCK_S tile size along sequence dimension (default: 32)")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA not available.")
        sys.exit(1)

    sm = args.sm
    if sm is None:
        major, minor = torch.cuda.get_device_capability()
        sm = major * 10 + minor

    print(f"[AOT] Target: sm_{sm}, BLOCK_S={args.block_s}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fwd, bwd, pen = compile_all(args.block_s, sm)

    write_ptx_header(fwd, bwd, pen, args.block_s, sm)
    write_c_header()
    write_cc_launcher(fwd, bwd, pen, args.block_s)

    print("\n[AOT] Done. Generated files:")
    for f in sorted(OUTPUT_DIR.glob("triton_chain_hmm*")):
        print(f"  {f}")
    print("\nNext steps:")
    print("  cmake -B build && cmake --build build")
    print("  Set KALDI_KERNEL_BACKEND=triton before running Kaldi")


if __name__ == "__main__":
    main()
