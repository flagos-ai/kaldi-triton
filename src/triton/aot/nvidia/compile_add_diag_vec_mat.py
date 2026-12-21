#!/usr/bin/env python3
"""
AOT (Ahead-of-Time) compiler for add_diag_vec_mat Triton kernel.

Generates:
  - generated/cudamatrix/triton_add_diag_vec_mat_ptx.h  : embedded PTX string
  - generated/cudamatrix/triton_add_diag_vec_mat.h       : C callable header
  - generated/cudamatrix/triton_add_diag_vec_mat.cc      : CUDA Driver API launcher

Usage:
  python aot/compile_add_diag_vec_mat.py [--sm SM] [--block-m BM] [--block-n BN]

The generated C function signature:
  void triton_add_diag_vec_mat_f32(
      float* mat, const float* mat2, const float* vec,
      float alpha, float beta,
      int rows, int cols, int mat_stride,
      int mat2_row_stride, int mat2_col_stride,
      CUstream stream);
"""

import argparse
import os
import sys
import textwrap
from pathlib import Path

TRITON_ROOT = Path(__file__).resolve().parents[2]
ROOT = TRITON_ROOT
sys.path.insert(0, str(TRITON_ROOT))

import torch
import triton
import triton.language as tl
from kernels.cudamatrix.add_diag_vec_mat import add_diag_vec_mat_kernel_f32

OUTPUT_DIR = ROOT / "generated" / "cudamatrix"


def get_kernel_ptx(sm: int, block_m: int, block_n: int) -> tuple[str, str, int]:
    """
    Compile the Triton kernel and extract PTX.

    Returns:
        (ptx_string, kernel_name_in_ptx)
    """
    # Trigger JIT compilation by running the kernel once with the desired specialization
    rows, cols = 64, 64
    mat = torch.zeros(rows, cols, device="cuda", dtype=torch.float32)
    mat2 = torch.ones(rows, cols, device="cuda", dtype=torch.float32)
    vec = torch.ones(rows, device="cuda", dtype=torch.float32)

    block = block_m * block_n
    grid = ((rows * cols + block - 1) // block,)

    # Launch to trigger compilation.
    # Use mat2_col_stride=1 (normal layout); do_not_specialize ensures it's not folded.
    add_diag_vec_mat_kernel_f32[grid](
        mat, mat2, vec,
        1.0, 0.0,
        rows, cols,
        cols,   # mat_stride = cols for contiguous
        cols,   # mat2_row_stride
        1,      # mat2_col_stride (do_not_specialize keeps this as runtime param)
        BLOCK=block,
    )
    torch.cuda.synchronize()

    # Access the compiled kernel from cache
    # Triton caches compiled kernels keyed by (device, constants, ...)
    # The cache is stored in the JITFunction object
    compiled_kernel = None
    kernel_name = None

    # Try Triton 3.x cache API
    try:
        # In triton 3.x, the cache key encodes constants
        # Walk the cache to find our compiled kernel
        for device_id, device_cache in add_diag_vec_mat_kernel_f32.cache.items():
            for key, binary in device_cache.items():
                compiled_kernel = binary
                break
            if compiled_kernel:
                break
    except AttributeError:
        pass

    if compiled_kernel is None:
        raise RuntimeError(
            "Could not find compiled kernel in Triton cache. "
            "Ensure the kernel ran successfully above."
        )

    # Extract PTX from compiled kernel
    ptx = None
    if hasattr(compiled_kernel, 'asm') and 'ptx' in compiled_kernel.asm:
        ptx = compiled_kernel.asm['ptx']
    elif hasattr(compiled_kernel, 'metadata'):
        # Try alternative access
        ptx = getattr(compiled_kernel, 'ptx', None)

    if ptx is None:
        raise RuntimeError(
            "Could not extract PTX from compiled kernel. "
            f"Available attrs: {dir(compiled_kernel)}"
        )

    # Extract the kernel function name from PTX
    import re
    matches = re.findall(r'\.visible\s+\.entry\s+(\w+)', ptx)
    if not matches:
        matches = re.findall(r'\.entry\s+(\w+)', ptx)
    if not matches:
        raise RuntimeError(f"Could not find entry function name in PTX. PTX head:\n{ptx[:500]}")
    kernel_name = matches[0]

    # Extract num_warps from metadata (needed for correct block dim in cuLaunchKernel)
    num_warps = 4  # default
    if hasattr(compiled_kernel, 'metadata'):
        md = compiled_kernel.metadata
        if hasattr(md, 'num_warps'):
            num_warps = md.num_warps
    num_threads = num_warps * 32

    # Verify all 10 parameters are present (mat2_col_stride must not be folded)
    param_count = len(re.findall(r'\.param\s+\.\w+\s+\w+_param_\d+', ptx))
    print(f"[AOT] PTX param count: {param_count} (expected 10)")
    if param_count != 10:
        print(f"[AOT] WARNING: Expected 10 parameters, got {param_count}.")
        print(f"[AOT]   Some parameters may have been constant-folded by Triton.")
        print(f"[AOT]   mat2_col_stride specialization may limit generality.")

    print(f"[AOT] Compiled kernel: {kernel_name}")
    print(f"[AOT] num_warps={num_warps}, threads_per_block={num_threads}")
    print(f"[AOT] PTX size: {len(ptx)} bytes")

    return ptx, kernel_name, num_threads


def write_ptx_header(ptx: str, kernel_name: str, sm: int,
                     block_m: int, block_n: int, num_threads: int):
    """Write the PTX as a C string literal header."""
    out_path = OUTPUT_DIR / "triton_add_diag_vec_mat_ptx.h"

    # Escape the PTX for embedding in C string
    ptx_escaped = ptx.replace("\\", "\\\\").replace('"', '\\"').replace("\n", '\\n"\n    "')

    content = f"""\
// AUTO-GENERATED by aot/compile_add_diag_vec_mat.py -- DO NOT EDIT
// sm={sm}, BLOCK_M={block_m}, BLOCK_N={block_n}, threads_per_block={num_threads}
#pragma once

#define TRITON_ADD_DIAG_VEC_MAT_F32_KERNEL_NAME  "{kernel_name}"
#define TRITON_ADD_DIAG_VEC_MAT_F32_BLOCK        {block_m * block_n}
#define TRITON_ADD_DIAG_VEC_MAT_F32_SM           {sm}
#define TRITON_ADD_DIAG_VEC_MAT_F32_NUM_THREADS  {num_threads}

static const char* kTritonAddDiagVecMatF32PTX =
    "{ptx_escaped}";
"""
    out_path.write_text(content)
    print(f"[AOT] Written PTX header: {out_path}")


def write_c_header():
    """Write the public C/C++ header."""
    out_path = OUTPUT_DIR / "triton_add_diag_vec_mat.h"
    content = """\
// AUTO-GENERATED by aot/compile_add_diag_vec_mat.py -- DO NOT EDIT
// C/C++ callable interface for the Triton add_diag_vec_mat kernel.
//
// Corresponds to CUDA kernel:
//   _add_diag_vec_mat (src/cudamatrix/cu-kernels.cu:112)
// ANSI-C wrapper:
//   cudaF_add_diag_vec_mat (src/cudamatrix/cu-kernels-ansi.h:92)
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
 * Initialize the Triton add_diag_vec_mat kernel (loads PTX module).
 * Thread-safe; idempotent after the first call.
 * Must be called before any triton_add_diag_vec_mat_f32() invocation.
 */
void triton_add_diag_vec_mat_f32_init(void);

/**
 * Triton implementation of: mat += alpha * diag(vec) * mat2 + (beta-1)*mat
 *
 * Computes: mat[j,i] = alpha * vec[j] * mat2[j*mat2_row_stride + i*mat2_col_stride]
 *                    + beta * mat[j,i]
 *
 * Equivalent to: cudaF_add_diag_vec_mat
 *
 * @param mat               Device pointer to output matrix (float*, row-major)
 * @param mat2              Device pointer to input matrix (const float*)
 * @param vec               Device pointer to input vector (const float*, length=rows)
 * @param alpha             Scale factor for diag(vec)*mat2
 * @param beta              Scale factor for existing mat values
 * @param rows              Number of rows
 * @param cols              Number of cols
 * @param mat_stride        Row stride of mat in elements
 * @param mat2_row_stride   Row stride of mat2 in elements
 * @param mat2_col_stride   Col stride of mat2 in elements (1=normal, stride=transposed)
 * @param stream            CUDA stream for asynchronous execution
 */
void triton_add_diag_vec_mat_f32(
    float* mat,
    const float* mat2,
    const float* vec,
    float alpha,
    float beta,
    int rows,
    int cols,
    int mat_stride,
    int mat2_row_stride,
    int mat2_col_stride,
    CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif
"""
    out_path.write_text(content)
    print(f"[AOT] Written C header: {out_path}")


def write_cc_launcher(kernel_name: str, block_m: int, block_n: int):
    """Write the C++ launcher using CUDA Driver API."""
    out_path = OUTPUT_DIR / "triton_add_diag_vec_mat.cc"
    content = f"""\
// AUTO-GENERATED by aot/compile_add_diag_vec_mat.py -- DO NOT EDIT
// CUDA Driver API launcher for the Triton add_diag_vec_mat kernel.
//
// Uses CUDA Driver API (not Runtime API) to:
//   1. Load the embedded PTX via cuModuleLoadData()
//   2. Get the kernel function via cuModuleGetFunction()
//   3. Launch via cuLaunchKernel()
//
// This file has no dependency on Python or the Triton runtime at execution time.

#include "triton_add_diag_vec_mat.h"
#include "triton_add_diag_vec_mat_ptx.h"

#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>

// ---------------------------------------------------------------------------
// Internal state
// ---------------------------------------------------------------------------

static CUmodule   g_add_diag_vec_mat_module   = nullptr;
static CUfunction g_add_diag_vec_mat_function = nullptr;
static std::once_flag g_init_once;

#define TRITON_CU_CHECK(call)                                               \\
  do {{                                                                      \\
    CUresult _res = (call);                                                 \\
    if (_res != CUDA_SUCCESS) {{                                             \\
      const char* _err_str = nullptr;                                       \\
      cuGetErrorString(_res, &_err_str);                                    \\
      fprintf(stderr,                                                       \\
              "[triton_add_diag_vec_mat] CUDA Driver error %d: %s\\n"       \\
              "  at %s:%d\\n",                                               \\
              (int)_res, _err_str ? _err_str : "unknown",                   \\
              __FILE__, __LINE__);                                           \\
      abort();                                                              \\
    }}                                                                       \\
  }} while (0)

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

extern "C" void triton_add_diag_vec_mat_f32_init(void) {{
  std::call_once(g_init_once, []() {{
    // Initialize CUDA Driver API (safe to call even if Runtime is already init)
    CUresult cu_res = cuInit(0);
    if (cu_res != CUDA_SUCCESS) {{
      fprintf(stderr, "[triton] cuInit failed: %d\\n", (int)cu_res);
      abort();
    }}

    // Load the embedded PTX module
    TRITON_CU_CHECK(cuModuleLoadData(&g_add_diag_vec_mat_module,
                                     kTritonAddDiagVecMatF32PTX));

    // Get the entry function
    TRITON_CU_CHECK(cuModuleGetFunction(&g_add_diag_vec_mat_function,
                                        g_add_diag_vec_mat_module,
                                        TRITON_ADD_DIAG_VEC_MAT_F32_KERNEL_NAME));
  }});
}}

extern "C" void triton_add_diag_vec_mat_f32(
    float*       mat,
    const float* mat2,
    const float* vec,
    float        alpha,
    float        beta,
    int          rows,
    int          cols,
    int          mat_stride,
    int          mat2_row_stride,
    int          mat2_col_stride,
    CUstream     stream)
{{
  // Ensure module is loaded
  triton_add_diag_vec_mat_f32_init();

  // Grid dimensions matching the Triton kernel's program_id layout
  const int BLOCK = TRITON_ADD_DIAG_VEC_MAT_F32_BLOCK;
  unsigned int grid_x = (unsigned int)((rows * cols + BLOCK - 1) / BLOCK);
  unsigned int grid_y = 1;
  unsigned int grid_z = 1;

  // Block dimensions: must match num_warps * warp_size from Triton compilation.
  // This value is encoded in TRITON_ADD_DIAG_VEC_MAT_F32_NUM_THREADS.
  unsigned int block_x = TRITON_ADD_DIAG_VEC_MAT_F32_NUM_THREADS;
  unsigned int block_y = 1;
  unsigned int block_z = 1;

  // Pack kernel arguments (must match Triton kernel parameter order exactly)
  void* args[] = {{
    &mat,
    &mat2,
    &vec,
    &alpha,
    &beta,
    &rows,
    &cols,
    &mat_stride,
    &mat2_row_stride,
    &mat2_col_stride,
  }};

  TRITON_CU_CHECK(cuLaunchKernel(
    g_add_diag_vec_mat_function,
    grid_x, grid_y, grid_z,
    block_x, block_y, block_z,
    0,       // shared memory bytes
    stream,
    args,
    nullptr  // extra
  ));
}}
"""
    out_path.write_text(content)
    print(f"[AOT] Written C++ launcher: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="AOT compile add_diag_vec_mat Triton kernel")
    parser.add_argument("--sm", type=int, default=None,
                        help="Target SM version (e.g. 80 for A100). Auto-detected if not set.")
    parser.add_argument("--block-m", type=int, default=16, help="BLOCK_M tile size")
    parser.add_argument("--block-n", type=int, default=16, help="BLOCK_N tile size")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA not available. Cannot compile Triton kernels.")
        sys.exit(1)

    sm = args.sm
    if sm is None:
        major, minor = torch.cuda.get_device_capability()
        sm = major * 10 + minor
    print(f"[AOT] Target: sm_{sm}, BLOCK_M={args.block_m}, BLOCK_N={args.block_n}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Compile and extract PTX
    ptx, kernel_name, num_threads = get_kernel_ptx(sm, args.block_m, args.block_n)

    # Step 2: Write PTX header
    write_ptx_header(ptx, kernel_name, sm, args.block_m, args.block_n, num_threads)

    # Step 3: Write C header
    write_c_header()

    # Step 4: Write C++ launcher
    write_cc_launcher(kernel_name, args.block_m, args.block_n)

    print("\n[AOT] Done. Generated files:")
    for f in OUTPUT_DIR.glob("triton_add_diag_vec_mat*"):
        print(f"  {f}")
    print("\nNext steps:")
    print("  1. cd src/triton && cmake . -B build && cmake --build build")
    print("     OR just compile generated/cudamatrix/triton_add_diag_vec_mat.cc")
    print("  2. Link against -lcuda (CUDA Driver API)")
    print("  3. Set KALDI_KERNEL_BACKEND=triton before running Kaldi")


if __name__ == "__main__":
    main()
