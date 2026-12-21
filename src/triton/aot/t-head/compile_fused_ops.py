#!/usr/bin/env python3
"""
AOT (Ahead-of-Time) compiler for fused inference Triton kernels on
CUDA-compatible platforms (T-HEAD and NVIDIA).

The T-HEAD platform uses a CUDA-compatible SDK at /usr/local/PPU_SDK/CUDA_SDK/;
the NVIDIA entry point uses the local CUDA toolkit and detected GPU SM.

Generated files in generated/cudamatrix/:
  triton_matmul_bias_relu_f32_cubin.h    - cubin for matmul_bias_relu
  triton_scale_bias_f32_cubin.h          - cubin for scale_bias
  triton_residual_add_relu_f32_cubin.h   - cubin for residual_add_relu
  triton_reorder_matmul_f32_cubin.h      - cubin for reorder_matmul
  triton_fused_ops.h                     - combined C header
  triton_fused_ops.cc                    - CUDA Driver API launcher

C function signatures (identical to the Cambricon C-ABI contract consumed by
cu-matrix.cc under HAVE_TRITON_FUSED_OPS):
  void triton_matmul_bias_relu_f32_init(void);
  void triton_matmul_bias_relu_f32(const float* a, const float* b,
      const float* bias, float* c,
      int M, int N, int K, int lda, int ldb, int ldc, int relu,
      CUstream stream);
  void triton_scale_bias_f32_init(void);
  void triton_scale_bias_f32(const float* x, const float* scale,
      const float* bias, float* y,
      int rows, int cols, int x_stride, int y_stride, int vec_stride,
      CUstream stream);
  void triton_residual_add_relu_f32_init(void);
  void triton_residual_add_relu_f32(const float* x, const float* residual,
      float* y,
      int rows, int cols, int x_stride, int residual_stride, int y_stride,
      CUstream stream);
  void triton_reorder_matmul_f32_init(void);
  void triton_reorder_matmul_f32(const float* a, const int* order,
      const float* b, float* c,
      int M, int N, int K, int lda, int lorder, int ldb, int ldc,
      CUstream stream);

Usage:
  python aot/t-head/compile_fused_ops.py [--sm SM]
"""

import argparse
import json
import os
import sys
from pathlib import Path

TRITON_ROOT = Path(__file__).resolve().parents[2]
ROOT = TRITON_ROOT
sys.path.insert(0, str(TRITON_ROOT))

import torch

OUTPUT_DIR = ROOT / "generated" / "cudamatrix"

# The CUDA-compatible launcher is shared by T-Head and NVIDIA.  Keep one
# implementation so both platforms compile the same C ABI and kernel
# specialization; the NVIDIA entry point sets this value before delegating.
AOT_PLATFORM = os.environ.get("KALDI_AOT_FUSED_PLATFORM", "t-head").lower()
AOT_PLATFORM_LABEL = {
    "nvidia": "NVIDIA",
    "t-head": "T-HEAD ZW810E",
}.get(AOT_PLATFORM, AOT_PLATFORM)
AOT_GENERATOR = f"aot/{AOT_PLATFORM}/compile_fused_ops.py"

# CUDA-compatible SDK used for the printed next-steps guidance (and, on
# T-Head, by callers following it).  The NVIDIA entry point links the
# launcher itself, so this is only informational there.
if AOT_PLATFORM == "t-head":
    AOT_CUDA_SDK = os.environ.get("T_HEAD_CUDA_PATH", "/usr/local/PPU_SDK/CUDA_SDK")
else:
    AOT_CUDA_SDK = (os.environ.get("CUDATKDIR")
                    or os.environ.get("CUDA_HOME")
                    or os.environ.get("CUDA_PATH")
                    or "/usr/local/cuda")

# Tile sizes (match the Cambricon AOT contract for the same kernels: 16x16
# tiles for the fused epilogues, 32x32 for the gather-GEMM).
BLOCK_M_MBR = 16   # matmul_bias_relu
BLOCK_N_MBR = 16
BLOCK_K_MBR = 16
BLOCK_M_SB = 16    # scale_bias
BLOCK_N_SB = 16
BLOCK_M_RAR = 16   # residual_add_relu
BLOCK_N_RAR = 16
BLOCK_M_RM = 32    # reorder_matmul
BLOCK_N_RM = 32
BLOCK_K_RM = 32

DEFAULT_SM = 80   # T-HEAD ZW810E compute capability 8.0


# ---------------------------------------------------------------------------
# cubin extraction
# ---------------------------------------------------------------------------

def extract_cubin(jit_fn):
    """Walk the Triton JIT cache and return (cubin, kernel_name, num_threads, shared_mem)."""
    compiled = None
    for _, dev_cache in jit_fn.cache.items():
        for _, binary in dev_cache.items():
            compiled = binary
            break
        if compiled:
            break
    if compiled is None:
        raise RuntimeError("Kernel not in Triton cache after warm-up launch.")

    cubin = None
    if hasattr(compiled, 'asm'):
        cubin = compiled.asm.get('cubin')
    if cubin is None:
        asm_keys = list(compiled.asm.keys()) if hasattr(compiled, 'asm') else []
        raise RuntimeError(
            f"No cubin in compiled kernel. Available asm keys: {asm_keys}"
        )

    metadata = getattr(compiled, 'metadata', None)
    kernel_name = getattr(metadata, 'name', None) if metadata is not None else None
    if kernel_name is None:
        kernel_name = getattr(compiled, 'name', None)
    if kernel_name is None:
        raise RuntimeError(f"Cannot determine kernel name. Attrs: {dir(compiled)}")

    num_warps = getattr(metadata, 'num_warps', 4) if metadata is not None else 4
    shared_mem = getattr(metadata, 'shared', 0) if metadata is not None else 0
    num_threads = num_warps * 32

    return bytes(cubin), kernel_name, num_threads, shared_mem


# ---------------------------------------------------------------------------
# cubin header writer
# ---------------------------------------------------------------------------

def write_cubin_header(out_path: Path, macro: str, kernel_name: str,
                       cubin: bytes, sm: int, num_threads: int):
    hex_lines = []
    num_chunks = (len(cubin) + 15) // 16
    for idx, i in enumerate(range(0, len(cubin), 16)):
        chunk = cubin[i:i+16]
        hex_vals = ', '.join(f'0x{b:02x}' for b in chunk)
        comma = ',' if idx < num_chunks - 1 else ''
        hex_lines.append(f'    {hex_vals}{comma}')

    parts = macro.replace("TRITON_", "").split("_")
    var = "k" + "".join(w.title() for w in parts) + "Cubin"

    content = f"""\
// AUTO-GENERATED by {AOT_GENERATOR} -- DO NOT EDIT
// sm={sm}, threads_per_block={num_threads}
// Platform: {AOT_PLATFORM_LABEL}
// Format: cubin (ELF binary), loaded via cuModuleLoadData
#pragma once

#include <stddef.h>

#define {macro}_KERNEL_NAME  "{kernel_name}"
#define {macro}_SM           {sm}
#define {macro}_NUM_THREADS  {num_threads}

static const unsigned char {var}[] = {{
{chr(10).join(hex_lines)}
}};

static const size_t {var}Size = sizeof({var});
"""
    out_path.write_text(content)
    print(f"[AOT] Written cubin header: {out_path}")


# ---------------------------------------------------------------------------
# Combined C header writer
# ---------------------------------------------------------------------------

def write_combined_header(out_path: Path):
    content = """\
// AUTO-GENERATED by __AOT_GENERATOR__ -- DO NOT EDIT
// C/C++ callable interface for Triton fused inference kernels.
// Platform: __AOT_PLATFORM_LABEL__
//
// The signatures match the Cambricon fused_ops C-ABI contract that
// cudamatrix/cu-matrix.cc consumes under HAVE_TRITON_FUSED_OPS.
#pragma once

#include <cuda.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void triton_matmul_bias_relu_f32_init(void);
/** C = relu(A @ B.T + bias), B laid out as [N, K]. */
void triton_matmul_bias_relu_f32(
    const float* a, const float* b, const float* bias, float* c,
    int M, int N, int K, int lda, int ldb, int ldc, int relu,
    CUstream stream);

void triton_scale_bias_f32_init(void);
/** Y[r,c] = X[r,c] * scale[c] + bias[c]. */
void triton_scale_bias_f32(
    const float* x, const float* scale, const float* bias, float* y,
    int rows, int cols, int x_stride, int y_stride, int vec_stride,
    CUstream stream);

void triton_residual_add_relu_f32_init(void);
/** Y = relu(X + residual). */
void triton_residual_add_relu_f32(
    const float* x, const float* residual, float* y,
    int rows, int cols, int x_stride, int residual_stride, int y_stride,
    CUstream stream);

void triton_reorder_matmul_f32_init(void);
/** C = gather(A, order) @ B.T; the gather is fused into the GEMM loads. */
void triton_reorder_matmul_f32(
    const float* a, const int* order, const float* b, float* c,
    int M, int N, int K, int lda, int lorder, int ldb, int ldc,
    CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif
"""
    content = content.replace("__AOT_GENERATOR__", AOT_GENERATOR)
    content = content.replace("__AOT_PLATFORM_LABEL__", AOT_PLATFORM_LABEL)
    out_path.write_text(content)
    print(f"[AOT] Written combined header: {out_path}")


# ---------------------------------------------------------------------------
# Combined .cc launcher writer
# ---------------------------------------------------------------------------

def write_combined_launcher(out_path: Path,
                            cubin_includes: list, launchers: list):
    incs = "\n".join(f'#include "{p}"' for p in cubin_includes)
    body = "\n\n".join(launchers)
    content = f"""\
// AUTO-GENERATED by {AOT_GENERATOR} -- DO NOT EDIT
// Combined CUDA Driver API launchers for Triton fused inference kernels.
// Platform: {AOT_PLATFORM_LABEL}
#include "triton_fused_ops.h"
{incs}

#include <cuda.h>
#include <cstdio>
#include <mutex>

#define _TRI_FUSED_CU_CHECK(call) \\
  do {{ CUresult _r = (call); \\
    if (_r != CUDA_SUCCESS) {{ \\
      const char* _e = nullptr; cuGetErrorString(_r, &_e); \\
      fprintf(stderr, "[triton_fused_ops] CUDA error %d: %s at %s:%d\\n", \\
              (int)_r, _e ? _e : "?", __FILE__, __LINE__); abort(); }} \\
  }} while (0)

{body}
"""
    out_path.write_text(content)
    print(f"[AOT] Written combined launcher: {out_path}")


# ---------------------------------------------------------------------------
# Launcher code generators
# ---------------------------------------------------------------------------

def _launcher_prelude(fn, cubin_var, kname_macro):
    return f"""\
static CUmodule   g_{fn}_module   = nullptr;
static CUfunction g_{fn}_function = nullptr;
static std::once_flag g_{fn}_once;

extern "C" void {fn}_init(void) {{
  std::call_once(g_{fn}_once, []() {{
    _TRI_FUSED_CU_CHECK(cuInit(0));
    _TRI_FUSED_CU_CHECK(cuModuleLoadData(&g_{fn}_module, {cubin_var}));
    _TRI_FUSED_CU_CHECK(cuModuleGetFunction(&g_{fn}_function, g_{fn}_module,
                                            {kname_macro}));
  }});
}}"""


def launcher_matmul_bias_relu(fn, cubin_var, kname_macro, nthreads, shared_mem):
    """
    matmul_bias_relu: 4 ptrs + 7 ints.
    Grid: (cdiv(M, BLOCK_M), cdiv(N, BLOCK_N), 1)
    """
    return f"""\
{_launcher_prelude(fn, cubin_var, kname_macro)}

extern "C" void {fn}(
    const float* a, const float* b, const float* bias, float* c,
    int M, int N, int K, int lda, int ldb, int ldc, int relu,
    CUstream stream)
{{
  {fn}_init();
  void* _a0  = (void*)&a;
  void* _a1  = (void*)&b;
  void* _a2  = (void*)&bias;
  void* _a3  = (void*)&c;
  void* _a4  = (void*)&M;
  void* _a5  = (void*)&N;
  void* _a6  = (void*)&K;
  void* _a7  = (void*)&lda;
  void* _a8  = (void*)&ldb;
  void* _a9  = (void*)&ldc;
  void* _a10 = (void*)&relu;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5,
                   _a6, _a7, _a8, _a9, _a10}};
  _TRI_FUSED_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)((M + {BLOCK_M_MBR - 1}) / {BLOCK_M_MBR}),
    (unsigned)((N + {BLOCK_N_MBR - 1}) / {BLOCK_N_MBR}), 1,
    {nthreads}, 1, 1, {shared_mem}, stream, _args, nullptr));
}}"""


def launcher_scale_bias(fn, cubin_var, kname_macro, nthreads, shared_mem):
    """
    scale_bias: 4 ptrs + 5 ints.
    Grid: (cdiv(rows, BLOCK_M), cdiv(cols, BLOCK_N), 1)
    """
    return f"""\
{_launcher_prelude(fn, cubin_var, kname_macro)}

extern "C" void {fn}(
    const float* x, const float* scale, const float* bias, float* y,
    int rows, int cols, int x_stride, int y_stride, int vec_stride,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&x;
  void* _a1 = (void*)&scale;
  void* _a2 = (void*)&bias;
  void* _a3 = (void*)&y;
  void* _a4 = (void*)&rows;
  void* _a5 = (void*)&cols;
  void* _a6 = (void*)&x_stride;
  void* _a7 = (void*)&y_stride;
  void* _a8 = (void*)&vec_stride;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7, _a8}};
  _TRI_FUSED_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)((rows + {BLOCK_M_SB - 1}) / {BLOCK_M_SB}),
    (unsigned)((cols + {BLOCK_N_SB - 1}) / {BLOCK_N_SB}), 1,
    {nthreads}, 1, 1, {shared_mem}, stream, _args, nullptr));
}}"""


def launcher_residual_add_relu(fn, cubin_var, kname_macro, nthreads, shared_mem):
    """
    residual_add_relu: 3 ptrs + 5 ints.
    Grid: (cdiv(rows, BLOCK_M), cdiv(cols, BLOCK_N), 1)
    """
    return f"""\
{_launcher_prelude(fn, cubin_var, kname_macro)}

extern "C" void {fn}(
    const float* x, const float* residual, float* y,
    int rows, int cols, int x_stride, int residual_stride, int y_stride,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&x;
  void* _a1 = (void*)&residual;
  void* _a2 = (void*)&y;
  void* _a3 = (void*)&rows;
  void* _a4 = (void*)&cols;
  void* _a5 = (void*)&x_stride;
  void* _a6 = (void*)&residual_stride;
  void* _a7 = (void*)&y_stride;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7}};
  _TRI_FUSED_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)((rows + {BLOCK_M_RAR - 1}) / {BLOCK_M_RAR}),
    (unsigned)((cols + {BLOCK_N_RAR - 1}) / {BLOCK_N_RAR}), 1,
    {nthreads}, 1, 1, {shared_mem}, stream, _args, nullptr));
}}"""


def launcher_reorder_matmul(fn, cubin_var, kname_macro, nthreads, shared_mem):
    """
    reorder_matmul: 4 ptrs (one int*) + 7 ints.
    Grid: (cdiv(M, BLOCK_M), cdiv(N, BLOCK_N), 1)
    """
    return f"""\
{_launcher_prelude(fn, cubin_var, kname_macro)}

extern "C" void {fn}(
    const float* a, const int* order, const float* b, float* c,
    int M, int N, int K, int lda, int lorder, int ldb, int ldc,
    CUstream stream)
{{
  {fn}_init();
  void* _a0  = (void*)&a;
  void* _a1  = (void*)&order;
  void* _a2  = (void*)&b;
  void* _a3  = (void*)&c;
  void* _a4  = (void*)&M;
  void* _a5  = (void*)&N;
  void* _a6  = (void*)&K;
  void* _a7  = (void*)&lda;
  void* _a8  = (void*)&lorder;
  void* _a9  = (void*)&ldb;
  void* _a10 = (void*)&ldc;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5,
                   _a6, _a7, _a8, _a9, _a10}};
  _TRI_FUSED_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)((M + {BLOCK_M_RM - 1}) / {BLOCK_M_RM}),
    (unsigned)((N + {BLOCK_N_RM - 1}) / {BLOCK_N_RM}), 1,
    {nthreads}, 1, 1, {shared_mem}, stream, _args, nullptr));
}}"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=f"AOT compile Triton fused inference kernels for {AOT_PLATFORM_LABEL}"
    )
    default_sm = None if AOT_PLATFORM == "nvidia" else DEFAULT_SM
    default_sm_text = "detected GPU" if default_sm is None else str(default_sm)
    parser.add_argument("--sm", type=int, default=default_sm,
                        help=f"Target SM version (default: {default_sm_text} for {AOT_PLATFORM_LABEL})")
    parser.add_argument("--kernel", default=None,
                        help="Kernel name to compile (for agent-isolation compat)")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="Output manifest JSON path (for agent-isolation compat)")
    parser.add_argument("--stage-dir", type=Path, default=None,
                        help="Temporary stage directory (for agent-isolation compat)")
    parser.add_argument("--output-so", type=Path, default=None,
                        help="Expected .so output path (for manifest)")

    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA not available. Cannot compile Triton kernels.")
        print("Ensure the CUDA-compatible SDK is accessible.")
        sys.exit(1)

    major, minor = torch.cuda.get_device_capability()
    detected_sm = major * 10 + minor
    sm = args.sm if args.sm is not None else detected_sm
    if sm != detected_sm:
        print(f"[AOT] Note: Requested sm_{sm}, device reports sm_{detected_sm}")
    print(f"[AOT] Target: sm_{sm}")
    print(f"[AOT] Platform: {AOT_PLATFORM_LABEL}")

    stage_dir = args.stage_dir or OUTPUT_DIR
    Path(stage_dir).mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    from kernels.cudamatrix.fused_ops import (
        matmul_bias_relu_kernel_f32,
        scale_bias_kernel_f32,
        residual_add_relu_kernel_f32,
        reorder_matmul_kernel_f32,
    )

    # ---- warm up matmul_bias_relu ----
    # All integer runtime arguments are do_not_specialize, so the warm-up
    # values only need to exercise the kernel once.
    M, N, K = 16, 16, 16
    a_mbr = torch.randn(M, K, device="cuda", dtype=torch.float32)
    b_mbr = torch.randn(N, K, device="cuda", dtype=torch.float32)
    bias_mbr = torch.randn(N, device="cuda", dtype=torch.float32)
    c_mbr = torch.zeros(M, N, device="cuda", dtype=torch.float32)
    grid_mbr = ((M + BLOCK_M_MBR - 1) // BLOCK_M_MBR,
                (N + BLOCK_N_MBR - 1) // BLOCK_N_MBR)
    matmul_bias_relu_kernel_f32[grid_mbr](
        a_mbr, b_mbr, bias_mbr, c_mbr,
        M, N, K, K, K, N, 1,
        BLOCK_M=BLOCK_M_MBR, BLOCK_N=BLOCK_N_MBR, BLOCK_K=BLOCK_K_MBR,
    )
    torch.cuda.synchronize()
    cubin_mbr, kname_mbr, nthreads_mbr, shared_mbr = extract_cubin(
        matmul_bias_relu_kernel_f32)
    print(f"[AOT] matmul_bias_relu:       kernel={kname_mbr}, threads={nthreads_mbr}, shared={shared_mbr}, cubin={len(cubin_mbr)} bytes")

    # ---- warm up scale_bias ----
    rows_sb, cols_sb = 5, 7
    x_sb = torch.randn(rows_sb, cols_sb, device="cuda", dtype=torch.float32)
    scale_sb = torch.randn(cols_sb, device="cuda", dtype=torch.float32)
    bias_sb = torch.randn(cols_sb, device="cuda", dtype=torch.float32)
    y_sb = torch.zeros(rows_sb, cols_sb, device="cuda", dtype=torch.float32)
    grid_sb = ((rows_sb + BLOCK_M_SB - 1) // BLOCK_M_SB,
               (cols_sb + BLOCK_N_SB - 1) // BLOCK_N_SB)
    scale_bias_kernel_f32[grid_sb](
        x_sb, scale_sb, bias_sb, y_sb,
        rows_sb, cols_sb, cols_sb, cols_sb, 1,
        BLOCK_M=BLOCK_M_SB, BLOCK_N=BLOCK_N_SB,
    )
    torch.cuda.synchronize()
    cubin_sb, kname_sb, nthreads_sb, shared_sb = extract_cubin(
        scale_bias_kernel_f32)
    print(f"[AOT] scale_bias:             kernel={kname_sb}, threads={nthreads_sb}, shared={shared_sb}, cubin={len(cubin_sb)} bytes")

    # ---- warm up residual_add_relu ----
    # rows/cols are do_not_specialize, but the three stride arguments are not
    # listed there; warm them up with values that are neither 1 nor divisible
    # by 16 so the compiled cubin keeps the generic (un-specialized) form and
    # stays correct for arbitrary runtime strides.
    rows_rar, cols_rar = 5, 7
    x_rar = torch.randn(rows_rar * 9, device="cuda", dtype=torch.float32)
    x_rar = torch.as_strided(x_rar, (rows_rar, cols_rar), (9, 1))
    r_rar = torch.randn(rows_rar * 11, device="cuda", dtype=torch.float32)
    r_rar = torch.as_strided(r_rar, (rows_rar, cols_rar), (11, 1))
    y_rar = torch.randn(rows_rar * 13, device="cuda", dtype=torch.float32)
    y_rar = torch.as_strided(y_rar, (rows_rar, cols_rar), (13, 1))
    grid_rar = ((rows_rar + BLOCK_M_RAR - 1) // BLOCK_M_RAR,
                (cols_rar + BLOCK_N_RAR - 1) // BLOCK_N_RAR)
    residual_add_relu_kernel_f32[grid_rar](
        x_rar, r_rar, y_rar,
        rows_rar, cols_rar, 9, 11, 13,
        BLOCK_M=BLOCK_M_RAR, BLOCK_N=BLOCK_N_RAR,
    )
    torch.cuda.synchronize()
    cubin_rar, kname_rar, nthreads_rar, shared_rar = extract_cubin(
        residual_add_relu_kernel_f32)
    print(f"[AOT] residual_add_relu:      kernel={kname_rar}, threads={nthreads_rar}, shared={shared_rar}, cubin={len(cubin_rar)} bytes")

    # ---- warm up reorder_matmul ----
    # lorder is not covered by do_not_specialize.  Triton folds arguments
    # whose warm-up value is 1 out of the compiled kernel signature, which
    # would then shift every later argument of the AOT launcher.  Warm it up
    # with a value that is neither 1 nor divisible by 16 so lorder stays a
    # runtime argument of the generated cubin and the C-ABI contract holds
    # for every caller value.
    M_rm, N_rm, K_rm = 32, 32, 32
    LORDER_WARMUP = 3
    a_rm = torch.randn(M_rm, K_rm, device="cuda", dtype=torch.float32)
    order_rm = torch.full((M_rm * LORDER_WARMUP,), -1, device="cuda", dtype=torch.int32)
    order_rm[::LORDER_WARMUP] = torch.randperm(M_rm, device="cuda").to(torch.int32)
    b_rm = torch.randn(N_rm, K_rm, device="cuda", dtype=torch.float32)
    c_rm = torch.zeros(M_rm, N_rm, device="cuda", dtype=torch.float32)
    grid_rm = ((M_rm + BLOCK_M_RM - 1) // BLOCK_M_RM,
               (N_rm + BLOCK_N_RM - 1) // BLOCK_N_RM)
    reorder_matmul_kernel_f32[grid_rm](
        a_rm, order_rm, b_rm, c_rm,
        M_rm, N_rm, K_rm, K_rm, LORDER_WARMUP, K_rm, N_rm,
        BLOCK_M=BLOCK_M_RM, BLOCK_N=BLOCK_N_RM, BLOCK_K=BLOCK_K_RM,
    )
    torch.cuda.synchronize()
    cubin_rm, kname_rm, nthreads_rm, shared_rm = extract_cubin(
        reorder_matmul_kernel_f32)
    print(f"[AOT] reorder_matmul:         kernel={kname_rm}, threads={nthreads_rm}, shared={shared_rm}, cubin={len(cubin_rm)} bytes")

    # ---- Write cubin headers ----
    write_cubin_header(
        OUTPUT_DIR / "triton_matmul_bias_relu_f32_cubin.h",
        "TRITON_MATMUL_BIAS_RELU_F32",
        kname_mbr, cubin_mbr, sm, nthreads_mbr)
    write_cubin_header(
        OUTPUT_DIR / "triton_scale_bias_f32_cubin.h",
        "TRITON_SCALE_BIAS_F32",
        kname_sb, cubin_sb, sm, nthreads_sb)
    write_cubin_header(
        OUTPUT_DIR / "triton_residual_add_relu_f32_cubin.h",
        "TRITON_RESIDUAL_ADD_RELU_F32",
        kname_rar, cubin_rar, sm, nthreads_rar)
    write_cubin_header(
        OUTPUT_DIR / "triton_reorder_matmul_f32_cubin.h",
        "TRITON_REORDER_MATMUL_F32",
        kname_rm, cubin_rm, sm, nthreads_rm)

    # ---- Write combined C header and launcher ----
    write_combined_header(OUTPUT_DIR / "triton_fused_ops.h")

    def cubin_var(macro_suffix):
        """'MATMUL_BIAS_RELU_F32' -> 'kMatmulBiasReluF32Cubin'"""
        return "k" + "".join(w.title() for w in macro_suffix.split("_")) + "Cubin"

    mbr_var = cubin_var("MATMUL_BIAS_RELU_F32")
    sb_var = cubin_var("SCALE_BIAS_F32")
    rar_var = cubin_var("RESIDUAL_ADD_RELU_F32")
    rm_var = cubin_var("REORDER_MATMUL_F32")

    write_combined_launcher(
        OUTPUT_DIR / "triton_fused_ops.cc",
        ["triton_matmul_bias_relu_f32_cubin.h",
         "triton_scale_bias_f32_cubin.h",
         "triton_residual_add_relu_f32_cubin.h",
         "triton_reorder_matmul_f32_cubin.h"],
        [
            launcher_matmul_bias_relu("triton_matmul_bias_relu_f32", mbr_var,
                                      "TRITON_MATMUL_BIAS_RELU_F32_KERNEL_NAME",
                                      nthreads_mbr, shared_mbr),
            launcher_scale_bias("triton_scale_bias_f32", sb_var,
                                "TRITON_SCALE_BIAS_F32_KERNEL_NAME",
                                nthreads_sb, shared_sb),
            launcher_residual_add_relu("triton_residual_add_relu_f32", rar_var,
                                       "TRITON_RESIDUAL_ADD_RELU_F32_KERNEL_NAME",
                                       nthreads_rar, shared_rar),
            launcher_reorder_matmul("triton_reorder_matmul_f32", rm_var,
                                    "TRITON_REORDER_MATMUL_F32_KERNEL_NAME",
                                    nthreads_rm, shared_rm),
        ],
    )

    generated_files = sorted(str(f) for f in OUTPUT_DIR.glob("triton_*fused*"))
    generated_files += sorted(str(f) for f in OUTPUT_DIR.glob("triton_matmul_bias_relu*"))
    generated_files += sorted(str(f) for f in OUTPUT_DIR.glob("triton_scale_bias*"))
    generated_files += sorted(str(f) for f in OUTPUT_DIR.glob("triton_residual_add_relu*"))
    generated_files += sorted(str(f) for f in OUTPUT_DIR.glob("triton_reorder_matmul*"))

    if args.manifest:
        kernel_name = args.kernel or "fused_ops"
        manifest = {
            "schema_version": "1.0",
            "platform": AOT_PLATFORM,
            "module": "fused_ops",
            "kernel": kernel_name,
            "kernel_count": 4,
            "compiled_count": 4,
            "failed_count": 0,
            "status": "ready",
            "stage_dir": str(stage_dir),
            "sm": sm,
            "kernels": {
                "matmul_bias_relu": {
                    "kernel_name": kname_mbr,
                    "num_threads": nthreads_mbr,
                    "shared_mem": shared_mbr,
                    "cubin_size": len(cubin_mbr),
                },
                "scale_bias": {
                    "kernel_name": kname_sb,
                    "num_threads": nthreads_sb,
                    "shared_mem": shared_sb,
                    "cubin_size": len(cubin_sb),
                },
                "residual_add_relu": {
                    "kernel_name": kname_rar,
                    "num_threads": nthreads_rar,
                    "shared_mem": shared_rar,
                    "cubin_size": len(cubin_rar),
                },
                "reorder_matmul": {
                    "kernel_name": kname_rm,
                    "num_threads": nthreads_rm,
                    "shared_mem": shared_rm,
                    "cubin_size": len(cubin_rm),
                },
            },
            "generated_files": generated_files,
            "output_so": str(args.output_so) if args.output_so else None,
        }
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[AOT] Manifest written: {args.manifest}")

    print("\n[AOT] Done. Generated files:")
    for f in sorted(set(generated_files)):
        print(f"  {f}")
    print("\nNext steps:")
    if AOT_PLATFORM == "nvidia":
        print("  1. The NVIDIA entry point already linked triton_fused_ops.so.")
        print("  2. Rebuild cudamatrix with KALDI_KERNEL_BACKEND=triton to enable")
        print("     the fused dispatch (the .so above must exist at make time).")
    else:
        print("  1. Build the C++ launcher with the platform CUDA SDK:")
        print(f"     CUDA_PATH={AOT_CUDA_SDK} \\")
        print("     c++ -shared -fPIC -std=c++17 -DHAVE_CUDA=1 \\")
        print("       -Igenerated/cudamatrix -Isrc \\")
        print(f"       -I{AOT_CUDA_SDK}/include \\")
        print("       generated/cudamatrix/triton_fused_ops.cc \\")
        print("       -o generated/cudamatrix/triton_fused_ops.so -lcuda")
        print("  2. Set KALDI_KERNEL_BACKEND=triton before running Kaldi")


if __name__ == "__main__":
    main()
