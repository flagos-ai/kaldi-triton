#!/usr/bin/env python3
"""
AOT (Ahead-of-Time) compiler for mat_copy_ext Triton kernels.

Compiles 7 out of 11 kernels from kernels/cudamatrix/mat_copy_ext.py:
  copy_from_mat, copy_from_mat_trans, add_mat_trans,
  add_mat_blocks, add_mat_blocks_trans, add_mat_repeated,
  mat_copy_range_clamped

Design decisions (4 kernels not compiled — device pointers in structs):
  add_mat_blockmat, add_mat_blockmat_trans,
  block_add_mat_mat, batch_copy_mats

Generated files in generated/cudamatrix/:
  triton_mat_copy_ext.h   - combined C header for all 7 kernels
  triton_mat_copy_ext.cc  - combined C++ launchers

Usage:
  python aot/compile_mat_copy_ext.py [--sm SM]
"""

import argparse
import os
import sys
from pathlib import Path

TRITON_ROOT = Path(__file__).resolve().parents[2]
ROOT = TRITON_ROOT
sys.path.insert(0, str(TRITON_ROOT))

import torch
import triton
import triton.language as tl
import re

OUTPUT_DIR = ROOT / "generated" / "cudamatrix"


def get_sm(args_sm):
    if args_sm:
        return args_sm
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor


def extract_ptx(jit_fn):
    compiled_kernel = None
    for dev_id, dev_cache in jit_fn.cache.items():
        for key, binary in dev_cache.items():
            compiled_kernel = binary
            break
        if compiled_kernel:
            break
    if compiled_kernel is None:
        raise RuntimeError("Could not find compiled kernel in Triton cache.")

    ptx = compiled_kernel.asm.get("ptx")
    if ptx is None:
        raise RuntimeError(f"No PTX in kernel. Attrs: {dir(compiled_kernel)}")

    matches = re.findall(r'\.visible\s+\.entry\s+(\w+)', ptx)
    if not matches:
        matches = re.findall(r'\.entry\s+(\w+)', ptx)
    if not matches:
        raise RuntimeError(f"Cannot find .entry in PTX:\n{ptx[:300]}")
    kernel_name = matches[0]

    num_warps = 4
    shared = 0
    if hasattr(compiled_kernel, 'metadata'):
        md = compiled_kernel.metadata
        if hasattr(md, 'num_warps'):
            num_warps = md.num_warps
        if hasattr(md, 'shared'):
            shared = md.shared
    num_threads = num_warps * 32

    param_count = len(re.findall(r'\.param\s+\.\w+\s+\w+_param_\d+', ptx))
    return ptx, kernel_name, num_threads, param_count, shared


def compile_and_collect(kernels_map):
    results = {}
    for fn_name, (jit_fn, warm_up_fn) in kernels_map.items():
        warm_up_fn()
        torch.cuda.synchronize()
        ptx, kname, nthreads, nparams, shared = extract_ptx(jit_fn)
        print(f"[AOT] {fn_name}: kernel={kname}, threads={nthreads}, params={nparams}, shared={shared}")
        results[fn_name] = (ptx, kname, nthreads, nparams, shared)
    return results


def write_ptx_header(out_path: Path, macro_prefix: str, kernel_name: str,
                     ptx: str, sm: int, num_threads: int):
    ptx_esc = ptx.replace("\\", "\\\\").replace('"', '\\"').replace("\n", '\\n"\n    "')
    defs = f'#define {macro_prefix}_KERNEL_NAME  "{kernel_name}"\n'
    defs += f'#define {macro_prefix}_SM           {sm}\n'
    defs += f'#define {macro_prefix}_NUM_THREADS  {num_threads}\n'
    var_name = ("k" + "".join(w.title() for w in
                              macro_prefix.replace("TRITON_", "").split("_")) + "PTX")
    content = f"""\
// AUTO-GENERATED -- DO NOT EDIT
// sm={sm}, threads_per_block={num_threads}
#pragma once

{defs}
static const char* {var_name} =
    "{ptx_esc}";
"""
    out_path.write_text(content)
    print(f"[AOT] Written PTX header: {out_path}")


def write_combined_header(out_path: Path, fn_decls: list):
    decls_str = "\n\n".join(fn_decls)
    content = f"""\
// AUTO-GENERATED -- DO NOT EDIT
// Combined C/C++ header for Triton mat_copy_ext kernels.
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
extern "C" {{
#endif

{decls_str}

#ifdef __cplusplus
}}  // extern "C"
#endif
"""
    out_path.write_text(content)
    print(f"[AOT] Written combined header: {out_path}")


def write_combined_launcher(out_path: Path, ptx_includes: list,
                            launchers: list):
    incs = "\n".join(f'#include "{p}"' for p in ptx_includes)
    body = "\n\n".join(launchers)
    content = f"""\
// AUTO-GENERATED -- DO NOT EDIT
// Combined C++ launchers for Triton mat_copy_ext kernels.
#include "triton_mat_copy_ext.h"
{incs}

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

{body}
"""
    out_path.write_text(content)
    print(f"[AOT] Written combined launcher: {out_path}")


def make_kernel_launcher(fn_name: str, ptx_var: str, kernel_name_macro: str,
                         num_threads_macro: str, params_c: list,
                         launch_args: list, grid_expr: tuple,
                         shared_mem: int = 0) -> str:
    param_str = ",\n    ".join(f"{t} {n}" for t, n in params_c)
    args_ptrs = "\n  ".join(f"void* _a{i} = (void*)&{a};" for i, a in enumerate(launch_args))
    args_array = ", ".join(f"_a{i}" for i in range(len(launch_args)))
    gx, gy, gz = grid_expr

    return f"""\
static CUmodule   g_{fn_name}_module   = nullptr;
static CUfunction g_{fn_name}_function = nullptr;
static std::once_flag g_{fn_name}_once;

extern "C" void {fn_name}_init(void) {{
  std::call_once(g_{fn_name}_once, []() {{
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_{fn_name}_module, {ptx_var}));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_{fn_name}_function,
                                      g_{fn_name}_module, {kernel_name_macro}));
  }});
}}

extern "C" void {fn_name}(
    {param_str},
    CUstream stream)
{{
  {fn_name}_init();
  {args_ptrs}
  void* _args[] = {{ {args_array} }};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn_name}_function,
    (unsigned)({gx}), (unsigned)({gy}), (unsigned)({gz}),
    {num_threads_macro}, 1, 1, {shared_mem}, stream, _args, nullptr));
}}"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sm", type=int, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA not available.")
        sys.exit(1)

    sm = get_sm(args.sm)
    print(f"[AOT] Target: sm_{sm}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    from kernels.cudamatrix.mat_copy_ext import (
        copy_from_mat_kernel_f32,
        copy_from_mat_trans_kernel_f32,
        add_mat_trans_kernel_f32,
        add_mat_blocks_kernel_f32,
        add_mat_blocks_trans_kernel_f32,
        add_mat_repeated_kernel_f32,
        mat_copy_range_clamped_kernel_f32,
        add_mat_blockmat_kernel_f32,
        add_mat_blockmat_trans_kernel_f32,
        block_add_mat_mat_kernel_f32,
    )

    rows, cols = 32, 32
    grid2d = ((rows + 15) // 16, (cols + 15) // 16)
    src = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
    dst = torch.zeros(rows, cols, device="cuda", dtype=torch.float32)
    # For add_mat_blocks tests: src is (rows*2 x cols*2)
    src_blocks = torch.randn(rows * 2, cols * 2, device="cuda", dtype=torch.float32)
    # For add_mat_repeated: src is smaller
    src_small = torch.randn(rows // 2, cols // 2, device="cuda", dtype=torch.float32)
    # For mat_copy_range_clamped: larger src
    src_big = torch.randn(rows * 2, cols, device="cuda", dtype=torch.float32)

    kernels_to_compile = {
        "triton_copy_from_mat_f32": (
            copy_from_mat_kernel_f32,
            lambda: copy_from_mat_kernel_f32[grid2d](
                dst.clone(), src, rows, cols, cols, cols,
                BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_copy_from_mat_trans_f32": (
            copy_from_mat_trans_kernel_f32,
            lambda: copy_from_mat_trans_kernel_f32[grid2d](
                dst.clone(), src, rows, cols, rows, cols,
                BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_add_mat_trans_f32": (
            add_mat_trans_kernel_f32,
            lambda: add_mat_trans_kernel_f32[grid2d](
                dst.clone(), src, rows, cols, cols, rows,
                1.0, BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_add_mat_blocks_f32": (
            add_mat_blocks_kernel_f32,
            lambda: add_mat_blocks_kernel_f32[grid2d](
                dst.clone(), src_blocks, rows, cols, cols, cols * 2,
                2, 2, 1.0, BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_add_mat_blocks_trans_f32": (
            add_mat_blocks_trans_kernel_f32,
            lambda: add_mat_blocks_trans_kernel_f32[grid2d](
                dst.clone(), src_blocks, rows, cols, cols, rows * 2,
                2, 2, 1.0, BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_add_mat_repeated_f32": (
            add_mat_repeated_kernel_f32,
            lambda: add_mat_repeated_kernel_f32[grid2d](
                dst.clone(), src_small,
                rows, cols, cols,
                rows // 2, cols // 2, cols // 2,
                1.0, BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_mat_copy_range_clamped_f32": (
            mat_copy_range_clamped_kernel_f32,
            lambda: mat_copy_range_clamped_kernel_f32[grid2d](
                dst.clone(), src_big, 0, rows, cols, cols, cols,
                0, rows * 2 - 1, BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_add_mat_blockmat_f32": (
            add_mat_blockmat_kernel_f32,
            lambda: add_mat_blockmat_kernel_f32[grid2d](
                dst.clone(), src, src_small,
                rows, cols, cols,
                cols, 1,
                rows // 2, cols // 2, cols // 2,
                1.0, 1.0,
                BLOCK_M=16, BLOCK_K=16, BLOCK_N=16)
        ),
        "triton_add_mat_blockmat_trans_f32": (
            add_mat_blockmat_trans_kernel_f32,
            lambda: add_mat_blockmat_trans_kernel_f32[grid2d](
                dst.clone(), src, src_small,
                rows, cols, cols,
                cols, 1,
                cols // 2, rows // 2, cols // 2,
                1.0, 1.0,
                BLOCK_M=16, BLOCK_K=16, BLOCK_N=16)
        ),
        "triton_block_add_mat_mat_f32": (
            block_add_mat_mat_kernel_f32,
            lambda: block_add_mat_mat_kernel_f32[grid2d](
                dst.clone(), src, src_small,
                rows, cols, cols,
                cols, 1,
                cols, 1,
                cols // 2,
                1.0, 1.0,
                BLOCK_M=16, BLOCK_K=16, BLOCK_N=16)
        ),
    }

    results = compile_and_collect(kernels_to_compile)

    ptx_includes = []
    fn_declarations = []
    launcher_bodies = []

    # Kernel specifications
    specs = [
        {
            "fn": "triton_copy_from_mat_f32",
            "params": [("float*", "dst"), ("const float*", "src"),
                       ("int", "rows"), ("int", "cols"),
                       ("int", "dst_stride"), ("int", "src_stride")],
            "args": ["dst", "src", "rows", "cols", "dst_stride", "src_stride"],
            "decl": ("void triton_copy_from_mat_f32_init(void);\n"
                     "void triton_copy_from_mat_f32(float* dst, const float* src,\n"
                     "                              int rows, int cols,\n"
                     "                              int dst_stride, int src_stride,\n"
                     "                              CUstream stream);"),
            "grid": ("(rows + 15) / 16", "(cols + 15) / 16", "1"),
        },
        {
            "fn": "triton_copy_from_mat_trans_f32",
            "params": [("float*", "dst"), ("const float*", "src"),
                       ("int", "src_rows"), ("int", "src_cols"),
                       ("int", "dst_stride"), ("int", "src_stride")],
            "args": ["dst", "src", "src_rows", "src_cols", "dst_stride", "src_stride"],
            "decl": ("void triton_copy_from_mat_trans_f32_init(void);\n"
                     "void triton_copy_from_mat_trans_f32(float* dst, const float* src,\n"
                     "                                   int src_rows, int src_cols,\n"
                     "                                   int dst_stride, int src_stride,\n"
                     "                                   CUstream stream);"),
            # dst is (src_cols x src_rows), grid dims: (src_cols/16, src_rows/16)
            "grid": ("(src_cols + 15) / 16", "(src_rows + 15) / 16", "1"),
        },
        {
            "fn": "triton_add_mat_trans_f32",
            "params": [("float*", "dst"), ("const float*", "src"),
                       ("int", "rows"), ("int", "cols"),
                       ("int", "dst_stride"), ("int", "src_stride"),
                       ("float", "alpha")],
            "args": ["dst", "src", "rows", "cols", "dst_stride", "src_stride", "alpha"],
            "decl": ("void triton_add_mat_trans_f32_init(void);\n"
                     "void triton_add_mat_trans_f32(float* dst, const float* src,\n"
                     "                             int rows, int cols,\n"
                     "                             int dst_stride, int src_stride,\n"
                     "                             float alpha, CUstream stream);"),
            "grid": ("(rows + 15) / 16", "(cols + 15) / 16", "1"),
        },
        {
            "fn": "triton_add_mat_blocks_f32",
            "params": [("float*", "dst"), ("const float*", "src"),
                       ("int", "rows"), ("int", "cols"),
                       ("int", "dst_stride"), ("int", "src_stride"),
                       ("int", "num_row_blocks"), ("int", "num_col_blocks"),
                       ("float", "alpha")],
            "args": ["dst", "src", "rows", "cols", "dst_stride", "src_stride",
                     "num_row_blocks", "num_col_blocks", "alpha"],
            "decl": ("void triton_add_mat_blocks_f32_init(void);\n"
                     "void triton_add_mat_blocks_f32(float* dst, const float* src,\n"
                     "                              int rows, int cols,\n"
                     "                              int dst_stride, int src_stride,\n"
                     "                              int num_row_blocks, int num_col_blocks,\n"
                     "                              float alpha, CUstream stream);"),
            "grid": ("(rows + 15) / 16", "(cols + 15) / 16", "1"),
        },
        {
            "fn": "triton_add_mat_blocks_trans_f32",
            "params": [("float*", "dst"), ("const float*", "src"),
                       ("int", "rows"), ("int", "cols"),
                       ("int", "dst_stride"), ("int", "src_stride"),
                       ("int", "num_row_blocks"), ("int", "num_col_blocks"),
                       ("float", "alpha")],
            "args": ["dst", "src", "rows", "cols", "dst_stride", "src_stride",
                     "num_row_blocks", "num_col_blocks", "alpha"],
            "decl": ("void triton_add_mat_blocks_trans_f32_init(void);\n"
                     "void triton_add_mat_blocks_trans_f32(float* dst, const float* src,\n"
                     "                                    int rows, int cols,\n"
                     "                                    int dst_stride, int src_stride,\n"
                     "                                    int num_row_blocks, int num_col_blocks,\n"
                     "                                    float alpha, CUstream stream);"),
            "grid": ("(rows + 15) / 16", "(cols + 15) / 16", "1"),
        },
        {
            "fn": "triton_add_mat_repeated_f32",
            "params": [("float*", "dst"), ("const float*", "src"),
                       ("int", "dst_rows"), ("int", "dst_cols"), ("int", "dst_stride"),
                       ("int", "src_rows"), ("int", "src_cols"), ("int", "src_stride"),
                       ("float", "alpha")],
            "args": ["dst", "src", "dst_rows", "dst_cols", "dst_stride",
                     "src_rows", "src_cols", "src_stride", "alpha"],
            "decl": ("void triton_add_mat_repeated_f32_init(void);\n"
                     "void triton_add_mat_repeated_f32(float* dst, const float* src,\n"
                     "                                int dst_rows, int dst_cols, int dst_stride,\n"
                     "                                int src_rows, int src_cols, int src_stride,\n"
                     "                                float alpha, CUstream stream);"),
            "grid": ("(dst_rows + 15) / 16", "(dst_cols + 15) / 16", "1"),
        },
        {
            "fn": "triton_mat_copy_range_clamped_f32",
            "params": [("float*", "dst"), ("const float*", "src"),
                       ("int", "row_start"), ("int", "row_end"), ("int", "num_cols"),
                       ("int", "dst_stride"), ("int", "src_stride"),
                       ("int", "clamp_low"), ("int", "clamp_high")],
            "args": ["dst", "src", "row_start", "row_end", "num_cols",
                     "dst_stride", "src_stride", "clamp_low", "clamp_high"],
            "decl": ("void triton_mat_copy_range_clamped_f32_init(void);\n"
                     "void triton_mat_copy_range_clamped_f32(float* dst, const float* src,\n"
                     "                                      int row_start, int row_end, int num_cols,\n"
                     "                                      int dst_stride, int src_stride,\n"
                     "                                      int clamp_low, int clamp_high,\n"
                     "                                      CUstream stream);"),
            "grid": ("(row_end - row_start + 15) / 16", "(num_cols + 15) / 16", "1"),
        },
        {
            "fn": "triton_add_mat_blockmat_f32",
            "params": [("float*", "C"), ("const float*", "A"), ("const float*", "B"),
                       ("int", "C_rows"), ("int", "C_cols"), ("int", "C_stride"),
                       ("int", "A_row_stride"), ("int", "A_col_stride"),
                       ("int", "B_rows"), ("int", "B_cols"), ("int", "B_stride"),
                       ("float", "alpha"), ("float", "beta")],
            "args": ["C", "A", "B", "C_rows", "C_cols", "C_stride",
                     "A_row_stride", "A_col_stride", "B_rows", "B_cols", "B_stride",
                     "alpha", "beta"],
            "decl": ("void triton_add_mat_blockmat_f32_init(void);\n"
                     "void triton_add_mat_blockmat_f32(float* C, const float* A, const float* B,\n"
                     "                                int C_rows, int C_cols, int C_stride,\n"
                     "                                int A_row_stride, int A_col_stride,\n"
                     "                                int B_rows, int B_cols, int B_stride,\n"
                     "                                float alpha, float beta, CUstream stream);"),
            "grid": ("(C_rows + 15) / 16", "(C_cols + 15) / 16", "1"),
        },
        {
            "fn": "triton_add_mat_blockmat_trans_f32",
            "params": [("float*", "C"), ("const float*", "A"), ("const float*", "B"),
                       ("int", "C_rows"), ("int", "C_cols"), ("int", "C_stride"),
                       ("int", "A_row_stride"), ("int", "A_col_stride"),
                       ("int", "B_rows"), ("int", "B_cols"), ("int", "B_stride"),
                       ("float", "alpha"), ("float", "beta")],
            "args": ["C", "A", "B", "C_rows", "C_cols", "C_stride",
                     "A_row_stride", "A_col_stride", "B_rows", "B_cols", "B_stride",
                     "alpha", "beta"],
            "decl": ("void triton_add_mat_blockmat_trans_f32_init(void);\n"
                     "void triton_add_mat_blockmat_trans_f32(float* C, const float* A, const float* B,\n"
                     "                                      int C_rows, int C_cols, int C_stride,\n"
                     "                                      int A_row_stride, int A_col_stride,\n"
                     "                                      int B_rows, int B_cols, int B_stride,\n"
                     "                                      float alpha, float beta, CUstream stream);"),
            "grid": ("(C_rows + 15) / 16", "(C_cols + 15) / 16", "1"),
        },
        {
            "fn": "triton_block_add_mat_mat_f32",
            "params": [("float*", "B"), ("const float*", "C"), ("const float*", "D"),
                       ("int", "B_rows"), ("int", "B_cols"), ("int", "B_stride"),
                       ("int", "C_row_stride"), ("int", "C_col_stride"),
                       ("int", "D_row_stride"), ("int", "D_col_stride"),
                       ("int", "K"), ("float", "alpha"), ("float", "beta")],
            "args": ["B", "C", "D", "B_rows", "B_cols", "B_stride",
                     "C_row_stride", "C_col_stride", "D_row_stride", "D_col_stride",
                     "K", "alpha", "beta"],
            "decl": ("void triton_block_add_mat_mat_f32_init(void);\n"
                     "void triton_block_add_mat_mat_f32(float* B, const float* C, const float* D,\n"
                     "                                 int B_rows, int B_cols, int B_stride,\n"
                     "                                 int C_row_stride, int C_col_stride,\n"
                     "                                 int D_row_stride, int D_col_stride,\n"
                     "                                 int K, float alpha, float beta, CUstream stream);"),
            "grid": ("(B_rows + 15) / 16", "(B_cols + 15) / 16", "1"),
        },
    ]

    for spec in specs:
        fn = spec["fn"]
        ptx, kname, nthreads, _, shared = results[fn]
        macro_prefix = fn.upper()
        ptx_filename = f"{fn}_ptx.h"
        ptx_path = OUTPUT_DIR / ptx_filename

        write_ptx_header(ptx_path, macro_prefix, kname, ptx, sm, nthreads)
        ptx_includes.append(ptx_filename)

        fn_declarations.append(spec["decl"])

        launcher = make_kernel_launcher(
            fn_name=fn,
            ptx_var=("k" + "".join(w.title() for w in
                                    macro_prefix.replace("TRITON_", "").split("_")) + "PTX"),
            kernel_name_macro=f"{macro_prefix}_KERNEL_NAME",
            num_threads_macro=f"{macro_prefix}_NUM_THREADS",
            params_c=spec["params"],
            launch_args=spec["args"],
            grid_expr=spec["grid"],
            shared_mem=shared,
        )
        launcher_bodies.append(launcher)

    write_combined_header(OUTPUT_DIR / "triton_mat_copy_ext.h", fn_declarations)
    write_combined_launcher(OUTPUT_DIR / "triton_mat_copy_ext.cc",
                            ptx_includes, launcher_bodies)

    print(f"\n[AOT] mat_copy_ext: {len(specs)} kernels compiled successfully.")
    print(f"[AOT] Output dir: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
