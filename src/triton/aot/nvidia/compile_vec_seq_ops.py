#!/usr/bin/env python3
"""
AOT (Ahead-of-Time) compiler for vec_seq_ops Triton kernels.

Compiles all 14 kernels from kernels/cudamatrix/vec_seq_ops.py:
  vec_set_one, sequence, splice, randomize,
  vec_apply_ceiling, vec_apply_floor, add_row_ranges, add_to_rows,
  copy_to_rows, sum_column_ranges, apply_mask, equal_element_mask,
  mul_rows, set_mat_mat_div_mat

Generated files in generated/cudamatrix/:
  triton_vec_seq_ops.h   - combined C header for all kernels
  triton_vec_seq_ops.cc  - combined C++ launchers

Usage:
  python aot/compile_vec_seq_ops.py [--sm SM]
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
    """Walk the Triton JIT cache and return (ptx, kernel_name, num_threads, param_count, shared)."""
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
// Combined C/C++ header for Triton vec_seq_ops kernels.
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
// Combined C++ launchers for Triton vec_seq_ops kernels.
#include "triton_vec_seq_ops.h"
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

    from kernels.cudamatrix.vec_seq_ops import (
        vec_set_one_kernel_f32,
        sequence_kernel_f32,
        splice_kernel_f32,
        randomize_kernel_f32,
        vec_apply_ceiling_kernel_f32,
        vec_apply_floor_kernel_f32,
        add_row_ranges_kernel_f32,
        add_to_rows_kernel_f32,
        copy_to_rows_kernel_f32,
        sum_column_ranges_kernel_f32,
        apply_mask_kernel_f32,
        equal_element_mask_kernel_f32,
        mul_rows_kernel_f32,
        set_mat_mat_div_mat_kernel_f32,
    )

    rows, cols = 32, 32
    n_vec = rows * cols
    grid2d = ((rows + 15) // 16, (cols + 15) // 16)
    grid1d = ((n_vec + 255) // 256,)

    v = torch.randn(n_vec, device="cuda", dtype=torch.float32)
    mat = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
    mat2 = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
    mat3 = torch.randn(rows, cols, device="cuda", dtype=torch.float32).abs() + 0.1
    count_buf = torch.zeros(n_vec, device="cuda", dtype=torch.float32)
    off_buf = torch.zeros(cols, device="cuda", dtype=torch.int32)
    copy_from_buf = torch.arange(rows, device="cuda", dtype=torch.int32)
    reorder_buf = torch.arange(rows, device="cuda", dtype=torch.int32)
    # pairs: [first, second] per row/col, BLOCK_M rows
    indices_buf = torch.zeros(rows * 2, device="cuda", dtype=torch.int32)
    mask_int8 = torch.ones(rows, cols, device="cuda", dtype=torch.int8)
    dst_mat = torch.zeros(rows, cols, device="cuda", dtype=torch.float32)

    kernels_to_compile = {
        "triton_vec_set_one_f32": (
            vec_set_one_kernel_f32,
            lambda: vec_set_one_kernel_f32[grid1d](v.clone(), n_vec, BLOCK=256)
        ),
        "triton_sequence_f32": (
            sequence_kernel_f32,
            lambda: sequence_kernel_f32[grid1d](v.clone(), n_vec, 0.0, BLOCK=256)
        ),
        "triton_splice_f32": (
            splice_kernel_f32,
            lambda: splice_kernel_f32[grid2d](
                mat.clone(), mat, off_buf,
                rows, cols, cols,
                rows, cols, cols,
                BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_randomize_f32": (
            randomize_kernel_f32,
            lambda: randomize_kernel_f32[grid2d](
                mat.clone(), mat, copy_from_buf,
                rows, cols, cols,
                rows, cols, cols,
                BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_vec_apply_ceiling_f32": (
            vec_apply_ceiling_kernel_f32,
            lambda: vec_apply_ceiling_kernel_f32[grid1d](
                v.clone(), 1.0, count_buf.clone(), n_vec, BLOCK=256)
        ),
        "triton_vec_apply_floor_f32": (
            vec_apply_floor_kernel_f32,
            lambda: vec_apply_floor_kernel_f32[grid1d](
                v.clone(), -1.0, count_buf.clone(), n_vec, BLOCK=256)
        ),
        "triton_add_row_ranges_f32": (
            add_row_ranges_kernel_f32,
            lambda: add_row_ranges_kernel_f32[grid2d](
                mat.clone(), rows, cols, cols,
                mat2, rows, cols, cols,
                indices_buf,
                BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_add_to_rows_f32": (
            add_to_rows_kernel_f32,
            # BLOCK_M=1 for scatter safety
            lambda: add_to_rows_kernel_f32[(rows, (cols + 15) // 16)](
                1.0, dst_mat.clone(), mat, reorder_buf,
                rows, cols, cols, cols,
                BLOCK_M=1, BLOCK_N=16)
        ),
        "triton_copy_to_rows_f32": (
            copy_to_rows_kernel_f32,
            lambda: copy_to_rows_kernel_f32[grid2d](
                dst_mat.clone(), mat,
                rows, cols, cols, cols,
                BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_sum_column_ranges_f32": (
            sum_column_ranges_kernel_f32,
            lambda: sum_column_ranges_kernel_f32[grid2d](
                mat.clone(), rows, cols, cols,
                mat2, rows, cols, cols,
                indices_buf,
                BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_apply_mask_f32": (
            apply_mask_kernel_f32,
            lambda: apply_mask_kernel_f32[grid2d](
                mat.clone(), mask_int8,
                rows, cols, cols, cols,
                BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_equal_element_mask_f32": (
            equal_element_mask_kernel_f32,
            lambda: equal_element_mask_kernel_f32[grid2d](
                mat, mat2, dst_mat.clone(),
                rows, cols, cols, cols, cols,
                BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_mul_rows_f32": (
            mul_rows_kernel_f32,
            lambda: mul_rows_kernel_f32[grid2d](
                mat.clone(), mat2, reorder_buf,
                rows, cols, cols, cols,
                BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_set_mat_mat_div_mat_f32": (
            set_mat_mat_div_mat_kernel_f32,
            lambda: set_mat_mat_div_mat_kernel_f32[grid2d](
                mat, mat2, mat3, dst_mat.clone(),
                rows, cols, cols, cols, cols, cols,
                BLOCK_M=16, BLOCK_N=16)
        ),
    }

    results = compile_and_collect(kernels_to_compile)

    ptx_includes = []
    fn_declarations = []
    launcher_bodies = []

    # Kernel specifications
    specs = [
        {
            "fn": "triton_vec_set_one_f32",
            "params": [("float*", "data"), ("int", "n")],
            "args": ["data", "n"],
            "decl": ("void triton_vec_set_one_f32_init(void);\n"
                     "void triton_vec_set_one_f32(float* data, int n, CUstream stream);"),
            "grid": ("(n + 255) / 256", "1", "1"),
        },
        {
            "fn": "triton_sequence_f32",
            "params": [("float*", "data"), ("int", "n"), ("float", "base")],
            "args": ["data", "n", "base"],
            "decl": ("void triton_sequence_f32_init(void);\n"
                     "void triton_sequence_f32(float* data, int n, float base,"
                     " CUstream stream);"),
            "grid": ("(n + 255) / 256", "1", "1"),
        },
        {
            "fn": "triton_splice_f32",
            "params": [("float*", "y"), ("const float*", "x"),
                       ("const int32_t*", "off"),
                       ("int", "out_rows"), ("int", "out_cols"), ("int", "out_stride"),
                       ("int", "in_rows"), ("int", "in_cols"), ("int", "in_stride")],
            "args": ["y", "x", "off", "out_rows", "out_cols", "out_stride",
                     "in_rows", "in_cols", "in_stride"],
            "decl": ("void triton_splice_f32_init(void);\n"
                     "void triton_splice_f32(float* y, const float* x,"
                     " const int32_t* off,\n"
                     "                       int out_rows, int out_cols, int out_stride,\n"
                     "                       int in_rows, int in_cols, int in_stride,"
                     " CUstream stream);"),
            "grid": ("(out_rows + 15) / 16", "(out_cols + 15) / 16", "1"),
        },
        {
            "fn": "triton_randomize_f32",
            "params": [("float*", "y"), ("const float*", "x"),
                       ("const int32_t*", "copy_from"),
                       ("int", "out_rows"), ("int", "out_cols"), ("int", "out_stride"),
                       ("int", "in_rows"), ("int", "in_cols"), ("int", "in_stride")],
            "args": ["y", "x", "copy_from", "out_rows", "out_cols", "out_stride",
                     "in_rows", "in_cols", "in_stride"],
            "decl": ("void triton_randomize_f32_init(void);\n"
                     "void triton_randomize_f32(float* y, const float* x,"
                     " const int32_t* copy_from,\n"
                     "                          int out_rows, int out_cols, int out_stride,\n"
                     "                          int in_rows, int in_cols, int in_stride,"
                     " CUstream stream);"),
            "grid": ("(out_rows + 15) / 16", "(out_cols + 15) / 16", "1"),
        },
        {
            "fn": "triton_vec_apply_ceiling_f32",
            "params": [("float*", "v"), ("float", "ceiling_val"),
                       ("float*", "count"), ("int", "dim")],
            "args": ["v", "ceiling_val", "count", "dim"],
            "decl": ("void triton_vec_apply_ceiling_f32_init(void);\n"
                     "void triton_vec_apply_ceiling_f32(float* v, float ceiling_val,"
                     " float* count, int dim, CUstream stream);"),
            "grid": ("(dim + 255) / 256", "1", "1"),
        },
        {
            "fn": "triton_vec_apply_floor_f32",
            "params": [("float*", "v"), ("float", "floor_val"),
                       ("float*", "count"), ("int", "dim")],
            "args": ["v", "floor_val", "count", "dim"],
            "decl": ("void triton_vec_apply_floor_f32_init(void);\n"
                     "void triton_vec_apply_floor_f32(float* v, float floor_val,"
                     " float* count, int dim, CUstream stream);"),
            "grid": ("(dim + 255) / 256", "1", "1"),
        },
        {
            "fn": "triton_add_row_ranges_f32",
            "params": [("float*", "data"), ("int", "rows"), ("int", "cols"),
                       ("int", "stride"),
                       ("const float*", "src"), ("int", "src_rows"), ("int", "src_cols"),
                       ("int", "src_stride"),
                       ("const int32_t*", "indices")],
            "args": ["data", "rows", "cols", "stride",
                     "src", "src_rows", "src_cols", "src_stride", "indices"],
            "decl": ("void triton_add_row_ranges_f32_init(void);\n"
                     "void triton_add_row_ranges_f32(float* data, int rows, int cols,"
                     " int stride,\n"
                     "                               const float* src, int src_rows,"
                     " int src_cols, int src_stride,\n"
                     "                               const int32_t* indices,"
                     " CUstream stream);"),
            "grid": ("(rows + 15) / 16", "(cols + 15) / 16", "1"),
        },
        {
            "fn": "triton_add_to_rows_f32",
            "params": [("float", "alpha"), ("float*", "dst"), ("const float*", "src"),
                       ("const int32_t*", "reorder"),
                       ("int", "src_rows"), ("int", "src_cols"),
                       ("int", "src_stride"), ("int", "dst_stride")],
            "args": ["alpha", "dst", "src", "reorder",
                     "src_rows", "src_cols", "src_stride", "dst_stride"],
            "decl": ("void triton_add_to_rows_f32_init(void);\n"
                     "void triton_add_to_rows_f32(float alpha, float* dst,"
                     " const float* src,\n"
                     "                            const int32_t* reorder,\n"
                     "                            int src_rows, int src_cols,"
                     " int src_stride, int dst_stride,\n"
                     "                            CUstream stream);"),
            # BLOCK_M=1 for scatter safety; grid uses src_rows directly
            "grid": ("src_rows", "(src_cols + 15) / 16", "1"),
        },
        {
            "fn": "triton_copy_to_rows_f32",
            "params": [("float*", "dst"), ("const float*", "src"),
                       ("int", "src_rows"), ("int", "src_cols"),
                       ("int", "src_stride"), ("int", "dst_stride")],
            "args": ["dst", "src", "src_rows", "src_cols", "src_stride", "dst_stride"],
            "decl": ("void triton_copy_to_rows_f32_init(void);\n"
                     "/** Simplified: dst treated as contiguous matrix; "
                     "no NULL row-ptr support */\n"
                     "void triton_copy_to_rows_f32(float* dst, const float* src,\n"
                     "                             int src_rows, int src_cols,"
                     " int src_stride, int dst_stride,\n"
                     "                             CUstream stream);"),
            "grid": ("(src_rows + 15) / 16", "(src_cols + 15) / 16", "1"),
        },
        {
            "fn": "triton_sum_column_ranges_f32",
            "params": [("float*", "data"), ("int", "rows"), ("int", "cols"),
                       ("int", "stride"),
                       ("const float*", "src"), ("int", "src_rows"), ("int", "src_cols"),
                       ("int", "src_stride"),
                       ("const int32_t*", "indices")],
            "args": ["data", "rows", "cols", "stride",
                     "src", "src_rows", "src_cols", "src_stride", "indices"],
            "decl": ("void triton_sum_column_ranges_f32_init(void);\n"
                     "void triton_sum_column_ranges_f32(float* data, int rows, int cols,"
                     " int stride,\n"
                     "                                   const float* src, int src_rows,"
                     " int src_cols, int src_stride,\n"
                     "                                   const int32_t* indices,"
                     " CUstream stream);"),
            "grid": ("(rows + 15) / 16", "(cols + 15) / 16", "1"),
        },
        {
            "fn": "triton_apply_mask_f32",
            "params": [("float*", "mat"), ("const int8_t*", "mask"),
                       ("int", "mat_rows"), ("int", "mat_cols"),
                       ("int", "mat_stride"), ("int", "mask_stride")],
            "args": ["mat", "mask", "mat_rows", "mat_cols", "mat_stride", "mask_stride"],
            "decl": ("void triton_apply_mask_f32_init(void);\n"
                     "void triton_apply_mask_f32(float* mat, const int8_t* mask,\n"
                     "                           int mat_rows, int mat_cols,"
                     " int mat_stride, int mask_stride,\n"
                     "                           CUstream stream);"),
            "grid": ("(mat_rows + 15) / 16", "(mat_cols + 15) / 16", "1"),
        },
        {
            "fn": "triton_equal_element_mask_f32",
            "params": [("const float*", "mat1"), ("const float*", "mat2"),
                       ("float*", "mask"),
                       ("int", "rows"), ("int", "cols"),
                       ("int", "mat1_stride"), ("int", "mat2_stride"),
                       ("int", "mask_stride")],
            "args": ["mat1", "mat2", "mask", "rows", "cols",
                     "mat1_stride", "mat2_stride", "mask_stride"],
            "decl": ("void triton_equal_element_mask_f32_init(void);\n"
                     "void triton_equal_element_mask_f32(const float* mat1,"
                     " const float* mat2, float* mask,\n"
                     "                                    int rows, int cols,\n"
                     "                                    int mat1_stride, int mat2_stride,"
                     " int mask_stride,\n"
                     "                                    CUstream stream);"),
            "grid": ("(rows + 15) / 16", "(cols + 15) / 16", "1"),
        },
        {
            "fn": "triton_mul_rows_f32",
            "params": [("float*", "dst"), ("const float*", "src"),
                       ("const int32_t*", "reorder"),
                       ("int", "dst_rows"), ("int", "dst_cols"),
                       ("int", "dst_stride"), ("int", "src_stride")],
            "args": ["dst", "src", "reorder", "dst_rows", "dst_cols",
                     "dst_stride", "src_stride"],
            "decl": ("void triton_mul_rows_f32_init(void);\n"
                     "void triton_mul_rows_f32(float* dst, const float* src,"
                     " const int32_t* reorder,\n"
                     "                         int dst_rows, int dst_cols,"
                     " int dst_stride, int src_stride,\n"
                     "                         CUstream stream);"),
            "grid": ("(dst_rows + 15) / 16", "(dst_cols + 15) / 16", "1"),
        },
        {
            "fn": "triton_set_mat_mat_div_mat_f32",
            "params": [("const float*", "A"), ("const float*", "B"),
                       ("const float*", "C"), ("float*", "dst"),
                       ("int", "rows"), ("int", "cols"),
                       ("int", "dst_stride"), ("int", "a_stride"),
                       ("int", "b_stride"), ("int", "c_stride")],
            "args": ["A", "B", "C", "dst", "rows", "cols",
                     "dst_stride", "a_stride", "b_stride", "c_stride"],
            "decl": ("void triton_set_mat_mat_div_mat_f32_init(void);\n"
                     "void triton_set_mat_mat_div_mat_f32(const float* A, const float* B,"
                     " const float* C, float* dst,\n"
                     "                                     int rows, int cols,\n"
                     "                                     int dst_stride, int a_stride,"
                     " int b_stride, int c_stride,\n"
                     "                                     CUstream stream);"),
            "grid": ("(rows + 15) / 16", "(cols + 15) / 16", "1"),
        },
    ]

    for spec in specs:
        fn_name = spec["fn"]
        ptx, kname, nthreads, _, shared = results[fn_name]
        macro = fn_name.upper()
        ptx_fname = f"{fn_name}_ptx.h"
        write_ptx_header(OUTPUT_DIR / ptx_fname, macro, kname, ptx, sm, nthreads)
        ptx_includes.append(ptx_fname)
        ptx_var = ("k" + "".join(w.title() for w in
                                 macro.replace("TRITON_", "").split("_")) + "PTX")
        fn_declarations.append(spec["decl"])
        grid = spec.get("grid", ("(rows + 15) / 16", "(cols + 15) / 16", "1"))
        launcher_bodies.append(make_kernel_launcher(
            fn_name, ptx_var,
            f'"{kname}"',
            str(nthreads),
            spec["params"],
            spec["args"],
            grid,
            shared_mem=shared,
        ))

    write_combined_header(OUTPUT_DIR / "triton_vec_seq_ops.h", fn_declarations)
    write_combined_launcher(OUTPUT_DIR / "triton_vec_seq_ops.cc", ptx_includes,
                            launcher_bodies)

    print("\n[AOT] Done. Generated files:")
    print(f"  {OUTPUT_DIR / 'triton_vec_seq_ops.h'}")
    print(f"  {OUTPUT_DIR / 'triton_vec_seq_ops.cc'}")


if __name__ == "__main__":
    main()
