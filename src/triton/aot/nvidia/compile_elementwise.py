#!/usr/bin/env python3
"""
AOT (Ahead-of-Time) compiler for elementwise Triton kernels.

Compiles:  sigmoid, tanh, exp, log, pow, pow_abs, add_scalar, scale,
           set_const, invert_elements, exp_special, heaviside, soft_hinge,
           ceiling, floor, exp_limited, vec_apply_exp, vec_apply_log

Generated files (per kernel) in generated/cudamatrix/:
  triton_<name>_ptx.h   - embedded PTX string + defines
  triton_elementwise.h  - single combined C header for all kernels
  triton_elementwise.cc - combined C++ launcher

Usage:
  python aot/compile_elementwise.py [--sm SM]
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
    """
    kernels_map: {fn_name: (jit_fn, warm_up_args)}
    Returns:     {fn_name: (ptx, kernel_name, num_threads, param_count, shared)}
    """
    results = {}
    for fn_name, (jit_fn, warm_up_fn) in kernels_map.items():
        warm_up_fn()
        torch.cuda.synchronize()
        ptx, kname, nthreads, nparams, shared = extract_ptx(jit_fn)
        print(f"[AOT] {fn_name}: kernel={kname}, threads={nthreads}, params={nparams}, shared={shared}")
        results[fn_name] = (ptx, kname, nthreads, nparams, shared)
    return results


def write_ptx_header(out_path: Path, macro_prefix: str, kernel_name: str,
                     ptx: str, sm: int, num_threads: int, extra_defines: dict = None):
    ptx_esc = ptx.replace("\\", "\\\\").replace('"', '\\"').replace("\n", '\\n"\n    "')
    defs = f'#define {macro_prefix}_KERNEL_NAME  "{kernel_name}"\n'
    defs += f'#define {macro_prefix}_SM           {sm}\n'
    defs += f'#define {macro_prefix}_NUM_THREADS  {num_threads}\n'
    if extra_defines:
        for k, v in extra_defines.items():
            defs += f'#define {macro_prefix}_{k}  {v}\n'
    var_name = "k" + "".join(w.title() for w in macro_prefix.replace("TRITON_", "").split("_")) + "PTX"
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


def write_combined_header(out_path: Path, fn_decls: list[str]):
    decls_str = "\n\n".join(fn_decls)
    content = f"""\
// AUTO-GENERATED -- DO NOT EDIT
// Combined C/C++ header for Triton elementwise kernels.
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
extern "C" {{
#endif

{decls_str}

#ifdef __cplusplus
}}  // extern "C"
#endif
"""
    out_path.write_text(content)
    print(f"[AOT] Written combined header: {out_path}")


def write_combined_launcher(out_path: Path, ptx_includes: list[str],
                            launchers: list[str]):
    incs = "\n".join(f'#include "{p}"' for p in ptx_includes)
    body = "\n\n".join(launchers)
    content = f"""\
// AUTO-GENERATED -- DO NOT EDIT
// Combined C++ launchers for Triton elementwise kernels.
#include "triton_elementwise.h"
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
                         num_threads_macro: str, params_c: list[tuple],
                         launch_args: list[str], grid_expr: tuple,
                         shared_mem: int = 0) -> str:
    """Generate a single kernel's launcher code (no #include boilerplate)."""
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

    from kernels.cudamatrix.elementwise_unary import (
        sigmoid_kernel_f32, tanh_kernel_f32, exp_kernel_f32, log_kernel_f32,
        exp_special_kernel_f32, heaviside_kernel_f32, soft_hinge_kernel_f32,
        invert_elements_kernel_f32, ceiling_kernel_f32, floor_kernel_f32,
        exp_limited_kernel_f32, pow_kernel_f32, pow_abs_kernel_f32,
        vec_apply_exp_kernel_f32, vec_apply_log_kernel_f32,
    )
    from kernels.cudamatrix.elementwise_binary import (
        add_scalar_kernel_f32, scale_kernel_f32, set_const_kernel_f32,
        mul_elements_kernel_f32, div_elements_kernel_f32,
        max_elements_kernel_f32, min_elements_kernel_f32,
        add_mat_kernel_f32, ensure_nonzero_kernel_f32,
    )

    rows, cols = 64, 64
    x = torch.randn(rows * cols, device="cuda", dtype=torch.float32)
    y = torch.zeros(rows * cols, device="cuda", dtype=torch.float32)
    grid2d = ((rows + 15) // 16, (cols + 15) // 16)
    n_vec = rows * cols
    v1d = torch.abs(torch.randn(n_vec, device="cuda", dtype=torch.float32)) + 0.1
    grid1d = ((n_vec + 1023) // 1024,)
    flag_buf = torch.zeros(1, device="cuda", dtype=torch.float32)

    kernels_to_compile = {
        "triton_sigmoid_f32": (
            sigmoid_kernel_f32,
            lambda: sigmoid_kernel_f32[grid2d](
                y, x, rows, cols, cols, cols, BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_tanh_f32": (
            tanh_kernel_f32,
            lambda: tanh_kernel_f32[grid2d](
                y, x, rows, cols, cols, cols, BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_exp_f32": (
            exp_kernel_f32,
            lambda: exp_kernel_f32[grid2d](
                y, x, rows, cols, cols, cols, BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_log_f32": (
            log_kernel_f32,
            lambda: log_kernel_f32[grid2d](
                y, torch.abs(x) + 1e-6, rows, cols, cols, cols, BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_exp_special_f32": (
            exp_special_kernel_f32,
            lambda: exp_special_kernel_f32[grid2d](
                y, x, rows, cols, cols, cols, BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_heaviside_f32": (
            heaviside_kernel_f32,
            lambda: heaviside_kernel_f32[grid2d](
                y, x, rows, cols, cols, cols, BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_soft_hinge_f32": (
            soft_hinge_kernel_f32,
            lambda: soft_hinge_kernel_f32[grid2d](
                y, x, rows, cols, cols, cols, BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_invert_elements_f32": (
            invert_elements_kernel_f32,
            lambda: invert_elements_kernel_f32[grid2d](
                x.abs() + 1e-6, rows, cols, cols, BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_add_scalar_f32": (
            add_scalar_kernel_f32,
            lambda: add_scalar_kernel_f32[grid2d](
                x, rows, cols, cols, 1.0, BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_scale_f32": (
            scale_kernel_f32,
            lambda: scale_kernel_f32[grid2d](
                x, rows, cols, cols, 2.0, BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_set_const_f32": (
            set_const_kernel_f32,
            lambda: set_const_kernel_f32[grid2d](
                x, rows, cols, cols, 0.0, BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_ceiling_f32": (
            ceiling_kernel_f32,
            lambda: ceiling_kernel_f32[grid2d](
                y, x, rows, cols, cols, cols, 1.0, BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_floor_f32": (
            floor_kernel_f32,
            lambda: floor_kernel_f32[grid2d](
                y, x, rows, cols, cols, cols, -1.0, BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_exp_limited_f32": (
            exp_limited_kernel_f32,
            lambda: exp_limited_kernel_f32[grid2d](
                y, x, rows, cols, cols, cols, -10.0, 10.0, BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_pow_f32": (
            pow_kernel_f32,
            lambda: pow_kernel_f32[grid2d](
                y, torch.abs(x) + 1e-30, rows, cols, cols, cols, 2.0,
                BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_pow_abs_f32": (
            pow_abs_kernel_f32,
            lambda: pow_abs_kernel_f32[grid2d](
                y, x, rows, cols, cols, cols, 2.0, 0, BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_vec_apply_exp_f32": (
            vec_apply_exp_kernel_f32,
            lambda: vec_apply_exp_kernel_f32[grid1d](v1d.clone(), n_vec, BLOCK=1024)
        ),
        "triton_vec_apply_log_f32": (
            vec_apply_log_kernel_f32,
            lambda: vec_apply_log_kernel_f32[grid1d](
                v1d.clone(), flag_buf.clone(), n_vec, BLOCK=1024)
        ),
        # --- elementwise_binary: matrix-matrix ops ---
        "triton_mul_elements_f32": (
            mul_elements_kernel_f32,
            lambda: mul_elements_kernel_f32[grid2d](
                x.clone(), torch.abs(x) + 1e-6, rows, cols, cols, cols,
                BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_div_elements_f32": (
            div_elements_kernel_f32,
            lambda: div_elements_kernel_f32[grid2d](
                x.clone(), torch.abs(x) + 1e-6, rows, cols, cols, cols,
                BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_max_elements_f32": (
            max_elements_kernel_f32,
            lambda: max_elements_kernel_f32[grid2d](
                x.clone(), x, rows, cols, cols, cols, BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_min_elements_f32": (
            min_elements_kernel_f32,
            lambda: min_elements_kernel_f32[grid2d](
                x.clone(), x, rows, cols, cols, cols, BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_add_mat_f32": (
            add_mat_kernel_f32,
            lambda: add_mat_kernel_f32[grid2d](
                y, x, rows, cols, cols, cols, 1.0, 0, BLOCK_M=16, BLOCK_N=16)
        ),
        "triton_ensure_nonzero_f32": (
            ensure_nonzero_kernel_f32,
            lambda: ensure_nonzero_kernel_f32[grid2d](
                y, x, rows, cols, cols, cols, 1e-6, BLOCK_M=16, BLOCK_N=16)
        ),
    }

    results = compile_and_collect(kernels_to_compile)

    # --- build per-kernel PTX headers ---
    ptx_includes = []
    fn_declarations = []
    launcher_bodies = []

    # Kernels with signature: (float* y, const float* x, int rows, int cols,
    #                           int y_stride, int x_stride, CUstream stream)
    unary_kernels = [
        "triton_sigmoid_f32", "triton_tanh_f32", "triton_exp_f32",
        "triton_log_f32", "triton_exp_special_f32", "triton_heaviside_f32",
        "triton_soft_hinge_f32",
    ]
    for fn_name in unary_kernels:
        ptx, kname, nthreads, _, shared = results[fn_name]
        macro = fn_name.upper()
        ptx_fname = f"{fn_name}_ptx.h"
        write_ptx_header(OUTPUT_DIR / ptx_fname, macro, kname, ptx, sm, nthreads)
        ptx_includes.append(ptx_fname)
        ptx_var = "k" + "".join(w.title() for w in macro.replace("TRITON_", "").split("_")) + "PTX"
        fn_declarations.append(
            f"void {fn_name}_init(void);\n"
            f"void {fn_name}(float* y, const float* x, int rows, int cols,\n"
            f"               int y_stride, int x_stride, CUstream stream);"
        )
        launcher_bodies.append(make_kernel_launcher(
            fn_name, ptx_var,
            f'"{kname}"',
            str(nthreads),
            [("float*", "y"), ("const float*", "x"),
             ("int", "rows"), ("int", "cols"),
             ("int", "y_stride"), ("int", "x_stride")],
            ["y", "x", "rows", "cols", "y_stride", "x_stride"],
            ("(rows + 15) / 16", "(cols + 15) / 16", "1"),
            shared_mem=shared,
        ))

    # Kernels with custom signatures (different from the standard unary pattern)
    for spec in [
        {
            "fn": "triton_invert_elements_f32",
            "params": [("float*", "mat"), ("int", "rows"), ("int", "cols"), ("int", "stride")],
            "args": ["mat", "rows", "cols", "stride"],
            "decl": "void triton_invert_elements_f32_init(void);\n"
                    "void triton_invert_elements_f32(float* mat, int rows, int cols,\n"
                    "                               int stride, CUstream stream);",
        },
        {
            "fn": "triton_add_scalar_f32",
            "params": [("float*", "mat"), ("int", "rows"), ("int", "cols"),
                       ("int", "stride"), ("float", "value")],
            "args": ["mat", "rows", "cols", "stride", "value"],
            "decl": "void triton_add_scalar_f32_init(void);\n"
                    "void triton_add_scalar_f32(float* mat, int rows, int cols,\n"
                    "                          int stride, float value, CUstream stream);",
        },
        {
            "fn": "triton_scale_f32",
            "params": [("float*", "mat"), ("int", "rows"), ("int", "cols"),
                       ("int", "stride"), ("float", "value")],
            "args": ["mat", "rows", "cols", "stride", "value"],
            "decl": "void triton_scale_f32_init(void);\n"
                    "void triton_scale_f32(float* mat, int rows, int cols,\n"
                    "                     int stride, float value, CUstream stream);",
        },
        {
            "fn": "triton_set_const_f32",
            "params": [("float*", "mat"), ("int", "rows"), ("int", "cols"),
                       ("int", "stride"), ("float", "value")],
            "args": ["mat", "rows", "cols", "stride", "value"],
            "decl": "void triton_set_const_f32_init(void);\n"
                    "void triton_set_const_f32(float* mat, int rows, int cols,\n"
                    "                         int stride, float value, CUstream stream);",
        },
        {
            "fn": "triton_ceiling_f32",
            "params": [("float*", "y"), ("const float*", "x"),
                       ("int", "rows"), ("int", "cols"),
                       ("int", "y_stride"), ("int", "x_stride"),
                       ("float", "ceiling_val")],
            "args": ["y", "x", "rows", "cols", "y_stride", "x_stride", "ceiling_val"],
            "decl": "void triton_ceiling_f32_init(void);\n"
                    "void triton_ceiling_f32(float* y, const float* x, int rows, int cols,\n"
                    "                       int y_stride, int x_stride, float ceiling_val,\n"
                    "                       CUstream stream);",
        },
        {
            "fn": "triton_floor_f32",
            "params": [("float*", "y"), ("const float*", "x"),
                       ("int", "rows"), ("int", "cols"),
                       ("int", "y_stride"), ("int", "x_stride"),
                       ("float", "floor_val")],
            "args": ["y", "x", "rows", "cols", "y_stride", "x_stride", "floor_val"],
            "decl": "void triton_floor_f32_init(void);\n"
                    "void triton_floor_f32(float* y, const float* x, int rows, int cols,\n"
                    "                     int y_stride, int x_stride, float floor_val,\n"
                    "                     CUstream stream);",
        },
        {
            "fn": "triton_exp_limited_f32",
            "params": [("float*", "y"), ("const float*", "x"),
                       ("int", "rows"), ("int", "cols"),
                       ("int", "y_stride"), ("int", "x_stride"),
                       ("float", "lower_limit"), ("float", "upper_limit")],
            "args": ["y", "x", "rows", "cols", "y_stride", "x_stride",
                     "lower_limit", "upper_limit"],
            "decl": "void triton_exp_limited_f32_init(void);\n"
                    "void triton_exp_limited_f32(float* y, const float* x, int rows, int cols,\n"
                    "                           int y_stride, int x_stride,\n"
                    "                           float lower_limit, float upper_limit,\n"
                    "                           CUstream stream);",
        },
        {
            "fn": "triton_pow_f32",
            "params": [("float*", "y"), ("const float*", "x"),
                       ("int", "rows"), ("int", "cols"),
                       ("int", "y_stride"), ("int", "x_stride"),
                       ("float", "power")],
            "args": ["y", "x", "rows", "cols", "y_stride", "x_stride", "power"],
            "decl": "void triton_pow_f32_init(void);\n"
                    "void triton_pow_f32(float* y, const float* x, int rows, int cols,\n"
                    "                   int y_stride, int x_stride, float power,\n"
                    "                   CUstream stream);",
        },
        {
            "fn": "triton_pow_abs_f32",
            "params": [("float*", "y"), ("const float*", "x"),
                       ("int", "rows"), ("int", "cols"),
                       ("int", "y_stride"), ("int", "x_stride"),
                       ("float", "power"), ("int", "include_sign")],
            "args": ["y", "x", "rows", "cols", "y_stride", "x_stride",
                     "power", "include_sign"],
            "decl": "void triton_pow_abs_f32_init(void);\n"
                    "void triton_pow_abs_f32(float* y, const float* x, int rows, int cols,\n"
                    "                       int y_stride, int x_stride, float power,\n"
                    "                       int include_sign, CUstream stream);",
        },
        {
            "fn": "triton_vec_apply_exp_f32",
            "params": [("float*", "v"), ("int", "n")],
            "args": ["v", "n"],
            "decl": "void triton_vec_apply_exp_f32_init(void);\n"
                    "void triton_vec_apply_exp_f32(float* v, int n, CUstream stream);",
            "grid": ("(n + 1023) / 1024", "1", "1"),
        },
        {
            "fn": "triton_vec_apply_log_f32",
            "params": [("float*", "v"), ("float*", "flag"), ("int", "n")],
            "args": ["v", "flag", "n"],
            "decl": "void triton_vec_apply_log_f32_init(void);\n"
                    "/** v[i]=log(v[i]) if v[i]>0 else v[i]; *flag+=count_of_negatives */\n"
                    "void triton_vec_apply_log_f32(float* v, float* flag, int n, CUstream stream);",
            "grid": ("(n + 1023) / 1024", "1", "1"),
        },
        # --- elementwise_binary: matrix-matrix ops ---
        {
            "fn": "triton_mul_elements_f32",
            "params": [("float*", "mat"), ("const float*", "src"),
                       ("int", "rows"), ("int", "cols"),
                       ("int", "mat_stride"), ("int", "src_stride")],
            "args": ["mat", "src", "rows", "cols", "mat_stride", "src_stride"],
            "decl": "void triton_mul_elements_f32_init(void);\n"
                    "void triton_mul_elements_f32(float* mat, const float* src,\n"
                    "                             int rows, int cols,\n"
                    "                             int mat_stride, int src_stride,\n"
                    "                             CUstream stream);",
        },
        {
            "fn": "triton_div_elements_f32",
            "params": [("float*", "mat"), ("const float*", "src"),
                       ("int", "rows"), ("int", "cols"),
                       ("int", "mat_stride"), ("int", "src_stride")],
            "args": ["mat", "src", "rows", "cols", "mat_stride", "src_stride"],
            "decl": "void triton_div_elements_f32_init(void);\n"
                    "void triton_div_elements_f32(float* mat, const float* src,\n"
                    "                             int rows, int cols,\n"
                    "                             int mat_stride, int src_stride,\n"
                    "                             CUstream stream);",
        },
        {
            "fn": "triton_max_elements_f32",
            "params": [("float*", "mat"), ("const float*", "src"),
                       ("int", "rows"), ("int", "cols"),
                       ("int", "mat_stride"), ("int", "src_stride")],
            "args": ["mat", "src", "rows", "cols", "mat_stride", "src_stride"],
            "decl": "void triton_max_elements_f32_init(void);\n"
                    "void triton_max_elements_f32(float* mat, const float* src,\n"
                    "                             int rows, int cols,\n"
                    "                             int mat_stride, int src_stride,\n"
                    "                             CUstream stream);",
        },
        {
            "fn": "triton_min_elements_f32",
            "params": [("float*", "mat"), ("const float*", "src"),
                       ("int", "rows"), ("int", "cols"),
                       ("int", "mat_stride"), ("int", "src_stride")],
            "args": ["mat", "src", "rows", "cols", "mat_stride", "src_stride"],
            "decl": "void triton_min_elements_f32_init(void);\n"
                    "void triton_min_elements_f32(float* mat, const float* src,\n"
                    "                             int rows, int cols,\n"
                    "                             int mat_stride, int src_stride,\n"
                    "                             CUstream stream);",
        },
        {
            "fn": "triton_add_mat_f32",
            "params": [("float*", "dst"), ("const float*", "src"),
                       ("int", "rows"), ("int", "cols"),
                       ("int", "dst_stride"), ("int", "src_stride"),
                       ("float", "alpha"), ("int", "trans")],
            "args": ["dst", "src", "rows", "cols", "dst_stride", "src_stride",
                     "alpha", "trans"],
            "decl": "void triton_add_mat_f32_init(void);\n"
                    "void triton_add_mat_f32(float* dst, const float* src,\n"
                    "                        int rows, int cols,\n"
                    "                        int dst_stride, int src_stride,\n"
                    "                        float alpha, int trans,\n"
                    "                        CUstream stream);",
        },
        {
            "fn": "triton_ensure_nonzero_f32",
            "params": [("float*", "y"), ("const float*", "x"),
                       ("int", "rows"), ("int", "cols"),
                       ("int", "y_stride"), ("int", "x_stride"),
                       ("float", "epsilon")],
            "args": ["y", "x", "rows", "cols", "y_stride", "x_stride", "epsilon"],
            "decl": "void triton_ensure_nonzero_f32_init(void);\n"
                    "void triton_ensure_nonzero_f32(float* y, const float* x,\n"
                    "                               int rows, int cols,\n"
                    "                               int y_stride, int x_stride,\n"
                    "                               float epsilon, CUstream stream);",
        },
    ]:
        fn_name = spec["fn"]
        ptx, kname, nthreads, _, shared = results[fn_name]
        macro = fn_name.upper()
        ptx_fname = f"{fn_name}_ptx.h"
        write_ptx_header(OUTPUT_DIR / ptx_fname, macro, kname, ptx, sm, nthreads)
        ptx_includes.append(ptx_fname)
        ptx_var = "k" + "".join(w.title() for w in macro.replace("TRITON_", "").split("_")) + "PTX"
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

    write_combined_header(OUTPUT_DIR / "triton_elementwise.h", fn_declarations)
    write_combined_launcher(OUTPUT_DIR / "triton_elementwise.cc", ptx_includes, launcher_bodies)

    print("\n[AOT] Done. Generated files:")
    for f in OUTPUT_DIR.glob("triton_*sigmoid*") :
        print(f"  {f}")
    print("  (plus other elementwise kernel files)")


if __name__ == "__main__":
    main()
