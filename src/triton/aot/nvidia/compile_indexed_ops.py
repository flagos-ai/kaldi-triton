#!/usr/bin/env python3
"""
AOT (Ahead-of-Time) compiler for indexed_ops Triton kernels.

Compiles all 7 kernels from kernels/cudamatrix/indexed_ops.py:
  matrix_lookup, comp_obj_deriv, matrix_add_elements,
  matrix_add_indexed_values, matrix_add_to_elements,
  vector_copy_elements, sy_add_tr2

Grid strategy: 1D grid, one program per index/element.
No BLOCK_SIZE constexpr -- each program handles one entry.

Struct flattening (AOT C interfaces cannot pass struct pointers):
  Int32Pair* -> const int32_t* indices_data  (stride-2: [first0, second0, ...])
  MatrixElement<float>* -> const int32_t* x_data  (stride-3: [row, col, wbits, ...])
    where wbits = float32 weight bits reinterpreted as int32

Generated files in generated/cudamatrix/:
  triton_indexed_ops.h   -- combined C header for all 7 kernels
  triton_indexed_ops.cc  -- combined C++ launchers

Usage:
  python aot/compile_indexed_ops.py [--sm SM]
"""

import argparse
import os
import re
import struct
import sys
from pathlib import Path

TRITON_ROOT = Path(__file__).resolve().parents[2]
ROOT = TRITON_ROOT
sys.path.insert(0, str(TRITON_ROOT))

import torch
import numpy as np
import triton
import triton.language as tl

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

    return ptx, kernel_name, num_threads, shared


def compile_and_collect(kernels_map):
    results = {}
    for fn_name, (jit_fn, warm_up_fn) in kernels_map.items():
        warm_up_fn()
        torch.cuda.synchronize()
        ptx, kname, nthreads, shared = extract_ptx(jit_fn)
        print(f"[AOT] {fn_name}: kernel={kname}, threads={nthreads}, shared={shared}")
        results[fn_name] = (ptx, kname, nthreads, shared)
    return results


def write_ptx_header(out_path: Path, macro_prefix: str, kernel_name: str,
                     ptx: str, sm: int, num_threads: int):
    ptx_esc = ptx.replace("\\", "\\\\").replace('"', '\\"').replace("\n", '\\n"\n    "')
    defs  = f'#define {macro_prefix}_KERNEL_NAME  "{kernel_name}"\n'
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
// Combined C/C++ header for Triton indexed_ops kernels.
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
// Combined C++ launchers for Triton indexed_ops kernels.
#include "triton_indexed_ops.h"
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
    param_str  = ",\n    ".join(f"{t} {n}" for t, n in params_c)
    args_ptrs  = "\n  ".join(f"void* _a{i} = (void*)&{a};"
                              for i, a in enumerate(launch_args))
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

    from kernels.cudamatrix.indexed_ops import (
        matrix_lookup_kernel_f32,
        comp_obj_deriv_kernel_f32,
        matrix_add_elements_kernel_f32,
        matrix_add_indexed_values_kernel_f32,
        matrix_add_to_elements_kernel_f32,
        vector_copy_elements_kernel_f32,
        sy_add_tr2_kernel_f32,
    )

    # ------------------------------------------------------------------
    # Warm-up data
    # ------------------------------------------------------------------
    rows, cols = 4, 6
    stride = cols

    # Dense matrix for lookup / add operations
    mat = torch.randn(rows, cols, dtype=torch.float32, device="cuda")
    mat2 = torch.randn(rows, cols, dtype=torch.float32, device="cuda")

    # Int32Pair flat array (stride-2): 3 pairs
    pairs = [(0, 1), (2, 4), (3, 0)]
    flat_pairs = []
    for r, c in pairs:
        flat_pairs.extend([r, c])
    indices_data = torch.tensor(flat_pairs, dtype=torch.int32, device="cuda")
    indices_size = len(pairs)

    output_vec = torch.empty(indices_size, dtype=torch.float32, device="cuda")

    # MatrixElement<float> flat array (stride-3): 3 elements
    elements = [(0, 1, 1.5), (2, 4, -0.3), (3, 0, 2.0)]
    flat_elems = []
    for r, c, w in elements:
        w_bits = struct.unpack('i', struct.pack('f', float(w)))[0]
        flat_elems.extend([r, c, w_bits])
    x_data = torch.tensor(flat_elems, dtype=torch.int32, device="cuda")
    num_elements = len(elements)

    # t buffer for comp_obj_deriv (2 floats: tot_objf, tot_weight)
    z = torch.rand(rows, cols, dtype=torch.float32, device="cuda") + 0.1
    z2 = torch.zeros(rows, cols, dtype=torch.float32, device="cuda")
    t_buf = torch.zeros(2, dtype=torch.float32, device="cuda")

    # x vals for matrix_add_indexed_values
    x_vals = torch.randn(indices_size, dtype=torch.float32, device="cuda")

    # elements for matrix_add_to_elements: [rows] int32 column indices (-1=skip)
    col_elems = torch.tensor([1, -1, 4, 0], dtype=torch.int32, device="cuda")

    # elements for vector_copy_elements
    dim = rows
    vec_data = torch.empty(dim, dtype=torch.float32, device="cuda")
    vec_elems = torch.tensor([2, 0, 5, 1], dtype=torch.int32, device="cuda")

    # T and S for sy_add_tr2 (n=4)
    n = 4
    T = torch.tril(torch.randn(n, n, dtype=torch.float32, device="cuda"))
    S = torch.zeros(n, n, dtype=torch.float32, device="cuda")

    kernels_to_compile = {
        # K1
        "triton_matrix_lookup_f32": (
            matrix_lookup_kernel_f32,
            lambda: matrix_lookup_kernel_f32[(indices_size,)](
                mat.flatten(), rows, cols, stride,
                indices_data, indices_size, output_vec.clone())
        ),
        # K2
        "triton_comp_obj_deriv_f32": (
            comp_obj_deriv_kernel_f32,
            lambda: comp_obj_deriv_kernel_f32[(num_elements,)](
                x_data, num_elements,
                z.flatten(), rows, cols, stride,
                z2.clone().flatten(), rows, cols, stride,
                t_buf.clone())
        ),
        # K3
        "triton_matrix_add_elements_f32": (
            matrix_add_elements_kernel_f32,
            lambda: matrix_add_elements_kernel_f32[(num_elements,)](
                mat.clone().flatten(), rows, cols, stride,
                1.0, x_data, num_elements)
        ),
        # K4
        "triton_matrix_add_indexed_values_f32": (
            matrix_add_indexed_values_kernel_f32,
            lambda: matrix_add_indexed_values_kernel_f32[(indices_size,)](
                rows, cols, stride, 1.0,
                indices_data, x_vals, indices_size,
                mat.clone().flatten())
        ),
        # K5
        "triton_matrix_add_to_elements_f32": (
            matrix_add_to_elements_kernel_f32,
            lambda: matrix_add_to_elements_kernel_f32[(rows,)](
                1.0, mat.clone().flatten(), rows, cols, stride, col_elems)
        ),
        # K6
        "triton_vector_copy_elements_f32": (
            vector_copy_elements_kernel_f32,
            lambda: vector_copy_elements_kernel_f32[(dim,)](
                vec_data.clone(), dim, mat.flatten(), stride, 0, vec_elems)
        ),
        # K7
        "triton_sy_add_tr2_f32": (
            sy_add_tr2_kernel_f32,
            lambda: sy_add_tr2_kernel_f32[(n * n,)](
                1.0, 0.0, T.flatten(), n, n, n,
                S.clone().flatten(), n, n, n)
        ),
    }

    results = compile_and_collect(kernels_to_compile)

    ptx_includes    = []
    fn_declarations = []
    launcher_bodies = []

    # ------------------------------------------------------------------
    # Kernel specifications (params_c order matches JIT kernel args,
    # minus tl.constexpr params which are compiled into PTX)
    # ------------------------------------------------------------------
    specs = [
        # K1. matrix_lookup_f32
        # JIT: data_ptr, rows, cols, stride, indices_data, indices_size, output_ptr
        # Grid: (indices_size,)
        {
            "fn": "triton_matrix_lookup_f32",
            "params": [
                ("const float*",   "data"),
                ("int",            "rows"),
                ("int",            "cols"),
                ("int",            "stride"),
                ("const int32_t*", "indices_data"),
                ("int",            "indices_size"),
                ("float*",         "output"),
            ],
            "args":  ["data", "rows", "cols", "stride",
                      "indices_data", "indices_size", "output"],
            "decl":  ("void triton_matrix_lookup_f32_init(void);\n"
                      "// output[ind] = data[indices[ind].first*stride + indices[ind].second]\n"
                      "// indices_data: stride-2 int32 [first0, second0, first1, second1, ...]\n"
                      "void triton_matrix_lookup_f32(\n"
                      "    const float* data, int rows, int cols, int stride,\n"
                      "    const int32_t* indices_data, int indices_size,\n"
                      "    float* output, CUstream stream);"),
            "grid":  ("indices_size", "1", "1"),
        },
        # K2. comp_obj_deriv_f32
        # JIT: x_data, s, z_ptr, z_rows, z_cols, z_stride,
        #      z2_ptr, z2_rows, z2_cols, z2_stride, t_ptr
        # Grid: (s,)
        {
            "fn": "triton_comp_obj_deriv_f32",
            "params": [
                ("const int32_t*", "x_data"),
                ("int",            "s"),
                ("const float*",   "z"),
                ("int",            "z_rows"),
                ("int",            "z_cols"),
                ("int",            "z_stride"),
                ("float*",         "z2"),
                ("int",            "z2_rows"),
                ("int",            "z2_cols"),
                ("int",            "z2_stride"),
                ("float*",         "t"),
            ],
            "args":  ["x_data", "s",
                      "z", "z_rows", "z_cols", "z_stride",
                      "z2", "z2_rows", "z2_cols", "z2_stride",
                      "t"],
            "decl":  ("void triton_comp_obj_deriv_f32_init(void);\n"
                      "// For each element i: row=x[i*3+0], label=x[i*3+1], weight=bitcast(x[i*3+2])\n"
                      "//   z2[row*z2_stride+label] += weight/z[row*z_stride+label]  (atomic)\n"
                      "//   t[0] += weight*log(z[...])  (atomic);  t[1] += weight  (atomic)\n"
                      "// x_data: stride-3 int32 [row, col, wbits, ...]\n"
                      "// Caller must zero t[0] and t[1] before this call.\n"
                      "void triton_comp_obj_deriv_f32(\n"
                      "    const int32_t* x_data, int s,\n"
                      "    const float* z, int z_rows, int z_cols, int z_stride,\n"
                      "    float* z2, int z2_rows, int z2_cols, int z2_stride,\n"
                      "    float* t, CUstream stream);"),
            "grid":  ("s", "1", "1"),
        },
        # K3. matrix_add_elements_f32
        # JIT: data_ptr, rows, cols, stride, alpha, x_data, num_elements
        # Grid: (num_elements,)
        {
            "fn": "triton_matrix_add_elements_f32",
            "params": [
                ("float*",         "data"),
                ("int",            "rows"),
                ("int",            "cols"),
                ("int",            "stride"),
                ("float",          "alpha"),
                ("const int32_t*", "x_data"),
                ("int",            "num_elements"),
            ],
            "args":  ["data", "rows", "cols", "stride", "alpha",
                      "x_data", "num_elements"],
            "decl":  ("void triton_matrix_add_elements_f32_init(void);\n"
                      "// data[x[i].row*stride + x[i].col] += alpha * x[i].weight  (atomic)\n"
                      "// x_data: stride-3 int32 [row, col, wbits, ...]\n"
                      "void triton_matrix_add_elements_f32(\n"
                      "    float* data, int rows, int cols, int stride, float alpha,\n"
                      "    const int32_t* x_data, int num_elements, CUstream stream);"),
            "grid":  ("num_elements", "1", "1"),
        },
        # K4. matrix_add_indexed_values_f32
        # JIT: rows, cols, stride, alpha, indices_data, x_ptr, s, data_ptr
        # Grid: (s,)
        {
            "fn": "triton_matrix_add_indexed_values_f32",
            "params": [
                ("int",            "rows"),
                ("int",            "cols"),
                ("int",            "stride"),
                ("float",          "alpha"),
                ("const int32_t*", "indices_data"),
                ("const float*",   "x"),
                ("int",            "s"),
                ("float*",         "data"),
            ],
            "args":  ["rows", "cols", "stride", "alpha",
                      "indices_data", "x", "s", "data"],
            "decl":  ("void triton_matrix_add_indexed_values_f32_init(void);\n"
                      "// data[indices[i].first*stride + indices[i].second] += alpha * x[i]  (atomic)\n"
                      "// indices_data: stride-2 int32 [first0, second0, first1, second1, ...]\n"
                      "void triton_matrix_add_indexed_values_f32(\n"
                      "    int rows, int cols, int stride, float alpha,\n"
                      "    const int32_t* indices_data, const float* x, int s,\n"
                      "    float* data, CUstream stream);"),
            "grid":  ("s", "1", "1"),
        },
        # K5. matrix_add_to_elements_f32
        # JIT: alpha, mat_ptr, rows, cols, stride, elements
        # Grid: (rows,)
        {
            "fn": "triton_matrix_add_to_elements_f32",
            "params": [
                ("float",          "alpha"),
                ("float*",         "mat"),
                ("int",            "rows"),
                ("int",            "cols"),
                ("int",            "stride"),
                ("const int32_t*", "elements"),
            ],
            "args":  ["alpha", "mat", "rows", "cols", "stride", "elements"],
            "decl":  ("void triton_matrix_add_to_elements_f32_init(void);\n"
                      "// For each row: col=elements[row]; if col>=0: mat[row*stride+col] += alpha\n"
                      "void triton_matrix_add_to_elements_f32(\n"
                      "    float alpha, float* mat, int rows, int cols, int stride,\n"
                      "    const int32_t* elements, CUstream stream);"),
            "grid":  ("rows", "1", "1"),
        },
        # K6. vector_copy_elements_f32
        # JIT: data_ptr, dim, src_mat_ptr, mat_stride, transpose, elements
        # Grid: (dim,)
        {
            "fn": "triton_vector_copy_elements_f32",
            "params": [
                ("float*",         "data"),
                ("int",            "dim"),
                ("const float*",   "src_mat"),
                ("int",            "mat_stride"),
                ("int32_t",        "transpose"),
                ("const int32_t*", "elements"),
            ],
            "args":  ["data", "dim", "src_mat", "mat_stride", "transpose", "elements"],
            "decl":  ("void triton_vector_copy_elements_f32_init(void);\n"
                      "// j=elements[i]; if transpose==0: data[i]=src_mat[j+i*mat_stride]\n"
                      "//                else:            data[i]=src_mat[i+j*mat_stride]\n"
                      "void triton_vector_copy_elements_f32(\n"
                      "    float* data, int dim, const float* src_mat, int mat_stride,\n"
                      "    int32_t transpose, const int32_t* elements, CUstream stream);"),
            "grid":  ("dim", "1", "1"),
        },
        # K7. sy_add_tr2_f32
        # JIT: alpha, beta, T_ptr, T_rows, T_cols, T_stride,
        #      S_ptr, S_rows, S_cols, S_stride
        # Grid: (T_rows * T_rows,)
        {
            "fn": "triton_sy_add_tr2_f32",
            "params": [
                ("float",        "alpha"),
                ("float",        "beta"),
                ("const float*", "T"),
                ("int",          "T_rows"),
                ("int",          "T_cols"),
                ("int",          "T_stride"),
                ("float*",       "S"),
                ("int",          "S_rows"),
                ("int",          "S_cols"),
                ("int",          "S_stride"),
            ],
            "args":  ["alpha", "beta",
                      "T", "T_rows", "T_cols", "T_stride",
                      "S", "S_rows", "S_cols", "S_stride"],
            "decl":  ("void triton_sy_add_tr2_f32_init(void);\n"
                      "// S = beta*S + alpha*T^T*T  where T is lower-triangular\n"
                      "// For (i,j) with j<=i<T_rows: sum=sum_{k=i}^{T_rows-1} T[k,i]*T[k,j]\n"
                      "//   S[i,j] = alpha*sum + beta*S[i,j];  S[j,i] = alpha*sum + beta*S[j,i]\n"
                      "void triton_sy_add_tr2_f32(\n"
                      "    float alpha, float beta,\n"
                      "    const float* T, int T_rows, int T_cols, int T_stride,\n"
                      "    float* S, int S_rows, int S_cols, int S_stride,\n"
                      "    CUstream stream);"),
            "grid":  ("T_rows * T_rows", "1", "1"),
        },
    ]

    for spec in specs:
        fn          = spec["fn"]
        ptx, kname, nthreads, shared = results[fn]
        macro_prefix = fn.upper()
        ptx_filename = f"{fn}_ptx.h"
        ptx_path     = OUTPUT_DIR / ptx_filename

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

    write_combined_header(OUTPUT_DIR / "triton_indexed_ops.h", fn_declarations)
    write_combined_launcher(OUTPUT_DIR / "triton_indexed_ops.cc",
                            ptx_includes, launcher_bodies)

    print(f"\n[AOT] indexed_ops: {len(specs)} kernels compiled successfully.")


if __name__ == "__main__":
    main()
