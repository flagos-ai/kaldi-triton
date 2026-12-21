#!/usr/bin/env python3
"""
AOT (Ahead-of-Time) compiler for sparse_ops Triton kernels.

Compiles all 7 kernels from kernels/cudamatrix/sparse_ops.py:
  copy_from_smat, copy_from_smat_trans,
  add_smat, add_smat_trans,
  trace_mat_smat, trace_mat_smat_trans,
  select_rows

Sparse matrix format: CSR (Compressed Sparse Row)
Grid strategy: 1D grid, one program per sparse row (or output row).
No BLOCK_SIZE constexpr -- iteration over nz elements is sequential per row.

Generated files in generated/cudamatrix/:
  triton_sparse_ops.h   -- combined C header for all 7 kernels
  triton_sparse_ops.cc  -- combined C++ launchers

Usage:
  python aot/compile_sparse_ops.py [--sm SM]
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
// Combined C/C++ header for Triton sparse_ops kernels.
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
// Combined C++ launchers for Triton sparse_ops kernels.
#include "triton_sparse_ops.h"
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

    from kernels.cudamatrix.sparse_ops import (
        copy_from_smat_kernel_f32,
        copy_from_smat_trans_kernel_f32,
        add_smat_kernel_f32,
        add_smat_trans_kernel_f32,
        trace_mat_smat_kernel_f32,
        trace_mat_smat_trans_kernel_f32,
        select_rows_kernel_f32,
    )

    # ------------------------------------------------------------------
    # Warm-up data: small CSR sparse matrix (4 rows, 8 cols, ~25% density)
    # ------------------------------------------------------------------
    smat_rows, mat_rows, mat_cols = 4, 8, 8
    nnz = 8  # approximate

    import numpy as np
    rng = np.random.default_rng(0)
    mask = rng.random((smat_rows, mat_cols)) < 0.5
    vals_np = rng.standard_normal((smat_rows, mat_cols)).astype(np.float32) * mask

    # CSR construction
    row_ptr_list = [0]
    col_idx_list = []
    val_list     = []
    for r in range(smat_rows):
        for c in range(mat_cols):
            if vals_np[r, c] != 0.0:
                col_idx_list.append(c)
                val_list.append(vals_np[r, c])
        row_ptr_list.append(len(col_idx_list))

    in_nnz = len(val_list)

    row_ptr = torch.tensor(row_ptr_list, dtype=torch.int32, device="cuda")
    col_idx = torch.tensor(col_idx_list, dtype=torch.int32, device="cuda")
    val     = torch.tensor(val_list,     dtype=torch.float32, device="cuda")

    mat_ff  = torch.zeros(smat_rows, mat_cols, dtype=torch.float32, device="cuda")
    mat_ft  = torch.zeros(mat_cols, smat_rows, dtype=torch.float32, device="cuda")
    mat_add = torch.randn(smat_rows, mat_cols, dtype=torch.float32, device="cuda")
    mat_add_trans = torch.randn(mat_cols, smat_rows, dtype=torch.float32, device="cuda")
    mat_dense = torch.randn(mat_cols, smat_rows, dtype=torch.float32, device="cuda")
    mat_dense_trans = torch.randn(smat_rows, mat_cols, dtype=torch.float32, device="cuda")
    trace_vec_smat  = torch.zeros(in_nnz, dtype=torch.float32, device="cuda")
    trace_vec_trans = torch.zeros(in_nnz, dtype=torch.float32, device="cuda")

    # For select_rows warm-up
    num_sel = 2
    row_indexes = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
    out_ptr_list = [0]
    for idx in [0, 2]:
        out_ptr_list.append(out_ptr_list[-1] +
                            (row_ptr_list[idx + 1] - row_ptr_list[idx]))
    out_nnz    = out_ptr_list[-1]
    out_rp     = torch.tensor(out_ptr_list, dtype=torch.int32, device="cuda")
    out_ci     = torch.empty(max(out_nnz, 1), dtype=torch.int32,   device="cuda")
    out_sv     = torch.empty(max(out_nnz, 1), dtype=torch.float32, device="cuda")

    stride_ff = mat_cols
    stride_ft = smat_rows
    stride_add = mat_cols
    stride_at  = smat_rows

    kernels_to_compile = {
        "triton_copy_from_smat_f32": (
            copy_from_smat_kernel_f32,
            lambda: copy_from_smat_kernel_f32[(smat_rows,)](
                mat_ff.clone(), smat_rows, mat_cols, stride_ff,
                row_ptr, col_idx, val)
        ),
        "triton_copy_from_smat_trans_f32": (
            copy_from_smat_trans_kernel_f32,
            lambda: copy_from_smat_trans_kernel_f32[(smat_rows,)](
                mat_ft.clone(), smat_rows, mat_cols, stride_ft,
                row_ptr, col_idx, val)
        ),
        "triton_add_smat_f32": (
            add_smat_kernel_f32,
            lambda: add_smat_kernel_f32[(smat_rows,)](
                mat_add.clone(), smat_rows, mat_cols, stride_add, 1.0,
                row_ptr, col_idx, val)
        ),
        "triton_add_smat_trans_f32": (
            add_smat_trans_kernel_f32,
            lambda: add_smat_trans_kernel_f32[(smat_rows,)](
                mat_add_trans.clone(), smat_rows, mat_cols, stride_at, 1.0,
                row_ptr, col_idx, val)
        ),
        "triton_trace_mat_smat_f32": (
            trace_mat_smat_kernel_f32,
            lambda: trace_mat_smat_kernel_f32[(smat_rows,)](
                mat_dense, smat_rows, mat_cols, stride_ff,
                row_ptr, col_idx, val, trace_vec_smat.clone())
        ),
        "triton_trace_mat_smat_trans_f32": (
            trace_mat_smat_trans_kernel_f32,
            lambda: trace_mat_smat_trans_kernel_f32[(smat_rows,)](
                mat_dense_trans, smat_rows, mat_cols, stride_add,
                row_ptr, col_idx, val, trace_vec_trans.clone())
        ),
        "triton_select_rows_f32": (
            select_rows_kernel_f32,
            lambda: select_rows_kernel_f32[(num_sel,)](
                out_rp, out_ci.clone(), out_sv.clone(),
                row_indexes, num_sel,
                row_ptr, col_idx, val)
        ),
    }

    results = compile_and_collect(kernels_to_compile)

    ptx_includes    = []
    fn_declarations = []
    launcher_bodies = []

    # ------------------------------------------------------------------
    # Kernel specifications  (params_c order matches JIT kernel args,
    # minus tl.constexpr params which are compiled into PTX)
    # ------------------------------------------------------------------
    specs = [
        # 1. copy_from_smat_f32
        # JIT: mat_ptr, rows, cols, stride, row_ptr, col_idx, val
        # Grid: (rows,)
        {
            "fn": "triton_copy_from_smat_f32",
            "params": [
                ("float*",        "mat"),
                ("int",           "rows"),
                ("int",           "cols"),
                ("int",           "stride"),
                ("const int*",    "smat_row_ptr"),
                ("const int*",    "smat_col_idx"),
                ("const float*",  "smat_val"),
            ],
            "args":  ["mat", "rows", "cols", "stride",
                      "smat_row_ptr", "smat_col_idx", "smat_val"],
            "decl":  ("void triton_copy_from_smat_f32_init(void);\n"
                      "// mat[i,j] = smat_val for each nz (i,j); smat.rows==rows\n"
                      "void triton_copy_from_smat_f32(\n"
                      "    float* mat, int rows, int cols, int stride,\n"
                      "    const int* smat_row_ptr, const int* smat_col_idx,\n"
                      "    const float* smat_val, CUstream stream);"),
            "grid":  ("rows", "1", "1"),
        },
        # 2. copy_from_smat_trans_f32
        # JIT: mat_ptr, smat_rows, mat_rows, stride, row_ptr, col_idx, val
        # Grid: (smat_rows,)  [smat_rows == mat.cols]
        {
            "fn": "triton_copy_from_smat_trans_f32",
            "params": [
                ("float*",        "mat"),
                ("int",           "smat_rows"),
                ("int",           "mat_rows"),
                ("int",           "stride"),
                ("const int*",    "smat_row_ptr"),
                ("const int*",    "smat_col_idx"),
                ("const float*",  "smat_val"),
            ],
            "args":  ["mat", "smat_rows", "mat_rows", "stride",
                      "smat_row_ptr", "smat_col_idx", "smat_val"],
            "decl":  ("void triton_copy_from_smat_trans_f32_init(void);\n"
                      "// mat[j,i] = smat_val for each nz (i,j); smat_rows==mat.cols, mat_rows==mat.rows\n"
                      "void triton_copy_from_smat_trans_f32(\n"
                      "    float* mat, int smat_rows, int mat_rows, int stride,\n"
                      "    const int* smat_row_ptr, const int* smat_col_idx,\n"
                      "    const float* smat_val, CUstream stream);"),
            "grid":  ("smat_rows", "1", "1"),
        },
        # 3. add_smat_f32
        # JIT: mat_ptr, rows, cols, stride, alpha, row_ptr, col_idx, val
        # Grid: (rows,)
        {
            "fn": "triton_add_smat_f32",
            "params": [
                ("float*",        "mat"),
                ("int",           "rows"),
                ("int",           "cols"),
                ("int",           "stride"),
                ("float",         "alpha"),
                ("const int*",    "smat_row_ptr"),
                ("const int*",    "smat_col_idx"),
                ("const float*",  "smat_val"),
            ],
            "args":  ["mat", "rows", "cols", "stride", "alpha",
                      "smat_row_ptr", "smat_col_idx", "smat_val"],
            "decl":  ("void triton_add_smat_f32_init(void);\n"
                      "// mat[i,j] += alpha * smat_val for each nz (i,j); smat.rows==rows\n"
                      "void triton_add_smat_f32(\n"
                      "    float* mat, int rows, int cols, int stride, float alpha,\n"
                      "    const int* smat_row_ptr, const int* smat_col_idx,\n"
                      "    const float* smat_val, CUstream stream);"),
            "grid":  ("rows", "1", "1"),
        },
        # 4. add_smat_trans_f32
        # JIT: mat_ptr, smat_rows, mat_rows, stride, alpha, row_ptr, col_idx, val
        # Grid: (smat_rows,)  [smat_rows == mat.cols]
        {
            "fn": "triton_add_smat_trans_f32",
            "params": [
                ("float*",        "mat"),
                ("int",           "smat_rows"),
                ("int",           "mat_rows"),
                ("int",           "stride"),
                ("float",         "alpha"),
                ("const int*",    "smat_row_ptr"),
                ("const int*",    "smat_col_idx"),
                ("const float*",  "smat_val"),
            ],
            "args":  ["mat", "smat_rows", "mat_rows", "stride", "alpha",
                      "smat_row_ptr", "smat_col_idx", "smat_val"],
            "decl":  ("void triton_add_smat_trans_f32_init(void);\n"
                      "// mat[j,i] += alpha * smat_val for each nz (i,j); smat_rows==mat.cols\n"
                      "void triton_add_smat_trans_f32(\n"
                      "    float* mat, int smat_rows, int mat_rows, int stride, float alpha,\n"
                      "    const int* smat_row_ptr, const int* smat_col_idx,\n"
                      "    const float* smat_val, CUstream stream);"),
            "grid":  ("smat_rows", "1", "1"),
        },
        # 5. trace_mat_smat_f32
        # JIT: mat_ptr, smat_rows, mat_rows, stride, row_ptr, col_idx, val, trace_vec
        # Grid: (smat_rows,)  [smat_rows == mat.cols]
        {
            "fn": "triton_trace_mat_smat_f32",
            "params": [
                ("const float*",  "mat"),
                ("int",           "smat_rows"),
                ("int",           "mat_rows"),
                ("int",           "stride"),
                ("const int*",    "smat_row_ptr"),
                ("const int*",    "smat_col_idx"),
                ("const float*",  "smat_val"),
                ("float*",        "trace_vec"),
            ],
            "args":  ["mat", "smat_rows", "mat_rows", "stride",
                      "smat_row_ptr", "smat_col_idx", "smat_val", "trace_vec"],
            "decl":  ("void triton_trace_mat_smat_f32_init(void);\n"
                      "// trace_vec[nz]=mat[j,i]*smat_val[nz]; smat_rows==mat.cols; caller sums trace_vec\n"
                      "void triton_trace_mat_smat_f32(\n"
                      "    const float* mat, int smat_rows, int mat_rows, int stride,\n"
                      "    const int* smat_row_ptr, const int* smat_col_idx,\n"
                      "    const float* smat_val, float* trace_vec, CUstream stream);"),
            "grid":  ("smat_rows", "1", "1"),
        },
        # 6. trace_mat_smat_trans_f32
        # JIT: mat_ptr, smat_rows, mat_cols, stride, row_ptr, col_idx, val, trace_vec
        # Grid: (smat_rows,)  [smat_rows == mat.rows]
        {
            "fn": "triton_trace_mat_smat_trans_f32",
            "params": [
                ("const float*",  "mat"),
                ("int",           "smat_rows"),
                ("int",           "mat_cols"),
                ("int",           "stride"),
                ("const int*",    "smat_row_ptr"),
                ("const int*",    "smat_col_idx"),
                ("const float*",  "smat_val"),
                ("float*",        "trace_vec"),
            ],
            "args":  ["mat", "smat_rows", "mat_cols", "stride",
                      "smat_row_ptr", "smat_col_idx", "smat_val", "trace_vec"],
            "decl":  ("void triton_trace_mat_smat_trans_f32_init(void);\n"
                      "// trace_vec[nz]=mat[i,j]*smat_val[nz]; smat_rows==mat.rows; caller sums trace_vec\n"
                      "void triton_trace_mat_smat_trans_f32(\n"
                      "    const float* mat, int smat_rows, int mat_cols, int stride,\n"
                      "    const int* smat_row_ptr, const int* smat_col_idx,\n"
                      "    const float* smat_val, float* trace_vec, CUstream stream);"),
            "grid":  ("smat_rows", "1", "1"),
        },
        # 7. select_rows_f32
        # JIT: out_row_ptr, out_col_idx, out_val, row_indexes, num_selected_rows,
        #      in_row_ptr, in_col_idx, in_val
        # Grid: (num_selected_rows,)
        {
            "fn": "triton_select_rows_f32",
            "params": [
                ("const int*",  "out_row_ptr"),
                ("int*",        "out_col_idx"),
                ("float*",      "out_val"),
                ("const int*",  "row_indexes"),
                ("int",         "num_selected_rows"),
                ("const int*",  "in_row_ptr"),
                ("const int*",  "in_col_idx"),
                ("const float*","in_val"),
            ],
            "args":  ["out_row_ptr", "out_col_idx", "out_val",
                      "row_indexes", "num_selected_rows",
                      "in_row_ptr", "in_col_idx", "in_val"],
            "decl":  ("void triton_select_rows_f32_init(void);\n"
                      "// Copy selected rows from input CSR to output CSR; out_row_ptr pre-computed\n"
                      "void triton_select_rows_f32(\n"
                      "    const int* out_row_ptr, int* out_col_idx, float* out_val,\n"
                      "    const int* row_indexes, int num_selected_rows,\n"
                      "    const int* in_row_ptr, const int* in_col_idx, const float* in_val,\n"
                      "    CUstream stream);"),
            "grid":  ("num_selected_rows", "1", "1"),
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

    write_combined_header(OUTPUT_DIR / "triton_sparse_ops.h", fn_declarations)
    write_combined_launcher(OUTPUT_DIR / "triton_sparse_ops.cc",
                            ptx_includes, launcher_bodies)

    print(f"\n[AOT] sparse_ops: {len(specs)} kernels compiled successfully.")


if __name__ == "__main__":
    main()
