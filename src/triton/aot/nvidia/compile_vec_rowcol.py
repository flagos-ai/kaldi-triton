#!/usr/bin/env python3
"""
AOT compiler for vector row/column broadcast Triton kernels.

Generated files in generated/cudamatrix/:
  triton_vec_rowcol.h   - combined C header
  triton_vec_rowcol.cc  - CUDA Driver API launcher
  triton_<name>_ptx.h  - individual PTX headers

C function signatures:
  void triton_mul_cols_vec_f32(float* mat, const float* scale,
                               int rows, int cols, int stride, CUstream stream);
  void triton_mul_rows_vec_f32(float* mat, const float* scale,
                               int rows, int cols, int stride, CUstream stream);
  void triton_div_rows_vec_f32(float* mat, const float* vec_div,
                               int rows, int cols, int stride, CUstream stream);
  void triton_add_vec_to_cols_f32(float* mat, const float* col_vec, float alpha,
                                  float beta, int rows, int cols, int stride,
                                  CUstream stream);
  void triton_add_vec_to_rows_f32(float* mat, const float* row_vec, float alpha,
                                  float beta, int rows, int cols, int stride,
                                  CUstream stream);
  void triton_add_mat_diag_vec_f32(float* mat, const float* mat2,
                                   const float* vec, int rows, int cols,
                                   int mat_stride, int mat2_stride,
                                   float alpha, float beta, CUstream stream);
  void triton_mul_rows_group_mat_f32(float* y, const float* x,
                                     int rows, int cols, int y_stride,
                                     int x_stride, int group_size,
                                     CUstream stream);
  void triton_vec_mul_elements_f32(float* v, const float* a, int n,
                                   CUstream stream);
  void triton_add_vec_vec_f32(float* v, const float* x, const float* y,
                              int n, float alpha, float beta, CUstream stream);
  void triton_replace_value_f32(float* v, int n, float orig, float changed,
                                CUstream stream);

Usage:
  python aot/compile_vec_rowcol.py [--sm SM]
"""

import argparse
import sys
import re
from pathlib import Path

TRITON_ROOT = Path(__file__).resolve().parents[2]
ROOT = TRITON_ROOT
sys.path.insert(0, str(TRITON_ROOT))

import torch

OUTPUT_DIR = ROOT / "generated" / "cudamatrix"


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
    matches = re.findall(r'\.visible\s+\.entry\s+(\w+)', ptx)
    if not matches:
        matches = re.findall(r'\.entry\s+(\w+)', ptx)
    kname = matches[0]
    num_warps = getattr(getattr(compiled, 'metadata', None), 'num_warps', 4)
    return ptx, kname, num_warps * 32


def write_ptx_h(path, macro, kname, ptx, sm, nthreads):
    esc = ptx.replace("\\", "\\\\").replace('"', '\\"').replace("\n", '\\n"\n    "')
    parts = macro.replace("TRITON_", "").split("_")
    var = "k" + "".join(w.title() for w in parts) + "PTX"
    path.write_text(f"""\
// AUTO-GENERATED -- DO NOT EDIT
// sm={sm}, threads_per_block={nthreads}
#pragma once

#define {macro}_KERNEL_NAME  "{kname}"
#define {macro}_SM           {sm}
#define {macro}_NUM_THREADS  {nthreads}

static const char* {var} =
    "{esc}";
""")
    print(f"[AOT] Written: {path}")


LAUNCHER_TEMPLATE = """\
static CUmodule   g_{fn}_module   = nullptr;
static CUfunction g_{fn}_function = nullptr;
static std::once_flag g_{fn}_once;

extern "C" void {fn}_init(void) {{
  std::call_once(g_{fn}_once, []() {{
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_{fn}_module, {ptx_var}));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_{fn}_function, g_{fn}_module,
                                      "{kname}"));
  }});
}}

extern "C" void {fn}(
    {param_str},
    CUstream stream)
{{
  {fn}_init();
  {args_ptrs}
  void* _args[] = {{ {args_array} }};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    {grid_x}, {grid_y}, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def make_launcher(fn, ptx_var, kname, nthreads, params, args, grid_x, grid_y):
    param_str = ",\n    ".join(f"{t} {n}" for t, n in params)
    args_ptrs = "\n  ".join(f"void* _a{i} = (void*)&{a};" for i, a in enumerate(args))
    args_array = ", ".join(f"_a{i}" for i in range(len(args)))
    return LAUNCHER_TEMPLATE.format(
        fn=fn, ptx_var=ptx_var, kname=kname, nthreads=nthreads,
        param_str=param_str, args_ptrs=args_ptrs, args_array=args_array,
        grid_x=grid_x, grid_y=grid_y,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sm", type=int, default=None)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available."); sys.exit(1)

    major, minor = torch.cuda.get_device_capability()
    sm = args.sm or (major * 10 + minor)
    print(f"[AOT] Target: sm_{sm}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    from kernels.cudamatrix.vec_rowcol import (
        mul_cols_vec_kernel_f32, mul_rows_vec_kernel_f32,
        div_rows_vec_kernel_f32,
        add_vec_to_cols_kernel_f32, add_vec_to_rows_kernel_f32,
        add_mat_diag_vec_kernel_f32,
        mul_rows_group_mat_kernel_f32,
        vec_mul_elements_kernel_f32,
        add_vec_vec_kernel_f32,
        replace_value_kernel_f32,
    )

    rows, cols = 64, 64
    mat = torch.randn(rows * cols, device="cuda", dtype=torch.float32)
    mat2 = torch.randn(rows * cols, device="cuda", dtype=torch.float32)
    vec_c = torch.ones(cols, device="cuda", dtype=torch.float32)
    vec_r = torch.ones(rows, device="cuda", dtype=torch.float32)
    vec1d = torch.randn(rows * cols, device="cuda", dtype=torch.float32)
    vec1d_b = torch.randn(rows * cols, device="cuda", dtype=torch.float32)
    n = rows * cols
    grid2d = ((rows + 15) // 16, (cols + 15) // 16)
    grid_mat_1d = ((rows * cols + 255) // 256,)
    grid1d = ((n + 255) // 256,)

    # warm-up (2D kernels)
    mul_cols_vec_kernel_f32[grid2d](mat, vec_c, rows, cols, cols,
                                    BLOCK_M=16, BLOCK_N=16)
    mul_rows_vec_kernel_f32[grid2d](mat, vec_r, rows, cols, cols,
                                    BLOCK_M=16, BLOCK_N=16)
    div_rows_vec_kernel_f32[grid2d](mat, vec_r, rows, cols, cols,
                                    BLOCK_M=16, BLOCK_N=16)
    add_vec_to_cols_kernel_f32[grid2d](mat, vec_r, rows, cols, cols,
                                       1.0, 1.0, BLOCK_M=16, BLOCK_N=16)
    add_vec_to_rows_kernel_f32[grid2d](mat, vec_c, rows, cols, cols,
                                       1.0, 1.0, BLOCK_M=16, BLOCK_N=16)
    add_mat_diag_vec_kernel_f32[grid2d](mat, mat2, vec_c, rows, cols,
                                        cols, cols, 1.0, 1.0,
                                        BLOCK_M=16, BLOCK_N=16)
    mul_rows_group_mat_kernel_f32[grid_mat_1d](mat, mat2, rows, cols, cols, cols,
                                               4, BLOCK_M=16, BLOCK_N=16)
    # warm-up (1D kernels)
    vec_mul_elements_kernel_f32[grid1d](vec1d, vec1d_b, n, BLOCK=256)
    add_vec_vec_kernel_f32[grid1d](vec1d, vec1d_b, vec1d_b, n,
                                   1.0, 1.0, BLOCK=256)
    replace_value_kernel_f32[grid1d](vec1d, n, 0.0, 1.0, BLOCK=256)
    torch.cuda.synchronize()

    kernels = {
        "triton_mul_cols_vec_f32":      mul_cols_vec_kernel_f32,
        "triton_mul_rows_vec_f32":      mul_rows_vec_kernel_f32,
        "triton_div_rows_vec_f32":      div_rows_vec_kernel_f32,
        "triton_add_vec_to_cols_f32":   add_vec_to_cols_kernel_f32,
        "triton_add_vec_to_rows_f32":   add_vec_to_rows_kernel_f32,
        "triton_add_mat_diag_vec_f32":  add_mat_diag_vec_kernel_f32,
        "triton_mul_rows_group_mat_f32": mul_rows_group_mat_kernel_f32,
        "triton_vec_mul_elements_f32":  vec_mul_elements_kernel_f32,
        "triton_add_vec_vec_f32":       add_vec_vec_kernel_f32,
        "triton_replace_value_f32":     replace_value_kernel_f32,
    }

    results = {}
    for fn_name, jit_fn in kernels.items():
        ptx, kname, nthreads = extract_ptx(jit_fn)
        print(f"[AOT] {fn_name}: kernel={kname}, threads={nthreads}")
        results[fn_name] = (ptx, kname, nthreads)
        macro = fn_name.upper()
        write_ptx_h(OUTPUT_DIR / f"{fn_name}_ptx.h", macro, kname, ptx, sm, nthreads)

    # --- Combined header ---
    (OUTPUT_DIR / "triton_vec_rowcol.h").write_text("""\
// AUTO-GENERATED by aot/compile_vec_rowcol.py -- DO NOT EDIT
// C/C++ callable interface for Triton vec row/col kernels.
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

void triton_mul_cols_vec_f32_init(void);
/** mat[i,j] *= scale[j]  -- equivalent to cudaF_mul_cols_vec */
void triton_mul_cols_vec_f32(float* mat, const float* scale,
                             int rows, int cols, int stride, CUstream stream);

void triton_mul_rows_vec_f32_init(void);
/** mat[i,j] *= scale[i]  -- equivalent to cudaF_mul_rows_vec */
void triton_mul_rows_vec_f32(float* mat, const float* scale,
                             int rows, int cols, int stride, CUstream stream);

void triton_div_rows_vec_f32_init(void);
/** mat[i,j] /= vec_div[i]  -- equivalent to cudaF_div_rows_vec */
void triton_div_rows_vec_f32(float* mat, const float* vec_div,
                             int rows, int cols, int stride, CUstream stream);

void triton_add_vec_to_cols_f32_init(void);
/** mat[i,j] = alpha*col[i] + beta*mat[i,j]  -- equivalent to cudaF_add_vec_to_cols */
void triton_add_vec_to_cols_f32(float* mat, const float* col_vec,
                                float alpha, float beta,
                                int rows, int cols, int stride, CUstream stream);

void triton_add_vec_to_rows_f32_init(void);
/** mat[i,j] = alpha*row[j] + beta*mat[i,j]  -- equivalent to cudaF_add_vec_to_rows */
void triton_add_vec_to_rows_f32(float* mat, const float* row_vec,
                                float alpha, float beta,
                                int rows, int cols, int stride, CUstream stream);

void triton_add_mat_diag_vec_f32_init(void);
/**
 * mat[i,j] = alpha*mat2[i,j]*vec[j] + beta*mat[i,j]  -- equivalent to cudaF_add_mat_diag_vec
 * Only valid when mat2 is stored row-major (mat2_col_stride == 1).
 */
void triton_add_mat_diag_vec_f32(float* mat, const float* mat2,
                                 const float* vec,
                                 int rows, int cols,
                                 int mat_stride, int mat2_stride,
                                 float alpha, float beta, CUstream stream);

void triton_mul_rows_group_mat_f32_init(void);
/** y[i,j] *= x[i, j/group_size]  -- equivalent to cudaF_mul_rows_group_mat */
void triton_mul_rows_group_mat_f32(float* y, const float* x,
                                   int rows, int cols,
                                   int y_stride, int x_stride,
                                   int group_size, CUstream stream);

void triton_vec_mul_elements_f32_init(void);
/** v[i] *= a[i]  -- equivalent to cudaF_vec_mul_elements */
void triton_vec_mul_elements_f32(float* v, const float* a, int n,
                                 CUstream stream);

void triton_add_vec_vec_f32_init(void);
/** v[i] = alpha*x[i]*y[i] + beta*v[i]  -- equivalent to cudaF_add_vec_vec */
void triton_add_vec_vec_f32(float* v, const float* x, const float* y,
                            int n, float alpha, float beta, CUstream stream);

void triton_replace_value_f32_init(void);
/** v[i] = (v[i]==orig) ? changed : v[i]  -- equivalent to cudaF_replace_value */
void triton_replace_value_f32(float* v, int n, float orig, float changed,
                              CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif
""")
    print(f"[AOT] Written: {OUTPUT_DIR}/triton_vec_rowcol.h")

    # --- Combined launcher ---
    ptx_incs = "\n".join(
        f'#include "{fn}_ptx.h"' for fn in kernels.keys()
    )

    def ptx_var(fn):
        return "k" + "".join(w.title() for w in fn.replace("triton_", "").split("_")) + "PTX"

    # Parameter/arg specs for each launcher
    scale_params = [("float*", "mat"), ("const float*", "scale"),
                    ("int", "rows"), ("int", "cols"), ("int", "stride")]
    scale_args = ["mat", "scale", "rows", "cols", "stride"]

    add_cols_params = [("float*", "mat"), ("const float*", "col_vec"),
                       ("float", "alpha"), ("float", "beta"),
                       ("int", "rows"), ("int", "cols"), ("int", "stride")]
    add_cols_args = ["mat", "col_vec", "rows", "cols", "stride", "alpha", "beta"]

    add_mat_diag_params = [("float*", "mat"), ("const float*", "mat2"),
                           ("const float*", "vec"),
                           ("int", "rows"), ("int", "cols"),
                           ("int", "mat_stride"), ("int", "mat2_stride"),
                           ("float", "alpha"), ("float", "beta")]
    add_mat_diag_args = ["mat", "mat2", "vec", "rows", "cols",
                         "mat_stride", "mat2_stride", "alpha", "beta"]

    mul_group_params = [("float*", "y"), ("const float*", "x"),
                        ("int", "rows"), ("int", "cols"),
                        ("int", "y_stride"), ("int", "x_stride"),
                        ("int", "group_size")]
    mul_group_args = ["y", "x", "rows", "cols", "y_stride", "x_stride", "group_size"]

    vec_mul_params = [("float*", "v"), ("const float*", "a"), ("int", "n")]
    vec_mul_args = ["v", "a", "n"]

    add_vec_vec_params = [("float*", "v"), ("const float*", "x"),
                          ("const float*", "y"), ("int", "n"),
                          ("float", "alpha"), ("float", "beta")]
    add_vec_vec_args = ["v", "x", "y", "n", "alpha", "beta"]

    replace_params = [("float*", "v"), ("int", "n"),
                      ("float", "orig"), ("float", "changed")]
    replace_args = ["v", "n", "orig", "changed"]

    launchers_code = []
    for fn_name, params, args, gx, gy in [
        ("triton_mul_cols_vec_f32",
         scale_params, scale_args,
         "(unsigned)((rows + 15) / 16)", "(unsigned)((cols + 15) / 16)"),
        ("triton_mul_rows_vec_f32",
         scale_params, scale_args,
         "(unsigned)((rows + 15) / 16)", "(unsigned)((cols + 15) / 16)"),
        ("triton_div_rows_vec_f32",
         scale_params, scale_args,
         "(unsigned)((rows + 15) / 16)", "(unsigned)((cols + 15) / 16)"),
        ("triton_add_vec_to_cols_f32",
         add_cols_params, add_cols_args,
         "(unsigned)((rows + 15) / 16)", "(unsigned)((cols + 15) / 16)"),
        ("triton_add_vec_to_rows_f32",
         add_cols_params, add_cols_args,
         "(unsigned)((rows + 15) / 16)", "(unsigned)((cols + 15) / 16)"),
        ("triton_add_mat_diag_vec_f32",
         add_mat_diag_params, add_mat_diag_args,
         "(unsigned)((rows + 15) / 16)", "(unsigned)((cols + 15) / 16)"),
        ("triton_mul_rows_group_mat_f32",
         mul_group_params, mul_group_args,
         "(unsigned)((rows * cols + 255) / 256)", "1"),
        ("triton_vec_mul_elements_f32",
         vec_mul_params, vec_mul_args,
         "(unsigned)((n + 255) / 256)", "1"),
        ("triton_add_vec_vec_f32",
         add_vec_vec_params, add_vec_vec_args,
         "(unsigned)((n + 255) / 256)", "1"),
        ("triton_replace_value_f32",
         replace_params, replace_args,
         "(unsigned)((n + 255) / 256)", "1"),
    ]:
        ptx, kname, nthreads = results[fn_name]
        launchers_code.append(make_launcher(
            fn_name, ptx_var(fn_name), kname, nthreads,
            params, args, gx, gy,
        ))

    cc_body = "\n\n".join(launchers_code)
    (OUTPUT_DIR / "triton_vec_rowcol.cc").write_text(f"""\
// AUTO-GENERATED by aot/compile_vec_rowcol.py -- DO NOT EDIT
#include "triton_vec_rowcol.h"
{ptx_incs}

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

{cc_body}
""")
    print(f"[AOT] Written: {OUTPUT_DIR}/triton_vec_rowcol.cc")
    print("\n[AOT] Done.")


if __name__ == "__main__":
    main()
