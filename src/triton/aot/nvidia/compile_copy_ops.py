#!/usr/bin/env python3
"""
AOT compiler for copy/index operation Triton kernels.

Generated files in generated/cudamatrix/:
  triton_copy_low_upp_f32_ptx.h
  triton_copy_upp_low_f32_ptx.h
  triton_copy_from_sp_f32_ptx.h
  triton_copy_rows_from_vec_f32_ptx.h
  triton_set_zero_above_diag_f32_ptx.h
  triton_take_lower_f32_ptx.h
  triton_take_upper_f32_ptx.h
  triton_take_mean_f32_ptx.h
  triton_copy_from_tp_f32_ptx.h
  triton_copy_from_tp_trans_f32_ptx.h
  triton_copy_col_from_mat_fd_f32_ptx.h
  triton_copy_col_from_mat_df_f32_ptx.h
  triton_copy_col_from_mat_df_f64_ptx.h
  triton_copy_cols_f32_ptx.h
  triton_add_cols_f32_ptx.h
  triton_copy_rows_f32_ptx.h
  triton_add_rows_f32_ptx.h
  triton_copy_ops.h       - combined C header
  triton_copy_ops.cc      - CUDA Driver API launchers

C function signatures:
  void triton_copy_low_upp_f32(float* A, int rows, int stride, CUstream stream);
  void triton_copy_upp_low_f32(float* A, int rows, int stride, CUstream stream);
  void triton_copy_from_sp_f32(const float* x, float* y,
                                int rows, int cols, int stride, CUstream stream);
  void triton_copy_rows_from_vec_f32(float* mat, const float* v,
                                     int rows, int cols, int stride, CUstream stream);
  void triton_set_zero_above_diag_f32(float* mat,
                                      int rows, int cols, int stride, CUstream stream);
  void triton_take_lower_f32(const float* x, float* y,
                              int rows, int stride, CUstream stream);
  void triton_take_upper_f32(const float* x, float* y,
                              int rows, int stride, CUstream stream);
  void triton_take_mean_f32(const float* x, float* y,
                             int rows, int stride, CUstream stream);
  void triton_copy_from_tp_f32(float* A, const float* B,
                                int rows, int cols, int stride, CUstream stream);
  void triton_copy_from_tp_trans_f32(float* A, const float* B,
                                     int rows, int cols, int stride, CUstream stream);
  void triton_copy_col_from_mat_fd_f32(float* v, const float* mat,
                                       int col, int mat_stride, int dim,
                                       CUstream stream);
  void triton_copy_col_from_mat_df_f32(float* v, const float* mat,
                                       int col, int mat_stride, int dim,
                                       CUstream stream);
  void triton_copy_col_from_mat_df_f64(double* v, const float* mat,
                                       int col, int mat_stride, int dim,
                                       CUstream stream);
  void triton_copy_cols_f32(float* dst, const float* src, const int32_t* reorder,
                             int dst_rows, int dst_cols,
                             int dst_stride, int src_stride, CUstream stream);
  void triton_add_cols_f32(float* dst, const float* src, const int32_t* reorder,
                            int dst_rows, int dst_cols,
                            int dst_stride, int src_stride, CUstream stream);
  void triton_copy_rows_f32(float* dst, const float* src, const int32_t* reorder,
                             int dst_rows, int dst_cols,
                             int dst_stride, int src_stride, CUstream stream);
  void triton_add_rows_f32(float* dst, const float* src, const int32_t* reorder,
                            float alpha,
                            int dst_rows, int dst_cols,
                            int dst_stride, int src_stride, CUstream stream);

Usage:
  python aot/compile_copy_ops.py [--sm SM]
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

# Fixed tile sizes used at AOT compile time (constexpr in JIT).
BLOCK    = 16     # for 2-D square ops (copy_low_upp, take_lower, etc.)
BLOCK_M  = 16     # for 2-D rectangular ops
BLOCK_N  = 16
BLOCK_COL = 128   # for 1-D column-vector ops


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
    meta = getattr(compiled, 'metadata', None)
    num_warps = getattr(meta, 'num_warps', 4)
    shared = getattr(meta, 'shared', 0)
    return ptx, kname, num_warps * 32, shared


def write_ptx_h(out_path, macro, kname, ptx, sm, nthreads, shared):
    esc = ptx.replace("\\", "\\\\").replace('"', '\\"').replace("\n", '\\n"\n    "')
    parts = macro.replace("TRITON_", "").split("_")
    var = "k" + "".join(w.title() for w in parts) + "PTX"
    out_path.write_text(f"""\
// AUTO-GENERATED -- DO NOT EDIT
// sm={sm}, threads_per_block={nthreads}, shared={shared}
#pragma once

#define {macro}_KERNEL_NAME  "{kname}"
#define {macro}_SM           {sm}
#define {macro}_NUM_THREADS  {nthreads}
#define {macro}_SHARED       {shared}

static const char* {var} =
    "{esc}";
""")
    print(f"[AOT] Written: {out_path}")


def ptx_var(macro_suffix):
    """E.g. COPY_LOW_UPP_F32 -> kCopyLowUppF32PTX"""
    return "k" + "".join(w.title() for w in macro_suffix.split("_")) + "PTX"


def launcher_2d(fn, ptx_v, kname_macro, nthreads, shared_macro,
                params_c, args_list, grid_x_expr, grid_y_expr):
    """2-D grid launcher."""
    param_decls = "\n    ".join(p + "," for p in params_c[:-1]) + "\n    " + params_c[-1]
    args_body = "\n  ".join(
        f"void* _a{i} = (void*)&{a};" for i, a in enumerate(args_list)
    )
    args_arr = ", ".join(f"_a{i}" for i in range(len(args_list)))
    return f"""\
static CUmodule   g_{fn}_module   = nullptr;
static CUfunction g_{fn}_function = nullptr;
static std::once_flag g_{fn}_once;

extern "C" void {fn}_init(void) {{
  std::call_once(g_{fn}_once, []() {{
    _TRI_CP_CU_CHECK(cuInit(0));
    _TRI_CP_CU_CHECK(cuModuleLoadData(&g_{fn}_module, {ptx_v}));
    _TRI_CP_CU_CHECK(cuModuleGetFunction(&g_{fn}_function, g_{fn}_module,
                                         {kname_macro}));
  }});
}}

extern "C" void {fn}(
    {param_decls})
{{
  {fn}_init();
  {args_body}
  void* _args[] = {{{args_arr}}};
  unsigned _gx = (unsigned)({grid_x_expr});
  unsigned _gy = (unsigned)({grid_y_expr});
  _TRI_CP_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    _gx, _gy, 1,
    {nthreads}, 1, 1, {shared_macro}, stream, _args, nullptr));
}}"""


def launcher_1d(fn, ptx_v, kname_macro, nthreads, shared_macro,
                params_c, args_list, grid_expr):
    """1-D grid launcher."""
    param_decls = "\n    ".join(p + "," for p in params_c[:-1]) + "\n    " + params_c[-1]
    args_body = "\n  ".join(
        f"void* _a{i} = (void*)&{a};" for i, a in enumerate(args_list)
    )
    args_arr = ", ".join(f"_a{i}" for i in range(len(args_list)))
    return f"""\
static CUmodule   g_{fn}_module   = nullptr;
static CUfunction g_{fn}_function = nullptr;
static std::once_flag g_{fn}_once;

extern "C" void {fn}_init(void) {{
  std::call_once(g_{fn}_once, []() {{
    _TRI_CP_CU_CHECK(cuInit(0));
    _TRI_CP_CU_CHECK(cuModuleLoadData(&g_{fn}_module, {ptx_v}));
    _TRI_CP_CU_CHECK(cuModuleGetFunction(&g_{fn}_function, g_{fn}_module,
                                         {kname_macro}));
  }});
}}

extern "C" void {fn}(
    {param_decls})
{{
  {fn}_init();
  {args_body}
  void* _args[] = {{{args_arr}}};
  _TRI_CP_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)({grid_expr}), 1, 1,
    {nthreads}, 1, 1, {shared_macro}, stream, _args, nullptr));
}}"""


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

    from kernels.cudamatrix.copy_ops import (
        copy_low_upp_kernel_f32,
        copy_upp_low_kernel_f32,
        copy_from_sp_kernel_f32,
        copy_rows_from_vec_kernel_f32,
        set_zero_above_diag_kernel_f32,
        take_lower_kernel_f32,
        take_upper_kernel_f32,
        take_mean_kernel_f32,
        copy_from_tp_kernel_f32,
        copy_from_tp_trans_kernel_f32,
        copy_col_from_mat_fd_kernel,
        copy_col_from_mat_df_kernel,
        copy_col_from_mat_df_f64_kernel,
        copy_cols_kernel_f32,
        add_cols_kernel_f32,
        copy_rows_kernel_f32,
        add_rows_kernel_f32,
    )

    rows, cols = 64, 64
    dim = 64
    packed_n = dim * (dim + 1) // 2

    A     = torch.randn(rows, cols,  device="cuda", dtype=torch.float32)
    B     = torch.randn(rows, cols,  device="cuda", dtype=torch.float32)
    x_sp  = torch.randn(packed_n,    device="cuda", dtype=torch.float32)
    y_sp  = torch.zeros(rows, cols,  device="cuda", dtype=torch.float32)
    v_col = torch.zeros(dim,         device="cuda", dtype=torch.float32)
    v_f64 = torch.zeros(dim,         device="cuda", dtype=torch.float64)
    v_row = torch.randn(cols,        device="cuda", dtype=torch.float32)
    mat   = torch.randn(rows, cols,  device="cuda", dtype=torch.float32)
    x_pack = torch.randn(packed_n,   device="cuda", dtype=torch.float32)
    y_pack = torch.zeros(packed_n,   device="cuda", dtype=torch.float32)
    x_tp   = torch.randn(packed_n,   device="cuda", dtype=torch.float32)
    A_tp   = torch.zeros(rows, cols, device="cuda", dtype=torch.float32)
    reorder = torch.arange(cols, dtype=torch.int32, device="cuda")
    dst_mat = torch.zeros(rows, cols, device="cuda", dtype=torch.float32)

    grid_sq  = ((rows + BLOCK   - 1) // BLOCK,)  * 2      # square 2-D
    grid_2d  = ((rows + BLOCK_M - 1) // BLOCK_M,
                (cols + BLOCK_N - 1) // BLOCK_N)           # rectangular 2-D
    grid_1d  = ((dim  + BLOCK_COL - 1) // BLOCK_COL,)     # 1-D column

    # --- warm-up ---

    # 1. copy_low_upp
    copy_low_upp_kernel_f32[grid_sq](A, rows, cols, BLOCK=BLOCK)
    torch.cuda.synchronize()
    ptx_clu, kname_clu, nth_clu, shd_clu = extract_ptx(copy_low_upp_kernel_f32)
    print(f"[AOT] copy_low_upp: kernel={kname_clu}, threads={nth_clu}, shared={shd_clu}")

    # 2. copy_upp_low
    copy_upp_low_kernel_f32[grid_sq](A, rows, cols, BLOCK=BLOCK)
    torch.cuda.synchronize()
    ptx_cul, kname_cul, nth_cul, shd_cul = extract_ptx(copy_upp_low_kernel_f32)
    print(f"[AOT] copy_upp_low: kernel={kname_cul}, threads={nth_cul}, shared={shd_cul}")

    # 3. copy_from_sp
    copy_from_sp_kernel_f32[grid_2d](
        x_sp, y_sp, rows, cols, cols, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    torch.cuda.synchronize()
    ptx_cfs, kname_cfs, nth_cfs, shd_cfs = extract_ptx(copy_from_sp_kernel_f32)
    print(f"[AOT] copy_from_sp: kernel={kname_cfs}, threads={nth_cfs}, shared={shd_cfs}")

    # 4. copy_rows_from_vec
    copy_rows_from_vec_kernel_f32[grid_2d](
        mat, v_row, rows, cols, cols, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    torch.cuda.synchronize()
    ptx_crfv, kname_crfv, nth_crfv, shd_crfv = extract_ptx(copy_rows_from_vec_kernel_f32)
    print(f"[AOT] copy_rows_from_vec: kernel={kname_crfv}, threads={nth_crfv}, shared={shd_crfv}")

    # 5. set_zero_above_diag
    set_zero_above_diag_kernel_f32[grid_2d](
        mat, rows, cols, cols, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    torch.cuda.synchronize()
    ptx_szad, kname_szad, nth_szad, shd_szad = extract_ptx(set_zero_above_diag_kernel_f32)
    print(f"[AOT] set_zero_above_diag: kernel={kname_szad}, threads={nth_szad}, shared={shd_szad}")

    # 6. take_lower
    take_lower_kernel_f32[grid_sq](A, y_pack, rows, cols, BLOCK=BLOCK)
    torch.cuda.synchronize()
    ptx_tl, kname_tl, nth_tl, shd_tl = extract_ptx(take_lower_kernel_f32)
    print(f"[AOT] take_lower: kernel={kname_tl}, threads={nth_tl}, shared={shd_tl}")

    # 7. take_upper
    take_upper_kernel_f32[grid_sq](A, y_pack, rows, cols, BLOCK=BLOCK)
    torch.cuda.synchronize()
    ptx_tu, kname_tu, nth_tu, shd_tu = extract_ptx(take_upper_kernel_f32)
    print(f"[AOT] take_upper: kernel={kname_tu}, threads={nth_tu}, shared={shd_tu}")

    # 8. take_mean
    take_mean_kernel_f32[grid_sq](A, y_pack, rows, cols, BLOCK=BLOCK)
    torch.cuda.synchronize()
    ptx_tm, kname_tm, nth_tm, shd_tm = extract_ptx(take_mean_kernel_f32)
    print(f"[AOT] take_mean: kernel={kname_tm}, threads={nth_tm}, shared={shd_tm}")

    # 9. copy_from_tp
    copy_from_tp_kernel_f32[grid_2d](
        A_tp, x_tp, rows, cols, cols, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    torch.cuda.synchronize()
    ptx_cftp, kname_cftp, nth_cftp, shd_cftp = extract_ptx(copy_from_tp_kernel_f32)
    print(f"[AOT] copy_from_tp: kernel={kname_cftp}, threads={nth_cftp}, shared={shd_cftp}")

    # 10. copy_from_tp_trans
    copy_from_tp_trans_kernel_f32[grid_2d](
        A_tp, x_tp, rows, cols, cols, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    torch.cuda.synchronize()
    ptx_cftpt, kname_cftpt, nth_cftpt, shd_cftpt = extract_ptx(copy_from_tp_trans_kernel_f32)
    print(f"[AOT] copy_from_tp_trans: kernel={kname_cftpt}, threads={nth_cftpt}, shared={shd_cftpt}")

    # 11. copy_col_from_mat_fd
    copy_col_from_mat_fd_kernel[grid_1d](
        v_col, mat, 0, cols, dim, BLOCK=BLOCK_COL)
    torch.cuda.synchronize()
    ptx_ccfd, kname_ccfd, nth_ccfd, shd_ccfd = extract_ptx(copy_col_from_mat_fd_kernel)
    print(f"[AOT] copy_col_from_mat_fd: kernel={kname_ccfd}, threads={nth_ccfd}, shared={shd_ccfd}")

    # 12. copy_col_from_mat_df
    copy_col_from_mat_df_kernel[grid_1d](
        v_col, mat, 0, cols, dim, BLOCK=BLOCK_COL)
    torch.cuda.synchronize()
    ptx_ccdf, kname_ccdf, nth_ccdf, shd_ccdf = extract_ptx(copy_col_from_mat_df_kernel)
    print(f"[AOT] copy_col_from_mat_df: kernel={kname_ccdf}, threads={nth_ccdf}, shared={shd_ccdf}")

    # 12a. copy_col_from_mat_df_f64
    copy_col_from_mat_df_f64_kernel[grid_1d](
        v_f64, mat, 0, cols, dim, BLOCK=BLOCK_COL)
    torch.cuda.synchronize()
    ptx_ccdf64, kname_ccdf64, nth_ccdf64, shd_ccdf64 = extract_ptx(copy_col_from_mat_df_f64_kernel)
    print(f"[AOT] copy_col_from_mat_df_f64: kernel={kname_ccdf64}, threads={nth_ccdf64}, shared={shd_ccdf64}")

    # 13. copy_cols
    copy_cols_kernel_f32[grid_2d](
        dst_mat, A, reorder, rows, cols, cols, cols,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    torch.cuda.synchronize()
    ptx_cc, kname_cc, nth_cc, shd_cc = extract_ptx(copy_cols_kernel_f32)
    print(f"[AOT] copy_cols: kernel={kname_cc}, threads={nth_cc}, shared={shd_cc}")

    # 14. add_cols
    add_cols_kernel_f32[grid_2d](
        dst_mat, A, reorder, rows, cols, cols, cols,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    torch.cuda.synchronize()
    ptx_ac, kname_ac, nth_ac, shd_ac = extract_ptx(add_cols_kernel_f32)
    print(f"[AOT] add_cols: kernel={kname_ac}, threads={nth_ac}, shared={shd_ac}")

    # 15. copy_rows
    copy_rows_kernel_f32[grid_2d](
        dst_mat, A, reorder, rows, cols, cols, cols,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    torch.cuda.synchronize()
    ptx_cr, kname_cr, nth_cr, shd_cr = extract_ptx(copy_rows_kernel_f32)
    print(f"[AOT] copy_rows: kernel={kname_cr}, threads={nth_cr}, shared={shd_cr}")

    # 16. add_rows
    add_rows_kernel_f32[grid_2d](
        dst_mat, A, reorder, 1.0, rows, cols, cols, cols,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    torch.cuda.synchronize()
    ptx_ar, kname_ar, nth_ar, shd_ar = extract_ptx(add_rows_kernel_f32)
    print(f"[AOT] add_rows: kernel={kname_ar}, threads={nth_ar}, shared={shd_ar}")

    # --- PTX headers ---
    write_ptx_h(OUTPUT_DIR / "triton_copy_low_upp_f32_ptx.h",
                "TRITON_COPY_LOW_UPP_F32", kname_clu, ptx_clu, sm, nth_clu, shd_clu)
    write_ptx_h(OUTPUT_DIR / "triton_copy_upp_low_f32_ptx.h",
                "TRITON_COPY_UPP_LOW_F32", kname_cul, ptx_cul, sm, nth_cul, shd_cul)
    write_ptx_h(OUTPUT_DIR / "triton_copy_from_sp_f32_ptx.h",
                "TRITON_COPY_FROM_SP_F32", kname_cfs, ptx_cfs, sm, nth_cfs, shd_cfs)
    write_ptx_h(OUTPUT_DIR / "triton_copy_rows_from_vec_f32_ptx.h",
                "TRITON_COPY_ROWS_FROM_VEC_F32", kname_crfv, ptx_crfv, sm, nth_crfv, shd_crfv)
    write_ptx_h(OUTPUT_DIR / "triton_set_zero_above_diag_f32_ptx.h",
                "TRITON_SET_ZERO_ABOVE_DIAG_F32", kname_szad, ptx_szad, sm, nth_szad, shd_szad)
    write_ptx_h(OUTPUT_DIR / "triton_take_lower_f32_ptx.h",
                "TRITON_TAKE_LOWER_F32", kname_tl, ptx_tl, sm, nth_tl, shd_tl)
    write_ptx_h(OUTPUT_DIR / "triton_take_upper_f32_ptx.h",
                "TRITON_TAKE_UPPER_F32", kname_tu, ptx_tu, sm, nth_tu, shd_tu)
    write_ptx_h(OUTPUT_DIR / "triton_take_mean_f32_ptx.h",
                "TRITON_TAKE_MEAN_F32", kname_tm, ptx_tm, sm, nth_tm, shd_tm)
    write_ptx_h(OUTPUT_DIR / "triton_copy_from_tp_f32_ptx.h",
                "TRITON_COPY_FROM_TP_F32", kname_cftp, ptx_cftp, sm, nth_cftp, shd_cftp)
    write_ptx_h(OUTPUT_DIR / "triton_copy_from_tp_trans_f32_ptx.h",
                "TRITON_COPY_FROM_TP_TRANS_F32", kname_cftpt, ptx_cftpt, sm, nth_cftpt, shd_cftpt)
    write_ptx_h(OUTPUT_DIR / "triton_copy_col_from_mat_fd_f32_ptx.h",
                "TRITON_COPY_COL_FROM_MAT_FD_F32", kname_ccfd, ptx_ccfd, sm, nth_ccfd, shd_ccfd)
    write_ptx_h(OUTPUT_DIR / "triton_copy_col_from_mat_df_f32_ptx.h",
                "TRITON_COPY_COL_FROM_MAT_DF_F32", kname_ccdf, ptx_ccdf, sm, nth_ccdf, shd_ccdf)
    write_ptx_h(OUTPUT_DIR / "triton_copy_col_from_mat_df_f64_ptx.h",
                "TRITON_COPY_COL_FROM_MAT_DF_F64", kname_ccdf64, ptx_ccdf64, sm, nth_ccdf64, shd_ccdf64)
    write_ptx_h(OUTPUT_DIR / "triton_copy_cols_f32_ptx.h",
                "TRITON_COPY_COLS_F32", kname_cc, ptx_cc, sm, nth_cc, shd_cc)
    write_ptx_h(OUTPUT_DIR / "triton_add_cols_f32_ptx.h",
                "TRITON_ADD_COLS_F32", kname_ac, ptx_ac, sm, nth_ac, shd_ac)
    write_ptx_h(OUTPUT_DIR / "triton_copy_rows_f32_ptx.h",
                "TRITON_COPY_ROWS_F32", kname_cr, ptx_cr, sm, nth_cr, shd_cr)
    write_ptx_h(OUTPUT_DIR / "triton_add_rows_f32_ptx.h",
                "TRITON_ADD_ROWS_F32", kname_ar, ptx_ar, sm, nth_ar, shd_ar)

    # --- Combined header (static, does not depend on PTX) ---
    _write_header(OUTPUT_DIR)

    # --- Combined launcher (.cc) ---
    _write_cc(OUTPUT_DIR,
              kname_clu, nth_clu, shd_clu,
              kname_cul, nth_cul, shd_cul,
              kname_cfs, nth_cfs, shd_cfs,
              kname_crfv, nth_crfv, shd_crfv,
              kname_szad, nth_szad, shd_szad,
              kname_tl, nth_tl, shd_tl,
              kname_tu, nth_tu, shd_tu,
              kname_tm, nth_tm, shd_tm,
              kname_cftp, nth_cftp, shd_cftp,
              kname_cftpt, nth_cftpt, shd_cftpt,
              kname_ccfd, nth_ccfd, shd_ccfd,
              kname_ccdf, nth_ccdf, shd_ccdf,
              kname_ccdf64, nth_ccdf64, shd_ccdf64,
              kname_cc, nth_cc, shd_cc,
              kname_ac, nth_ac, shd_ac,
              kname_cr, nth_cr, shd_cr,
              kname_ar, nth_ar, shd_ar)

    print("\n[AOT] Done.")


def _write_header(out_dir):
    (out_dir / "triton_copy_ops.h").write_text("""\
// AUTO-GENERATED by aot/compile_copy_ops.py -- DO NOT EDIT
// C/C++ callable interface for Triton copy/index operation kernels.
//
// Corresponds to CUDA kernels in src/cudamatrix/cu-kernels.cu:
//   _copy_low_upp, _copy_upp_low, _copy_from_sp, _copy_rows_from_vec,
//   _set_zero_above_diag, _take_lower, _take_upper, _take_mean,
//   _copy_from_tp, _copy_from_tp_trans, _copy_col_from_mat_fd/df,
//   _copy_cols, _add_cols, _copy_rows, _add_rows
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
extern "C" {
#endif

void triton_copy_low_upp_f32_init(void);
/** A[j,i] = A[i,j] for j>i (copy lower triangle to upper, in-place). */
void triton_copy_low_upp_f32(float* A, int rows, int stride, CUstream stream);

void triton_copy_upp_low_f32_init(void);
/** A[j,i] = A[i,j] for j<i (copy upper triangle to lower, in-place). */
void triton_copy_upp_low_f32(float* A, int rows, int stride, CUstream stream);

void triton_copy_from_sp_f32_init(void);
/** y[i,j] = x[packed_index(i,j)]  (unpack symmetric packed matrix). */
void triton_copy_from_sp_f32(const float* x, float* y,
                              int rows, int cols, int stride, CUstream stream);

void triton_copy_rows_from_vec_f32_init(void);
/** mat[i,j] = v[j]  (broadcast vector to all rows). */
void triton_copy_rows_from_vec_f32(float* mat, const float* v,
                                   int rows, int cols, int stride,
                                   CUstream stream);

void triton_set_zero_above_diag_f32_init(void);
/** mat[j,i] = 0 for i>j  (zero out above the diagonal). */
void triton_set_zero_above_diag_f32(float* mat,
                                    int rows, int cols, int stride,
                                    CUstream stream);

void triton_take_lower_f32_init(void);
/** y[i*(i+1)/2+j] = x[i,j]  for j<=i  (pack lower triangle). */
void triton_take_lower_f32(const float* x, float* y,
                            int rows, int stride, CUstream stream);

void triton_take_upper_f32_init(void);
/** y[j*(j+1)/2+i] = x[i,j]  for i<=j  (pack upper triangle). */
void triton_take_upper_f32(const float* x, float* y,
                            int rows, int stride, CUstream stream);

void triton_take_mean_f32_init(void);
/** y[j*(j+1)/2+i] = 0.5*(x[i,j]+x[j,i])  for i<=j  (symmetric average). */
void triton_take_mean_f32(const float* x, float* y,
                           int rows, int stride, CUstream stream);

void triton_copy_from_tp_f32_init(void);
/** A[i,j] = B[i*(i+1)/2+j] if j<=i, else 0  (unpack lower-triangular packed). */
void triton_copy_from_tp_f32(float* A, const float* B,
                              int rows, int cols, int stride, CUstream stream);

void triton_copy_from_tp_trans_f32_init(void);
/** A[i,j] = B[j*(j+1)/2+i] if i<=j, else 0  (unpack transposed lower-triangular). */
void triton_copy_from_tp_trans_f32(float* A, const float* B,
                                   int rows, int cols, int stride, CUstream stream);

void triton_copy_col_from_mat_fd_f32_init(void);
/** v[i] = (float) mat[i, col]  (copy column, float->float). */
void triton_copy_col_from_mat_fd_f32(float* v, const float* mat,
                                     int col, int mat_stride, int dim,
                                     CUstream stream);

void triton_copy_col_from_mat_df_f32_init(void);
/**
 * v[i] = mat[i, col]  (float precision; output pointer treated as float*).
 * NOTE: This kernel computes fp32 only. Callers requiring true fp64 precision
 * should use the original CUDA kernel instead.
 */
void triton_copy_col_from_mat_df_f32(float* v, const float* mat,
                                     int col, int mat_stride, int dim,
                                     CUstream stream);

void triton_copy_col_from_mat_df_f64_init(void);
/** v[i] = (double) mat[i, col]  (true float64 output, float32 input). */
void triton_copy_col_from_mat_df_f64(double* v, const float* mat,
                                     int col, int mat_stride, int dim,
                                     CUstream stream);

void triton_copy_cols_f32_init(void);
/** dst[:,i] = src[:,reorder[i]]  (indexed column copy; 0 if reorder[i]<0). */
void triton_copy_cols_f32(float* dst, const float* src, const int32_t* reorder,
                           int dst_rows, int dst_cols,
                           int dst_stride, int src_stride, CUstream stream);

void triton_add_cols_f32_init(void);
/** dst[:,i] += src[:,reorder[i]]  (indexed column accumulate). */
void triton_add_cols_f32(float* dst, const float* src, const int32_t* reorder,
                          int dst_rows, int dst_cols,
                          int dst_stride, int src_stride, CUstream stream);

void triton_copy_rows_f32_init(void);
/** dst[i,:] = src[reorder[i],:]  (indexed row copy; 0 if reorder[i]<0). */
void triton_copy_rows_f32(float* dst, const float* src, const int32_t* reorder,
                           int dst_rows, int dst_cols,
                           int dst_stride, int src_stride, CUstream stream);

void triton_add_rows_f32_init(void);
/** dst[i,:] += alpha*src[reorder[i],:]  (indexed row accumulate with scale). */
void triton_add_rows_f32(float* dst, const float* src, const int32_t* reorder,
                          float alpha,
                          int dst_rows, int dst_cols,
                          int dst_stride, int src_stride, CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif
""")
    print(f"[AOT] Written: {out_dir}/triton_copy_ops.h")


def _write_cc(out_dir,
              kname_clu, nth_clu, shd_clu,
              kname_cul, nth_cul, shd_cul,
              kname_cfs, nth_cfs, shd_cfs,
              kname_crfv, nth_crfv, shd_crfv,
              kname_szad, nth_szad, shd_szad,
              kname_tl, nth_tl, shd_tl,
              kname_tu, nth_tu, shd_tu,
              kname_tm, nth_tm, shd_tm,
              kname_cftp, nth_cftp, shd_cftp,
              kname_cftpt, nth_cftpt, shd_cftpt,
              kname_ccfd, nth_ccfd, shd_ccfd,
              kname_ccdf, nth_ccdf, shd_ccdf,
              kname_ccdf64, nth_ccdf64, shd_ccdf64,
              kname_cc, nth_cc, shd_cc,
              kname_ac, nth_ac, shd_ac,
              kname_cr, nth_cr, shd_cr,
              kname_ar, nth_ar, shd_ar):

    v_clu   = ptx_var("COPY_LOW_UPP_F32")
    v_cul   = ptx_var("COPY_UPP_LOW_F32")
    v_cfs   = ptx_var("COPY_FROM_SP_F32")
    v_crfv  = ptx_var("COPY_ROWS_FROM_VEC_F32")
    v_szad  = ptx_var("SET_ZERO_ABOVE_DIAG_F32")
    v_tl    = ptx_var("TAKE_LOWER_F32")
    v_tu    = ptx_var("TAKE_UPPER_F32")
    v_tm    = ptx_var("TAKE_MEAN_F32")
    v_cftp  = ptx_var("COPY_FROM_TP_F32")
    v_cftpt = ptx_var("COPY_FROM_TP_TRANS_F32")
    v_ccfd  = ptx_var("COPY_COL_FROM_MAT_FD_F32")
    v_ccdf  = ptx_var("COPY_COL_FROM_MAT_DF_F32")
    v_ccdf64 = ptx_var("COPY_COL_FROM_MAT_DF_F64")
    v_cc    = ptx_var("COPY_COLS_F32")
    v_ac    = ptx_var("ADD_COLS_F32")
    v_cr    = ptx_var("COPY_ROWS_F32")
    v_ar    = ptx_var("ADD_ROWS_F32")

    preamble = """\
// AUTO-GENERATED by aot/compile_copy_ops.py -- DO NOT EDIT
// Combined CUDA Driver API launchers for Triton copy/index operation kernels.
#include "triton_copy_ops.h"
#include "triton_copy_low_upp_f32_ptx.h"
#include "triton_copy_upp_low_f32_ptx.h"
#include "triton_copy_from_sp_f32_ptx.h"
#include "triton_copy_rows_from_vec_f32_ptx.h"
#include "triton_set_zero_above_diag_f32_ptx.h"
#include "triton_take_lower_f32_ptx.h"
#include "triton_take_upper_f32_ptx.h"
#include "triton_take_mean_f32_ptx.h"
#include "triton_copy_from_tp_f32_ptx.h"
#include "triton_copy_from_tp_trans_f32_ptx.h"
#include "triton_copy_col_from_mat_fd_f32_ptx.h"
#include "triton_copy_col_from_mat_df_f32_ptx.h"
#include "triton_copy_col_from_mat_df_f64_ptx.h"
#include "triton_copy_cols_f32_ptx.h"
#include "triton_add_cols_f32_ptx.h"
#include "triton_copy_rows_f32_ptx.h"
#include "triton_add_rows_f32_ptx.h"

#include <cuda.h>
#include <cstdio>
#include <mutex>
#include <stdint.h>

#define _TRI_CP_CU_CHECK(call) \\
  do { CUresult _r = (call); \\
    if (_r != CUDA_SUCCESS) { \\
      const char* _e = nullptr; cuGetErrorString(_r, &_e); \\
      fprintf(stderr, "[triton_copy_ops] CUDA error %d: %s at %s:%d\\n", \\
              (int)_r, _e ? _e : "?", __FILE__, __LINE__); abort(); } \\
  } while (0)

"""

    # 1. copy_low_upp  (2D square grid)
    l_clu = launcher_2d(
        "triton_copy_low_upp_f32", v_clu,
        "TRITON_COPY_LOW_UPP_F32_KERNEL_NAME", nth_clu,
        "TRITON_COPY_LOW_UPP_F32_SHARED",
        params_c=["float* A", "int rows", "int stride", "CUstream stream"],
        args_list=["A", "rows", "stride"],
        grid_x_expr=f"(rows + {BLOCK - 1}) / {BLOCK}",
        grid_y_expr=f"(rows + {BLOCK - 1}) / {BLOCK}",
    )

    # 2. copy_upp_low  (2D square grid)
    l_cul = launcher_2d(
        "triton_copy_upp_low_f32", v_cul,
        "TRITON_COPY_UPP_LOW_F32_KERNEL_NAME", nth_cul,
        "TRITON_COPY_UPP_LOW_F32_SHARED",
        params_c=["float* A", "int rows", "int stride", "CUstream stream"],
        args_list=["A", "rows", "stride"],
        grid_x_expr=f"(rows + {BLOCK - 1}) / {BLOCK}",
        grid_y_expr=f"(rows + {BLOCK - 1}) / {BLOCK}",
    )

    # 3. copy_from_sp  (2D rect grid)
    l_cfs = launcher_2d(
        "triton_copy_from_sp_f32", v_cfs,
        "TRITON_COPY_FROM_SP_F32_KERNEL_NAME", nth_cfs,
        "TRITON_COPY_FROM_SP_F32_SHARED",
        params_c=["const float* x", "float* y",
                  "int rows", "int cols", "int stride", "CUstream stream"],
        args_list=["x", "y", "rows", "cols", "stride"],
        grid_x_expr=f"(rows + {BLOCK_M - 1}) / {BLOCK_M}",
        grid_y_expr=f"(cols + {BLOCK_N - 1}) / {BLOCK_N}",
    )

    # 4. copy_rows_from_vec  (2D rect grid)
    l_crfv = launcher_2d(
        "triton_copy_rows_from_vec_f32", v_crfv,
        "TRITON_COPY_ROWS_FROM_VEC_F32_KERNEL_NAME", nth_crfv,
        "TRITON_COPY_ROWS_FROM_VEC_F32_SHARED",
        params_c=["float* mat", "const float* v",
                  "int rows", "int cols", "int stride", "CUstream stream"],
        args_list=["mat", "v", "rows", "cols", "stride"],
        grid_x_expr=f"(rows + {BLOCK_M - 1}) / {BLOCK_M}",
        grid_y_expr=f"(cols + {BLOCK_N - 1}) / {BLOCK_N}",
    )

    # 5. set_zero_above_diag  (2D rect grid)
    l_szad = launcher_2d(
        "triton_set_zero_above_diag_f32", v_szad,
        "TRITON_SET_ZERO_ABOVE_DIAG_F32_KERNEL_NAME", nth_szad,
        "TRITON_SET_ZERO_ABOVE_DIAG_F32_SHARED",
        params_c=["float* mat", "int rows", "int cols", "int stride", "CUstream stream"],
        args_list=["mat", "rows", "cols", "stride"],
        grid_x_expr=f"(rows + {BLOCK_M - 1}) / {BLOCK_M}",
        grid_y_expr=f"(cols + {BLOCK_N - 1}) / {BLOCK_N}",
    )

    # 6. take_lower  (2D square grid)
    l_tl = launcher_2d(
        "triton_take_lower_f32", v_tl,
        "TRITON_TAKE_LOWER_F32_KERNEL_NAME", nth_tl,
        "TRITON_TAKE_LOWER_F32_SHARED",
        params_c=["const float* x", "float* y",
                  "int rows", "int stride", "CUstream stream"],
        args_list=["x", "y", "rows", "stride"],
        grid_x_expr=f"(rows + {BLOCK - 1}) / {BLOCK}",
        grid_y_expr=f"(rows + {BLOCK - 1}) / {BLOCK}",
    )

    # 7. take_upper  (2D square grid)
    l_tu = launcher_2d(
        "triton_take_upper_f32", v_tu,
        "TRITON_TAKE_UPPER_F32_KERNEL_NAME", nth_tu,
        "TRITON_TAKE_UPPER_F32_SHARED",
        params_c=["const float* x", "float* y",
                  "int rows", "int stride", "CUstream stream"],
        args_list=["x", "y", "rows", "stride"],
        grid_x_expr=f"(rows + {BLOCK - 1}) / {BLOCK}",
        grid_y_expr=f"(rows + {BLOCK - 1}) / {BLOCK}",
    )

    # 8. take_mean  (2D square grid)
    l_tm = launcher_2d(
        "triton_take_mean_f32", v_tm,
        "TRITON_TAKE_MEAN_F32_KERNEL_NAME", nth_tm,
        "TRITON_TAKE_MEAN_F32_SHARED",
        params_c=["const float* x", "float* y",
                  "int rows", "int stride", "CUstream stream"],
        args_list=["x", "y", "rows", "stride"],
        grid_x_expr=f"(rows + {BLOCK - 1}) / {BLOCK}",
        grid_y_expr=f"(rows + {BLOCK - 1}) / {BLOCK}",
    )

    # 9. copy_from_tp  (2D rect grid)
    l_cftp = launcher_2d(
        "triton_copy_from_tp_f32", v_cftp,
        "TRITON_COPY_FROM_TP_F32_KERNEL_NAME", nth_cftp,
        "TRITON_COPY_FROM_TP_F32_SHARED",
        params_c=["float* A", "const float* B",
                  "int rows", "int cols", "int stride", "CUstream stream"],
        args_list=["A", "B", "rows", "cols", "stride"],
        grid_x_expr=f"(rows + {BLOCK_M - 1}) / {BLOCK_M}",
        grid_y_expr=f"(cols + {BLOCK_N - 1}) / {BLOCK_N}",
    )

    # 10. copy_from_tp_trans  (2D rect grid)
    l_cftpt = launcher_2d(
        "triton_copy_from_tp_trans_f32", v_cftpt,
        "TRITON_COPY_FROM_TP_TRANS_F32_KERNEL_NAME", nth_cftpt,
        "TRITON_COPY_FROM_TP_TRANS_F32_SHARED",
        params_c=["float* A", "const float* B",
                  "int rows", "int cols", "int stride", "CUstream stream"],
        args_list=["A", "B", "rows", "cols", "stride"],
        grid_x_expr=f"(rows + {BLOCK_M - 1}) / {BLOCK_M}",
        grid_y_expr=f"(cols + {BLOCK_N - 1}) / {BLOCK_N}",
    )

    # 11. copy_col_from_mat_fd  (1D grid)
    l_ccfd = launcher_1d(
        "triton_copy_col_from_mat_fd_f32", v_ccfd,
        "TRITON_COPY_COL_FROM_MAT_FD_F32_KERNEL_NAME", nth_ccfd,
        "TRITON_COPY_COL_FROM_MAT_FD_F32_SHARED",
        params_c=["float* v", "const float* mat",
                  "int col", "int mat_stride", "int dim", "CUstream stream"],
        args_list=["v", "mat", "col", "mat_stride", "dim"],
        grid_expr=f"(dim + {BLOCK_COL - 1}) / {BLOCK_COL}",
    )

    # 12. copy_col_from_mat_df  (1D grid; fp32 output only)
    l_ccdf = launcher_1d(
        "triton_copy_col_from_mat_df_f32", v_ccdf,
        "TRITON_COPY_COL_FROM_MAT_DF_F32_KERNEL_NAME", nth_ccdf,
        "TRITON_COPY_COL_FROM_MAT_DF_F32_SHARED",
        params_c=["float* v", "const float* mat",
                  "int col", "int mat_stride", "int dim", "CUstream stream"],
        args_list=["v", "mat", "col", "mat_stride", "dim"],
        grid_expr=f"(dim + {BLOCK_COL - 1}) / {BLOCK_COL}",
    )

    # 12a. copy_col_from_mat_df_f64  (1D grid; true float64 output)
    l_ccdf64 = launcher_1d(
        "triton_copy_col_from_mat_df_f64", v_ccdf64,
        "TRITON_COPY_COL_FROM_MAT_DF_F64_KERNEL_NAME", nth_ccdf64,
        "TRITON_COPY_COL_FROM_MAT_DF_F64_SHARED",
        params_c=["double* v", "const float* mat",
                  "int col", "int mat_stride", "int dim", "CUstream stream"],
        args_list=["v", "mat", "col", "mat_stride", "dim"],
        grid_expr=f"(dim + {BLOCK_COL - 1}) / {BLOCK_COL}",
    )

    # 13. copy_cols  (2D rect grid)
    l_cc = launcher_2d(
        "triton_copy_cols_f32", v_cc,
        "TRITON_COPY_COLS_F32_KERNEL_NAME", nth_cc,
        "TRITON_COPY_COLS_F32_SHARED",
        params_c=["float* dst", "const float* src", "const int32_t* reorder",
                  "int dst_rows", "int dst_cols",
                  "int dst_stride", "int src_stride", "CUstream stream"],
        args_list=["dst", "src", "reorder", "dst_rows", "dst_cols",
                   "dst_stride", "src_stride"],
        grid_x_expr=f"(dst_rows + {BLOCK_M - 1}) / {BLOCK_M}",
        grid_y_expr=f"(dst_cols + {BLOCK_N - 1}) / {BLOCK_N}",
    )

    # 14. add_cols  (2D rect grid)
    l_ac = launcher_2d(
        "triton_add_cols_f32", v_ac,
        "TRITON_ADD_COLS_F32_KERNEL_NAME", nth_ac,
        "TRITON_ADD_COLS_F32_SHARED",
        params_c=["float* dst", "const float* src", "const int32_t* reorder",
                  "int dst_rows", "int dst_cols",
                  "int dst_stride", "int src_stride", "CUstream stream"],
        args_list=["dst", "src", "reorder", "dst_rows", "dst_cols",
                   "dst_stride", "src_stride"],
        grid_x_expr=f"(dst_rows + {BLOCK_M - 1}) / {BLOCK_M}",
        grid_y_expr=f"(dst_cols + {BLOCK_N - 1}) / {BLOCK_N}",
    )

    # 15. copy_rows  (2D rect grid)
    l_cr = launcher_2d(
        "triton_copy_rows_f32", v_cr,
        "TRITON_COPY_ROWS_F32_KERNEL_NAME", nth_cr,
        "TRITON_COPY_ROWS_F32_SHARED",
        params_c=["float* dst", "const float* src", "const int32_t* reorder",
                  "int dst_rows", "int dst_cols",
                  "int dst_stride", "int src_stride", "CUstream stream"],
        args_list=["dst", "src", "reorder", "dst_rows", "dst_cols",
                   "dst_stride", "src_stride"],
        grid_x_expr=f"(dst_rows + {BLOCK_M - 1}) / {BLOCK_M}",
        grid_y_expr=f"(dst_cols + {BLOCK_N - 1}) / {BLOCK_N}",
    )

    # 16. add_rows  (2D rect grid; alpha before dim params in JIT param order)
    l_ar = launcher_2d(
        "triton_add_rows_f32", v_ar,
        "TRITON_ADD_ROWS_F32_KERNEL_NAME", nth_ar,
        "TRITON_ADD_ROWS_F32_SHARED",
        params_c=["float* dst", "const float* src", "const int32_t* reorder",
                  "float alpha",
                  "int dst_rows", "int dst_cols",
                  "int dst_stride", "int src_stride", "CUstream stream"],
        args_list=["dst", "src", "reorder", "alpha",
                   "dst_rows", "dst_cols", "dst_stride", "src_stride"],
        grid_x_expr=f"(dst_rows + {BLOCK_M - 1}) / {BLOCK_M}",
        grid_y_expr=f"(dst_cols + {BLOCK_N - 1}) / {BLOCK_N}",
    )

    cc_content = (preamble
                  + l_clu   + "\n\n"
                  + l_cul   + "\n\n"
                  + l_cfs   + "\n\n"
                  + l_crfv  + "\n\n"
                  + l_szad  + "\n\n"
                  + l_tl    + "\n\n"
                  + l_tu    + "\n\n"
                  + l_tm    + "\n\n"
                  + l_cftp  + "\n\n"
                  + l_cftpt + "\n\n"
                  + l_ccfd  + "\n\n"
                  + l_ccdf  + "\n\n"
                  + l_ccdf64 + "\n\n"
                  + l_cc    + "\n\n"
                  + l_ac    + "\n\n"
                  + l_cr    + "\n\n"
                  + l_ar    + "\n")
    (out_dir / "triton_copy_ops.cc").write_text(cc_content)
    print(f"[AOT] Written: {out_dir}/triton_copy_ops.cc")


if __name__ == "__main__":
    main()
