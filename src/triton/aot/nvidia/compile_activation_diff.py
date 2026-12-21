#!/usr/bin/env python3
"""
AOT compiler for activation-function gradient Triton kernels.

Generated files in generated/cudamatrix/:
  triton_diff_sigmoid_f32_ptx.h
  triton_diff_tanh_f32_ptx.h
  triton_parametric_relu_f32_ptx.h
  triton_diff_parametric_relu_f32_ptx.h
  triton_group_pnorm_f32_ptx.h
  triton_group_max_f32_ptx.h
  triton_calc_group_max_deriv_f32_ptx.h
  triton_diff_xent_f32_ptx.h
  triton_activation_diff.h       - combined C header
  triton_activation_diff.cc      - CUDA Driver API launcher

C function signatures:
  void triton_diff_sigmoid_f32(float* eout, const float* e, const float* y,
                               int rows, int cols,
                               int y_stride, int e_stride, int eout_stride,
                               CUstream stream);
  void triton_diff_tanh_f32(float* eout, const float* e, const float* y,
                            int rows, int cols,
                            int y_stride, int e_stride, int eout_stride,
                            CUstream stream);
  void triton_parametric_relu_f32(float* y, const float* x,
                                  const float* a, const float* b,
                                  int rows, int cols,
                                  int x_stride, int y_stride,
                                  CUstream stream);
  void triton_diff_parametric_relu_f32(float* eout, const float* e,
                                       const float* y,
                                       const float* a, const float* b,
                                       int rows, int cols,
                                       int y_stride, int e_stride,
                                       int eout_stride,
                                       CUstream stream);
  void triton_group_pnorm_f32(float* y, const float* x,
                              int rows, int in_cols, int group_size,
                              float p, int x_stride, int y_stride,
                              CUstream stream);
  void triton_group_max_f32(float* y, const float* x,
                            int rows, int in_cols, int group_size,
                            int x_stride, int y_stride,
                            CUstream stream);
  void triton_calc_group_max_deriv_f32(float* deriv, const float* vec,
                                       const float* maxv,
                                       int rows, int in_cols, int group_size,
                                       int vec_stride, int maxv_stride,
                                       int deriv_stride,
                                       CUstream stream);
  void triton_diff_xent_f32(float* vec_log_post, float* mat_net_out,
                            const int32_t* vec_tgt,
                            int rows, int cols, int mat_stride,
                            CUstream stream);

Note: mul_rows_group_mat is already covered by triton_vec_rowcol
      (triton_mul_rows_group_mat_f32) and is not re-compiled here.

Usage:
  python aot/compile_activation_diff.py [--sm SM]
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

BLOCK_M   = 16   # 2-D kernels: tile rows
BLOCK_N   = 16   # 2-D kernels: tile cols
BLOCK_GS  = 32   # group kernels: tile over group elements (covers group_size<=32)
BLOCK_M_G = 1    # group kernels: one row per program
BLOCK_M_X = 128  # diff_xent: rows per program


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
    return ptx, kname, num_warps * 32, int(compiled.metadata.shared)


def write_ptx_h(out_path, macro, kname, ptx, sm, nthreads):
    esc = ptx.replace("\\", "\\\\").replace('"', '\\"').replace("\n", '\\n"\n    "')
    parts = macro.replace("TRITON_", "").split("_")
    var = "k" + "".join(w.title() for w in parts) + "PTX"
    out_path.write_text(f"""\
// AUTO-GENERATED -- DO NOT EDIT
// sm={sm}, threads_per_block={nthreads}
#pragma once

#define {macro}_KERNEL_NAME  "{kname}"
#define {macro}_SM           {sm}
#define {macro}_NUM_THREADS  {nthreads}

static const char* {var} =
    "{esc}";
""")
    print(f"[AOT] Written: {out_path}")


def ptx_var(macro_suffix):
    """'DIFF_SIGMOID_F32' -> 'kDiffSigmoidF32PTX'"""
    return "k" + "".join(w.title() for w in macro_suffix.split("_")) + "PTX"


# ---------------------------------------------------------------------------
# Launcher code generators (one per signature shape)
# ---------------------------------------------------------------------------

def launcher_2d_3ptr(fn, ptx_v, kname_macro, nthreads, shared):
    """diff_sigmoid / diff_tanh: 3 ptrs + 5 ints (rows,cols,y_str,e_str,eout_str)."""
    return f"""\
static CUmodule   g_{fn}_module   = nullptr;
static CUfunction g_{fn}_function = nullptr;
static std::once_flag g_{fn}_once;

extern "C" void {fn}_init(void) {{
  std::call_once(g_{fn}_once, []() {{
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_{fn}_module, {ptx_v}));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_{fn}_function, g_{fn}_module,
                                      {kname_macro}));
  }});
}}

extern "C" void {fn}(
    float* eout, const float* e, const float* y,
    int rows, int cols,
    int y_stride, int e_stride, int eout_stride,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&eout;
  void* _a1 = (void*)&e;
  void* _a2 = (void*)&y;
  void* _a3 = (void*)&rows;
  void* _a4 = (void*)&cols;
  void* _a5 = (void*)&y_stride;
  void* _a6 = (void*)&e_stride;
  void* _a7 = (void*)&eout_stride;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7}};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)((rows + {BLOCK_M - 1}) / {BLOCK_M}),
    (unsigned)((cols + {BLOCK_N - 1}) / {BLOCK_N}), 1,
    {nthreads}, 1, 1, {shared}, stream, _args, nullptr));
}}"""


def launcher_prelu(fn, ptx_v, kname_macro, nthreads, shared):
    """parametric_relu: 4 ptrs + 4 ints (rows,cols,x_str,y_str)."""
    return f"""\
static CUmodule   g_{fn}_module   = nullptr;
static CUfunction g_{fn}_function = nullptr;
static std::once_flag g_{fn}_once;

extern "C" void {fn}_init(void) {{
  std::call_once(g_{fn}_once, []() {{
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_{fn}_module, {ptx_v}));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_{fn}_function, g_{fn}_module,
                                      {kname_macro}));
  }});
}}

extern "C" void {fn}(
    float* y, const float* x, const float* a, const float* b,
    int rows, int cols,
    int x_stride, int y_stride,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&y;
  void* _a1 = (void*)&x;
  void* _a2 = (void*)&a;
  void* _a3 = (void*)&b;
  void* _a4 = (void*)&rows;
  void* _a5 = (void*)&cols;
  void* _a6 = (void*)&x_stride;
  void* _a7 = (void*)&y_stride;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7}};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)((rows + {BLOCK_M - 1}) / {BLOCK_M}),
    (unsigned)((cols + {BLOCK_N - 1}) / {BLOCK_N}), 1,
    {nthreads}, 1, 1, {shared}, stream, _args, nullptr));
}}"""


def launcher_diff_prelu(fn, ptx_v, kname_macro, nthreads, shared):
    """diff_parametric_relu: 5 ptrs + 5 ints."""
    return f"""\
static CUmodule   g_{fn}_module   = nullptr;
static CUfunction g_{fn}_function = nullptr;
static std::once_flag g_{fn}_once;

extern "C" void {fn}_init(void) {{
  std::call_once(g_{fn}_once, []() {{
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_{fn}_module, {ptx_v}));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_{fn}_function, g_{fn}_module,
                                      {kname_macro}));
  }});
}}

extern "C" void {fn}(
    float* eout, const float* e, const float* y,
    const float* a, const float* b,
    int rows, int cols,
    int y_stride, int e_stride, int eout_stride,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&eout;
  void* _a1 = (void*)&e;
  void* _a2 = (void*)&y;
  void* _a3 = (void*)&a;
  void* _a4 = (void*)&b;
  void* _a5 = (void*)&rows;
  void* _a6 = (void*)&cols;
  void* _a7 = (void*)&y_stride;
  void* _a8 = (void*)&e_stride;
  void* _a9 = (void*)&eout_stride;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7, _a8, _a9}};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)((rows + {BLOCK_M - 1}) / {BLOCK_M}),
    (unsigned)((cols + {BLOCK_N - 1}) / {BLOCK_N}), 1,
    {nthreads}, 1, 1, {shared}, stream, _args, nullptr));
}}"""


def launcher_group_pnorm(fn, ptx_v, kname_macro, nthreads, shared):
    """group_pnorm: 2 ptrs + 3 ints + 1 float + 2 ints.
    Grid: (rows, in_cols/group_size) — BLOCK_M_G=1 so grid_x==rows."""
    return f"""\
static CUmodule   g_{fn}_module   = nullptr;
static CUfunction g_{fn}_function = nullptr;
static std::once_flag g_{fn}_once;

extern "C" void {fn}_init(void) {{
  std::call_once(g_{fn}_once, []() {{
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_{fn}_module, {ptx_v}));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_{fn}_function, g_{fn}_module,
                                      {kname_macro}));
  }});
}}

extern "C" void {fn}(
    float* y, const float* x,
    int rows, int in_cols, int group_size,
    float p, int x_stride, int y_stride,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&y;
  void* _a1 = (void*)&x;
  void* _a2 = (void*)&rows;
  void* _a3 = (void*)&in_cols;
  void* _a4 = (void*)&group_size;
  void* _a5 = (void*)&p;
  void* _a6 = (void*)&x_stride;
  void* _a7 = (void*)&y_stride;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7}};
  /* BLOCK_M_G=1 => grid_x == rows; grid_y == num_groups */
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)rows, (unsigned)(in_cols / group_size), 1,
    {nthreads}, 1, 1, {shared}, stream, _args, nullptr));
}}"""


def launcher_group_max(fn, ptx_v, kname_macro, nthreads, shared):
    """group_max: 2 ptrs + 3 ints + 2 ints.
    Grid: (rows, in_cols/group_size) — BLOCK_M_G=1."""
    return f"""\
static CUmodule   g_{fn}_module   = nullptr;
static CUfunction g_{fn}_function = nullptr;
static std::once_flag g_{fn}_once;

extern "C" void {fn}_init(void) {{
  std::call_once(g_{fn}_once, []() {{
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_{fn}_module, {ptx_v}));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_{fn}_function, g_{fn}_module,
                                      {kname_macro}));
  }});
}}

extern "C" void {fn}(
    float* y, const float* x,
    int rows, int in_cols, int group_size,
    int x_stride, int y_stride,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&y;
  void* _a1 = (void*)&x;
  void* _a2 = (void*)&rows;
  void* _a3 = (void*)&in_cols;
  void* _a4 = (void*)&group_size;
  void* _a5 = (void*)&x_stride;
  void* _a6 = (void*)&y_stride;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6}};
  /* BLOCK_M_G=1 => grid_x == rows; grid_y == num_groups */
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)rows, (unsigned)(in_cols / group_size), 1,
    {nthreads}, 1, 1, {shared}, stream, _args, nullptr));
}}"""


def launcher_cgmd(fn, ptx_v, kname_macro, nthreads, shared):
    """calc_group_max_deriv: 3 ptrs + 6 ints."""
    return f"""\
static CUmodule   g_{fn}_module   = nullptr;
static CUfunction g_{fn}_function = nullptr;
static std::once_flag g_{fn}_once;

extern "C" void {fn}_init(void) {{
  std::call_once(g_{fn}_once, []() {{
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_{fn}_module, {ptx_v}));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_{fn}_function, g_{fn}_module,
                                      {kname_macro}));
  }});
}}

extern "C" void {fn}(
    float* deriv, const float* vec, const float* maxv,
    int rows, int in_cols, int group_size,
    int vec_stride, int maxv_stride, int deriv_stride,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&deriv;
  void* _a1 = (void*)&vec;
  void* _a2 = (void*)&maxv;
  void* _a3 = (void*)&rows;
  void* _a4 = (void*)&in_cols;
  void* _a5 = (void*)&group_size;
  void* _a6 = (void*)&vec_stride;
  void* _a7 = (void*)&maxv_stride;
  void* _a8 = (void*)&deriv_stride;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7, _a8}};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)((rows    + {BLOCK_M - 1}) / {BLOCK_M}),
    (unsigned)((in_cols + {BLOCK_N - 1}) / {BLOCK_N}), 1,
    {nthreads}, 1, 1, 1088, stream, _args, nullptr));
}}"""


def launcher_diff_xent(fn, ptx_v, kname_macro, nthreads, shared):
    """diff_xent: 2 float ptrs + 1 int32 ptr + 3 ints.
    vec_tgt_size (do_not_specialize) == rows; passed twice internally."""
    return f"""\
static CUmodule   g_{fn}_module   = nullptr;
static CUfunction g_{fn}_function = nullptr;
static std::once_flag g_{fn}_once;

extern "C" void {fn}_init(void) {{
  std::call_once(g_{fn}_once, []() {{
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_{fn}_module, {ptx_v}));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_{fn}_function, g_{fn}_module,
                                      {kname_macro}));
  }});
}}

extern "C" void {fn}(
    float* vec_log_post, float* mat_net_out, const int32_t* vec_tgt,
    int rows, int cols, int mat_stride,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&vec_log_post;
  void* _a1 = (void*)&mat_net_out;
  void* _a2 = (void*)&vec_tgt;
  void* _a3 = (void*)&rows;
  void* _a4 = (void*)&cols;
  void* _a5 = (void*)&mat_stride;
  void* _a6 = (void*)&rows;   /* vec_tgt_size == rows (do_not_specialize) */
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6}};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)((rows + {BLOCK_M_X - 1}) / {BLOCK_M_X}), 1, 1,
    {nthreads}, 1, 1, {shared}, stream, _args, nullptr));
}}"""


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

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

    from kernels.cudamatrix.activation_diff import (
        diff_sigmoid_kernel_f32,
        diff_tanh_kernel_f32,
        parametric_relu_kernel_f32,
        diff_parametric_relu_kernel_f32,
        group_pnorm_kernel_f32,
        group_max_kernel_f32,
        calc_group_max_deriv_kernel_f32,
        diff_xent_kernel_f32,
    )

    # ---- common tensors for 2-D kernels ----
    rows, cols = 32, 32
    inp    = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
    y_sig  = torch.sigmoid(inp)
    y_tanh = torch.tanh(inp)
    e      = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
    eout   = torch.zeros_like(e)
    a      = torch.ones(cols, device="cuda", dtype=torch.float32)
    b      = torch.full((cols,), 0.01, device="cuda", dtype=torch.float32)
    out    = torch.zeros_like(inp)
    grid_2d = ((rows + BLOCK_M - 1) // BLOCK_M,
                (cols + BLOCK_N - 1) // BLOCK_N)

    # ---- warm up diff_sigmoid ----
    diff_sigmoid_kernel_f32[grid_2d](
        eout, e, y_sig, rows, cols,
        y_sig.stride(0), e.stride(0), eout.stride(0),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    torch.cuda.synchronize()
    ptx_ds, kname_ds, nthreads_ds, shared_ds = extract_ptx(diff_sigmoid_kernel_f32)
    print(f"[AOT] diff_sigmoid:         kernel={kname_ds}, threads={nthreads_ds}")

    # ---- warm up diff_tanh ----
    diff_tanh_kernel_f32[grid_2d](
        eout, e, y_tanh, rows, cols,
        y_tanh.stride(0), e.stride(0), eout.stride(0),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    torch.cuda.synchronize()
    ptx_dt, kname_dt, nthreads_dt, shared_dt = extract_ptx(diff_tanh_kernel_f32)
    print(f"[AOT] diff_tanh:            kernel={kname_dt}, threads={nthreads_dt}")

    # ---- warm up parametric_relu ----
    parametric_relu_kernel_f32[grid_2d](
        out, inp, a, b, rows, cols,
        inp.stride(0), out.stride(0),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    torch.cuda.synchronize()
    ptx_pr, kname_pr, nthreads_pr, shared_pr = extract_ptx(parametric_relu_kernel_f32)
    print(f"[AOT] parametric_relu:      kernel={kname_pr}, threads={nthreads_pr}")

    # ---- warm up diff_parametric_relu ----
    diff_parametric_relu_kernel_f32[grid_2d](
        eout, e, out, a, b, rows, cols,
        out.stride(0), e.stride(0), eout.stride(0),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    torch.cuda.synchronize()
    ptx_dpr, kname_dpr, nthreads_dpr, shared_dpr = extract_ptx(diff_parametric_relu_kernel_f32)
    print(f"[AOT] diff_parametric_relu: kernel={kname_dpr}, threads={nthreads_dpr}")

    # ---- warm up group_pnorm ----
    rows_g, in_cols_g, gs = 4, 16, 4
    num_groups_g = in_cols_g // gs
    xg  = torch.randn(rows_g, in_cols_g, device="cuda", dtype=torch.float32)
    yg  = torch.zeros(rows_g, num_groups_g, device="cuda", dtype=torch.float32)
    grid_g = ((rows_g + BLOCK_M_G - 1) // BLOCK_M_G, num_groups_g)
    group_pnorm_kernel_f32[grid_g](
        yg, xg, rows_g, in_cols_g, gs, 2.0,
        xg.stride(0), yg.stride(0),
        BLOCK_M=BLOCK_M_G, BLOCK_GS=BLOCK_GS)
    torch.cuda.synchronize()
    ptx_gpn, kname_gpn, nthreads_gpn, shared_gpn = extract_ptx(group_pnorm_kernel_f32)
    print(f"[AOT] group_pnorm:          kernel={kname_gpn}, threads={nthreads_gpn}")

    # ---- warm up group_max ----
    yg2 = torch.zeros(rows_g, num_groups_g, device="cuda", dtype=torch.float32)
    group_max_kernel_f32[grid_g](
        yg2, xg, rows_g, in_cols_g, gs,
        xg.stride(0), yg2.stride(0),
        BLOCK_M=BLOCK_M_G, BLOCK_GS=BLOCK_GS)
    torch.cuda.synchronize()
    ptx_gm, kname_gm, nthreads_gm, shared_gm = extract_ptx(group_max_kernel_f32)
    print(f"[AOT] group_max:            kernel={kname_gm}, threads={nthreads_gm}")

    # ---- warm up calc_group_max_deriv ----
    deriv = torch.zeros(rows_g, in_cols_g, device="cuda", dtype=torch.float32)
    grid_cgmd = ((rows_g + BLOCK_M - 1) // BLOCK_M,
                 (in_cols_g + BLOCK_N - 1) // BLOCK_N)
    calc_group_max_deriv_kernel_f32[grid_cgmd](
        deriv, xg, yg2, rows_g, in_cols_g, gs,
        xg.stride(0), yg2.stride(0), deriv.stride(0),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    torch.cuda.synchronize()
    ptx_cgmd, kname_cgmd, nthreads_cgmd, shared_cgmd = extract_ptx(calc_group_max_deriv_kernel_f32)
    print(f"[AOT] calc_group_max_deriv: kernel={kname_cgmd}, threads={nthreads_cgmd}")

    # ---- warm up diff_xent ----
    rows_x, cols_x = 256, 32
    mat_net_out  = torch.rand(rows_x, cols_x, device="cuda", dtype=torch.float32)
    vec_tgt      = torch.randint(0, cols_x, (rows_x,), device="cuda",
                                 dtype=torch.int32)
    vec_log_post = torch.zeros(rows_x, device="cuda", dtype=torch.float32)
    grid_xent = ((rows_x + BLOCK_M_X - 1) // BLOCK_M_X,)
    diff_xent_kernel_f32[grid_xent](
        vec_log_post, mat_net_out, vec_tgt,
        rows_x, cols_x, mat_net_out.stride(0), rows_x,
        BLOCK_M=BLOCK_M_X)
    torch.cuda.synchronize()
    ptx_dxent, kname_dxent, nthreads_dxent, shared_dxent = extract_ptx(diff_xent_kernel_f32)
    print(f"[AOT] diff_xent:            kernel={kname_dxent}, threads={nthreads_dxent}")

    # ---- Write PTX headers ----
    write_ptx_h(OUTPUT_DIR / "triton_diff_sigmoid_f32_ptx.h",
                "TRITON_DIFF_SIGMOID_F32", kname_ds, ptx_ds, sm, nthreads_ds)
    write_ptx_h(OUTPUT_DIR / "triton_diff_tanh_f32_ptx.h",
                "TRITON_DIFF_TANH_F32", kname_dt, ptx_dt, sm, nthreads_dt)
    write_ptx_h(OUTPUT_DIR / "triton_parametric_relu_f32_ptx.h",
                "TRITON_PARAMETRIC_RELU_F32", kname_pr, ptx_pr, sm, nthreads_pr)
    write_ptx_h(OUTPUT_DIR / "triton_diff_parametric_relu_f32_ptx.h",
                "TRITON_DIFF_PARAMETRIC_RELU_F32", kname_dpr, ptx_dpr, sm, nthreads_dpr)
    write_ptx_h(OUTPUT_DIR / "triton_group_pnorm_f32_ptx.h",
                "TRITON_GROUP_PNORM_F32", kname_gpn, ptx_gpn, sm, nthreads_gpn)
    write_ptx_h(OUTPUT_DIR / "triton_group_max_f32_ptx.h",
                "TRITON_GROUP_MAX_F32", kname_gm, ptx_gm, sm, nthreads_gm)
    write_ptx_h(OUTPUT_DIR / "triton_calc_group_max_deriv_f32_ptx.h",
                "TRITON_CALC_GROUP_MAX_DERIV_F32", kname_cgmd, ptx_cgmd, sm, nthreads_cgmd)
    write_ptx_h(OUTPUT_DIR / "triton_diff_xent_f32_ptx.h",
                "TRITON_DIFF_XENT_F32", kname_dxent, ptx_dxent, sm, nthreads_dxent)

    # ---- Combined C header ----
    (OUTPUT_DIR / "triton_activation_diff.h").write_text("""\
// AUTO-GENERATED -- DO NOT EDIT
// C/C++ callable interface for Triton activation-diff kernels.
// Note: triton_mul_rows_group_mat_f32 is in triton_vec_rowcol.h.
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

void triton_diff_sigmoid_f32_init(void);
void triton_diff_sigmoid_f32(float* eout, const float* e, const float* y,
                             int rows, int cols,
                             int y_stride, int e_stride, int eout_stride,
                             CUstream stream);

void triton_diff_tanh_f32_init(void);
void triton_diff_tanh_f32(float* eout, const float* e, const float* y,
                          int rows, int cols,
                          int y_stride, int e_stride, int eout_stride,
                          CUstream stream);

void triton_parametric_relu_f32_init(void);
void triton_parametric_relu_f32(float* y, const float* x,
                                const float* a, const float* b,
                                int rows, int cols,
                                int x_stride, int y_stride,
                                CUstream stream);

void triton_diff_parametric_relu_f32_init(void);
void triton_diff_parametric_relu_f32(float* eout, const float* e, const float* y,
                                     const float* a, const float* b,
                                     int rows, int cols,
                                     int y_stride, int e_stride, int eout_stride,
                                     CUstream stream);

void triton_group_pnorm_f32_init(void);
void triton_group_pnorm_f32(float* y, const float* x,
                            int rows, int in_cols, int group_size,
                            float p, int x_stride, int y_stride,
                            CUstream stream);

void triton_group_max_f32_init(void);
void triton_group_max_f32(float* y, const float* x,
                          int rows, int in_cols, int group_size,
                          int x_stride, int y_stride,
                          CUstream stream);

void triton_calc_group_max_deriv_f32_init(void);
void triton_calc_group_max_deriv_f32(float* deriv, const float* vec,
                                     const float* maxv,
                                     int rows, int in_cols, int group_size,
                                     int vec_stride, int maxv_stride,
                                     int deriv_stride,
                                     CUstream stream);

void triton_diff_xent_f32_init(void);
void triton_diff_xent_f32(float* vec_log_post, float* mat_net_out,
                          const int32_t* vec_tgt,
                          int rows, int cols, int mat_stride,
                          CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif
""")
    print(f"[AOT] Written: {OUTPUT_DIR}/triton_activation_diff.h")

    # ---- Combined .cc launcher ----
    ds_var   = ptx_var("DIFF_SIGMOID_F32")
    dt_var   = ptx_var("DIFF_TANH_F32")
    pr_var   = ptx_var("PARAMETRIC_RELU_F32")
    dpr_var  = ptx_var("DIFF_PARAMETRIC_RELU_F32")
    gpn_var  = ptx_var("GROUP_PNORM_F32")
    gm_var   = ptx_var("GROUP_MAX_F32")
    cgmd_var = ptx_var("CALC_GROUP_MAX_DERIV_F32")
    dxent_var = ptx_var("DIFF_XENT_F32")

    cc_content = f"""\
// AUTO-GENERATED -- DO NOT EDIT
#include "triton_activation_diff.h"
#include "triton_diff_sigmoid_f32_ptx.h"
#include "triton_diff_tanh_f32_ptx.h"
#include "triton_parametric_relu_f32_ptx.h"
#include "triton_diff_parametric_relu_f32_ptx.h"
#include "triton_group_pnorm_f32_ptx.h"
#include "triton_group_max_f32_ptx.h"
#include "triton_calc_group_max_deriv_f32_ptx.h"
#include "triton_diff_xent_f32_ptx.h"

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

{launcher_2d_3ptr("triton_diff_sigmoid_f32", ds_var,
                  "TRITON_DIFF_SIGMOID_F32_KERNEL_NAME", nthreads_ds, shared_ds)}

{launcher_2d_3ptr("triton_diff_tanh_f32", dt_var,
                  "TRITON_DIFF_TANH_F32_KERNEL_NAME", nthreads_dt, shared_dt)}

{launcher_prelu("triton_parametric_relu_f32", pr_var,
                "TRITON_PARAMETRIC_RELU_F32_KERNEL_NAME", nthreads_pr, shared_pr)}

{launcher_diff_prelu("triton_diff_parametric_relu_f32", dpr_var,
                     "TRITON_DIFF_PARAMETRIC_RELU_F32_KERNEL_NAME", nthreads_dpr, shared_dpr)}

{launcher_group_pnorm("triton_group_pnorm_f32", gpn_var,
                      "TRITON_GROUP_PNORM_F32_KERNEL_NAME", nthreads_gpn, shared_gpn)}

{launcher_group_max("triton_group_max_f32", gm_var,
                    "TRITON_GROUP_MAX_F32_KERNEL_NAME", nthreads_gm, shared_gm)}

{launcher_cgmd("triton_calc_group_max_deriv_f32", cgmd_var,
               "TRITON_CALC_GROUP_MAX_DERIV_F32_KERNEL_NAME", nthreads_cgmd, shared_cgmd)}

{launcher_diff_xent("triton_diff_xent_f32", dxent_var,
                    "TRITON_DIFF_XENT_F32_KERNEL_NAME", nthreads_dxent, shared_dxent)}
"""
    (OUTPUT_DIR / "triton_activation_diff.cc").write_text(cc_content)
    print(f"[AOT] Written: {OUTPUT_DIR}/triton_activation_diff.cc")
    print("\n[AOT] Done.")


if __name__ == "__main__":
    main()
