#!/usr/bin/env python3
"""
AOT compiler for i-vector feature Triton kernels.

Original CUDA kernels: src/cudafeat/online-ivector-feature-cuda-kernels.cu

Generated files in generated/cudafeat/:
  triton_square_matrix_f32_ptx.h
  triton_splice_features_f32_ptx.h
  triton_batched_gemv_reduce_f32_ptx.h
  triton_get_matrix_sum_double_buffer_f32_ptx.h
  triton_update_linear_and_quadratic_terms_f32_ptx.h
  triton_matmul_nt_t_f32_ptx.h          (generic 32x32x32)
  triton_matmul_nt_t_f32_v*_ptx.h       (shape-specialized grouped variants,
                                         one per distinct tuned geometry)
  triton_matmul_t_nt_f32_ptx.h
  triton_matvec_t_f32_ptx.h
  triton_ivector.h       - combined C header
  triton_ivector.cc      - CUDA Driver API launcher

C function signatures:
  void triton_square_matrix_f32(const float* feats, float* feats_sq,
                                 int num_rows, int num_cols,
                                 int ldf, int lds,
                                 CUstream stream);

  void triton_splice_features_f32(const float* feats, float* sfeats,
                                   int num_frames, int feat_dim,
                                   int left, int size,
                                   int ldf, int lds,
                                   CUstream stream);

  void triton_batched_gemv_reduce_f32(const float* A, const float* X,
                                       float* C,
                                       int rows, int cols,
                                       int lda, int ldx,
                                       int batch_size,
                                       CUstream stream);

  void triton_get_matrix_sum_double_buffer_f32(float* A, float* retval,
                                                int b,
                                                int num_rows, int num_cols,
                                                int lda, float scale,
                                                CUstream stream);

  void triton_update_linear_and_quadratic_terms_f32(
                                                int n,
                                                float old_num_frames,
                                                float prior_offset,
                                                float* cur_tot_weight,
                                                int max_count,
                                                float* quadratic,
                                                float* linear,
                                                CUstream stream);

  void triton_matmul_nt_t_f32(const float* A, const float* B, float* C,
                               int M, int N, int K,
                               int lda, int ldb, int ldc,
                               float alpha, float beta,
                               CUstream stream);

  void triton_matmul_t_nt_f32(const float* A, const float* B, float* C,
                               int M, int N, int K,
                               int lda, int ldb, int ldc,
                               float alpha, float beta,
                               CUstream stream);

  void triton_matvec_t_f32(const float* A, const float* x, float* y,
                            int rows, int cols,
                            int lda,
                            float alpha, float beta,
                            CUstream stream);

Notes:
  square_matrix        compiled with BLOCK_M=32, BLOCK_N=32.
                       Grid: ((num_rows+31)/32, (num_cols+31)/32).
  splice_features      compiled with BLOCK=128.
                       Grid: (num_frames,).
  batched_gemv         compiled with BLOCK_COL=64, BLOCK_ROW=32.
                       Grid: ((cols+63)/64,).
                       Output C must be pre-zeroed before calling (single-writer
                       per column tile accumulates across all batches).
  get_matrix_sum_db    compiled with BLOCK_ROW=4, BLOCK_COL=32.
                       Grid: ((num_rows+3)/4, (num_cols+31)/32).
                       Accumulates into retval[b]; zeroes retval[1-b].
  update_lq_terms      compiled with BLOCK=1024. Grid: (1,).
                       Single-program kernel (matches original <<<1, 1024>>>).

Usage:
  python aot/compile_ivector.py [--sm SM]
"""

import argparse
import sys
import re
from pathlib import Path

TRITON_ROOT = Path(__file__).resolve().parents[2]
ROOT = TRITON_ROOT
sys.path.insert(0, str(TRITON_ROOT))

import torch

OUTPUT_DIR = ROOT / "generated" / "cudafeat"

# Which per-backend tuned table this generator compiles.  The NVIDIA script
# defaults to "cuda"; the T-HEAD wrapper (aot/t-head/compile_ivector.py)
# overrides it to "ppu" before re-running this module's main().
_AOT_BACKEND_KEY = "cuda"

BLOCK_M    = 32    # square_matrix tile rows
BLOCK_N    = 32    # square_matrix tile cols
BLOCK_SP   = 128   # splice_features tile size
BLOCK_COL  = 64    # batched_gemv tile cols
BLOCK_ROW  = 32    # batched_gemv tile rows
BLOCK_DB_R = 4     # get_matrix_sum_double_buffer tile rows (= GPU_MAX_WARPS_PER_BLOCK)
BLOCK_DB_C = 32    # get_matrix_sum_double_buffer tile cols (= GPU_WARP_SIZE)
BLOCK_ULQ  = 1024  # update_linear_and_quadratic_terms (matches <<<1, 1024>>>)
BLOCK_MM   = 32    # matmul tile rows
BLOCK_MN   = 32    # matmul tile cols
BLOCK_MK   = 32    # formal FP32 K-block; deterministic cuBLAS-compatible policy
BLOCK_VC   = 32    # matvec tile cols (sm_90-safe tile)
BLOCK_VR   = 16    # matvec reduction tile (sm_90-safe tile)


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
    metadata = getattr(compiled, 'metadata', None)
    num_warps = getattr(metadata, 'num_warps', 4)
    shared_mem = getattr(metadata, 'shared', 0) or 0
    return ptx, kname, num_warps * 32, int(shared_mem)


def warmup_extract_new(jit_fn, warm_fn):
    """Run ``warm_fn`` (a JIT launch) and return the PTX/metadata of the
    specialization it just compiled, tracked via the JIT cache diff.

    The JIT cache key is built from the signature/specialization plus the
    constexpr values and launch kwargs, so each distinct blocking config
    (BLOCK_M/N/K, num_warps, num_stages) gets its own cache entry.  This
    lets the AOT step compile several shape-specialized variants of the
    same kernel in one process and extract each PTX reliably.
    """
    dev = torch.cuda.current_device()
    before = set(jit_fn.cache.get(dev, {}).keys())
    warm_fn()
    torch.cuda.synchronize()
    cache_dev = jit_fn.cache.get(dev, {})
    new_keys = [k for k in cache_dev.keys() if k not in before]
    if new_keys:
        compiled = cache_dev[new_keys[0]]
    else:
        # Variant already compiled earlier in this process; take the most
        # recently inserted entry.
        compiled = list(cache_dev.values())[-1]
    ptx = compiled.asm.get("ptx")
    if ptx is None:
        raise RuntimeError("No PTX.")
    matches = re.findall(r'\.visible\s+\.entry\s+(\w+)', ptx)
    if not matches:
        matches = re.findall(r'\.entry\s+(\w+)', ptx)
    kname = matches[0]
    metadata = getattr(compiled, 'metadata', None)
    num_warps = getattr(metadata, 'num_warps', 4)
    shared_mem = getattr(metadata, 'shared', 0) or 0
    return ptx, kname, num_warps * 32, int(shared_mem)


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
    return "k" + "".join(w.title() for w in macro_suffix.split("_")) + "PTX"


def launcher_square_matrix(fn, ptx_v, kname_macro, nthreads, shared_mem):
    """square_matrix: 2 ptrs + 4 ints. Grid: 2D ((nr+BM-1)/BM, (nc+BN-1)/BN)."""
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
    const float* feats, float* feats_sq,
    int num_rows, int num_cols,
    int ldf, int lds,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&feats;
  void* _a1 = (void*)&feats_sq;
  void* _a2 = (void*)&num_rows;
  void* _a3 = (void*)&num_cols;
  void* _a4 = (void*)&ldf;
  void* _a5 = (void*)&lds;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5}};
  /* Grid: ((num_rows+BLOCK_M-1)/BLOCK_M, (num_cols+BLOCK_N-1)/BLOCK_N) */
  /* BLOCK_M={BLOCK_M}, BLOCK_N={BLOCK_N} baked into PTX */
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)((num_rows + {BLOCK_M - 1}) / {BLOCK_M}),
    (unsigned)((num_cols + {BLOCK_N - 1}) / {BLOCK_N}), 1,
    {nthreads}, 1, 1, {shared_mem}, stream, _args, nullptr));
}}"""


def launcher_splice_features(fn, ptx_v, kname_macro, nthreads, shared_mem):
    """splice_features: 2 ptrs + 6 ints. Grid: (num_frames,)."""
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
    const float* feats, float* sfeats,
    int num_frames, int feat_dim,
    int left, int size,
    int ldf, int lds,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&feats;
  void* _a1 = (void*)&sfeats;
  void* _a2 = (void*)&num_frames;
  void* _a3 = (void*)&feat_dim;
  void* _a4 = (void*)&left;
  void* _a5 = (void*)&size;
  void* _a6 = (void*)&ldf;
  void* _a7 = (void*)&lds;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7}};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)num_frames, 1, 1,
    {nthreads}, 1, 1, {shared_mem}, stream, _args, nullptr));
}}"""


def launcher_get_matrix_sum_db(fn, ptx_v, kname_macro, nthreads, shared_mem):
    """get_matrix_sum_double_buffer: A, retval ptrs + b,num_rows,num_cols,lda ints + scale float.
    Grid: ((num_rows+BLOCK_DB_R-1)/BLOCK_DB_R, (num_cols+BLOCK_DB_C-1)/BLOCK_DB_C).
    NOTE: accumulates into retval[b] via atomic_add; zeroes retval[1-b]."""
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
    float* A, float* retval,
    int b,
    int num_rows, int num_cols,
    int lda, float scale,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&A;
  void* _a1 = (void*)&retval;
  void* _a2 = (void*)&b;
  void* _a3 = (void*)&num_rows;
  void* _a4 = (void*)&num_cols;
  void* _a5 = (void*)&lda;
  void* _a6 = (void*)&scale;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6}};
  /* Grid: ((num_rows+BLOCK_DB_R-1)/BLOCK_DB_R, (num_cols+BLOCK_DB_C-1)/BLOCK_DB_C) */
  /* BLOCK_DB_R={BLOCK_DB_R}, BLOCK_DB_C={BLOCK_DB_C} baked into PTX */
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)((num_rows + {BLOCK_DB_R - 1}) / {BLOCK_DB_R}),
    (unsigned)((num_cols + {BLOCK_DB_C - 1}) / {BLOCK_DB_C}), 1,
    {nthreads}, 1, 1, {shared_mem}, stream, _args, nullptr));
}}"""


def launcher_update_lq_terms(fn, ptx_v, kname_macro, nthreads, shared_mem):
    """update_linear_and_quadratic_terms: n,old_num_frames,prior_offset ints/floats,
    cur_tot_weight ptr, max_count int, quadratic/linear ptrs.
    Grid: (1,). Single-program kernel."""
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
    int n, float old_num_frames, float prior_offset,
    float* cur_tot_weight,
    int max_count,
    float* quadratic, float* linear,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&n;
  void* _a1 = (void*)&old_num_frames;
  void* _a2 = (void*)&prior_offset;
  void* _a3 = (void*)&cur_tot_weight;
  void* _a4 = (void*)&max_count;
  void* _a5 = (void*)&quadratic;
  void* _a6 = (void*)&linear;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6}};
  /* Grid: (1,). Single-program kernel matching original <<<1, 1024>>> */
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    1, 1, 1,
    {nthreads}, 1, 1, {shared_mem}, stream, _args, nullptr));
}}"""


def launcher_batched_gemv(fn, ptx_v, kname_macro, nthreads, shared_mem):
    """batched_gemv_reduce: 3 ptrs + 5 ints (rows,cols,lda,ldx,batch_size).
    Grid: ((cols + BLOCK_COL - 1) / BLOCK_COL,).
    NOTE: output C must be pre-zeroed; the kernel accumulates the batch
    reduction into the existing values of C (single writer per column)."""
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
    const float* A, const float* X, float* C,
    int rows, int cols,
    int lda, int ldx,
    int batch_size,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&A;
  void* _a1 = (void*)&X;
  void* _a2 = (void*)&C;
  void* _a3 = (void*)&rows;
  void* _a4 = (void*)&cols;
  void* _a5 = (void*)&lda;
  void* _a6 = (void*)&ldx;
  void* _a7 = (void*)&batch_size;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7}};
  /* Grid: one program per output-column tile; each program walks all
     batches (single writer per column, pre-zeroed C accumulates). */
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)((cols + {BLOCK_COL} - 1) / {BLOCK_COL}), 1, 1,
    {nthreads}, 1, 1, {shared_mem}, stream, _args, nullptr));
}}"""


def launcher_matmul(fn, ptx_v, kname_macro, nthreads, shared_mem):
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
    const float* A, const float* B, float* C,
    int M, int N, int K,
    int lda, int ldb, int ldc,
    float alpha, float beta,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&A;
  void* _a1 = (void*)&B;
  void* _a2 = (void*)&C;
  void* _a3 = (void*)&M;
  void* _a4 = (void*)&N;
  void* _a5 = (void*)&K;
  void* _a6 = (void*)&lda;
  void* _a7 = (void*)&ldb;
  void* _a8 = (void*)&ldc;
  void* _a9 = (void*)&alpha;
  void* _a10 = (void*)&beta;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7, _a8, _a9, _a10}};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)((M + {BLOCK_MM - 1}) / {BLOCK_MM}),
    (unsigned)((N + {BLOCK_MN - 1}) / {BLOCK_MN}), 1,
    {nthreads}, 1, 1, {shared_mem}, stream, _args, nullptr));
}}"""


def launcher_matmul_variants(fn, ptx_v, kname_macro, nthreads, shared_mem, variants):
    """matmul_nt_t launcher with shape-specialized variants.

    Same C ABI as ``launcher_matmul``.  At runtime the entry point matches
    the GEMM weight structure (N, K) against the tuned variant table
    (mirroring kernels/cudafeat/ivector.py MATMUL_NT_T_TUNED_CONFIGS);
    a hit with M >= BLOCK_M launches the specialized grouped (L2-swizzled)
    tiling with a 1D grid, anything else falls back to the generic
    32x32x32 path.  M only drives the grid, so any minibatch fill of a
    matched weight structure reuses the variant.
    """
    variant_inits = []
    variant_cases = []
    for v in variants:
        # Dynamic shared memory beyond the 48KB default needs an explicit
        # opt-in on the function, mirroring what the Triton runtime does
        # for JIT launches.
        smem_optin = ""
        if v["shared"] > 49152:
            smem_optin = (f"\n      _TRI_CU_CHECK(cuFuncSetAttribute("
                          f"g_{fn}_v{v['index']}_function,\n"
                          f"          CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,\n"
                          f"          {v['shared']}));")
        variant_inits.append(f"""\
    {{
      _TRI_CU_CHECK(cuModuleLoadData(&g_{fn}_v{v['index']}_module, {v['ptx_v']}));
      _TRI_CU_CHECK(cuModuleGetFunction(&g_{fn}_v{v['index']}_function,
                                        g_{fn}_v{v['index']}_module,
                                        {v['kname_macro']}));{smem_optin}
    }}""")
        conds = " || ".join(
            f"(N == {n} && K == {k})" for (n, k) in v["matches"])
        bm, bn, gm = v["block_m"], v["block_n"], v["group_m"]
        variant_cases.append(f"""\
  if (({conds}) && M >= {bm}) {{
    /* 1D grid: ceil(M/{bm}) * ceil(N/{bn}) programs, GROUP_M={gm} swizzle. */
    _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_v{v['index']}_function,
      (unsigned)(((M + {bm - 1}) / {bm}) * ((N + {bn - 1}) / {bn})), 1, 1,
      {v['nthreads']}, 1, 1, {v['shared']}, stream, _args, nullptr));
    return;
  }}""")
    variant_decls = "\n".join(
        f"static CUmodule   g_{fn}_v{v['index']}_module   = nullptr;\n"
        f"static CUfunction g_{fn}_v{v['index']}_function = nullptr;"
        for v in variants)
    variant_inits = "\n".join(variant_inits)
    variant_cases = "\n".join(variant_cases)
    return f"""\
{variant_decls}
static CUmodule   g_{fn}_module   = nullptr;
static CUfunction g_{fn}_function = nullptr;
static std::once_flag g_{fn}_once;

extern "C" void {fn}_init(void) {{
  std::call_once(g_{fn}_once, []() {{
    _TRI_CU_CHECK(cuInit(0));
    _TRI_CU_CHECK(cuModuleLoadData(&g_{fn}_module, {ptx_v}));
    _TRI_CU_CHECK(cuModuleGetFunction(&g_{fn}_function, g_{fn}_module,
                                      {kname_macro}));
{variant_inits}
  }});
}}

extern "C" void {fn}(
    const float* A, const float* B, float* C,
    int M, int N, int K,
    int lda, int ldb, int ldc,
    float alpha, float beta,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&A;
  void* _a1 = (void*)&B;
  void* _a2 = (void*)&C;
  void* _a3 = (void*)&M;
  void* _a4 = (void*)&N;
  void* _a5 = (void*)&K;
  void* _a6 = (void*)&lda;
  void* _a7 = (void*)&ldb;
  void* _a8 = (void*)&ldc;
  void* _a9 = (void*)&alpha;
  void* _a10 = (void*)&beta;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7, _a8, _a9, _a10}};
  /* Shape-specialized variants: exact (N, K) match, M >= BLOCK_M. */
{variant_cases}
  /* Generic 32x32x32 fallback. */
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)((M + {BLOCK_MM - 1}) / {BLOCK_MM}),
    (unsigned)((N + {BLOCK_MN - 1}) / {BLOCK_MN}), 1,
    {nthreads}, 1, 1, {shared_mem}, stream, _args, nullptr));
}}"""


def launcher_matvec_t(fn, ptx_v, kname_macro, nthreads, shared_mem):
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
    const float* A, const float* x, float* y,
    int rows, int cols,
    int lda,
    float alpha, float beta,
    CUstream stream)
{{
  {fn}_init();
  void* _a0 = (void*)&A;
  void* _a1 = (void*)&x;
  void* _a2 = (void*)&y;
  void* _a3 = (void*)&rows;
  void* _a4 = (void*)&cols;
  void* _a5 = (void*)&lda;
  void* _a6 = (void*)&alpha;
  void* _a7 = (void*)&beta;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7}};
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)((cols + {BLOCK_VC - 1}) / {BLOCK_VC}), 1, 1,
    {nthreads}, 1, 1, {shared_mem}, stream, _args, nullptr));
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

    from kernels.cudafeat.ivector import (
        square_matrix_kernel,
        splice_features_kernel,
        batched_gemv_reduce_kernel,
        get_matrix_sum_double_buffer_kernel,
        update_linear_and_quadratic_terms_kernel,
        matmul_nt_t_kernel,
        matmul_nt_t_grouped_kernel,
        matmul_t_nt_kernel,
        matvec_t_kernel,
        MATMUL_NT_T_TUNED_CONFIGS,
    )
    # The table is keyed by backend; the T-HEAD wrapper overrides
    # _AOT_BACKEND_KEY to "ppu" (see module docstring above).
    _tuned = dict(MATMUL_NT_T_TUNED_CONFIGS.get(_AOT_BACKEND_KEY, {}))

    # ---- warm up square_matrix ----
    num_rows, num_cols = 64, 64
    feats    = torch.randn(num_rows, num_cols, device="cuda", dtype=torch.float32)
    feats_sq = torch.zeros_like(feats)
    grid_sm = (
        (num_rows + BLOCK_M - 1) // BLOCK_M,
        (num_cols + BLOCK_N - 1) // BLOCK_N,
    )
    square_matrix_kernel[grid_sm](
        feats, feats_sq, num_rows, num_cols, feats.stride(0), feats_sq.stride(0),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
    torch.cuda.synchronize()
    ptx_sq, kname_sq, nthreads_sq, shared_sq = extract_ptx(square_matrix_kernel)
    print(f"[AOT] square_matrix:        kernel={kname_sq}, threads={nthreads_sq}")

    # ---- warm up splice_features ----
    num_frames, feat_dim = 32, 40
    left, size = -2, 5
    sfeats = torch.zeros(num_frames, feat_dim * size, device="cuda", dtype=torch.float32)
    splice_features_kernel[(num_frames,)](
        feats[:num_frames, :feat_dim], sfeats,
        num_frames, feat_dim, left, size,
        feat_dim, sfeats.stride(0),
        BLOCK=BLOCK_SP)
    torch.cuda.synchronize()
    ptx_sp, kname_sp, nthreads_sp, shared_sp = extract_ptx(splice_features_kernel)
    print(f"[AOT] splice_features:      kernel={kname_sp}, threads={nthreads_sp}")

    # ---- warm up batched_gemv_reduce ----
    batch_size_aot = 32
    rows, cols = 40, 100
    lda = rows
    ldx = rows
    A = torch.randn(batch_size_aot, rows, lda, device="cuda", dtype=torch.float32)
    X = torch.randn(batch_size_aot, ldx, device="cuda", dtype=torch.float32)
    C = torch.zeros(cols, device="cuda", dtype=torch.float32)
    batched_gemv_reduce_kernel[((cols + BLOCK_COL - 1) // BLOCK_COL,)](
        A, X, C,
        rows, cols, lda, ldx, batch_size_aot,
        BLOCK_COL=BLOCK_COL, BLOCK_ROW=BLOCK_ROW)
    torch.cuda.synchronize()
    ptx_gv, kname_gv, nthreads_gv, shared_gv = extract_ptx(batched_gemv_reduce_kernel)
    print(f"[AOT] batched_gemv_reduce:  kernel={kname_gv}, threads={nthreads_gv}")

    # ---- warm up get_matrix_sum_double_buffer ----
    db_rows, db_cols = 64, 80
    A_db   = torch.randn(db_rows, db_cols, device="cuda", dtype=torch.float32)
    retval = torch.zeros(2, device="cuda", dtype=torch.float32)
    grid_db = (
        (db_rows + BLOCK_DB_R - 1) // BLOCK_DB_R,
        (db_cols + BLOCK_DB_C - 1) // BLOCK_DB_C,
    )
    get_matrix_sum_double_buffer_kernel[grid_db](
        A_db, retval, 0, db_rows, db_cols, A_db.stride(0), 1.0,
        BLOCK_ROW=BLOCK_DB_R, BLOCK_COL=BLOCK_DB_C)
    torch.cuda.synchronize()
    ptx_db, kname_db, nthreads_db, shared_db = extract_ptx(get_matrix_sum_double_buffer_kernel)
    print(f"[AOT] get_matrix_sum_db:    kernel={kname_db}, threads={nthreads_db}")

    # ---- warm up update_linear_and_quadratic_terms ----
    ulq_n = 100   # typical ivector dim
    quadratic = torch.zeros(ulq_n * (ulq_n + 1) // 2, device="cuda", dtype=torch.float32)
    linear    = torch.zeros(ulq_n, device="cuda", dtype=torch.float32)
    tot_w     = torch.tensor([50.0], device="cuda", dtype=torch.float32)
    update_linear_and_quadratic_terms_kernel[(1,)](
        ulq_n, 0.0, 0.1, tot_w, 0, quadratic, linear,
        BLOCK=BLOCK_ULQ)
    torch.cuda.synchronize()
    ptx_ulq, kname_ulq, nthreads_ulq, shared_ulq = extract_ptx(update_linear_and_quadratic_terms_kernel)
    print(f"[AOT] update_lq_terms:      kernel={kname_ulq}, threads={nthreads_ulq}")

    # ---- warm up matmul_nt_t (generic 32x32x32) ----
    mm_M, mm_N, mm_K = 20, 8, 15
    A_mm = torch.randn(mm_M, mm_K, device="cuda", dtype=torch.float32)
    B_mm = torch.randn(mm_N, mm_K, device="cuda", dtype=torch.float32)
    C_mm = torch.zeros(mm_M, mm_N, device="cuda", dtype=torch.float32)
    grid_mm = (
        (mm_M + BLOCK_MM - 1) // BLOCK_MM,
        (mm_N + BLOCK_MN - 1) // BLOCK_MN,
    )
    ptx_mnt, kname_mnt, nthreads_mnt, shared_mnt = warmup_extract_new(
        matmul_nt_t_kernel,
        lambda: matmul_nt_t_kernel[grid_mm](
            A_mm, B_mm, C_mm,
            mm_M, mm_N, mm_K,
            A_mm.stride(0), B_mm.stride(0), C_mm.stride(0),
            1.0, 0.0,
            BLOCK_M=BLOCK_MM, BLOCK_N=BLOCK_MN, BLOCK_K=BLOCK_MK))
    print(f"[AOT] matmul_nt_t:          kernel={kname_mnt}, threads={nthreads_mnt}")

    # ---- warm up matmul_nt_t shape-specialized variants ----
    # Blocking configs tuned per weight structure (N, K) for the batched
    # nnet3 decode GEMMs; see kernels/cudafeat/ivector.py
    # MATMUL_NT_T_TUNED_CONFIGS for the shape provenance and dispatch rule.
    # Each variant is the grouped (L2-swizzled) kernel body with a tuned
    # tile geometry; the C launcher picks a variant by exact (N, K) match
    # and falls back to the generic 32x32x32 path otherwise.  Identical
    # geometries are deduplicated so one PTX serves several (N, K) keys.
    geometry_index = {}
    mm_variants = []
    for (n_key, k_key), cfg in sorted(_tuned.items()):
        geom = (cfg["BLOCK_M"], cfg["BLOCK_N"], cfg["BLOCK_K"],
                cfg.get("GROUP_M"), cfg.get("num_warps"), cfg.get("num_stages"))
        if geom in geometry_index:
            # Reuse the already-compiled variant for this geometry.
            for v in mm_variants:
                if v["index"] == geometry_index[geom]:
                    v["matches"].append((n_key, k_key))
                    break
            continue
        vM = cfg["M"]
        A_v = torch.randn(vM, k_key, device="cuda", dtype=torch.float32)
        B_v = torch.randn(n_key, k_key, device="cuda", dtype=torch.float32)
        C_v = torch.zeros(vM, n_key, device="cuda", dtype=torch.float32)
        vgrid = (((vM + cfg["BLOCK_M"] - 1) // cfg["BLOCK_M"])
                 * ((n_key + cfg["BLOCK_N"] - 1) // cfg["BLOCK_N"]),)

        def _warm(vgrid=vgrid, A_v=A_v, B_v=B_v, C_v=C_v, cfg=cfg, vM=vM,
                  n_key=n_key, k_key=k_key):
            matmul_nt_t_grouped_kernel[vgrid](
                A_v, B_v, C_v,
                vM, n_key, k_key,
                A_v.stride(0), B_v.stride(0), C_v.stride(0),
                1.0, 0.0,
                BLOCK_M=cfg["BLOCK_M"], BLOCK_N=cfg["BLOCK_N"],
                BLOCK_K=cfg["BLOCK_K"], GROUP_M=cfg["GROUP_M"],
                num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])

        ptx_v, kname_v, nthreads_v, shared_v = warmup_extract_new(
            matmul_nt_t_grouped_kernel, _warm)
        index = len(mm_variants) + 1
        suffix = f"v{index}_bm{geom[0]}bn{geom[1]}bk{geom[2]}g{geom[3]}"
        write_ptx_h(OUTPUT_DIR / f"triton_matmul_nt_t_f32_{suffix}_ptx.h",
                    f"TRITON_MATMUL_NT_T_F32_V{index}", kname_v, ptx_v, sm, nthreads_v)
        geometry_index[geom] = index
        mm_variants.append({
            "index": index,
            "matches": [(n_key, k_key)],
            "block_m": cfg["BLOCK_M"],
            "block_n": cfg["BLOCK_N"],
            "group_m": cfg["GROUP_M"],
            "ptx_v": ptx_var(f"MATMUL_NT_T_F32_V{index}"),
            "kname_macro": f"TRITON_MATMUL_NT_T_F32_V{index}_KERNEL_NAME",
            "nthreads": nthreads_v,
            "shared": shared_v,
            "suffix": suffix,
        })
        print(f"[AOT] matmul_nt_t v{index} (N,K={n_key},{k_key}): "
              f"BLOCK {cfg['BLOCK_M']}x{cfg['BLOCK_N']}x{cfg['BLOCK_K']} "
              f"G{cfg['GROUP_M']} w{cfg['num_warps']} s{cfg['num_stages']}, "
              f"threads={nthreads_v}")
    for v in mm_variants:
        print(f"[AOT] matmul_nt_t {v['suffix']}: matches (N,K) in {v['matches']}")

    # ---- warm up matmul_t_nt ----
    mt_M, mt_N, mt_K = 7, 11, 19
    A_tnt = torch.randn(mt_K, mt_M, device="cuda", dtype=torch.float32)
    B_tnt = torch.randn(mt_K, mt_N, device="cuda", dtype=torch.float32)
    C_tnt = torch.zeros(mt_M, mt_N, device="cuda", dtype=torch.float32)
    grid_tnt = (
        (mt_M + BLOCK_MM - 1) // BLOCK_MM,
        (mt_N + BLOCK_MN - 1) // BLOCK_MN,
    )
    matmul_t_nt_kernel[grid_tnt](
        A_tnt, B_tnt, C_tnt,
        mt_M, mt_N, mt_K,
        A_tnt.stride(0), B_tnt.stride(0), C_tnt.stride(0),
        1.0, 0.0,
        BLOCK_M=BLOCK_MM, BLOCK_N=BLOCK_MN, BLOCK_K=BLOCK_MK)
    torch.cuda.synchronize()
    ptx_tnt, kname_tnt, nthreads_tnt, shared_tnt = extract_ptx(matmul_t_nt_kernel)
    print(f"[AOT] matmul_t_nt:          kernel={kname_tnt}, threads={nthreads_tnt}")

    # ---- warm up matvec_t ----
    mv_rows, mv_cols = 9, 37
    A_mv = torch.randn(mv_rows, mv_cols, device="cuda", dtype=torch.float32)
    x_mv = torch.randn(mv_rows, device="cuda", dtype=torch.float32)
    y_mv = torch.zeros(mv_cols, device="cuda", dtype=torch.float32)
    matvec_t_kernel[((mv_cols + BLOCK_VC - 1) // BLOCK_VC,)](
        A_mv, x_mv, y_mv,
        mv_rows, mv_cols, A_mv.stride(0),
        1.0, 0.0,
        BLOCK_COL=BLOCK_VC, BLOCK_ROW=BLOCK_VR)
    torch.cuda.synchronize()
    ptx_mvt, kname_mvt, nthreads_mvt, shared_mvt = extract_ptx(matvec_t_kernel)
    print(f"[AOT] matvec_t:             kernel={kname_mvt}, threads={nthreads_mvt}")

    # ---- Write PTX headers ----
    write_ptx_h(OUTPUT_DIR / "triton_square_matrix_f32_ptx.h",
                "TRITON_SQUARE_MATRIX_F32", kname_sq, ptx_sq, sm, nthreads_sq)
    write_ptx_h(OUTPUT_DIR / "triton_splice_features_f32_ptx.h",
                "TRITON_SPLICE_FEATURES_F32", kname_sp, ptx_sp, sm, nthreads_sp)
    write_ptx_h(OUTPUT_DIR / "triton_batched_gemv_reduce_f32_ptx.h",
                "TRITON_BATCHED_GEMV_REDUCE_F32", kname_gv, ptx_gv, sm, nthreads_gv)
    write_ptx_h(OUTPUT_DIR / "triton_get_matrix_sum_double_buffer_f32_ptx.h",
                "TRITON_GET_MATRIX_SUM_DB_F32", kname_db, ptx_db, sm, nthreads_db)
    write_ptx_h(OUTPUT_DIR / "triton_update_linear_and_quadratic_terms_f32_ptx.h",
                "TRITON_UPDATE_LQ_TERMS_F32", kname_ulq, ptx_ulq, sm, nthreads_ulq)
    write_ptx_h(OUTPUT_DIR / "triton_matmul_nt_t_f32_ptx.h",
                "TRITON_MATMUL_NT_T_F32", kname_mnt, ptx_mnt, sm, nthreads_mnt)
    write_ptx_h(OUTPUT_DIR / "triton_matmul_t_nt_f32_ptx.h",
                "TRITON_MATMUL_T_NT_F32", kname_tnt, ptx_tnt, sm, nthreads_tnt)
    write_ptx_h(OUTPUT_DIR / "triton_matvec_t_f32_ptx.h",
                "TRITON_MATVEC_T_F32", kname_mvt, ptx_mvt, sm, nthreads_mvt)

    # ---- Combined C header ----
    (OUTPUT_DIR / "triton_ivector.h").write_text("""\
// AUTO-GENERATED -- DO NOT EDIT
// C/C++ callable interface for Triton i-vector feature kernels.
//
// square_matrix      compiled with BLOCK_M=32, BLOCK_N=32.
//                    Grid: ((num_rows+31)/32, (num_cols+31)/32).
// splice_features    compiled with BLOCK=128.
//                    Grid: (num_frames,).
// batched_gemv       compiled with BLOCK_COL=64, BLOCK_ROW=32.
//                    Grid: ((cols+63)/64,).
//                    Output C MUST be pre-zeroed (kernel accumulates into C
//                    with a single writer per column tile).
// get_matrix_sum_db  compiled with BLOCK_ROW=4, BLOCK_COL=32.
//                    Grid: ((num_rows+3)/4, (num_cols+31)/32).
//                    Accumulates into retval[b]; zeroes retval[1-b].
// update_lq_terms    compiled with BLOCK=1024. Grid: (1,).
//                    Single-program kernel (matches original <<<1, 1024>>>).
// matmul_nt_t        generic: BLOCK_M=32, BLOCK_N=32, BLOCK_K=32.
//                    Grid: ((M+31)/32, (N+31)/32).
//                    Shape-specialized variants (exact (N, K) match with
//                    M >= BLOCK_M, else this generic path): grouped
//                    L2-swizzled kernel with tuned BLOCK/GROUP_M geometry;
//                    1D grid ceil(M/BLOCK_M)*ceil(N/BLOCK_N).  Matches the
//                    table in kernels/cudafeat/ivector.py
//                    MATMUL_NT_T_TUNED_CONFIGS.
// matmul_t_nt        compiled with BLOCK_M=32, BLOCK_N=32, BLOCK_K=32.
//                    Grid: ((M+31)/32, (N+31)/32).
// matvec_t           compiled with BLOCK_COL=64, BLOCK_ROW=32.
//                    Grid: ((cols+63)/64,).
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

void triton_square_matrix_f32_init(void);
void triton_square_matrix_f32(const float* feats, float* feats_sq,
                               int num_rows, int num_cols,
                               int ldf, int lds,
                               CUstream stream);

void triton_splice_features_f32_init(void);
void triton_splice_features_f32(const float* feats, float* sfeats,
                                  int num_frames, int feat_dim,
                                  int left, int size,
                                  int ldf, int lds,
                                  CUstream stream);

void triton_batched_gemv_reduce_f32_init(void);
void triton_batched_gemv_reduce_f32(const float* A, const float* X, float* C,
                                     int rows, int cols,
                                     int lda, int ldx,
                                     int batch_size,
                                     CUstream stream);

void triton_get_matrix_sum_double_buffer_f32_init(void);
void triton_get_matrix_sum_double_buffer_f32(float* A, float* retval,
                                              int b,
                                              int num_rows, int num_cols,
                                              int lda, float scale,
                                              CUstream stream);

void triton_update_linear_and_quadratic_terms_f32_init(void);
void triton_update_linear_and_quadratic_terms_f32(int n,
                                                   float old_num_frames,
                                                   float prior_offset,
                                                   float* cur_tot_weight,
                                                   int max_count,
                                                   float* quadratic,
                                                   float* linear,
                                                   CUstream stream);

void triton_matmul_nt_t_f32_init(void);
void triton_matmul_nt_t_f32(const float* A, const float* B, float* C,
                             int M, int N, int K,
                             int lda, int ldb, int ldc,
                             float alpha, float beta,
                             CUstream stream);

void triton_matmul_t_nt_f32_init(void);
void triton_matmul_t_nt_f32(const float* A, const float* B, float* C,
                             int M, int N, int K,
                             int lda, int ldb, int ldc,
                             float alpha, float beta,
                             CUstream stream);

void triton_matvec_t_f32_init(void);
void triton_matvec_t_f32(const float* A, const float* x, float* y,
                          int rows, int cols,
                          int lda,
                          float alpha, float beta,
                          CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif
""")
    print(f"[AOT] Written: {OUTPUT_DIR}/triton_ivector.h")

    # ---- Combined .cc launcher ----
    sq_var  = ptx_var("SQUARE_MATRIX_F32")
    sp_var  = ptx_var("SPLICE_FEATURES_F32")
    gv_var  = ptx_var("BATCHED_GEMV_REDUCE_F32")
    db_var  = ptx_var("GET_MATRIX_SUM_DB_F32")
    ulq_var = ptx_var("UPDATE_LQ_TERMS_F32")
    mnt_var = ptx_var("MATMUL_NT_T_F32")
    tnt_var = ptx_var("MATMUL_T_NT_F32")
    mvt_var = ptx_var("MATVEC_T_F32")
    variant_includes = "\n".join(
        f'#include "triton_matmul_nt_t_f32_{v["suffix"]}_ptx.h"'
        for v in mm_variants)

    cc_content = f"""\
// AUTO-GENERATED -- DO NOT EDIT
#include "triton_ivector.h"
#include "triton_square_matrix_f32_ptx.h"
#include "triton_splice_features_f32_ptx.h"
#include "triton_batched_gemv_reduce_f32_ptx.h"
#include "triton_get_matrix_sum_double_buffer_f32_ptx.h"
#include "triton_update_linear_and_quadratic_terms_f32_ptx.h"
#include "triton_matmul_nt_t_f32_ptx.h"
{variant_includes}
#include "triton_matmul_t_nt_f32_ptx.h"
#include "triton_matvec_t_f32_ptx.h"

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

{launcher_square_matrix("triton_square_matrix_f32", sq_var,
                        "TRITON_SQUARE_MATRIX_F32_KERNEL_NAME", nthreads_sq, shared_sq)}

{launcher_splice_features("triton_splice_features_f32", sp_var,
                           "TRITON_SPLICE_FEATURES_F32_KERNEL_NAME", nthreads_sp, shared_sp)}

{launcher_batched_gemv("triton_batched_gemv_reduce_f32", gv_var,
                        "TRITON_BATCHED_GEMV_REDUCE_F32_KERNEL_NAME", nthreads_gv, shared_gv)}

{launcher_get_matrix_sum_db("triton_get_matrix_sum_double_buffer_f32", db_var,
                             "TRITON_GET_MATRIX_SUM_DB_F32_KERNEL_NAME", nthreads_db, shared_db)}

{launcher_update_lq_terms("triton_update_linear_and_quadratic_terms_f32", ulq_var,
                           "TRITON_UPDATE_LQ_TERMS_F32_KERNEL_NAME", nthreads_ulq, shared_ulq)}

{launcher_matmul_variants("triton_matmul_nt_t_f32", mnt_var,
                          "TRITON_MATMUL_NT_T_F32_KERNEL_NAME", nthreads_mnt, shared_mnt,
                          mm_variants)}

{launcher_matmul("triton_matmul_t_nt_f32", tnt_var,
                  "TRITON_MATMUL_T_NT_F32_KERNEL_NAME", nthreads_tnt, shared_tnt)}

{launcher_matvec_t("triton_matvec_t_f32", mvt_var,
                    "TRITON_MATVEC_T_F32_KERNEL_NAME", nthreads_mvt, shared_mvt)}
"""
    (OUTPUT_DIR / "triton_ivector.cc").write_text(cc_content)
    print(f"[AOT] Written: {OUTPUT_DIR}/triton_ivector.cc")
    print("\n[AOT] Done.")


if __name__ == "__main__":
    main()
