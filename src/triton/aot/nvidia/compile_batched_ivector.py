#!/usr/bin/env python3
"""
AOT compiler for batched i-vector extraction Triton kernels (LaneDesc-based).

Original CUDA file: src/cudafeat/feature-online-batched-ivector-cuda-kernels.cu

Generated files in generated/cudafeat/:
  triton_batched_square_matrix_f32_ptx.h
  triton_batched_zero_invalid_posteriors_f32_ptx.h
  triton_batched_splice_features_f32_ptx.h
  triton_batched_shift_feats_f32_ptx.h
  triton_batched_stash_feats_f32_ptx.h
  triton_batched_update_linear_quadratic_f32_ptx.h
  triton_batched_compute_linear_term_f32_ptx.h
  triton_batched_convert_sp_to_dense_f32_ptx.h
  triton_batched_sum_posteriors_f32_ptx.h
  triton_batched_initialize_channels_f32_ptx.h
  triton_batched_apply_and_update_stash_f32_ptx.h
  triton_batched_ivector.h     - combined C header
  triton_batched_ivector.cc    - CUDA Driver API launcher

Constexpr choices baked in:
  square_matrix              : BLOCK_M=32, BLOCK_N=32
  zero_invalid_posteriors    : BLOCK_M=32, BLOCK_N=32
  splice_features            : BLOCK_C=32
  shift_feats                : BLOCK_C=32
  stash_feats                : BLOCK_C=32
  update_linear_quadratic    : BLOCK_D=128
  compute_linear_term        : BLOCK_C=128, BLOCK_R=16
  convert_sp_to_dense        : BLOCK_M=32, BLOCK_N=32
  sum_posteriors             : BLOCK_N=128
  initialize_channels        : BLOCK_N=32, BLOCK_C=32
  apply_and_update_stash     : BLOCK_N=32, BLOCK_C=32

LaneDesc flat layout (7 × int32 per lane):
  [lane*7+0] = channel
  [lane*7+1] = num_chunk_samples
  [lane*7+2] = current_sample
  [lane*7+3] = num_chunk_frames
  [lane*7+4] = current_frame
  [lane*7+5] = last
  [lane*7+6] = first

Usage:
  python aot/compile_batched_ivector.py [--sm SM]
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


# ---------------------------------------------------------------------------
# Generic launcher generator helpers
# ---------------------------------------------------------------------------

def _launcher_header(fn, ptx_v, kname_macro):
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
}}"""


def _args_block(names):
    lines = [f"  void* _a{i} = (void*)&{n};" for i, n in enumerate(names)]
    arr = "{" + ", ".join(f"_a{i}" for i in range(len(names))) + "}"
    lines.append(f"  void* _args[] = {arr};")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Individual launcher generators
# ---------------------------------------------------------------------------

def launcher_square_matrix(fn, ptx_v, kname_macro, nthreads):
    """Grid: (ceil(chunk_frames/BLOCK_M), ceil(num_cols/BLOCK_N), num_lanes)."""
    args = ["feats", "ldf", "stridef", "feats_sq", "lds", "strides",
            "chunk_frames", "num_cols", "num_lanes"]
    return f"""\
{_launcher_header(fn, ptx_v, kname_macro)}

extern "C" void {fn}(
    const float* feats, int ldf, int stridef,
    float* feats_sq, int lds, int strides,
    int chunk_frames, int num_cols, int num_lanes,
    CUstream stream)
{{
  {fn}_init();
{_args_block(args)}
  /* Grid: ceil(chunk_frames/32) x ceil(num_cols/32) x num_lanes */
  unsigned gx = ((unsigned)chunk_frames + 31) / 32;
  unsigned gy = ((unsigned)num_cols     + 31) / 32;
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    gx, gy, (unsigned)num_lanes,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def launcher_zero_invalid_posteriors(fn, ptx_v, kname_macro, nthreads):
    """Grid: (ceil(num_gauss/BLOCK_N), ceil(chunk_size/BLOCK_M), num_lanes)."""
    args = ["lanes_data", "posteriors", "ldp", "stridep",
            "chunk_size", "num_gauss", "right", "num_lanes"]
    return f"""\
{_launcher_header(fn, ptx_v, kname_macro)}

extern "C" void {fn}(
    const int32_t* lanes_data,
    float* posteriors, int ldp, int stridep,
    int chunk_size, int num_gauss, int right, int num_lanes,
    CUstream stream)
{{
  {fn}_init();
{_args_block(args)}
  /* Grid: ceil(num_gauss/32) x ceil(chunk_size/32) x num_lanes */
  unsigned gx = ((unsigned)num_gauss   + 31) / 32;
  unsigned gy = ((unsigned)chunk_size  + 31) / 32;
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    gx, gy, (unsigned)num_lanes,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def launcher_splice_features(fn, ptx_v, kname_macro, nthreads):
    """Grid: (chunk_size, num_lanes)."""
    args = ["lanes_data",
            "feats_in", "ldi", "stridei",
            "feats_stash", "ldst", "stridest",
            "feats_out", "ldo", "strideo",
            "chunk_size", "feat_dim", "left", "right", "num_lanes"]
    return f"""\
{_launcher_header(fn, ptx_v, kname_macro)}

extern "C" void {fn}(
    const int32_t* lanes_data,
    const float* feats_in, int ldi, int stridei,
    const float* feats_stash, int ldst, int stridest,
    float* feats_out, int ldo, int strideo,
    int chunk_size, int feat_dim, int left, int right, int num_lanes,
    CUstream stream)
{{
  {fn}_init();
{_args_block(args)}
  /* Grid: chunk_size x num_lanes */
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)chunk_size, (unsigned)num_lanes, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def launcher_shift_feats(fn, ptx_v, kname_macro, nthreads):
    """Shift from an immutable stash snapshot into the live stash."""
    args = ["lanes_data",
            "src_stash", "src_ldstash", "src_strides",
            "stash", "ssize", "lds", "strides",
            "chunk_size", "feat_dim", "num_lanes"]
    return f"""\
{_launcher_header(fn, ptx_v, kname_macro)}

extern "C" void {fn}(
    const int32_t* lanes_data,
    const float* src_stash, int src_ldstash, int src_strides,
    float* stash, int ssize, int lds, int strides,
    int chunk_size, int feat_dim, int num_lanes,
    CUstream stream)
{{
  {fn}_init();
{_args_block(args)}
  /* Grid: num_lanes x ssize; src_stash is immutable during the shift. */
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)num_lanes, (unsigned)ssize, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def launcher_stash_feats(fn, ptx_v, kname_macro, nthreads):
    """Grid: (ssize, num_lanes). Called after shift_feats in host code."""
    args = ["lanes_data",
            "feats", "ldf", "stridef",
            "stash", "ssize", "lds", "strides",
            "chunk_size", "feat_dim", "num_lanes"]
    return f"""\
{_launcher_header(fn, ptx_v, kname_macro)}

extern "C" void {fn}(
    const int32_t* lanes_data,
    const float* feats, int ldf, int stridef,
    float* stash, int ssize, int lds, int strides,
    int chunk_size, int feat_dim, int num_lanes,
    CUstream stream)
{{
  {fn}_init();
{_args_block(args)}
  /* Grid: ssize x num_lanes */
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)ssize, (unsigned)num_lanes, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def launcher_update_linear_quadratic(fn, ptx_v, kname_macro, nthreads):
    """Grid: (num_lanes,)."""
    args = ["lanes_data",
            "quadratic", "ldq", "strideq",
            "linear", "stridel",
            "ivector_dim", "prior_offset", "posterior_scale", "max_count",
            "num_lanes"]
    return f"""\
{_launcher_header(fn, ptx_v, kname_macro)}

extern "C" void {fn}(
    const int32_t* lanes_data,
    float* quadratic, int ldq, int strideq,
    float* linear, int stridel,
    int ivector_dim, float prior_offset, float posterior_scale, int max_count,
    int num_lanes,
    CUstream stream)
{{
  {fn}_init();
{_args_block(args)}
  /* Grid: num_lanes */
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)num_lanes, 1, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def launcher_compute_linear_term(fn, ptx_v, kname_macro, nthreads):
    """Grid: (num_gauss,)."""
    args = ["sigma", "lds",
            "X", "ldx", "stridex",
            "linear", "stridel",
            "num_gauss", "feat_dim", "ivector_dim", "num_lanes"]
    return f"""\
{_launcher_header(fn, ptx_v, kname_macro)}

extern "C" void {fn}(
    const float* sigma, int lds,
    const float* X, int ldx, int stridex,
    float* linear, int stridel,
    int num_gauss, int feat_dim, int ivector_dim, int num_lanes,
    CUstream stream)
{{
  {fn}_init();
{_args_block(args)}
  /* Grid: num_gauss */
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)num_gauss, 1, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def launcher_convert_sp_to_dense(fn, ptx_v, kname_macro, nthreads):
    """Grid: (ceil(n/BLOCK_N), ceil(n/BLOCK_M), num_lanes)."""
    args = ["lanes_data",
            "A_sp", "strides",
            "A", "lda", "stridea",
            "n", "num_lanes"]
    # `batched_convert_sp_to_dense_kernel_f32` uses `.extern .shared` in PTX.
    # For the current BLOCK_M/BLOCK_N=32 specialization, launch requires 4224 bytes.
    shared_mem_bytes = 4224
    return f"""\
{_launcher_header(fn, ptx_v, kname_macro)}

extern "C" void {fn}(
    const int32_t* lanes_data,
    const float* A_sp, int strides,
    float* A, int lda, int stridea,
    int n, int num_lanes,
    CUstream stream)
{{
  {fn}_init();
{_args_block(args)}
  /* Grid: ceil(n/32) x ceil(n/32) x num_lanes */
  unsigned gx = ((unsigned)n + 31) / 32;
  unsigned gy = ((unsigned)n + 31) / 32;
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    gx, gy, (unsigned)num_lanes,
    {nthreads}, 1, 1, {shared_mem_bytes}, stream, _args, nullptr));
}}"""


def launcher_sum_posteriors(fn, ptx_v, kname_macro, nthreads):
    """Grid: (ceil(num_gauss/BLOCK_N), num_lanes)."""
    args = ["lanes_data",
            "posteriors", "ldp", "stridep",
            "gamma", "strideg",
            "chunk_size", "num_gauss", "post_scale", "num_lanes"]
    return f"""\
{_launcher_header(fn, ptx_v, kname_macro)}

extern "C" void {fn}(
    const int32_t* lanes_data,
    const float* posteriors, int ldp, int stridep,
    float* gamma, int strideg,
    int chunk_size, int num_gauss, float post_scale, int num_lanes,
    CUstream stream)
{{
  {fn}_init();
{_args_block(args)}
  /* Grid: ceil(num_gauss/128) x num_lanes */
  unsigned gx = ((unsigned)num_gauss + 127) / 128;
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    gx, (unsigned)num_lanes, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def launcher_initialize_channels(fn, ptx_v, kname_macro, nthreads):
    """Grid: (num_lanes,)."""
    args = ["lanes_data",
            "gamma", "strideg",
            "X", "ldx", "stridex",
            "num_gauss", "feat_dim", "num_lanes"]
    return f"""\
{_launcher_header(fn, ptx_v, kname_macro)}

extern "C" void {fn}(
    const int32_t* lanes_data,
    float* gamma, int strideg,
    float* X, int ldx, int stridex,
    int num_gauss, int feat_dim, int num_lanes,
    CUstream stream)
{{
  {fn}_init();
{_args_block(args)}
  /* Grid: num_lanes */
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)num_lanes, 1, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
}}"""


def launcher_apply_and_update_stash(fn, ptx_v, kname_macro, nthreads):
    """Grid: (num_lanes,)."""
    args = ["lanes_data",
            "gamma", "gamma_stash", "strideg",
            "X", "ldx", "stridex",
            "X_stash", "lds", "strides",
            "num_gauss", "feat_dim", "num_lanes"]
    return f"""\
{_launcher_header(fn, ptx_v, kname_macro)}

extern "C" void {fn}(
    const int32_t* lanes_data,
    float* gamma, float* gamma_stash, int strideg,
    float* X, int ldx, int stridex,
    float* X_stash, int lds, int strides,
    int num_gauss, int feat_dim, int num_lanes,
    CUstream stream)
{{
  {fn}_init();
{_args_block(args)}
  /* Grid: num_lanes */
  _TRI_CU_CHECK(cuLaunchKernel(g_{fn}_function,
    (unsigned)num_lanes, 1, 1,
    {nthreads}, 1, 1, 0, stream, _args, nullptr));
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

    from kernels.cudafeat.batched_ivector import (
        batched_square_matrix_kernel_f32,
        batched_zero_invalid_posteriors_kernel_f32,
        batched_splice_features_kernel_f32,
        batched_shift_feats_kernel_f32,
        batched_stash_feats_kernel_f32,
        batched_update_linear_quadratic_kernel_f32,
        batched_compute_linear_term_kernel_f32,
        batched_convert_sp_to_dense_kernel_f32,
        batched_sum_posteriors_kernel_f32,
        batched_initialize_channels_kernel_f32,
        batched_apply_and_update_stash_kernel_f32,
    )

    # Helper: make a minimal 1-lane LaneDesc tensor
    def make_lanes(channel=0, num_chunk_frames=8, current_frame=0, last=1):
        t = torch.zeros(7, dtype=torch.int32, device="cuda")
        t[0] = channel; t[3] = num_chunk_frames; t[4] = current_frame; t[5] = last
        return t

    # -----------------------------------------------------------------------
    # 1. square_matrix  BLOCK_M=32, BLOCK_N=32
    # -----------------------------------------------------------------------
    NL, CF, NC = 2, 8, 16
    feats_sm  = torch.randn(NL, CF, NC, device="cuda")
    feats_sq_sm = torch.zeros_like(feats_sm)
    batched_square_matrix_kernel_f32[(1, 1, NL)](
        feats_sm.reshape(-1), NC, CF*NC,
        feats_sq_sm.reshape(-1), NC, CF*NC,
        CF, NC, NL,
        BLOCK_M=32, BLOCK_N=32,
    )
    torch.cuda.synchronize()
    ptx_sm, kname_sm, nth_sm = extract_ptx(batched_square_matrix_kernel_f32)
    print(f"[AOT] square_matrix: kernel={kname_sm}, threads={nth_sm}")

    # -----------------------------------------------------------------------
    # 2. zero_invalid_posteriors  BLOCK_M=32, BLOCK_N=32
    # -----------------------------------------------------------------------
    NL2, CS, NG = 2, 8, 16
    lanes_z = torch.zeros(NL2 * 7, dtype=torch.int32, device="cuda")
    lanes_z[3] = CS; lanes_z[5] = 1
    lanes_z[7+3] = CS; lanes_z[7+5] = 1
    post_z = torch.randn(NL2, CS, NG, device="cuda")
    batched_zero_invalid_posteriors_kernel_f32[(1, 1, NL2)](
        lanes_z, post_z.reshape(-1), NG, CS*NG,
        CS, NG, 2, NL2,
        BLOCK_M=32, BLOCK_N=32,
    )
    torch.cuda.synchronize()
    ptx_z, kname_z, nth_z = extract_ptx(batched_zero_invalid_posteriors_kernel_f32)
    print(f"[AOT] zero_invalid_posteriors: kernel={kname_z}, threads={nth_z}")

    # -----------------------------------------------------------------------
    # 3. splice_features  BLOCK_C=32
    # -----------------------------------------------------------------------
    NL3, CS3, FD3, LEFT3, RIGHT3 = 2, 6, 4, 1, 1
    ssize3 = LEFT3 + RIGHT3; size3 = ssize3 + 1
    lanes_sp = torch.zeros(NL3 * 7, dtype=torch.int32, device="cuda")
    for li in range(NL3):
        lanes_sp[li*7+0] = li; lanes_sp[li*7+3] = CS3; lanes_sp[li*7+5] = 1
    fi = torch.randn(NL3, CS3, FD3, device="cuda")
    fs = torch.zeros(NL3, ssize3, FD3, device="cuda")
    fo = torch.zeros(NL3, CS3, size3*FD3, device="cuda")
    batched_splice_features_kernel_f32[(CS3, NL3)](
        lanes_sp,
        fi.reshape(-1), FD3, CS3*FD3,
        fs.reshape(-1), FD3, ssize3*FD3,
        fo.reshape(-1), size3*FD3, CS3*size3*FD3,
        CS3, FD3, LEFT3, RIGHT3, NL3,
        BLOCK_C=32,
    )
    torch.cuda.synchronize()
    ptx_sp, kname_sp, nth_sp = extract_ptx(batched_splice_features_kernel_f32)
    print(f"[AOT] splice_features: kernel={kname_sp}, threads={nth_sp}")

    # -----------------------------------------------------------------------
    # 4. shift_feats  BLOCK_C=32
    # -----------------------------------------------------------------------
    NL4, CS4, FD4, SSIZE4 = 2, 6, 8, 4
    lanes_sh = torch.zeros(NL4 * 7, dtype=torch.int32, device="cuda")
    lanes_sh[0+0] = 0; lanes_sh[0+3] = 2   # num_chunk_frames < ssize -> shift
    lanes_sh[7+0] = 1; lanes_sh[7+3] = 6   # num_chunk_frames >= ssize -> no shift
    feats_sh = torch.randn(NL4, CS4, FD4, device="cuda")
    stash_sh = torch.randn(NL4, SSIZE4, FD4, device="cuda")
    batched_shift_feats_kernel_f32[(NL4, SSIZE4)](
        lanes_sh,
        stash_sh.clone().reshape(-1), FD4, SSIZE4*FD4,
        stash_sh.reshape(-1), SSIZE4, FD4, SSIZE4*FD4,
        CS4, FD4, NL4,
        BLOCK_C=32,
    )
    torch.cuda.synchronize()
    ptx_sh, kname_sh, nth_sh = extract_ptx(batched_shift_feats_kernel_f32)
    print(f"[AOT] shift_feats: kernel={kname_sh}, threads={nth_sh}")

    # -----------------------------------------------------------------------
    # 5. stash_feats  BLOCK_C=32
    # -----------------------------------------------------------------------
    NL5, CS5, FD5, SSIZE5 = 2, 8, 6, 4
    lanes_stf = torch.zeros(NL5 * 7, dtype=torch.int32, device="cuda")
    for li in range(NL5):
        lanes_stf[li*7+0] = li; lanes_stf[li*7+3] = CS5
    feats_stf = torch.randn(NL5, CS5, FD5, device="cuda")
    stash_stf = torch.randn(NL5, SSIZE5, FD5, device="cuda")
    batched_stash_feats_kernel_f32[(SSIZE5, NL5)](
        lanes_stf,
        feats_stf.reshape(-1), FD5, CS5*FD5,
        stash_stf.reshape(-1), SSIZE5, FD5, SSIZE5*FD5,
        CS5, FD5, NL5,
        BLOCK_C=32,
    )
    torch.cuda.synchronize()
    ptx_stf, kname_stf, nth_stf = extract_ptx(batched_stash_feats_kernel_f32)
    print(f"[AOT] stash_feats: kernel={kname_stf}, threads={nth_stf}")

    # -----------------------------------------------------------------------
    # 6. update_linear_quadratic  BLOCK_D=128
    # -----------------------------------------------------------------------
    NL6, ID6 = 2, 8
    lanes_ulq = torch.zeros(NL6 * 7, dtype=torch.int32, device="cuda")
    lanes_ulq[3] = 10; lanes_ulq[7+3] = 8
    quad_ulq = torch.zeros(NL6, ID6, ID6, device="cuda")
    lin_ulq  = torch.zeros(NL6, ID6, device="cuda")
    batched_update_linear_quadratic_kernel_f32[(NL6,)](
        lanes_ulq,
        quad_ulq.reshape(-1), ID6, ID6*ID6,
        lin_ulq.reshape(-1), ID6,
        ID6, 1.0, 1.0, 10, NL6,
        BLOCK_D=128,
    )
    torch.cuda.synchronize()
    ptx_ulq, kname_ulq, nth_ulq = extract_ptx(batched_update_linear_quadratic_kernel_f32)
    print(f"[AOT] update_linear_quadratic: kernel={kname_ulq}, threads={nth_ulq}")

    # -----------------------------------------------------------------------
    # 7. compute_linear_term  BLOCK_C=128, BLOCK_R=16
    # -----------------------------------------------------------------------
    NL7, NG7, FD7, ID7 = 2, 4, 8, 16
    sigma_clt = torch.randn(NG7, FD7, ID7, device="cuda")
    X_clt     = torch.randn(NL7, NG7, FD7, device="cuda")
    lin_clt   = torch.zeros(NL7, ID7, device="cuda")
    batched_compute_linear_term_kernel_f32[(NG7,)](
        sigma_clt.reshape(-1), ID7,
        X_clt.reshape(-1), FD7, NG7*FD7,
        lin_clt.reshape(-1), ID7,
        NG7, FD7, ID7, NL7,
        BLOCK_C=128, BLOCK_R=16,
    )
    torch.cuda.synchronize()
    ptx_clt, kname_clt, nth_clt = extract_ptx(batched_compute_linear_term_kernel_f32)
    print(f"[AOT] compute_linear_term: kernel={kname_clt}, threads={nth_clt}")

    # -----------------------------------------------------------------------
    # 8. convert_sp_to_dense  BLOCK_M=32, BLOCK_N=32
    # -----------------------------------------------------------------------
    NL8, N8 = 2, 8
    sp_size8 = N8 * (N8 + 1) // 2
    lanes_csd = torch.zeros(NL8 * 7, dtype=torch.int32, device="cuda")
    A_sp8 = torch.randn(NL8, sp_size8, device="cuda")
    A8    = torch.zeros(NL8, N8, N8, device="cuda")
    batched_convert_sp_to_dense_kernel_f32[(1, 1, NL8)](
        lanes_csd,
        A_sp8.reshape(-1), sp_size8,
        A8.reshape(-1), N8, N8*N8,
        N8, NL8,
        BLOCK_M=32, BLOCK_N=32,
    )
    torch.cuda.synchronize()
    ptx_csd, kname_csd, nth_csd = extract_ptx(batched_convert_sp_to_dense_kernel_f32)
    print(f"[AOT] convert_sp_to_dense: kernel={kname_csd}, threads={nth_csd}")

    # -----------------------------------------------------------------------
    # 9. sum_posteriors  BLOCK_N=128
    # -----------------------------------------------------------------------
    NL9, CS9, NG9 = 2, 8, 16
    lanes_sp9 = torch.zeros(NL9 * 7, dtype=torch.int32, device="cuda")
    post_sp9  = torch.randn(NL9, CS9, NG9, device="cuda").abs()
    gamma_sp9 = torch.zeros(NL9, NG9, device="cuda")
    batched_sum_posteriors_kernel_f32[(1, NL9)](
        lanes_sp9,
        post_sp9.reshape(-1), NG9, CS9*NG9,
        gamma_sp9.reshape(-1), NG9,
        CS9, NG9, 1.0, NL9,
        BLOCK_N=128,
    )
    torch.cuda.synchronize()
    ptx_sp9, kname_sp9, nth_sp9 = extract_ptx(batched_sum_posteriors_kernel_f32)
    print(f"[AOT] sum_posteriors: kernel={kname_sp9}, threads={nth_sp9}")

    # -----------------------------------------------------------------------
    # 10. initialize_channels  BLOCK_N=32, BLOCK_C=32
    # -----------------------------------------------------------------------
    NL10, NG10, FD10 = 2, 8, 6
    lanes_ic = torch.zeros(NL10 * 7, dtype=torch.int32, device="cuda")
    lanes_ic[0] = 0; lanes_ic[4] = 0   # channel=0, current_frame=0
    lanes_ic[7] = 1; lanes_ic[7+4] = 0  # channel=1, current_frame=0
    gamma_ic = torch.randn(NL10, NG10, device="cuda")
    X_ic     = torch.randn(NL10, NG10, FD10, device="cuda")
    batched_initialize_channels_kernel_f32[(NL10,)](
        lanes_ic,
        gamma_ic.reshape(-1), NG10,
        X_ic.reshape(-1), FD10, NG10*FD10,
        NG10, FD10, NL10,
        BLOCK_N=32, BLOCK_C=32,
    )
    torch.cuda.synchronize()
    ptx_ic, kname_ic, nth_ic = extract_ptx(batched_initialize_channels_kernel_f32)
    print(f"[AOT] initialize_channels: kernel={kname_ic}, threads={nth_ic}")

    # -----------------------------------------------------------------------
    # 11. apply_and_update_stash  BLOCK_N=32, BLOCK_C=32
    # -----------------------------------------------------------------------
    NL11, NG11, FD11 = 2, 8, 6
    lanes_aus = torch.zeros(NL11 * 7, dtype=torch.int32, device="cuda")
    lanes_aus[0] = 0; lanes_aus[7] = 1
    gamma_aus       = torch.randn(NL11, NG11, device="cuda")
    gamma_stash_aus = torch.randn(NL11, NG11, device="cuda")
    X_aus           = torch.randn(NL11, NG11, FD11, device="cuda")
    X_stash_aus     = torch.randn(NL11, NG11, FD11, device="cuda")
    batched_apply_and_update_stash_kernel_f32[(NL11,)](
        lanes_aus,
        gamma_aus.reshape(-1), gamma_stash_aus.reshape(-1), NG11,
        X_aus.reshape(-1), FD11, NG11*FD11,
        X_stash_aus.reshape(-1), FD11, NG11*FD11,
        NG11, FD11, NL11,
        BLOCK_N=32, BLOCK_C=32,
    )
    torch.cuda.synchronize()
    ptx_aus, kname_aus, nth_aus = extract_ptx(batched_apply_and_update_stash_kernel_f32)
    print(f"[AOT] apply_and_update_stash: kernel={kname_aus}, threads={nth_aus}")

    # -----------------------------------------------------------------------
    # Write PTX headers
    # -----------------------------------------------------------------------
    kernels_ptx = [
        ("triton_batched_square_matrix_f32",            "TRITON_BATCHED_SQUARE_MATRIX_F32",            ptx_sm,  kname_sm,  nth_sm),
        ("triton_batched_zero_invalid_posteriors_f32",  "TRITON_BATCHED_ZERO_INVALID_POSTERIORS_F32",  ptx_z,   kname_z,   nth_z),
        ("triton_batched_splice_features_f32",          "TRITON_BATCHED_SPLICE_FEATURES_F32",          ptx_sp,  kname_sp,  nth_sp),
        ("triton_batched_shift_feats_f32",              "TRITON_BATCHED_SHIFT_FEATS_F32",              ptx_sh,  kname_sh,  nth_sh),
        ("triton_batched_stash_feats_f32",              "TRITON_BATCHED_STASH_FEATS_F32",              ptx_stf, kname_stf, nth_stf),
        ("triton_batched_update_linear_quadratic_f32",  "TRITON_BATCHED_UPDATE_LINEAR_QUADRATIC_F32",  ptx_ulq, kname_ulq, nth_ulq),
        ("triton_batched_compute_linear_term_f32",      "TRITON_BATCHED_COMPUTE_LINEAR_TERM_F32",      ptx_clt, kname_clt, nth_clt),
        ("triton_batched_convert_sp_to_dense_f32",      "TRITON_BATCHED_CONVERT_SP_TO_DENSE_F32",      ptx_csd, kname_csd, nth_csd),
        ("triton_batched_sum_posteriors_f32",            "TRITON_BATCHED_SUM_POSTERIORS_F32",            ptx_sp9, kname_sp9, nth_sp9),
        ("triton_batched_initialize_channels_f32",      "TRITON_BATCHED_INITIALIZE_CHANNELS_F32",      ptx_ic,  kname_ic,  nth_ic),
        ("triton_batched_apply_and_update_stash_f32",   "TRITON_BATCHED_APPLY_AND_UPDATE_STASH_F32",   ptx_aus, kname_aus, nth_aus),
    ]

    for fn_name, macro, ptx, kname, nth in kernels_ptx:
        write_ptx_h(OUTPUT_DIR / f"{fn_name}_ptx.h", macro, kname, ptx, sm, nth)

    # -----------------------------------------------------------------------
    # Combined C header
    # -----------------------------------------------------------------------
    (OUTPUT_DIR / "triton_batched_ivector.h").write_text("""\
// AUTO-GENERATED -- DO NOT EDIT
// C/C++ callable interface for Triton batched i-vector extraction kernels.
//
// Original CUDA: src/cudafeat/feature-online-batched-ivector-cuda-kernels.cu
//
// Dispatch guard: #if defined(HAVE_TRITON_BATCHED_IVECTOR)
//
// LaneDesc is passed as const int32_t* (flat int32 array, 7 ints per lane):
//   [lane*7+0] = channel
//   [lane*7+1] = num_chunk_samples
//   [lane*7+2] = current_sample
//   [lane*7+3] = num_chunk_frames
//   [lane*7+4] = current_frame
//   [lane*7+5] = last
//   [lane*7+6] = first
//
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

void triton_batched_square_matrix_f32_init(void);
void triton_batched_square_matrix_f32(
    const float* feats, int ldf, int stridef,
    float* feats_sq, int lds, int strides,
    int chunk_frames, int num_cols, int num_lanes,
    CUstream stream);

void triton_batched_zero_invalid_posteriors_f32_init(void);
void triton_batched_zero_invalid_posteriors_f32(
    const int32_t* lanes_data,
    float* posteriors, int ldp, int stridep,
    int chunk_size, int num_gauss, int right, int num_lanes,
    CUstream stream);

void triton_batched_splice_features_f32_init(void);
void triton_batched_splice_features_f32(
    const int32_t* lanes_data,
    const float* feats_in, int ldi, int stridei,
    const float* feats_stash, int ldst, int stridest,
    float* feats_out, int ldo, int strideo,
    int chunk_size, int feat_dim, int left, int right, int num_lanes,
    CUstream stream);

void triton_batched_shift_feats_f32_init(void);
void triton_batched_shift_feats_f32(
    const int32_t* lanes_data,
    const float* src_stash, int src_ldstash, int src_strides,
    float* stash, int ssize, int lds, int strides,
    int chunk_size, int feat_dim, int num_lanes,
    CUstream stream);

void triton_batched_stash_feats_f32_init(void);
void triton_batched_stash_feats_f32(
    const int32_t* lanes_data,
    const float* feats, int ldf, int stridef,
    float* stash, int ssize, int lds, int strides,
    int chunk_size, int feat_dim, int num_lanes,
    CUstream stream);

void triton_batched_update_linear_quadratic_f32_init(void);
void triton_batched_update_linear_quadratic_f32(
    const int32_t* lanes_data,
    float* quadratic, int ldq, int strideq,
    float* linear, int stridel,
    int ivector_dim, float prior_offset, float posterior_scale, int max_count,
    int num_lanes,
    CUstream stream);

void triton_batched_compute_linear_term_f32_init(void);
void triton_batched_compute_linear_term_f32(
    const float* sigma, int lds,
    const float* X, int ldx, int stridex,
    float* linear, int stridel,
    int num_gauss, int feat_dim, int ivector_dim, int num_lanes,
    CUstream stream);

void triton_batched_convert_sp_to_dense_f32_init(void);
void triton_batched_convert_sp_to_dense_f32(
    const int32_t* lanes_data,
    const float* A_sp, int strides,
    float* A, int lda, int stridea,
    int n, int num_lanes,
    CUstream stream);

void triton_batched_sum_posteriors_f32_init(void);
void triton_batched_sum_posteriors_f32(
    const int32_t* lanes_data,
    const float* posteriors, int ldp, int stridep,
    float* gamma, int strideg,
    int chunk_size, int num_gauss, float post_scale, int num_lanes,
    CUstream stream);

void triton_batched_initialize_channels_f32_init(void);
void triton_batched_initialize_channels_f32(
    const int32_t* lanes_data,
    float* gamma, int strideg,
    float* X, int ldx, int stridex,
    int num_gauss, int feat_dim, int num_lanes,
    CUstream stream);

void triton_batched_apply_and_update_stash_f32_init(void);
void triton_batched_apply_and_update_stash_f32(
    const int32_t* lanes_data,
    float* gamma, float* gamma_stash, int strideg,
    float* X, int ldx, int stridex,
    float* X_stash, int lds, int strides,
    int num_gauss, int feat_dim, int num_lanes,
    CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif
""")
    print(f"[AOT] Written: {OUTPUT_DIR}/triton_batched_ivector.h")

    # -----------------------------------------------------------------------
    # Combined .cc launcher
    # -----------------------------------------------------------------------
    includes = "\n".join(
        f'#include "{fn_name}_ptx.h"'
        for fn_name, macro, ptx, kname, nth in kernels_ptx
    )

    launcher_fns = []
    launcher_fns.append(launcher_square_matrix(
        "triton_batched_square_matrix_f32",
        ptx_var("BATCHED_SQUARE_MATRIX_F32"),
        "TRITON_BATCHED_SQUARE_MATRIX_F32_KERNEL_NAME", nth_sm))
    launcher_fns.append(launcher_zero_invalid_posteriors(
        "triton_batched_zero_invalid_posteriors_f32",
        ptx_var("BATCHED_ZERO_INVALID_POSTERIORS_F32"),
        "TRITON_BATCHED_ZERO_INVALID_POSTERIORS_F32_KERNEL_NAME", nth_z))
    launcher_fns.append(launcher_splice_features(
        "triton_batched_splice_features_f32",
        ptx_var("BATCHED_SPLICE_FEATURES_F32"),
        "TRITON_BATCHED_SPLICE_FEATURES_F32_KERNEL_NAME", nth_sp))
    launcher_fns.append(launcher_shift_feats(
        "triton_batched_shift_feats_f32",
        ptx_var("BATCHED_SHIFT_FEATS_F32"),
        "TRITON_BATCHED_SHIFT_FEATS_F32_KERNEL_NAME", nth_sh))
    launcher_fns.append(launcher_stash_feats(
        "triton_batched_stash_feats_f32",
        ptx_var("BATCHED_STASH_FEATS_F32"),
        "TRITON_BATCHED_STASH_FEATS_F32_KERNEL_NAME", nth_stf))
    launcher_fns.append(launcher_update_linear_quadratic(
        "triton_batched_update_linear_quadratic_f32",
        ptx_var("BATCHED_UPDATE_LINEAR_QUADRATIC_F32"),
        "TRITON_BATCHED_UPDATE_LINEAR_QUADRATIC_F32_KERNEL_NAME", nth_ulq))
    launcher_fns.append(launcher_compute_linear_term(
        "triton_batched_compute_linear_term_f32",
        ptx_var("BATCHED_COMPUTE_LINEAR_TERM_F32"),
        "TRITON_BATCHED_COMPUTE_LINEAR_TERM_F32_KERNEL_NAME", nth_clt))
    launcher_fns.append(launcher_convert_sp_to_dense(
        "triton_batched_convert_sp_to_dense_f32",
        ptx_var("BATCHED_CONVERT_SP_TO_DENSE_F32"),
        "TRITON_BATCHED_CONVERT_SP_TO_DENSE_F32_KERNEL_NAME", nth_csd))
    launcher_fns.append(launcher_sum_posteriors(
        "triton_batched_sum_posteriors_f32",
        ptx_var("BATCHED_SUM_POSTERIORS_F32"),
        "TRITON_BATCHED_SUM_POSTERIORS_F32_KERNEL_NAME", nth_sp9))
    launcher_fns.append(launcher_initialize_channels(
        "triton_batched_initialize_channels_f32",
        ptx_var("BATCHED_INITIALIZE_CHANNELS_F32"),
        "TRITON_BATCHED_INITIALIZE_CHANNELS_F32_KERNEL_NAME", nth_ic))
    launcher_fns.append(launcher_apply_and_update_stash(
        "triton_batched_apply_and_update_stash_f32",
        ptx_var("BATCHED_APPLY_AND_UPDATE_STASH_F32"),
        "TRITON_BATCHED_APPLY_AND_UPDATE_STASH_F32_KERNEL_NAME", nth_aus))

    cc_content = f"""\
// AUTO-GENERATED -- DO NOT EDIT
#include "triton_batched_ivector.h"
{includes}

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

{chr(10).join(launcher_fns)}
"""
    (OUTPUT_DIR / "triton_batched_ivector.cc").write_text(cc_content)
    print(f"[AOT] Written: {OUTPUT_DIR}/triton_batched_ivector.cc")
    print("\n[AOT] Done.")


if __name__ == "__main__":
    main()
