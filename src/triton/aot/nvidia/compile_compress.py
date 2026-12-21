#!/usr/bin/env python3
"""
AOT (Ahead-of-Time) compiler for compress Triton kernels (A6).

Compiles 4 JIT kernels → 13 typed C functions:
  compress_uint8_sign_kernel       → triton_compress_uint8_sign        (1)
  compress_bounds_check_kernel     → triton_compress_bounds_check_{int8,uint8,int16,uint16} (4)
  compress_no_bounds_check_kernel  → triton_compress_no_bounds_check_{int8,uint8,int16,uint16} (4)
  uncompress_kernel                → triton_uncompress_{int8,uint8,int16,uint16} (4)

Typed entry points use the integer type name in place of the _f32 suffix.

DTYPE codes (tl.constexpr):
  0 = int8, 1 = uint8, 2 = int16, 3 = uint16

Grid strategy: 2D tiled, BLOCK_R=8, BLOCK_C=32
  grid = (ceil(rows / 8), ceil(cols / 32))
  In C launcher: grid_x = (rows + 7) / 8, grid_y = (cols + 31) / 32

Generated files in generated/cudamatrix/:
  triton_compress.h   -- combined C header for all 13 kernels
  triton_compress.cc  -- combined C++ launchers
  triton_compress_<fn>_ptx.h per kernel

Usage:
  python aot/compile_compress.py [--sm SM]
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

BLOCK_R = 8
BLOCK_C = 32

# DTYPE code → (torch dtype, C type string, C type short)
DTYPE_MAP = {
    0: (torch.int8,  "int8_t",   "int8"),
    1: (torch.uint8, "uint8_t",  "uint8"),
    2: (torch.int16, "int16_t",  "int16"),
    3: (torch.int16, "uint16_t", "uint16"),  # torch int16 used for uint16 (same size)
}


def get_sm(args_sm):
    if args_sm:
        return args_sm
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor


def extract_ptx(jit_fn):
    """Extract PTX from the first cache entry of a JIT function."""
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


def clear_cache(jit_fn):
    """Clear the Triton JIT cache to allow fresh specialization extraction."""
    try:
        jit_fn.cache.clear()
    except Exception:
        jit_fn.cache = {}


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
// Combined C/C++ header for Triton compress kernels (A6).
// Type naming exception: no _f32 suffix; integer type names used directly.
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


def write_combined_launcher(out_path: Path, ptx_includes: list, launchers: list):
    incs = "\n".join(f'#include "{p}"' for p in ptx_includes)
    body = "\n\n".join(launchers)
    content = f"""\
// AUTO-GENERATED -- DO NOT EDIT
// Combined C++ launchers for Triton compress kernels (A6).
#include "triton_compress.h"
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

    from kernels.cudamatrix.compress import (
        compress_uint8_sign_kernel,
        compress_bounds_check_kernel,
        compress_no_bounds_check_kernel,
        uncompress_kernel,
    )

    # ------------------------------------------------------------------
    # Warm-up data (small enough to compile quickly)
    # ------------------------------------------------------------------
    rows, cols = 8, 16
    src_f = torch.randn(rows, cols, dtype=torch.float32, device="cuda")
    dest_uint8 = torch.zeros(rows, cols, dtype=torch.uint8, device="cuda")
    dest_int8  = torch.zeros(rows, cols, dtype=torch.int8, device="cuda")
    dest_int16 = torch.zeros(rows, cols, dtype=torch.int16, device="cuda")  # used for both int16 and uint16
    dest_f  = torch.zeros(rows, cols, dtype=torch.float32, device="cuda")
    inv_scale = 1.0
    scale = 1.0

    grid_2d = (1, 1)  # minimal grid for warm-up (BLOCK_R=8 >= rows=8, BLOCK_C=32 >= cols=16)

    results = {}  # fn_name → (ptx, kernel_name, num_threads, shared)

    # ------------------------------------------------------------------
    # 1. compress_uint8_sign  (no DTYPE constexpr)
    # ------------------------------------------------------------------
    clear_cache(compress_uint8_sign_kernel)
    compress_uint8_sign_kernel[grid_2d](
        src_f.flatten(), rows, cols, cols, dest_uint8.flatten(), cols,
        BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
    torch.cuda.synchronize()
    ptx, kname, nth, shared = extract_ptx(compress_uint8_sign_kernel)
    results["triton_compress_uint8_sign"] = (ptx, kname, nth, shared)
    print(f"[AOT] triton_compress_uint8_sign: kernel={kname}, threads={nth}")

    # ------------------------------------------------------------------
    # 2–5. compress_bounds_check  (DTYPE = 0,1,2,3)
    # ------------------------------------------------------------------
    for dtype_code, (th_dtype, c_type, short_name) in DTYPE_MAP.items():
        fn_name = f"triton_compress_bounds_check_{short_name}"
        dest_t = dest_int8 if dtype_code == 0 else (dest_uint8 if dtype_code == 1 else dest_int16)
        clear_cache(compress_bounds_check_kernel)
        compress_bounds_check_kernel[grid_2d](
            src_f.flatten(), rows, cols, cols, dest_t.flatten(), cols, inv_scale,
            DTYPE=dtype_code, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        torch.cuda.synchronize()
        ptx, kname, nth, shared = extract_ptx(compress_bounds_check_kernel)
        results[fn_name] = (ptx, kname, nth, shared)
        print(f"[AOT] {fn_name}: kernel={kname}, threads={nth}")

    # ------------------------------------------------------------------
    # 6–9. compress_no_bounds_check  (DTYPE = 0,1,2,3)
    # ------------------------------------------------------------------
    for dtype_code, (th_dtype, c_type, short_name) in DTYPE_MAP.items():
        fn_name = f"triton_compress_no_bounds_check_{short_name}"
        dest_t = dest_int8 if dtype_code == 0 else (dest_uint8 if dtype_code == 1 else dest_int16)
        clear_cache(compress_no_bounds_check_kernel)
        compress_no_bounds_check_kernel[grid_2d](
            src_f.flatten(), rows, cols, cols, dest_t.flatten(), cols, inv_scale,
            DTYPE=dtype_code, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        torch.cuda.synchronize()
        ptx, kname, nth, shared = extract_ptx(compress_no_bounds_check_kernel)
        results[fn_name] = (ptx, kname, nth, shared)
        print(f"[AOT] {fn_name}: kernel={kname}, threads={nth}")

    # ------------------------------------------------------------------
    # 10–13. uncompress  (DTYPE = 0,1,2,3)
    # ------------------------------------------------------------------
    for dtype_code, (th_dtype, c_type, short_name) in DTYPE_MAP.items():
        fn_name = f"triton_uncompress_{short_name}"
        src_t = dest_int8 if dtype_code == 0 else (dest_uint8 if dtype_code == 1 else dest_int16)
        clear_cache(uncompress_kernel)
        uncompress_kernel[grid_2d](
            dest_f.flatten(), rows, cols, cols, src_t.flatten(), cols, scale,
            DTYPE=dtype_code, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        torch.cuda.synchronize()
        ptx, kname, nth, shared = extract_ptx(uncompress_kernel)
        results[fn_name] = (ptx, kname, nth, shared)
        print(f"[AOT] {fn_name}: kernel={kname}, threads={nth}")

    # ------------------------------------------------------------------
    # Build kernel specs for header/launcher generation
    # ------------------------------------------------------------------
    # Grid for 2D tiled compress/uncompress: BLOCK_R=8, BLOCK_C=32
    GRID_2D = ("(rows + 7) / 8", "(cols + 31) / 32", "1")

    specs = [
        # 1. compress_uint8_sign
        # JIT: src_ptr, rows, cols, src_stride, dest_ptr, dest_stride, BLOCK_R, BLOCK_C
        {
            "fn": "triton_compress_uint8_sign",
            "params": [
                ("const float*",  "src"),
                ("int",           "rows"),
                ("int",           "cols"),
                ("int",           "src_stride"),
                ("uint8_t*",      "dest"),
                ("int",           "dest_stride"),
            ],
            "args": ["src", "rows", "cols", "src_stride", "dest", "dest_stride"],
            "decl": ("void triton_compress_uint8_sign_init(void);\n"
                     "// dest[i,j] = (src[i,j] > 0) ? 1 : 0  (uint8 binary sign compression)\n"
                     "void triton_compress_uint8_sign(\n"
                     "    const float* src, int rows, int cols, int src_stride,\n"
                     "    uint8_t* dest, int dest_stride, CUstream stream);"),
            "grid": GRID_2D,
        },
    ]

    # 2–5. compress_bounds_check per type
    for dtype_code, (th_dtype, c_type, short_name) in DTYPE_MAP.items():
        fn = f"triton_compress_bounds_check_{short_name}"
        specs.append({
            "fn": fn,
            "params": [
                ("const float*", "src"),
                ("int",          "rows"),
                ("int",          "cols"),
                ("int",          "src_stride"),
                (f"{c_type}*",   "dest"),
                ("int",          "dest_stride"),
                ("float",        "inv_scale"),
            ],
            "args": ["src", "rows", "cols", "src_stride", "dest", "dest_stride", "inv_scale"],
            "decl": (f"void {fn}_init(void);\n"
                     f"// dest[i,j] = clamp(round(src[i,j]*inv_scale), [{DTYPE_INFO_STR[dtype_code]}]) as {c_type}\n"
                     f"void {fn}(\n"
                     f"    const float* src, int rows, int cols, int src_stride,\n"
                     f"    {c_type}* dest, int dest_stride, float inv_scale, CUstream stream);"),
            "grid": GRID_2D,
        })

    # 6–9. compress_no_bounds_check per type
    for dtype_code, (th_dtype, c_type, short_name) in DTYPE_MAP.items():
        fn = f"triton_compress_no_bounds_check_{short_name}"
        specs.append({
            "fn": fn,
            "params": [
                ("const float*", "src"),
                ("int",          "rows"),
                ("int",          "cols"),
                ("int",          "src_stride"),
                (f"{c_type}*",   "dest"),
                ("int",          "dest_stride"),
                ("float",        "inv_scale"),
            ],
            "args": ["src", "rows", "cols", "src_stride", "dest", "dest_stride", "inv_scale"],
            "decl": (f"void {fn}_init(void);\n"
                     f"// dest[i,j] = ({c_type}) round(src[i,j]*inv_scale)  (no bounds check)\n"
                     f"void {fn}(\n"
                     f"    const float* src, int rows, int cols, int src_stride,\n"
                     f"    {c_type}* dest, int dest_stride, float inv_scale, CUstream stream);"),
            "grid": GRID_2D,
        })

    # 10–13. uncompress per type
    for dtype_code, (th_dtype, c_type, short_name) in DTYPE_MAP.items():
        fn = f"triton_uncompress_{short_name}"
        specs.append({
            "fn": fn,
            "params": [
                ("float*",           "dest"),
                ("int",              "rows"),
                ("int",              "cols"),
                ("int",              "dest_stride"),
                (f"const {c_type}*", "src"),
                ("int",              "src_stride"),
                ("float",            "scale"),
            ],
            "args": ["dest", "rows", "cols", "dest_stride", "src", "src_stride", "scale"],
            "decl": (f"void {fn}_init(void);\n"
                     f"// dest[i,j] = float(src[i,j]) * scale  ({c_type} -> float)\n"
                     f"void {fn}(\n"
                     f"    float* dest, int rows, int cols, int dest_stride,\n"
                     f"    const {c_type}* src, int src_stride, float scale, CUstream stream);"),
            "grid": GRID_2D,
        })

    # ------------------------------------------------------------------
    # Generate files
    # ------------------------------------------------------------------
    ptx_includes    = []
    fn_declarations = []
    launcher_bodies = []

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

    write_combined_header(OUTPUT_DIR / "triton_compress.h", fn_declarations)
    write_combined_launcher(OUTPUT_DIR / "triton_compress.cc",
                            ptx_includes, launcher_bodies)

    print(f"\n[AOT] compress: {len(specs)} kernel variants compiled successfully.")


# Pre-built dtype info strings for declarations
DTYPE_INFO_STR = {
    0: "-128, 127",
    1: "0, 255",
    2: "-32768, 32767",
    3: "0, 65535",
}

if __name__ == "__main__":
    main()
