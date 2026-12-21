"""
Common utilities for Triton AOT compilation.
All per-kernel compile scripts import from here.
"""

import re
import sys
from pathlib import Path

import torch


def get_triton_version() -> str:
    try:
        import triton
        return triton.__version__
    except Exception:
        return "unknown"


def get_sm() -> int:
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor


def extract_ptx_and_meta(jit_fn, block_kwargs: dict) -> tuple[str, str, int]:
    """
    Trigger JIT compilation of a Triton kernel and extract PTX + metadata.

    Args:
        jit_fn:       A @triton.jit decorated function
        block_kwargs: kwargs containing BLOCK_* constexpr values

    Returns:
        (ptx, kernel_name, num_threads_per_block)
    """
    compiled_kernel = None
    for dev_id, dev_cache in jit_fn.cache.items():
        for key, binary in dev_cache.items():
            compiled_kernel = binary
            break
        if compiled_kernel:
            break

    if compiled_kernel is None:
        raise RuntimeError(
            "Could not find compiled kernel in Triton cache after warm-up launch."
        )

    ptx = None
    if hasattr(compiled_kernel, 'asm') and 'ptx' in compiled_kernel.asm:
        ptx = compiled_kernel.asm['ptx']
    if ptx is None:
        raise RuntimeError(f"No PTX in compiled kernel. attrs: {dir(compiled_kernel)}")

    # Kernel name from PTX
    matches = re.findall(r'\.visible\s+\.entry\s+(\w+)', ptx)
    if not matches:
        matches = re.findall(r'\.entry\s+(\w+)', ptx)
    if not matches:
        raise RuntimeError(f"Cannot find .entry in PTX:\n{ptx[:300]}")
    kernel_name = matches[0]

    # num_warps → threads per block
    num_warps = 4
    if hasattr(compiled_kernel, 'metadata'):
        md = compiled_kernel.metadata
        if hasattr(md, 'num_warps'):
            num_warps = md.num_warps
    num_threads = num_warps * 32

    # Warn if param count is unexpected
    param_count = len(re.findall(r'\.param\s+\.\w+\s+\w+_param_\d+', ptx))

    return ptx, kernel_name, num_threads, param_count


def write_ptx_header(out_path: Path, ptx: str, kernel_name: str,
                     sm: int, num_threads: int, defines: dict):
    """Write PTX embedded as C string literal + #defines."""
    ptx_escaped = ptx.replace("\\", "\\\\").replace('"', '\\"').replace("\n", '\\n"\n    "')

    define_lines = "\n".join(
        f'#define {k}  {v}' for k, v in defines.items()
    )
    content = f"""\
// AUTO-GENERATED -- DO NOT EDIT
// sm={sm}, threads_per_block={num_threads}
#pragma once

{define_lines}

static const char* k{kernel_name.replace('_kernel', '').title().replace('_','')}PTX =
    "{ptx_escaped}";
"""
    out_path.write_text(content)
    print(f"[AOT] Written PTX header: {out_path}")


def write_c_header(out_path: Path, fn_declarations: list[str], description: str):
    """Write a clean C/C++ header with function declarations.

    The header is platform-neutral: on NVIDIA it pulls in <cuda.h> for the
    real CUstream, and on other platforms (Ascend, Cambricon, ...) falls
    back to `typedef void* CUstream` so the same symbols can be satisfied
    by platform-specific libtriton_*.so at link time.
    """
    decls = "\n\n".join(fn_declarations)
    content = f"""\
// AUTO-GENERATED -- DO NOT EDIT
// {description}
#pragma once

// Platform-neutral CUstream: on NVIDIA <cuda.h> supplies the real type;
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

{decls}

#ifdef __cplusplus
}}  // extern "C"
#endif

#endif  // HAVE_CUDA
"""
    out_path.write_text(content)
    print(f"[AOT] Written C header: {out_path}")


def write_cc_launcher(out_path: Path, ptx_header: str, kernel_name: str,
                      fn_name: str, params_c: list[tuple[str, str]],
                      launch_args: list[str], grid_expr: str,
                      num_threads_define: str):
    """
    Write a C++ launcher using CUDA Driver API.

    Args:
        ptx_header:        filename of the PTX header to #include
        kernel_name:       PTX entry function name
        fn_name:           public C function name
        params_c:          list of (type, name) for function params
        launch_args:       list of arg names to pass (must match PTX param order)
        grid_expr:         C expression for (grid_x, grid_y, grid_z)
        num_threads_define: macro name for threads-per-block
    """
    param_str = ",\n    ".join(f"{t} {n}" for t, n in params_c)
    args_ptrs = "\n  ".join(f"void* _a{i} = (void*)&{a};" for i, a in enumerate(launch_args))
    args_array = ", ".join(f"_a{i}" for i in range(len(launch_args)))
    grid_x, grid_y, grid_z = grid_expr

    static_prefix = fn_name.upper().replace("TRITON_", "TRITON_")

    content = f"""\
// AUTO-GENERATED -- DO NOT EDIT
#if HAVE_CUDA
#include "{ptx_header}"
#include "{out_path.stem}.h"

#include <cuda.h>
#include <cstdio>
#include <mutex>

static CUmodule   g_{fn_name}_module   = nullptr;
static CUfunction g_{fn_name}_function = nullptr;
static std::once_flag g_{fn_name}_once;

#define _TRITON_CU_CHECK(call) \\
  do {{ CUresult _r = (call); \\
    if (_r != CUDA_SUCCESS) {{ \\
      const char* _e = nullptr; cuGetErrorString(_r, &_e); \\
      fprintf(stderr, "[triton] CUDA Driver error %d: %s at %s:%d\\n", \\
              (int)_r, _e ? _e : "?", __FILE__, __LINE__); abort(); }} \\
  }} while (0)

extern "C" void {fn_name}_init(void) {{
  std::call_once(g_{fn_name}_once, []() {{
    _TRITON_CU_CHECK(cuInit(0));
    _TRITON_CU_CHECK(cuModuleLoadData(&g_{fn_name}_module, k{kernel_name.replace('_kernel','').title().replace('_','')}PTX));
    _TRITON_CU_CHECK(cuModuleGetFunction(&g_{fn_name}_function, g_{fn_name}_module, "{kernel_name}"));
  }});
}}

extern "C" void {fn_name}(
    {param_str})
{{
  {fn_name}_init();
  {args_ptrs}
  void* _args[] = {{ {args_array} }};
  unsigned int _gx = (unsigned int)({grid_x});
  unsigned int _gy = (unsigned int)({grid_y});
  unsigned int _gz = (unsigned int)({grid_z});
  _TRITON_CU_CHECK(cuLaunchKernel(g_{fn_name}_function,
    _gx, _gy, _gz, {num_threads_define}, 1, 1, 0, stream, _args, nullptr));
}}
#endif  // HAVE_CUDA
"""
    out_path.write_text(content)
    print(f"[AOT] Written C++ launcher: {out_path}")
