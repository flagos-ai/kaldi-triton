#!/usr/bin/env python3
"""AOT compiler for cudamatrix/copy_ops on the MTT MUSA platform."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TRITON_ROOT = Path(__file__).resolve().parents[2]
ROOT = TRITON_ROOT
sys.path.insert(0, str(TRITON_ROOT))

import triton
from triton.backends import backends
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource

from kernels.cudamatrix.copy_ops import (
    add_cols_kernel_f32,
    add_rows_kernel_f32,
    copy_col_from_mat_df_f64_kernel,
    copy_col_from_mat_df_kernel,
    copy_col_from_mat_fd_kernel,
    copy_cols_kernel_f32,
    copy_from_sp_kernel_f32,
    copy_from_tp_kernel_f32,
    copy_from_tp_trans_kernel_f32,
    copy_low_upp_kernel_f32,
    copy_rows_from_vec_kernel_f32,
    copy_rows_kernel_f32,
    copy_upp_low_kernel_f32,
    set_zero_above_diag_kernel_f32,
    take_lower_kernel_f32,
    take_mean_kernel_f32,
    take_upper_kernel_f32,
)

try:
    from triton.compiler.compiler import AttrsDescriptor
except Exception:  # pragma: no cover - Triton version dependent
    AttrsDescriptor = None


OUTPUT_DIR = ROOT / "generated" / "cudamatrix"
DEFAULT_ARCH = 31
DEFAULT_BLOCK = 16
DEFAULT_BLOCK_M = 16
DEFAULT_BLOCK_N = 16
DEFAULT_BLOCK_COL = 256


@dataclass(frozen=True)
class KernelSpec:
    c_name: str
    jit_fn: Any
    signature: dict[str, str]
    constants: dict[str, int]
    ptr_indices: tuple[int, ...]
    params: tuple[tuple[str, str], ...]
    args: tuple[str, ...]
    grid: tuple[str, str, str]
    decl: str

    @property
    def kernel_name(self) -> str:
        return self.c_name.removeprefix("triton_")

    @property
    def macro(self) -> str:
        return self.c_name.upper()

    @property
    def symbol(self) -> str:
        return "".join(part.title() for part in self.c_name.removeprefix("triton_").split("_"))


def _attrs_descriptor(ptr_indices: tuple[int, ...]):
    if AttrsDescriptor is None:
        return None
    if hasattr(AttrsDescriptor, "from_hints"):
        return AttrsDescriptor.from_hints({idx: 16 for idx in ptr_indices})
    return AttrsDescriptor(divisible_by_16=set(ptr_indices), equal_to_1=set())


def build_kernel_specs(block: int, block_m: int, block_n: int, block_col: int) -> tuple[KernelSpec, ...]:
    tri_params = (
        ("float*", "A"),
        ("int", "rows"),
        ("int", "stride"),
    )
    tri_args = ("A", "rows", "stride")
    sp_tp_params = (
        ("const float*", "x"),
        ("float*", "y"),
        ("int", "rows"),
        ("int", "cols"),
        ("int", "stride"),
    )
    sp_tp_args = ("x", "y", "rows", "cols", "stride")
    rows_from_vec_params = (
        ("float*", "mat"),
        ("const float*", "v"),
        ("int", "rows"),
        ("int", "cols"),
        ("int", "stride"),
    )
    rows_from_vec_args = ("mat", "v", "rows", "cols", "stride")
    zero_diag_params = (
        ("float*", "mat"),
        ("int", "rows"),
        ("int", "cols"),
        ("int", "stride"),
    )
    zero_diag_args = ("mat", "rows", "cols", "stride")
    take_params = (
        ("const float*", "x"),
        ("float*", "y"),
        ("int", "rows"),
        ("int", "stride"),
    )
    take_args = ("x", "y", "rows", "stride")
    copy_tp_params = (
        ("float*", "A"),
        ("const float*", "B"),
        ("int", "rows"),
        ("int", "cols"),
        ("int", "stride"),
    )
    copy_tp_args = ("A", "B", "rows", "cols", "stride")
    copy_col_f32_params = (
        ("float*", "v"),
        ("const float*", "mat"),
        ("int", "col"),
        ("int", "mat_stride"),
        ("int", "dim"),
    )
    copy_col_f32_args = ("v", "mat", "col", "mat_stride", "dim")
    copy_col_f64_params = (
        ("double*", "v"),
        ("const float*", "mat"),
        ("int", "col"),
        ("int", "mat_stride"),
        ("int", "dim"),
    )
    copy_col_f64_args = ("v", "mat", "col", "mat_stride", "dim")
    copy_index_params = (
        ("float*", "dst"),
        ("const float*", "src"),
        ("const int32_t*", "reorder"),
        ("int", "dst_rows"),
        ("int", "dst_cols"),
        ("int", "dst_stride"),
        ("int", "src_stride"),
    )
    copy_index_args = ("dst", "src", "reorder", "dst_rows", "dst_cols", "dst_stride", "src_stride")
    add_rows_params = (
        ("float*", "dst"),
        ("const float*", "src"),
        ("const int32_t*", "reorder"),
        ("float", "alpha"),
        ("int", "dst_rows"),
        ("int", "dst_cols"),
        ("int", "dst_stride"),
        ("int", "src_stride"),
    )
    add_rows_args = ("dst", "src", "reorder", "alpha", "dst_rows", "dst_cols", "dst_stride", "src_stride")

    return (
        KernelSpec(
            "triton_copy_low_upp_f32",
            copy_low_upp_kernel_f32,
            {"A_ptr": "*fp32", "rows": "i32", "stride": "i32", "BLOCK": "constexpr"},
            {"BLOCK": block},
            (0,),
            tri_params,
            tri_args,
            (f"(rows + {block} - 1) / {block}", f"(rows + {block} - 1) / {block}", "1"),
            "void triton_copy_low_upp_f32_init(void);\n"
            "void triton_copy_low_upp_f32(float* A, int rows, int stride, CUstream stream);",
        ),
        KernelSpec(
            "triton_copy_upp_low_f32",
            copy_upp_low_kernel_f32,
            {"A_ptr": "*fp32", "rows": "i32", "stride": "i32", "BLOCK": "constexpr"},
            {"BLOCK": block},
            (0,),
            tri_params,
            tri_args,
            (f"(rows + {block} - 1) / {block}", f"(rows + {block} - 1) / {block}", "1"),
            "void triton_copy_upp_low_f32_init(void);\n"
            "void triton_copy_upp_low_f32(float* A, int rows, int stride, CUstream stream);",
        ),
        KernelSpec(
            "triton_copy_from_sp_f32",
            copy_from_sp_kernel_f32,
            {"x_ptr": "*fp32", "y_ptr": "*fp32", "rows": "i32", "cols": "i32", "stride": "i32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr"},
            {"BLOCK_M": block_m, "BLOCK_N": block_n},
            (0, 1),
            sp_tp_params,
            sp_tp_args,
            (f"(rows + {block_m} - 1) / {block_m}", f"(cols + {block_n} - 1) / {block_n}", "1"),
            "void triton_copy_from_sp_f32_init(void);\n"
            "void triton_copy_from_sp_f32(const float* x, float* y,\n"
            "                             int rows, int cols, int stride, CUstream stream);",
        ),
        KernelSpec(
            "triton_copy_rows_from_vec_f32",
            copy_rows_from_vec_kernel_f32,
            {"mat_ptr": "*fp32", "v_ptr": "*fp32", "rows": "i32", "cols": "i32", "stride": "i32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr"},
            {"BLOCK_M": block_m, "BLOCK_N": block_n},
            (0, 1),
            rows_from_vec_params,
            rows_from_vec_args,
            (f"(rows + {block_m} - 1) / {block_m}", f"(cols + {block_n} - 1) / {block_n}", "1"),
            "void triton_copy_rows_from_vec_f32_init(void);\n"
            "void triton_copy_rows_from_vec_f32(float* mat, const float* v,\n"
            "                                    int rows, int cols, int stride, CUstream stream);",
        ),
        KernelSpec(
            "triton_set_zero_above_diag_f32",
            set_zero_above_diag_kernel_f32,
            {"mat_ptr": "*fp32", "rows": "i32", "cols": "i32", "stride": "i32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr"},
            {"BLOCK_M": block_m, "BLOCK_N": block_n},
            (0,),
            zero_diag_params,
            zero_diag_args,
            (f"(rows + {block_m} - 1) / {block_m}", f"(cols + {block_n} - 1) / {block_n}", "1"),
            "void triton_set_zero_above_diag_f32_init(void);\n"
            "void triton_set_zero_above_diag_f32(float* mat,\n"
            "                                     int rows, int cols, int stride, CUstream stream);",
        ),
        KernelSpec(
            "triton_take_lower_f32",
            take_lower_kernel_f32,
            {"x_ptr": "*fp32", "y_ptr": "*fp32", "rows": "i32", "stride": "i32", "BLOCK": "constexpr"},
            {"BLOCK": block},
            (0, 1),
            take_params,
            take_args,
            (f"(rows + {block} - 1) / {block}", f"(rows + {block} - 1) / {block}", "1"),
            "void triton_take_lower_f32_init(void);\n"
            "void triton_take_lower_f32(const float* x, float* y,\n"
            "                           int rows, int stride, CUstream stream);",
        ),
        KernelSpec(
            "triton_take_upper_f32",
            take_upper_kernel_f32,
            {"x_ptr": "*fp32", "y_ptr": "*fp32", "rows": "i32", "stride": "i32", "BLOCK": "constexpr"},
            {"BLOCK": block},
            (0, 1),
            take_params,
            take_args,
            (f"(rows + {block} - 1) / {block}", f"(rows + {block} - 1) / {block}", "1"),
            "void triton_take_upper_f32_init(void);\n"
            "void triton_take_upper_f32(const float* x, float* y,\n"
            "                           int rows, int stride, CUstream stream);",
        ),
        KernelSpec(
            "triton_take_mean_f32",
            take_mean_kernel_f32,
            {"x_ptr": "*fp32", "y_ptr": "*fp32", "rows": "i32", "stride": "i32", "BLOCK": "constexpr"},
            {"BLOCK": block},
            (0, 1),
            take_params,
            take_args,
            (f"(rows + {block} - 1) / {block}", f"(rows + {block} - 1) / {block}", "1"),
            "void triton_take_mean_f32_init(void);\n"
            "void triton_take_mean_f32(const float* x, float* y,\n"
            "                          int rows, int stride, CUstream stream);",
        ),
        KernelSpec(
            "triton_copy_from_tp_f32",
            copy_from_tp_kernel_f32,
            {"A_ptr": "*fp32", "B_ptr": "*fp32", "rows": "i32", "cols": "i32", "stride": "i32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr"},
            {"BLOCK_M": block_m, "BLOCK_N": block_n},
            (0, 1),
            copy_tp_params,
            copy_tp_args,
            (f"(rows + {block_m} - 1) / {block_m}", f"(cols + {block_n} - 1) / {block_n}", "1"),
            "void triton_copy_from_tp_f32_init(void);\n"
            "void triton_copy_from_tp_f32(float* A, const float* B,\n"
            "                             int rows, int cols, int stride, CUstream stream);",
        ),
        KernelSpec(
            "triton_copy_from_tp_trans_f32",
            copy_from_tp_trans_kernel_f32,
            {"A_ptr": "*fp32", "B_ptr": "*fp32", "rows": "i32", "cols": "i32", "stride": "i32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr"},
            {"BLOCK_M": block_m, "BLOCK_N": block_n},
            (0, 1),
            copy_tp_params,
            copy_tp_args,
            (f"(rows + {block_m} - 1) / {block_m}", f"(cols + {block_n} - 1) / {block_n}", "1"),
            "void triton_copy_from_tp_trans_f32_init(void);\n"
            "void triton_copy_from_tp_trans_f32(float* A, const float* B,\n"
            "                                   int rows, int cols, int stride, CUstream stream);",
        ),
        KernelSpec(
            "triton_copy_col_from_mat_fd_f32",
            copy_col_from_mat_fd_kernel,
            {"v_ptr": "*fp32", "mat_ptr": "*fp32", "col": "i32", "mat_stride": "i32", "dim": "i32", "BLOCK": "constexpr"},
            {"BLOCK": block_col},
            (0, 1),
            copy_col_f32_params,
            copy_col_f32_args,
            (f"(dim + {block_col} - 1) / {block_col}", "1", "1"),
            "void triton_copy_col_from_mat_fd_f32_init(void);\n"
            "void triton_copy_col_from_mat_fd_f32(float* v, const float* mat,\n"
            "                                      int col, int mat_stride, int dim,\n"
            "                                      CUstream stream);",
        ),
        KernelSpec(
            "triton_copy_col_from_mat_df_f32",
            copy_col_from_mat_df_kernel,
            {"v_ptr": "*fp32", "mat_ptr": "*fp32", "col": "i32", "mat_stride": "i32", "dim": "i32", "BLOCK": "constexpr"},
            {"BLOCK": block_col},
            (0, 1),
            copy_col_f32_params,
            copy_col_f32_args,
            (f"(dim + {block_col} - 1) / {block_col}", "1", "1"),
            "void triton_copy_col_from_mat_df_f32_init(void);\n"
            "void triton_copy_col_from_mat_df_f32(float* v, const float* mat,\n"
            "                                      int col, int mat_stride, int dim,\n"
            "                                      CUstream stream);",
        ),
        KernelSpec(
            "triton_copy_col_from_mat_df_f64",
            copy_col_from_mat_df_f64_kernel,
            {"v_ptr": "*fp64", "mat_ptr": "*fp32", "col": "i32", "mat_stride": "i32", "dim": "i32", "BLOCK": "constexpr"},
            {"BLOCK": block_col},
            (0, 1),
            copy_col_f64_params,
            copy_col_f64_args,
            (f"(dim + {block_col} - 1) / {block_col}", "1", "1"),
            "void triton_copy_col_from_mat_df_f64_init(void);\n"
            "void triton_copy_col_from_mat_df_f64(double* v, const float* mat,\n"
            "                                      int col, int mat_stride, int dim,\n"
            "                                      CUstream stream);",
        ),
        KernelSpec(
            "triton_copy_cols_f32",
            copy_cols_kernel_f32,
            {"dst_ptr": "*fp32", "src_ptr": "*fp32", "reorder_ptr": "*i32", "dst_rows": "i32", "dst_cols": "i32", "dst_stride": "i32", "src_stride": "i32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr"},
            {"BLOCK_M": block_m, "BLOCK_N": block_n},
            (0, 1, 2),
            copy_index_params,
            copy_index_args,
            (f"(dst_rows + {block_m} - 1) / {block_m}", f"(dst_cols + {block_n} - 1) / {block_n}", "1"),
            "void triton_copy_cols_f32_init(void);\n"
            "void triton_copy_cols_f32(float* dst, const float* src, const int32_t* reorder,\n"
            "                          int dst_rows, int dst_cols,\n"
            "                          int dst_stride, int src_stride, CUstream stream);",
        ),
        KernelSpec(
            "triton_add_cols_f32",
            add_cols_kernel_f32,
            {"dst_ptr": "*fp32", "src_ptr": "*fp32", "reorder_ptr": "*i32", "dst_rows": "i32", "dst_cols": "i32", "dst_stride": "i32", "src_stride": "i32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr"},
            {"BLOCK_M": block_m, "BLOCK_N": block_n},
            (0, 1, 2),
            copy_index_params,
            copy_index_args,
            (f"(dst_rows + {block_m} - 1) / {block_m}", f"(dst_cols + {block_n} - 1) / {block_n}", "1"),
            "void triton_add_cols_f32_init(void);\n"
            "void triton_add_cols_f32(float* dst, const float* src, const int32_t* reorder,\n"
            "                         int dst_rows, int dst_cols,\n"
            "                         int dst_stride, int src_stride, CUstream stream);",
        ),
        KernelSpec(
            "triton_copy_rows_f32",
            copy_rows_kernel_f32,
            {"dst_ptr": "*fp32", "src_ptr": "*fp32", "reorder_ptr": "*i32", "dst_rows": "i32", "dst_cols": "i32", "dst_stride": "i32", "src_stride": "i32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr"},
            {"BLOCK_M": block_m, "BLOCK_N": block_n},
            (0, 1, 2),
            copy_index_params,
            copy_index_args,
            (f"(dst_rows + {block_m} - 1) / {block_m}", f"(dst_cols + {block_n} - 1) / {block_n}", "1"),
            "void triton_copy_rows_f32_init(void);\n"
            "void triton_copy_rows_f32(float* dst, const float* src, const int32_t* reorder,\n"
            "                          int dst_rows, int dst_cols,\n"
            "                          int dst_stride, int src_stride, CUstream stream);",
        ),
        KernelSpec(
            "triton_add_rows_f32",
            add_rows_kernel_f32,
            {"dst_ptr": "*fp32", "src_ptr": "*fp32", "reorder_ptr": "*i32", "alpha": "fp32", "dst_rows": "i32", "dst_cols": "i32", "dst_stride": "i32", "src_stride": "i32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr"},
            {"BLOCK_M": block_m, "BLOCK_N": block_n},
            (0, 1, 2),
            add_rows_params,
            add_rows_args,
            (f"(dst_rows + {block_m} - 1) / {block_m}", f"(dst_cols + {block_n} - 1) / {block_n}", "1"),
            "void triton_add_rows_f32_init(void);\n"
            "void triton_add_rows_f32(float* dst, const float* src, const int32_t* reorder,\n"
            "                         float alpha,\n"
            "                         int dst_rows, int dst_cols,\n"
            "                         int dst_stride, int src_stride, CUstream stream);",
        ),
    )


def compile_kernel(spec: KernelSpec, arch: int):
    target = GPUTarget("musa", arch, 32)
    backend = backends["mtgpu"].compiler(target)
    options = backend.parse_options(
        {
            "num_warps": 4,
            "num_stages": 0,
            "kernel_name": spec.kernel_name,
            "opt_level": "O1",
        }
    )
    source = ASTSource(fn=spec.jit_fn, signature=spec.signature, constants=spec.constants, attrs=_attrs_descriptor(spec.ptr_indices))
    compiled = triton.compile(source, target=target, options=options.__dict__)
    kernel_name = getattr(compiled.metadata, "name", None)
    if not kernel_name:
        raise RuntimeError(f"{spec.c_name}: Triton metadata did not expose a kernel name")
    mubin = compiled.asm.get("mubin")
    if not isinstance(mubin, (bytes, bytearray)):
        raise RuntimeError(f"{spec.c_name}: Triton compile did not emit mubin; asm keys={sorted(compiled.asm)}")
    num_warps = getattr(compiled.metadata, "num_warps", 4)
    shared_mem = getattr(compiled.metadata, "shared", 0)
    return compiled, bytes(mubin), str(kernel_name), int(num_warps) * 32, int(shared_mem)


def _write_stage_files(spec: KernelSpec, compiled, stage_dir: Path) -> list[str]:
    kernel_stage_dir = stage_dir / spec.kernel_name
    kernel_stage_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for stage_name, payload in compiled.asm.items():
        path = kernel_stage_dir / f"{spec.kernel_name}.{stage_name}"
        if isinstance(payload, bytes):
            path.write_bytes(payload)
        else:
            path.write_text(str(payload), encoding="utf-8")
        written.append(str(path))
    return written


def _write_bytes_header(spec: KernelSpec, mubin: bytes, kernel_name: str, arch: int, num_threads: int) -> Path:
    out_path = OUTPUT_DIR / f"{spec.c_name}_mubin.h"
    chunks = (len(mubin) + 15) // 16
    hex_lines = []
    for idx, offset in enumerate(range(0, len(mubin), 16)):
        chunk = mubin[offset:offset + 16]
        values = ", ".join(f"0x{byte:02x}" for byte in chunk)
        comma = "," if idx < chunks - 1 else ""
        hex_lines.append(f"    {values}{comma}")
    out_path.write_text(
        f"""\
// AUTO-GENERATED by aot/mtt/compile_copy_ops.py -- DO NOT EDIT
// arch={arch}, threads_per_block={num_threads}
// Platform: MTT S5000 (Moore Threads)
// Format: mubin (MUSA binary), loaded via muModuleLoadData
#pragma once

#include <stddef.h>

#define {spec.macro}_KERNEL_NAME  "{kernel_name}"
#define {spec.macro}_ARCH         {arch}
#define {spec.macro}_NUM_THREADS  {num_threads}

static const unsigned char k{spec.symbol}Mubin[] = {{
{chr(10).join(hex_lines)}
}};

static const size_t k{spec.symbol}MubinSize = sizeof(k{spec.symbol}Mubin);
""",
        encoding="utf-8",
    )
    return out_path


def _write_combined_header(specs: tuple[KernelSpec, ...]) -> Path:
    out_path = OUTPUT_DIR / "triton_copy_ops.h"
    decls = "\n\n".join(spec.decl for spec in specs)
    out_path.write_text(
        "// AUTO-GENERATED by aot/mtt/compile_copy_ops.py -- DO NOT EDIT\n"
        "// C/C++ callable interface for Triton copy_ops kernels.\n"
        "#pragma once\n\n"
        "#ifndef CUstream\n"
        "typedef void* CUstream;\n"
        "#endif\n"
        "#include <stdint.h>\n\n"
        "#ifdef __cplusplus\n"
        "extern \"C\" {\n"
        "#endif\n\n"
        f"{decls}\n\n"
        "#ifdef __cplusplus\n"
        "}  // extern \"C\"\n"
        "#endif\n",
        encoding="utf-8",
    )
    return out_path


def _make_launcher(spec: KernelSpec, shared_mem: int) -> str:
    param_str = ",\n    ".join(f"{ctype} {name}" for ctype, name in spec.params)
    arg_lines = "\n  ".join(f"void* _a{idx} = (void*)&{name};" for idx, name in enumerate(spec.args))
    arg_array = ", ".join(f"_a{idx}" for idx in range(len(spec.args)))
    gx, gy, gz = spec.grid
    symbol = spec.c_name
    return f"""\
static MUmodule g_{symbol}_module = nullptr;
static MUfunction g_{symbol}_function = nullptr;
static std::once_flag g_{symbol}_once;

extern "C" void {spec.c_name}_init(void) {{
  std::call_once(g_{symbol}_once, []() {{
    TRITON_MU_CHECK(muInit(0));
    TRITON_MU_CHECK(muModuleLoadData(&g_{symbol}_module, k{spec.symbol}Mubin));
    TRITON_MU_CHECK(muModuleGetFunction(&g_{symbol}_function,
                                        g_{symbol}_module,
                                        {spec.macro}_KERNEL_NAME));
  }});
}}

extern "C" void {spec.c_name}(
    {param_str},
    CUstream stream) {{
  {spec.c_name}_init();
  {arg_lines}
  void* _args[] = {{ {arg_array} }};
  TRITON_MU_CHECK(muLaunchKernel(
      g_{symbol}_function,
      (unsigned)({gx}), (unsigned)({gy}), (unsigned)({gz}),
      {spec.macro}_NUM_THREADS, 1, 1,
      {shared_mem},
      reinterpret_cast<MUstream>(stream),
      _args,
      nullptr));
}}
"""


def _write_combined_launcher(specs: tuple[KernelSpec, ...], headers: list[Path], shared_mem: dict[str, int]) -> Path:
    out_path = OUTPUT_DIR / "triton_copy_ops.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    bodies = "\n\n".join(_make_launcher(spec, shared_mem[spec.c_name]) for spec in specs)
    out_path.write_text(
        "// AUTO-GENERATED by aot/mtt/compile_copy_ops.py -- DO NOT EDIT\n"
        "// MUSA Driver API launchers for Triton copy_ops kernels.\n\n"
        "#include \"triton_copy_ops.h\"\n"
        f"{includes}\n\n"
        "#include <musa.h>\n\n"
        "#include <cstdio>\n"
        "#include <cstdlib>\n"
        "#include <mutex>\n\n"
        "#define TRITON_MU_CHECK(call)                                            \\\n"
        "  do {                                                                   \\\n"
        "    MUresult _err = (call);                                              \\\n"
        "    if (_err != MUSA_SUCCESS) {                                          \\\n"
        "      const char* _err_str = nullptr;                                    \\\n"
        "      muGetErrorString(_err, &_err_str);                                 \\\n"
        "      fprintf(stderr, \"[triton_copy_ops] MUSA Driver error %d: %s at %s:%d\\n\", \\\n"
        "              (int)_err, _err_str ? _err_str : \"unknown\", __FILE__, __LINE__); \\\n"
        "      abort();                                                           \\\n"
        "    }                                                                    \\\n"
        "  } while (0)\n\n"
        f"{bodies}",
        encoding="utf-8",
    )
    return out_path


def _resolve_output_so(arg_output_so: Path | None) -> Path:
    if arg_output_so is not None:
        return arg_output_so
    expected = os.environ.get("KERNEL_TEST_EXPECTED_ARTIFACT")
    if expected:
        return Path(expected)
    return OUTPUT_DIR / "triton_copy_ops.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile copy_ops for MTT MUSA")
    parser.add_argument("--arch", type=int, default=DEFAULT_ARCH, help=f"Target MUSA arch (default: {DEFAULT_ARCH})")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; maps to --arch when set")
    parser.add_argument("--block", type=int, default=DEFAULT_BLOCK)
    parser.add_argument("--block-m", type=int, default=DEFAULT_BLOCK_M)
    parser.add_argument("--block-n", type=int, default=DEFAULT_BLOCK_N)
    parser.add_argument("--block-col", type=int, default=DEFAULT_BLOCK_COL)
    parser.add_argument("--kernel", default=None, help="Optional C ABI function name to compile")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    specs = build_kernel_specs(args.block, args.block_m, args.block_n, args.block_col)
    selected = [spec for spec in specs if args.kernel in {None, spec.c_name, spec.kernel_name}]
    if not selected:
        raise SystemExit(f"Unknown copy_ops kernel: {args.kernel}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stage_dir = args.stage_dir or OUTPUT_DIR
    if args.sm is not None:
        args.arch = args.sm
    output_so = _resolve_output_so(args.output_so)
    compiled_records: list[dict[str, Any]] = []
    stage_files: list[str] = []
    mubin_headers: list[Path] = []
    shared_mem: dict[str, int] = {}
    failed: list[str] = []

    for spec in selected:
        try:
            compiled, mubin, kernel_name, num_threads, kernel_shared = compile_kernel(spec, args.arch)
            stage_files.extend(_write_stage_files(spec, compiled, stage_dir))
            header_path = _write_bytes_header(spec, mubin, kernel_name, args.arch, num_threads)
            mubin_headers.append(header_path)
            shared_mem[spec.c_name] = kernel_shared
            compiled_records.append(
                {
                    "c_name": spec.c_name,
                    "kernel_name": kernel_name,
                    "mubin_header": str(header_path),
                    "mubin_size": len(mubin),
                    "num_threads": num_threads,
                    "shared_mem": kernel_shared,
                    "status": "ready",
                }
            )
        except Exception as exc:
            failed.append(spec.c_name)
            compiled_records.append({"c_name": spec.c_name, "status": "failed", "error": repr(exc)})

    c_header = None
    cc_launcher = None
    if not failed and len(selected) == len(specs):
        c_header = _write_combined_header(specs)
        cc_launcher = _write_combined_launcher(specs, mubin_headers, shared_mem)

    generated_files = sorted(str(path) for path in OUTPUT_DIR.glob("triton_*copy*"))
    status = "ready" if not failed and (len(selected) != len(specs) or cc_launcher is not None) else "failed"
    manifest = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "copy_ops",
        "backend": "mtgpu",
        "target_backend": "musa",
        "arch": args.arch,
        "kernel_count": len(specs),
        "selected_count": len(selected),
        "compiled_count": len([record for record in compiled_records if record.get("status") == "ready"]),
        "failed_count": len(failed),
        "status": status,
        "stage_dir": str(stage_dir),
        "kernels": compiled_records,
        "stage_files": stage_files,
        "headers": [str(path) for path in mubin_headers] + ([str(c_header)] if c_header else []),
        "launcher": str(cc_launcher) if cc_launcher else "",
        "output_so": str(output_so),
        "generated_files": sorted(dict.fromkeys(generated_files)),
        "build": {"status": "deferred", "reason": "kernel-test invoke_aot post-build links generated launcher"},
        "triton_version": getattr(triton, "__version__", "unknown"),
    }
    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0 if status == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
