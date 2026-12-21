#!/usr/bin/env python3
"""AOT compiler for cudamatrix/vec_seq_ops on the MTT MUSA platform."""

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

from kernels.cudamatrix.vec_seq_ops import (
    add_row_ranges_kernel_f32,
    add_to_rows_kernel_f32,
    apply_mask_kernel_f32,
    copy_to_rows_kernel_f32,
    equal_element_mask_kernel_f32,
    mul_rows_kernel_f32,
    randomize_kernel_f32,
    sequence_kernel_f32,
    set_mat_mat_div_mat_kernel_f32,
    splice_kernel_f32,
    sum_column_ranges_kernel_f32,
    vec_apply_ceiling_kernel_f32,
    vec_apply_floor_kernel_f32,
    vec_set_one_kernel_f32,
)

try:
    from triton.compiler.compiler import AttrsDescriptor
except Exception:  # pragma: no cover - Triton version dependent
    AttrsDescriptor = None


OUTPUT_DIR = ROOT / "generated" / "cudamatrix"
DEFAULT_ARCH = 31
BLOCK = 256
BLOCK_M = 16
BLOCK_N = 16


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
        return "".join(part.title() for part in self.kernel_name.split("_"))


def _attrs_descriptor(ptr_indices: tuple[int, ...]):
    if AttrsDescriptor is None:
        return None
    if hasattr(AttrsDescriptor, "from_hints"):
        return AttrsDescriptor.from_hints({idx: 16 for idx in ptr_indices})
    return AttrsDescriptor(divisible_by_16=set(ptr_indices), equal_to_1=set())


KERNEL_SPECS: tuple[KernelSpec, ...] = (
    KernelSpec(
        "triton_vec_set_one_f32",
        vec_set_one_kernel_f32,
        {"data_ptr": "*fp32", "n": "i32", "BLOCK": "constexpr"},
        {"BLOCK": BLOCK},
        (0,),
        (("float*", "data"), ("int", "n")),
        ("data", "n"),
        ("(n + 255) / 256", "1", "1"),
        "void triton_vec_set_one_f32_init(void);\n"
        "void triton_vec_set_one_f32(float* data, int n, CUstream stream);",
    ),
    KernelSpec(
        "triton_sequence_f32",
        sequence_kernel_f32,
        {"data_ptr": "*fp32", "n": "i32", "base": "fp32", "BLOCK": "constexpr"},
        {"BLOCK": BLOCK},
        (0,),
        (("float*", "data"), ("int", "n"), ("float", "base")),
        ("data", "n", "base"),
        ("(n + 255) / 256", "1", "1"),
        "void triton_sequence_f32_init(void);\n"
        "void triton_sequence_f32(float* data, int n, float base, CUstream stream);",
    ),
    KernelSpec(
        "triton_splice_f32",
        splice_kernel_f32,
        {
            "y_ptr": "*fp32",
            "x_ptr": "*fp32",
            "off_ptr": "*i32",
            "out_rows": "i32",
            "out_cols": "i32",
            "out_stride": "i32",
            "in_rows": "i32",
            "in_cols": "i32",
            "in_stride": "i32",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
        },
        {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N},
        (0, 1, 2),
        (
            ("float*", "y"),
            ("const float*", "x"),
            ("const int32_t*", "off"),
            ("int", "out_rows"),
            ("int", "out_cols"),
            ("int", "out_stride"),
            ("int", "in_rows"),
            ("int", "in_cols"),
            ("int", "in_stride"),
        ),
        ("y", "x", "off", "out_rows", "out_cols", "out_stride", "in_rows", "in_cols", "in_stride"),
        ("(out_rows + 15) / 16", "(out_cols + 15) / 16", "1"),
        "void triton_splice_f32_init(void);\n"
        "void triton_splice_f32(float* y, const float* x, const int32_t* off,\n"
        "                       int out_rows, int out_cols, int out_stride,\n"
        "                       int in_rows, int in_cols, int in_stride,\n"
        "                       CUstream stream);",
    ),
    KernelSpec(
        "triton_randomize_f32",
        randomize_kernel_f32,
        {
            "y_ptr": "*fp32",
            "x_ptr": "*fp32",
            "copy_from_ptr": "*i32",
            "out_rows": "i32",
            "out_cols": "i32",
            "out_stride": "i32",
            "in_rows": "i32",
            "in_cols": "i32",
            "in_stride": "i32",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
        },
        {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N},
        (0, 1, 2),
        (
            ("float*", "y"),
            ("const float*", "x"),
            ("const int32_t*", "copy_from"),
            ("int", "out_rows"),
            ("int", "out_cols"),
            ("int", "out_stride"),
            ("int", "in_rows"),
            ("int", "in_cols"),
            ("int", "in_stride"),
        ),
        ("y", "x", "copy_from", "out_rows", "out_cols", "out_stride", "in_rows", "in_cols", "in_stride"),
        ("(out_rows + 15) / 16", "(out_cols + 15) / 16", "1"),
        "void triton_randomize_f32_init(void);\n"
        "void triton_randomize_f32(float* y, const float* x, const int32_t* copy_from,\n"
        "                          int out_rows, int out_cols, int out_stride,\n"
        "                          int in_rows, int in_cols, int in_stride,\n"
        "                          CUstream stream);",
    ),
    KernelSpec(
        "triton_vec_apply_ceiling_f32",
        vec_apply_ceiling_kernel_f32,
        {
            "v_ptr": "*fp32",
            "ceiling_val": "fp32",
            "count_ptr": "*fp32",
            "dim": "i32",
            "BLOCK": "constexpr",
        },
        {"BLOCK": BLOCK},
        (0, 2),
        (("float*", "v"), ("float", "ceiling_val"), ("float*", "count"), ("int", "dim")),
        ("v", "ceiling_val", "count", "dim"),
        ("(dim + 255) / 256", "1", "1"),
        "void triton_vec_apply_ceiling_f32_init(void);\n"
        "void triton_vec_apply_ceiling_f32(float* v, float ceiling_val,\n"
        "                                    float* count, int dim, CUstream stream);",
    ),
    KernelSpec(
        "triton_vec_apply_floor_f32",
        vec_apply_floor_kernel_f32,
        {
            "v_ptr": "*fp32",
            "floor_val": "fp32",
            "count_ptr": "*fp32",
            "dim": "i32",
            "BLOCK": "constexpr",
        },
        {"BLOCK": BLOCK},
        (0, 2),
        (("float*", "v"), ("float", "floor_val"), ("float*", "count"), ("int", "dim")),
        ("v", "floor_val", "count", "dim"),
        ("(dim + 255) / 256", "1", "1"),
        "void triton_vec_apply_floor_f32_init(void);\n"
        "void triton_vec_apply_floor_f32(float* v, float floor_val,\n"
        "                                  float* count, int dim, CUstream stream);",
    ),
    KernelSpec(
        "triton_add_row_ranges_f32",
        add_row_ranges_kernel_f32,
        {
            "data_ptr": "*fp32",
            "rows": "i32",
            "cols": "i32",
            "stride": "i32",
            "src_ptr": "*fp32",
            "src_rows": "i32",
            "src_cols": "i32",
            "src_stride": "i32",
            "indices_ptr": "*i32",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
        },
        {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N},
        (0, 4, 8),
        (
            ("float*", "data"),
            ("int", "rows"),
            ("int", "cols"),
            ("int", "stride"),
            ("const float*", "src"),
            ("int", "src_rows"),
            ("int", "src_cols"),
            ("int", "src_stride"),
            ("const int32_t*", "indices"),
        ),
        ("data", "rows", "cols", "stride", "src", "src_rows", "src_cols", "src_stride", "indices"),
        ("(rows + 15) / 16", "(cols + 15) / 16", "1"),
        "void triton_add_row_ranges_f32_init(void);\n"
        "void triton_add_row_ranges_f32(float* data, int rows, int cols, int stride,\n"
        "                               const float* src, int src_rows, int src_cols,\n"
        "                               int src_stride, const int32_t* indices,\n"
        "                               CUstream stream);",
    ),
    KernelSpec(
        "triton_add_to_rows_f32",
        add_to_rows_kernel_f32,
        {
            "alpha": "fp32",
            "dst_ptr": "*fp32",
            "src_ptr": "*fp32",
            "reorder_ptr": "*i32",
            "src_rows": "i32",
            "src_cols": "i32",
            "src_stride": "i32",
            "dst_stride": "i32",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
        },
        {"BLOCK_M": 1, "BLOCK_N": BLOCK_N},
        (1, 2, 3),
        (
            ("float", "alpha"),
            ("float*", "dst"),
            ("const float*", "src"),
            ("const int32_t*", "reorder"),
            ("int", "src_rows"),
            ("int", "src_cols"),
            ("int", "src_stride"),
            ("int", "dst_stride"),
        ),
        ("alpha", "dst", "src", "reorder", "src_rows", "src_cols", "src_stride", "dst_stride"),
        ("src_rows", "(src_cols + 15) / 16", "1"),
        "void triton_add_to_rows_f32_init(void);\n"
        "void triton_add_to_rows_f32(float alpha, float* dst, const float* src,\n"
        "                            const int32_t* reorder,\n"
        "                            int src_rows, int src_cols, int src_stride,\n"
        "                            int dst_stride, CUstream stream);",
    ),
    KernelSpec(
        "triton_copy_to_rows_f32",
        copy_to_rows_kernel_f32,
        {
            "dst_ptr": "*fp32",
            "src_ptr": "*fp32",
            "src_rows": "i32",
            "src_cols": "i32",
            "src_stride": "i32",
            "dst_stride": "i32",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
        },
        {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N},
        (0, 1),
        (
            ("float*", "dst"),
            ("const float*", "src"),
            ("int", "src_rows"),
            ("int", "src_cols"),
            ("int", "src_stride"),
            ("int", "dst_stride"),
        ),
        ("dst", "src", "src_rows", "src_cols", "src_stride", "dst_stride"),
        ("(src_rows + 15) / 16", "(src_cols + 15) / 16", "1"),
        "void triton_copy_to_rows_f32_init(void);\n"
        "void triton_copy_to_rows_f32(float* dst, const float* src,\n"
        "                             int src_rows, int src_cols,\n"
        "                             int src_stride, int dst_stride,\n"
        "                             CUstream stream);",
    ),
    KernelSpec(
        "triton_sum_column_ranges_f32",
        sum_column_ranges_kernel_f32,
        {
            "data_ptr": "*fp32",
            "rows": "i32",
            "cols": "i32",
            "stride": "i32",
            "src_ptr": "*fp32",
            "src_rows": "i32",
            "src_cols": "i32",
            "src_stride": "i32",
            "indices_ptr": "*i32",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
        },
        {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N},
        (0, 4, 8),
        (
            ("float*", "data"),
            ("int", "rows"),
            ("int", "cols"),
            ("int", "stride"),
            ("const float*", "src"),
            ("int", "src_rows"),
            ("int", "src_cols"),
            ("int", "src_stride"),
            ("const int32_t*", "indices"),
        ),
        ("data", "rows", "cols", "stride", "src", "src_rows", "src_cols", "src_stride", "indices"),
        ("(rows + 15) / 16", "(cols + 15) / 16", "1"),
        "void triton_sum_column_ranges_f32_init(void);\n"
        "void triton_sum_column_ranges_f32(float* data, int rows, int cols, int stride,\n"
        "                                   const float* src, int src_rows, int src_cols,\n"
        "                                   int src_stride, const int32_t* indices,\n"
        "                                   CUstream stream);",
    ),
    KernelSpec(
        "triton_apply_mask_f32",
        apply_mask_kernel_f32,
        {
            "mat_ptr": "*fp32",
            "mask_ptr": "*i8",
            "mat_rows": "i32",
            "mat_cols": "i32",
            "mat_stride": "i32",
            "mask_stride": "i32",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
        },
        {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N},
        (0, 1),
        (
            ("float*", "mat"),
            ("const int8_t*", "mask"),
            ("int", "mat_rows"),
            ("int", "mat_cols"),
            ("int", "mat_stride"),
            ("int", "mask_stride"),
        ),
        ("mat", "mask", "mat_rows", "mat_cols", "mat_stride", "mask_stride"),
        ("(mat_rows + 15) / 16", "(mat_cols + 15) / 16", "1"),
        "void triton_apply_mask_f32_init(void);\n"
        "void triton_apply_mask_f32(float* mat, const int8_t* mask,\n"
        "                           int mat_rows, int mat_cols,\n"
        "                           int mat_stride, int mask_stride,\n"
        "                           CUstream stream);",
    ),
    KernelSpec(
        "triton_equal_element_mask_f32",
        equal_element_mask_kernel_f32,
        {
            "mat1_ptr": "*fp32",
            "mat2_ptr": "*fp32",
            "mask_ptr": "*fp32",
            "rows": "i32",
            "cols": "i32",
            "mat1_stride": "i32",
            "mat2_stride": "i32",
            "mask_stride": "i32",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
        },
        {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N},
        (0, 1, 2),
        (
            ("const float*", "mat1"),
            ("const float*", "mat2"),
            ("float*", "mask"),
            ("int", "rows"),
            ("int", "cols"),
            ("int", "mat1_stride"),
            ("int", "mat2_stride"),
            ("int", "mask_stride"),
        ),
        ("mat1", "mat2", "mask", "rows", "cols", "mat1_stride", "mat2_stride", "mask_stride"),
        ("(rows + 15) / 16", "(cols + 15) / 16", "1"),
        "void triton_equal_element_mask_f32_init(void);\n"
        "void triton_equal_element_mask_f32(const float* mat1, const float* mat2,\n"
        "                                    float* mask, int rows, int cols,\n"
        "                                    int mat1_stride, int mat2_stride,\n"
        "                                    int mask_stride, CUstream stream);",
    ),
    KernelSpec(
        "triton_mul_rows_f32",
        mul_rows_kernel_f32,
        {
            "dst_ptr": "*fp32",
            "src_ptr": "*fp32",
            "reorder_ptr": "*i32",
            "dst_rows": "i32",
            "dst_cols": "i32",
            "dst_stride": "i32",
            "src_stride": "i32",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
        },
        {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N},
        (0, 1, 2),
        (
            ("float*", "dst"),
            ("const float*", "src"),
            ("const int32_t*", "reorder"),
            ("int", "dst_rows"),
            ("int", "dst_cols"),
            ("int", "dst_stride"),
            ("int", "src_stride"),
        ),
        ("dst", "src", "reorder", "dst_rows", "dst_cols", "dst_stride", "src_stride"),
        ("(dst_rows + 15) / 16", "(dst_cols + 15) / 16", "1"),
        "void triton_mul_rows_f32_init(void);\n"
        "void triton_mul_rows_f32(float* dst, const float* src,\n"
        "                         const int32_t* reorder,\n"
        "                         int dst_rows, int dst_cols,\n"
        "                         int dst_stride, int src_stride,\n"
        "                         CUstream stream);",
    ),
    KernelSpec(
        "triton_set_mat_mat_div_mat_f32",
        set_mat_mat_div_mat_kernel_f32,
        {
            "A_ptr": "*fp32",
            "B_ptr": "*fp32",
            "C_ptr": "*fp32",
            "dst_ptr": "*fp32",
            "rows": "i32",
            "cols": "i32",
            "dst_stride": "i32",
            "a_stride": "i32",
            "b_stride": "i32",
            "c_stride": "i32",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
        },
        {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N},
        (0, 1, 2, 3),
        (
            ("const float*", "A"),
            ("const float*", "B"),
            ("const float*", "C"),
            ("float*", "dst"),
            ("int", "rows"),
            ("int", "cols"),
            ("int", "dst_stride"),
            ("int", "a_stride"),
            ("int", "b_stride"),
            ("int", "c_stride"),
        ),
        ("A", "B", "C", "dst", "rows", "cols", "dst_stride", "a_stride", "b_stride", "c_stride"),
        ("(rows + 15) / 16", "(cols + 15) / 16", "1"),
        "void triton_set_mat_mat_div_mat_f32_init(void);\n"
        "void triton_set_mat_mat_div_mat_f32(const float* A, const float* B,\n"
        "                                     const float* C, float* dst,\n"
        "                                     int rows, int cols,\n"
        "                                     int dst_stride, int a_stride,\n"
        "                                     int b_stride, int c_stride,\n"
        "                                     CUstream stream);",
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
    source = ASTSource(
        fn=spec.jit_fn,
        signature=spec.signature,
        constants=spec.constants,
        attrs=_attrs_descriptor(spec.ptr_indices),
    )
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
        chunk = mubin[offset : offset + 16]
        values = ", ".join(f"0x{byte:02x}" for byte in chunk)
        comma = "," if idx < chunks - 1 else ""
        hex_lines.append(f"    {values}{comma}")
    out_path.write_text(
        f"""\
// AUTO-GENERATED by aot/mtt/compile_vec_seq_ops.py -- DO NOT EDIT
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
    out_path = OUTPUT_DIR / "triton_vec_seq_ops.h"
    decls = "\n\n".join(spec.decl for spec in specs)
    out_path.write_text(
        "// AUTO-GENERATED by aot/mtt/compile_vec_seq_ops.py -- DO NOT EDIT\n"
        "// C/C++ callable interface for Triton vec_seq_ops kernels.\n"
        "#pragma once\n\n"
        "#include <stdint.h>\n\n"
        "#ifndef CUstream\n"
        "typedef void* CUstream;\n"
        "#endif\n\n"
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
    TRITON_MU_CHECK(muModuleGetFunction(
        &g_{symbol}_function, g_{symbol}_module, {spec.macro}_KERNEL_NAME));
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
    out_path = OUTPUT_DIR / "triton_vec_seq_ops.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    bodies = "\n\n".join(_make_launcher(spec, shared_mem[spec.c_name]) for spec in specs)
    out_path.write_text(
        "// AUTO-GENERATED by aot/mtt/compile_vec_seq_ops.py -- DO NOT EDIT\n"
        "// MUSA Driver API launchers for Triton vec_seq_ops kernels.\n\n"
        "#include \"triton_vec_seq_ops.h\"\n"
        f"{includes}\n\n"
        "#include <musa.h>\n\n"
        "#include <cstdio>\n"
        "#include <cstdlib>\n"
        "#include <mutex>\n\n"
        "#define TRITON_MU_CHECK(call)                                         \\\n"
        "  do {                                                                \\\n"
        "    MUresult _err = (call);                                           \\\n"
        "    if (_err != MUSA_SUCCESS) {                                       \\\n"
        "      const char* _err_str = nullptr;                                 \\\n"
        "      muGetErrorString(_err, &_err_str);                              \\\n"
        "      fprintf(stderr, \"[triton_vec_seq_ops] MUSA Driver error %d: %s at %s:%d\\n\", \\\n"
        "              (int)_err, _err_str ? _err_str : \"unknown\", __FILE__, __LINE__); \\\n"
        "      abort();                                                        \\\n"
        "    }                                                                 \\\n"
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
    return OUTPUT_DIR / "triton_vec_seq_ops.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile vec_seq_ops for MTT MUSA")
    parser.add_argument("--arch", type=int, default=DEFAULT_ARCH, help=f"Target MUSA arch (default: {DEFAULT_ARCH})")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; maps to --arch when set")
    parser.add_argument("--kernel", default=None, help="Optional C ABI function name to compile")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.sm is not None:
        args.arch = args.sm

    compile_all = args.kernel in {None, "vec_seq_ops"}
    selected = [spec for spec in KERNEL_SPECS if compile_all or args.kernel in {spec.c_name, spec.kernel_name}]
    if not selected:
        raise SystemExit(f"Unknown vec_seq_ops kernel: {args.kernel}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stage_dir = args.stage_dir or OUTPUT_DIR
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
    generated_files = [str(path) for path in mubin_headers]
    if not failed and len(selected) == len(KERNEL_SPECS):
        c_header = _write_combined_header(KERNEL_SPECS)
        cc_launcher = _write_combined_launcher(KERNEL_SPECS, mubin_headers, shared_mem)
        generated_files.extend([str(c_header), str(cc_launcher)])

    status = "ready" if not failed and (len(selected) != len(KERNEL_SPECS) or cc_launcher is not None) else "failed"
    manifest = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "vec_seq_ops",
        "backend": "mtgpu",
        "target_backend": "musa",
        "arch": args.arch,
        "kernel_count": len(KERNEL_SPECS),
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
        "generated_files": generated_files,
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
