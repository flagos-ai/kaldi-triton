#!/usr/bin/env python3
"""AOT compiler for cudamatrix/lstm on the Hygon DTK/HIP platform."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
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

from kernels.cudamatrix.lstm import (
    diff_lstm_nonlinearity_kernel_f32,
    diff_lstm_nonlinearity_kernel_f64,
    lstm_nonlinearity_kernel_f32,
    lstm_nonlinearity_kernel_f64,
)

try:
    from triton.compiler.compiler import AttrsDescriptor
except Exception:  # pragma: no cover - Triton version dependent
    AttrsDescriptor = None


OUTPUT_DIR = ROOT / "generated" / "cudamatrix"
DEFAULT_ARCH = "gfx936"
FWD_BLOCK_M = 4
FWD_BLOCK_N = 128
BWD_BLOCK_M = 8
BWD_BLOCK_N = 64


@dataclass(frozen=True)
class KernelSpec:
    c_name: str
    jit_fn: Any
    signature: dict[str, str]
    constants: dict[str, int]
    ptr_indices: tuple[int, ...]
    mode: str
    scalar_type: str

    @property
    def kernel_name(self) -> str:
        return self.c_name.removeprefix("triton_")

    @property
    def macro(self) -> str:
        return self.c_name.upper()

    @property
    def symbol(self) -> str:
        return "".join(part.title() for part in self.c_name.removeprefix("triton_").split("_"))

    @property
    def header_decl(self) -> str:
        if self.mode == "forward":
            return (
                f"void {self.c_name}_init(void);\n"
                f"void {self.c_name}(\n"
                f"    const {self.scalar_type}* in, int in_stride,\n"
                f"    const {self.scalar_type}* params, int params_stride,\n"
                f"    int out_stride, int cell_dim,\n"
                f"    int have_dropout_mask, int num_rows,\n"
                f"    {self.scalar_type}* out, CUstream stream);"
            )
        return (
            f"void {self.c_name}_init(void);\n"
            f"void {self.c_name}(\n"
            f"    int cell_dim, int have_dropout_mask, int num_rows,\n"
            f"    const {self.scalar_type}* input, int input_stride,\n"
            f"    const {self.scalar_type}* params, int params_stride,\n"
            f"    const {self.scalar_type}* output_deriv, int output_deriv_stride,\n"
            f"    const double* deriv_sum_in, int deriv_sum_in_stride,\n"
            f"    const {self.scalar_type}* self_repair_config, double count,\n"
            f"    {self.scalar_type}* input_deriv, int input_deriv_stride,\n"
            f"    {self.scalar_type}* params_deriv, int params_deriv_stride,\n"
            f"    double* value_sum_out, int value_sum_out_stride,\n"
            f"    double* deriv_sum_out, int deriv_sum_out_stride,\n"
            f"    {self.scalar_type}* self_repair_sum_out, int self_repair_sum_out_stride,\n"
            f"    CUstream stream);"
        )


def _attrs_descriptor(ptr_indices: tuple[int, ...]):
    if AttrsDescriptor is None:
        return None
    if hasattr(AttrsDescriptor, "from_hints"):
        return AttrsDescriptor.from_hints({idx: 16 for idx in ptr_indices})
    return AttrsDescriptor(divisible_by_16=set(ptr_indices), equal_to_1=set())


KERNEL_SPECS: tuple[KernelSpec, ...] = (
    KernelSpec(
        "triton_lstm_nonlinearity_f32",
        lstm_nonlinearity_kernel_f32,
        {
            "in_ptr": "*fp32",
            "params_ptr": "*fp32",
            "out_ptr": "*fp32",
            "num_rows": "i32",
            "cell_dim": "i32",
            "in_stride": "i32",
            "params_stride": "i32",
            "out_stride": "i32",
            "have_dropout_mask": "i32",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
        },
        {"BLOCK_M": FWD_BLOCK_M, "BLOCK_N": FWD_BLOCK_N},
        (0, 1, 2),
        "forward",
        "float",
    ),
    KernelSpec(
        "triton_lstm_nonlinearity_f64",
        lstm_nonlinearity_kernel_f64,
        {
            "in_ptr": "*fp64",
            "params_ptr": "*fp64",
            "out_ptr": "*fp64",
            "num_rows": "i32",
            "cell_dim": "i32",
            "in_stride": "i32",
            "params_stride": "i32",
            "out_stride": "i32",
            "have_dropout_mask": "i32",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
        },
        {"BLOCK_M": FWD_BLOCK_M, "BLOCK_N": FWD_BLOCK_N},
        (0, 1, 2),
        "forward",
        "double",
    ),
    KernelSpec(
        "triton_diff_lstm_nonlinearity_f32",
        diff_lstm_nonlinearity_kernel_f32,
        {
            "input_ptr": "*fp32",
            "params_ptr": "*fp32",
            "output_deriv_ptr": "*fp32",
            "deriv_sum_in_ptr": "*fp64",
            "self_repair_config_ptr": "*fp32",
            "input_deriv_ptr": "*fp32",
            "params_deriv_ptr": "*fp32",
            "value_sum_out_ptr": "*fp64",
            "deriv_sum_out_ptr": "*fp64",
            "self_repair_sum_out_ptr": "*fp32",
            "cell_dim": "i32",
            "have_dropout_mask": "i32",
            "num_rows": "i32",
            "input_stride": "i32",
            "params_stride": "i32",
            "output_deriv_stride": "i32",
            "deriv_sum_in_stride": "i32",
            "input_deriv_stride": "i32",
            "params_deriv_stride": "i32",
            "value_sum_out_stride": "i32",
            "deriv_sum_out_stride": "i32",
            "self_repair_sum_out_stride": "i32",
            "count": "fp32",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
        },
        {"BLOCK_M": BWD_BLOCK_M, "BLOCK_N": BWD_BLOCK_N},
        (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
        "backward",
        "float",
    ),
    KernelSpec(
        "triton_diff_lstm_nonlinearity_f64",
        diff_lstm_nonlinearity_kernel_f64,
        {
            "input_ptr": "*fp64",
            "params_ptr": "*fp64",
            "output_deriv_ptr": "*fp64",
            "deriv_sum_in_ptr": "*fp64",
            "self_repair_config_ptr": "*fp64",
            "input_deriv_ptr": "*fp64",
            "params_deriv_ptr": "*fp64",
            "value_sum_out_ptr": "*fp64",
            "deriv_sum_out_ptr": "*fp64",
            "self_repair_sum_out_ptr": "*fp64",
            "cell_dim": "i32",
            "have_dropout_mask": "i32",
            "num_rows": "i32",
            "input_stride": "i32",
            "params_stride": "i32",
            "output_deriv_stride": "i32",
            "deriv_sum_in_stride": "i32",
            "input_deriv_stride": "i32",
            "params_deriv_stride": "i32",
            "value_sum_out_stride": "i32",
            "deriv_sum_out_stride": "i32",
            "self_repair_sum_out_stride": "i32",
            "count": "fp32",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
        },
        {"BLOCK_M": BWD_BLOCK_M, "BLOCK_N": BWD_BLOCK_N},
        (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
        "backward",
        "double",
    ),
)


def compile_kernel(spec: KernelSpec, arch: str):
    target = GPUTarget("hip", arch, 0)
    backend = backends["amd"].compiler(target)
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
    hsaco = compiled.asm.get("hsaco")
    if not isinstance(hsaco, (bytes, bytearray)):
        raise RuntimeError(f"{spec.c_name}: Triton compile did not emit hsaco; asm keys={sorted(compiled.asm)}")
    num_warps = getattr(compiled.metadata, "num_warps", 4)
    shared_mem = getattr(compiled.metadata, "shared", 0)
    return compiled, bytes(hsaco), str(kernel_name), int(num_warps) * 64, int(shared_mem)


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


def _write_bytes_header(spec: KernelSpec, hsaco: bytes, kernel_name: str, arch: str, num_threads: int) -> Path:
    out_path = OUTPUT_DIR / f"{spec.c_name}_hsaco.h"
    chunks = (len(hsaco) + 15) // 16
    hex_lines = []
    for idx, offset in enumerate(range(0, len(hsaco), 16)):
        chunk = hsaco[offset : offset + 16]
        values = ", ".join(f"0x{byte:02x}" for byte in chunk)
        comma = "," if idx < chunks - 1 else ""
        hex_lines.append(f"    {values}{comma}")
    out_path.write_text(
        f"""\
// AUTO-GENERATED by aot/hygon/compile_lstm.py -- DO NOT EDIT
// arch={arch}, threads_per_block={num_threads}
#pragma once

#include <stddef.h>

#define {spec.macro}_KERNEL_NAME  "{kernel_name}"
#define {spec.macro}_ARCH         "{arch}"
#define {spec.macro}_NUM_THREADS  {num_threads}

static const unsigned char k{spec.symbol}Hsaco[] = {{
{chr(10).join(hex_lines)}
}};

static const size_t k{spec.symbol}HsacoSize = sizeof(k{spec.symbol}Hsaco);
""",
        encoding="utf-8",
    )
    return out_path


def _write_combined_header(specs: tuple[KernelSpec, ...]) -> Path:
    out_path = OUTPUT_DIR / "triton_lstm.h"
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_lstm.py -- DO NOT EDIT\n"
        "// C/C++ callable interface for Triton LSTM kernels.\n"
        "#pragma once\n\n"
        "#if defined(HAVE_CUDA) && HAVE_CUDA == 1 && !defined(__IS_HIP_COMPILE__) && !defined(__HIP_PLATFORM_AMD__)\n"
        "#include <cuda.h>\n"
        "#else\n"
        "#ifndef CUstream\n"
        "typedef void* CUstream;\n"
        "#endif\n"
        "#endif\n"
        "#include <stdint.h>\n\n"
        "#ifdef __cplusplus\n"
        "extern \"C\" {\n"
        "#endif\n\n"
        + "\n\n".join(spec.header_decl for spec in specs)
        + "\n\n#ifdef __cplusplus\n"
        "}  // extern \"C\"\n"
        "#endif\n",
        encoding="utf-8",
    )
    return out_path


def _make_forward_launcher(spec: KernelSpec, shared_mem: int) -> str:
    grid_x = f"(unsigned)((num_rows + {FWD_BLOCK_M - 1}) / {FWD_BLOCK_M})"
    grid_y = f"(unsigned)((cell_dim + {FWD_BLOCK_N - 1}) / {FWD_BLOCK_N})"
    return f"""\
static hipModule_t g_{spec.c_name}_module = nullptr;
static hipFunction_t g_{spec.c_name}_function = nullptr;
static std::once_flag g_{spec.c_name}_once;

extern "C" void {spec.c_name}_init(void) {{
  std::call_once(g_{spec.c_name}_once, []() {{
    TRITON_HIP_CHECK(hipInit(0));
    TRITON_HIP_CHECK(hipModuleLoadData(&g_{spec.c_name}_module, k{spec.symbol}Hsaco));
    TRITON_HIP_CHECK(hipModuleGetFunction(&g_{spec.c_name}_function,
                                          g_{spec.c_name}_module,
                                          {spec.macro}_KERNEL_NAME));
  }});
  return;
}}

extern "C" void {spec.c_name}(
    const {spec.scalar_type}* in, int in_stride,
    const {spec.scalar_type}* params, int params_stride,
    int out_stride, int cell_dim,
    int have_dropout_mask, int num_rows,
    {spec.scalar_type}* out, CUstream stream) {{
  {spec.c_name}_init();
  void* _a0 = (void*)&in;
  void* _a1 = (void*)&params;
  void* _a2 = (void*)&out;
  void* _a3 = (void*)&num_rows;
  void* _a4 = (void*)&cell_dim;
  void* _a5 = (void*)&in_stride;
  void* _a6 = (void*)&params_stride;
  void* _a7 = (void*)&out_stride;
  void* _a8 = (void*)&have_dropout_mask;
  void* _args[] = {{_a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7, _a8}};
  TRITON_HIP_CHECK(hipModuleLaunchKernel(
      g_{spec.c_name}_function,
      {grid_x}, {grid_y}, 1,
      {spec.macro}_NUM_THREADS, 1, 1,
      {shared_mem},
      reinterpret_cast<hipStream_t>(stream),
      _args,
      nullptr));
  return;
}}
"""


def _make_backward_launcher(spec: KernelSpec, shared_mem: int) -> str:
    value_type = spec.scalar_type
    count_cast = "const float count_f32 = static_cast<float>(count);"
    return f"""\
static hipModule_t g_{spec.c_name}_module = nullptr;
static hipFunction_t g_{spec.c_name}_function = nullptr;
static std::once_flag g_{spec.c_name}_once;

extern "C" void {spec.c_name}_init(void) {{
  std::call_once(g_{spec.c_name}_once, []() {{
    TRITON_HIP_CHECK(hipInit(0));
    TRITON_HIP_CHECK(hipModuleLoadData(&g_{spec.c_name}_module, k{spec.symbol}Hsaco));
    TRITON_HIP_CHECK(hipModuleGetFunction(&g_{spec.c_name}_function,
                                          g_{spec.c_name}_module,
                                          {spec.macro}_KERNEL_NAME));
  }});
  return;
}}

extern "C" void {spec.c_name}(
    int cell_dim, int have_dropout_mask, int num_rows,
    const {value_type}* input, int input_stride,
    const {value_type}* params, int params_stride,
    const {value_type}* output_deriv, int output_deriv_stride,
    const double* deriv_sum_in, int deriv_sum_in_stride,
    const {value_type}* self_repair_config, double count,
    {value_type}* input_deriv, int input_deriv_stride,
    {value_type}* params_deriv, int params_deriv_stride,
    double* value_sum_out, int value_sum_out_stride,
    double* deriv_sum_out, int deriv_sum_out_stride,
    {value_type}* self_repair_sum_out, int self_repair_sum_out_stride,
    CUstream stream) {{
  {spec.c_name}_init();

  const int input_cols = 5 * cell_dim + (have_dropout_mask ? 3 : 0);

  void* tmp_input_deriv = nullptr;
  void* tmp_params_deriv = nullptr;
  void* tmp_value_sum_out = nullptr;
  void* tmp_deriv_sum_out = nullptr;
  void* tmp_self_repair_sum_out = nullptr;

  {value_type}* input_deriv_arg = input_deriv;
  {value_type}* params_deriv_arg = params_deriv;
  double* value_sum_out_arg = value_sum_out;
  double* deriv_sum_out_arg = deriv_sum_out;
  {value_type}* self_repair_sum_out_arg = self_repair_sum_out;

  int input_deriv_stride_arg = input_deriv_stride;
  int params_deriv_stride_arg = params_deriv_stride;
  int value_sum_out_stride_arg = value_sum_out_stride;
  int deriv_sum_out_stride_arg = deriv_sum_out_stride;
  int self_repair_sum_out_stride_arg = self_repair_sum_out_stride;

  if (input_deriv_arg == nullptr) {{
    input_deriv_stride_arg = input_cols;
    TRITON_HIP_CHECK(hipMalloc(&tmp_input_deriv, sizeof({value_type}) * (size_t)num_rows * input_deriv_stride_arg));
    input_deriv_arg = reinterpret_cast<{value_type}*>(tmp_input_deriv);
  }}

  if (params_deriv_arg == nullptr) {{
    params_deriv_stride_arg = cell_dim;
    TRITON_HIP_CHECK(hipMalloc(&tmp_params_deriv, sizeof({value_type}) * (size_t)3 * params_deriv_stride_arg));
    params_deriv_arg = reinterpret_cast<{value_type}*>(tmp_params_deriv);
  }}
  TRITON_HIP_CHECK(hipMemsetAsync(
      params_deriv_arg, 0, sizeof({value_type}) * (size_t)3 * params_deriv_stride_arg, reinterpret_cast<hipStream_t>(stream)));

  if (value_sum_out_arg == nullptr) {{
    value_sum_out_stride_arg = cell_dim;
    TRITON_HIP_CHECK(hipMalloc(&tmp_value_sum_out, sizeof(double) * (size_t)5 * value_sum_out_stride_arg));
    value_sum_out_arg = reinterpret_cast<double*>(tmp_value_sum_out);
    TRITON_HIP_CHECK(hipMemsetAsync(
        value_sum_out_arg, 0, sizeof(double) * (size_t)5 * value_sum_out_stride_arg, reinterpret_cast<hipStream_t>(stream)));
  }}

  if (deriv_sum_out_arg == nullptr) {{
    deriv_sum_out_stride_arg = cell_dim;
    TRITON_HIP_CHECK(hipMalloc(&tmp_deriv_sum_out, sizeof(double) * (size_t)5 * deriv_sum_out_stride_arg));
    deriv_sum_out_arg = reinterpret_cast<double*>(tmp_deriv_sum_out);
    TRITON_HIP_CHECK(hipMemsetAsync(
        deriv_sum_out_arg, 0, sizeof(double) * (size_t)5 * deriv_sum_out_stride_arg, reinterpret_cast<hipStream_t>(stream)));
  }}

  if (self_repair_sum_out_arg == nullptr) {{
    self_repair_sum_out_stride_arg = cell_dim;
    TRITON_HIP_CHECK(hipMalloc(&tmp_self_repair_sum_out, sizeof({value_type}) * (size_t)5 * self_repair_sum_out_stride_arg));
    self_repair_sum_out_arg = reinterpret_cast<{value_type}*>(tmp_self_repair_sum_out);
  }}

  {count_cast}
  void* _a0 = (void*)&input;
  void* _a1 = (void*)&params;
  void* _a2 = (void*)&output_deriv;
  void* _a3 = (void*)&deriv_sum_in;
  void* _a4 = (void*)&self_repair_config;
  void* _a5 = (void*)&input_deriv_arg;
  void* _a6 = (void*)&params_deriv_arg;
  void* _a7 = (void*)&value_sum_out_arg;
  void* _a8 = (void*)&deriv_sum_out_arg;
  void* _a9 = (void*)&self_repair_sum_out_arg;
  void* _a10 = (void*)&cell_dim;
  void* _a11 = (void*)&have_dropout_mask;
  void* _a12 = (void*)&num_rows;
  void* _a13 = (void*)&input_stride;
  void* _a14 = (void*)&params_stride;
  void* _a15 = (void*)&output_deriv_stride;
  void* _a16 = (void*)&deriv_sum_in_stride;
  void* _a17 = (void*)&input_deriv_stride_arg;
  void* _a18 = (void*)&params_deriv_stride_arg;
  void* _a19 = (void*)&value_sum_out_stride_arg;
  void* _a20 = (void*)&deriv_sum_out_stride_arg;
  void* _a21 = (void*)&self_repair_sum_out_stride_arg;
  void* _a22 = (void*)&count_f32;
  void* _args[] = {{
      _a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7, _a8, _a9, _a10,
      _a11, _a12, _a13, _a14, _a15, _a16, _a17, _a18, _a19, _a20, _a21, _a22
  }};
  TRITON_HIP_CHECK(hipModuleLaunchKernel(
      g_{spec.c_name}_function,
      (unsigned)((cell_dim + {BWD_BLOCK_N - 1}) / {BWD_BLOCK_N}),
      (unsigned)((num_rows + {BWD_BLOCK_M - 1}) / {BWD_BLOCK_M}), 1,
      {spec.macro}_NUM_THREADS, 1, 1,
      {shared_mem},
      reinterpret_cast<hipStream_t>(stream),
      _args,
      nullptr));

  TRITON_HIP_CHECK(hipStreamSynchronize(reinterpret_cast<hipStream_t>(stream)));

  if (tmp_input_deriv != nullptr) {{
    TRITON_HIP_CHECK(hipFree(tmp_input_deriv));
  }}
  if (tmp_params_deriv != nullptr) {{
    TRITON_HIP_CHECK(hipFree(tmp_params_deriv));
  }}
  if (tmp_value_sum_out != nullptr) {{
    TRITON_HIP_CHECK(hipFree(tmp_value_sum_out));
  }}
  if (tmp_deriv_sum_out != nullptr) {{
    TRITON_HIP_CHECK(hipFree(tmp_deriv_sum_out));
  }}
  if (tmp_self_repair_sum_out != nullptr) {{
    TRITON_HIP_CHECK(hipFree(tmp_self_repair_sum_out));
  }}
  return;
}}
"""


def _write_combined_launcher(headers: list[Path], specs: tuple[KernelSpec, ...], shared_mem: dict[str, int]) -> Path:
    out_path = OUTPUT_DIR / "triton_lstm.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    bodies = []
    for spec in specs:
        if spec.mode == "forward":
            bodies.append(_make_forward_launcher(spec, shared_mem[spec.c_name]))
        else:
            bodies.append(_make_backward_launcher(spec, shared_mem[spec.c_name]))
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_lstm.py -- DO NOT EDIT\n"
        "// HIP module launchers for Triton LSTM kernels.\n\n"
        "#include \"triton_lstm.h\"\n"
        f"{includes}\n\n"
        "#include <hip/hip_runtime_api.h>\n\n"
        "#include <cstdio>\n"
        "#include <cstdlib>\n"
        "#include <cstddef>\n"
        "#include <mutex>\n\n"
        "#define TRITON_HIP_CHECK(call)                                       \\\n"
        "  do {                                                               \\\n"
        "    hipError_t _err = (call);                                        \\\n"
        "    if (_err != hipSuccess) {                                        \\\n"
        "      fprintf(stderr, \"[triton_lstm] HIP error %d: %s at %s:%d\\n\", \\\n"
        "              (int)_err, hipGetErrorString(_err), __FILE__, __LINE__); \\\n"
        "      abort();                                                       \\\n"
        "    }                                                                \\\n"
        "  } while (0)\n\n"
        + "\n\n".join(bodies)
        + "\n",
        encoding="utf-8",
    )
    return out_path


def build_shared_object(source: Path, output_so: Path) -> dict[str, object]:
    dtk_root = Path(os.environ.get("DTKROOT", "/opt/dtk-25.04.2"))
    hipcc = Path(os.environ.get("HIPCC", str(dtk_root / "bin" / "hipcc")))
    if output_so.exists():
        output_so.unlink()
    command = [
        str(hipcc),
        "-shared",
        "-fPIC",
        "-std=c++17",
        "-I",
        str(source.parent),
        "-I",
        str(dtk_root / "hip" / "include"),
        "-I",
        str(dtk_root / "include"),
        str(source),
        "-o",
        str(output_so),
    ]
    output_so.parent.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    return {
        "command": shlex.join(command),
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "output_so": str(output_so),
        "output_exists": output_so.exists(),
    }


def _resolve_output_so(arg_output_so: Path | None) -> Path:
    if arg_output_so is not None:
        return arg_output_so
    expected = os.environ.get("KERNEL_TEST_EXPECTED_ARTIFACT")
    if expected:
        return Path(expected)
    return OUTPUT_DIR / "triton_lstm.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile lstm for Hygon DTK/HIP")
    parser.add_argument("--arch", default=DEFAULT_ARCH, help=f"Target HIP arch (default: {DEFAULT_ARCH})")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; ignored for HIP")
    parser.add_argument("--kernel", default=None, help="Optional C ABI function name to compile")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    selected = [spec for spec in KERNEL_SPECS if args.kernel in {None, "all", spec.c_name, spec.kernel_name}]
    if not selected:
        raise SystemExit(f"Unknown lstm kernel: {args.kernel}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stage_dir = args.stage_dir or OUTPUT_DIR
    output_so = _resolve_output_so(args.output_so)
    compiled_records: list[dict[str, Any]] = []
    stage_files: list[str] = []
    hsaco_headers: list[Path] = []
    shared_mem: dict[str, int] = {}
    failed: list[str] = []

    for spec in selected:
        try:
            compiled, hsaco, kernel_name, num_threads, kernel_shared = compile_kernel(spec, args.arch)
            stage_files.extend(_write_stage_files(spec, compiled, stage_dir))
            hsaco_headers.append(_write_bytes_header(spec, hsaco, kernel_name, args.arch, num_threads))
            shared_mem[spec.c_name] = kernel_shared
            compiled_records.append(
                {
                    "c_name": spec.c_name,
                    "kernel_name": kernel_name,
                    "hsaco_header": str(hsaco_headers[-1]),
                    "num_threads": num_threads,
                    "shared_mem": kernel_shared,
                    "status": "ready",
                }
            )
        except Exception as exc:
            failed.append(spec.c_name)
            compiled_records.append({"c_name": spec.c_name, "status": "failed", "error": repr(exc)})

    build: dict[str, object] = {"status": "skipped", "reason": "compile failures present"}
    c_header = None
    cc_launcher = None
    if not failed and len(selected) == len(KERNEL_SPECS):
        c_header = _write_combined_header(KERNEL_SPECS)
        cc_launcher = _write_combined_launcher(hsaco_headers, KERNEL_SPECS, shared_mem)
        build = build_shared_object(cc_launcher, output_so)
    elif not failed:
        build = {"status": "ready", "reason": "single-kernel compile requested; module launcher not rebuilt"}

    generated_files = sorted(str(path) for path in OUTPUT_DIR.glob("triton_*lstm*"))
    status = "ready" if not failed and (len(selected) != len(KERNEL_SPECS) or (build.get("returncode") == 0 and build.get("output_exists"))) else "failed"
    manifest = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "lstm",
        "backend": "amd",
        "target_backend": "hip",
        "arch": args.arch,
        "kernel_count": len(KERNEL_SPECS),
        "selected_count": len(selected),
        "compiled_count": len([record for record in compiled_records if record.get("status") == "ready"]),
        "failed_count": len(failed),
        "status": status,
        "stage_dir": str(stage_dir),
        "kernels": compiled_records,
        "stage_files": stage_files,
        "headers": [str(path) for path in hsaco_headers] + ([str(c_header)] if c_header else []),
        "launcher": str(cc_launcher) if cc_launcher else "",
        "output_so": str(output_so),
        "generated_files": generated_files,
        "build": build,
        "triton_version": getattr(triton, "__version__", "unknown"),
    }
    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0 if status == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
