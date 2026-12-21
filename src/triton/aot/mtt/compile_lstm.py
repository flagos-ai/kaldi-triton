#!/usr/bin/env python3
"""AOT compiler for cudamatrix/lstm on the MTT MUSA platform."""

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
DEFAULT_ARCH = 31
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
    decl: str
    kind: str
    dtype: str
    grid: tuple[str, str, str]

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


FWD_F32_DECL = """void triton_lstm_nonlinearity_f32_init(void);
void triton_lstm_nonlinearity_f32(
    const float* in, int in_stride,
    const float* params, int params_stride,
    int out_stride, int cell_dim,
    int have_dropout_mask, int num_rows,
    float* out, CUstream stream);"""

FWD_F64_DECL = """void triton_lstm_nonlinearity_f64_init(void);
void triton_lstm_nonlinearity_f64(
    const double* in, int in_stride,
    const double* params, int params_stride,
    int out_stride, int cell_dim,
    int have_dropout_mask, int num_rows,
    double* out, CUstream stream);"""

BWD_F32_DECL = """void triton_diff_lstm_nonlinearity_f32_init(void);
void triton_diff_lstm_nonlinearity_f32(
    int cell_dim, int have_dropout_mask, int num_rows,
    const float* input, int input_stride,
    const float* params, int params_stride,
    const float* output_deriv, int output_deriv_stride,
    const double* deriv_sum_in, int deriv_sum_in_stride,
    const float* self_repair_config, double count,
    float* input_deriv, int input_deriv_stride,
    float* params_deriv, int params_deriv_stride,
    double* value_sum_out, int value_sum_out_stride,
    double* deriv_sum_out, int deriv_sum_out_stride,
    float* self_repair_sum_out, int self_repair_sum_out_stride,
    CUstream stream);"""

BWD_F64_DECL = """void triton_diff_lstm_nonlinearity_f64_init(void);
void triton_diff_lstm_nonlinearity_f64(
    int cell_dim, int have_dropout_mask, int num_rows,
    const double* input, int input_stride,
    const double* params, int params_stride,
    const double* output_deriv, int output_deriv_stride,
    const double* deriv_sum_in, int deriv_sum_in_stride,
    const double* self_repair_config, double count,
    double* input_deriv, int input_deriv_stride,
    double* params_deriv, int params_deriv_stride,
    double* value_sum_out, int value_sum_out_stride,
    double* deriv_sum_out, int deriv_sum_out_stride,
    double* self_repair_sum_out, int self_repair_sum_out_stride,
    CUstream stream);"""


FWD_F32_SIGNATURE = {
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
}

FWD_F64_SIGNATURE = dict(FWD_F32_SIGNATURE)
FWD_F64_SIGNATURE.update({"in_ptr": "*fp64", "params_ptr": "*fp64", "out_ptr": "*fp64"})

BWD_F32_SIGNATURE = {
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
}

BWD_F64_SIGNATURE = dict(BWD_F32_SIGNATURE)
BWD_F64_SIGNATURE.update(
    {
        "input_ptr": "*fp64",
        "params_ptr": "*fp64",
        "output_deriv_ptr": "*fp64",
        "self_repair_config_ptr": "*fp64",
        "input_deriv_ptr": "*fp64",
        "params_deriv_ptr": "*fp64",
        "self_repair_sum_out_ptr": "*fp64",
    }
)


KERNEL_SPECS: tuple[KernelSpec, ...] = (
    KernelSpec(
        "triton_lstm_nonlinearity_f32",
        lstm_nonlinearity_kernel_f32,
        FWD_F32_SIGNATURE,
        {"BLOCK_M": FWD_BLOCK_M, "BLOCK_N": FWD_BLOCK_N},
        (0, 1, 2),
        FWD_F32_DECL,
        "forward",
        "float",
        (f"(num_rows + {FWD_BLOCK_M - 1}) / {FWD_BLOCK_M}", f"(cell_dim + {FWD_BLOCK_N - 1}) / {FWD_BLOCK_N}", "1"),
    ),
    KernelSpec(
        "triton_lstm_nonlinearity_f64",
        lstm_nonlinearity_kernel_f64,
        FWD_F64_SIGNATURE,
        {"BLOCK_M": FWD_BLOCK_M, "BLOCK_N": FWD_BLOCK_N},
        (0, 1, 2),
        FWD_F64_DECL,
        "forward",
        "double",
        (f"(num_rows + {FWD_BLOCK_M - 1}) / {FWD_BLOCK_M}", f"(cell_dim + {FWD_BLOCK_N - 1}) / {FWD_BLOCK_N}", "1"),
    ),
    KernelSpec(
        "triton_diff_lstm_nonlinearity_f32",
        diff_lstm_nonlinearity_kernel_f32,
        BWD_F32_SIGNATURE,
        {"BLOCK_M": BWD_BLOCK_M, "BLOCK_N": BWD_BLOCK_N},
        (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
        BWD_F32_DECL,
        "backward",
        "float",
        (f"(cell_dim + {BWD_BLOCK_N - 1}) / {BWD_BLOCK_N}", f"(num_rows + {BWD_BLOCK_M - 1}) / {BWD_BLOCK_M}", "1"),
    ),
    KernelSpec(
        "triton_diff_lstm_nonlinearity_f64",
        diff_lstm_nonlinearity_kernel_f64,
        BWD_F64_SIGNATURE,
        {"BLOCK_M": BWD_BLOCK_M, "BLOCK_N": BWD_BLOCK_N},
        (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
        BWD_F64_DECL,
        "backward",
        "double",
        (f"(cell_dim + {BWD_BLOCK_N - 1}) / {BWD_BLOCK_N}", f"(num_rows + {BWD_BLOCK_M - 1}) / {BWD_BLOCK_M}", "1"),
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
        chunk = mubin[offset:offset + 16]
        values = ", ".join(f"0x{byte:02x}" for byte in chunk)
        comma = "," if idx < chunks - 1 else ""
        hex_lines.append(f"    {values}{comma}")
    out_path.write_text(
        f"""\
// AUTO-GENERATED by aot/mtt/compile_lstm.py -- DO NOT EDIT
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
    out_path = OUTPUT_DIR / "triton_lstm.h"
    decls = "\n\n".join(spec.decl for spec in specs)
    out_path.write_text(
        "// AUTO-GENERATED by aot/mtt/compile_lstm.py -- DO NOT EDIT\n"
        "// C/C++ callable interface for Triton LSTM kernels.\n"
        "#pragma once\n\n"
        "#if !defined(CUDA_VERSION)\n"
        "#ifndef CUstream\n"
        "typedef void* CUstream;\n"
        "#endif\n"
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


def _forward_launcher(spec: KernelSpec, shared_mem: int) -> str:
    scalar = spec.dtype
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
    const {scalar}* in, int in_stride,
    const {scalar}* params, int params_stride,
    int out_stride, int cell_dim,
    int have_dropout_mask, int num_rows,
    {scalar}* out, CUstream stream) {{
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
  void* _args[] = {{ _a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7, _a8 }};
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


def _backward_launcher(spec: KernelSpec, shared_mem: int) -> str:
    scalar = spec.dtype
    scalar_bytes = f"sizeof({scalar})"
    gx, gy, gz = spec.grid
    symbol = spec.c_name
    self_repair_config_type = scalar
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
    int cell_dim, int have_dropout_mask, int num_rows,
    const {scalar}* input, int input_stride,
    const {scalar}* params, int params_stride,
    const {scalar}* output_deriv, int output_deriv_stride,
    const double* deriv_sum_in, int deriv_sum_in_stride,
    const {self_repair_config_type}* self_repair_config, double count,
    {scalar}* input_deriv, int input_deriv_stride,
    {scalar}* params_deriv, int params_deriv_stride,
    double* value_sum_out, int value_sum_out_stride,
    double* deriv_sum_out, int deriv_sum_out_stride,
    {scalar}* self_repair_sum_out, int self_repair_sum_out_stride,
    CUstream stream) {{
  {spec.c_name}_init();
  MUstream mu_stream = reinterpret_cast<MUstream>(stream);
  const int input_cols = 5 * cell_dim + (have_dropout_mask ? 3 : 0);

  MUdeviceptr tmp_input_deriv = 0;
  MUdeviceptr tmp_params_deriv = 0;
  MUdeviceptr tmp_value_sum_out = 0;
  MUdeviceptr tmp_deriv_sum_out = 0;
  MUdeviceptr tmp_self_repair_sum_out = 0;

  {scalar}* input_deriv_arg = input_deriv;
  {scalar}* params_deriv_arg = params_deriv;
  double* value_sum_out_arg = value_sum_out;
  double* deriv_sum_out_arg = deriv_sum_out;
  {scalar}* self_repair_sum_out_arg = self_repair_sum_out;

  int input_deriv_stride_arg = input_deriv_stride;
  int params_deriv_stride_arg = params_deriv_stride;
  int value_sum_out_stride_arg = value_sum_out_stride;
  int deriv_sum_out_stride_arg = deriv_sum_out_stride;
  int self_repair_sum_out_stride_arg = self_repair_sum_out_stride;

  if (input_deriv_arg == nullptr) {{
    input_deriv_stride_arg = input_cols;
    tmp_input_deriv = AllocBytes({scalar_bytes} * (size_t)num_rows * input_deriv_stride_arg);
    input_deriv_arg = reinterpret_cast<{scalar}*>(tmp_input_deriv);
  }}

  if (params_deriv_arg == nullptr) {{
    params_deriv_stride_arg = cell_dim;
    tmp_params_deriv = AllocBytes({scalar_bytes} * (size_t)3 * params_deriv_stride_arg);
    params_deriv_arg = reinterpret_cast<{scalar}*>(tmp_params_deriv);
  }}
  ZeroBytes(reinterpret_cast<MUdeviceptr>(params_deriv_arg),
            {scalar_bytes} * (size_t)3 * params_deriv_stride_arg, mu_stream);

  if (value_sum_out_arg == nullptr) {{
    value_sum_out_stride_arg = cell_dim;
    tmp_value_sum_out = AllocBytes(sizeof(double) * (size_t)5 * value_sum_out_stride_arg);
    value_sum_out_arg = reinterpret_cast<double*>(tmp_value_sum_out);
    ZeroBytes(tmp_value_sum_out, sizeof(double) * (size_t)5 * value_sum_out_stride_arg, mu_stream);
  }}

  if (deriv_sum_out_arg == nullptr) {{
    deriv_sum_out_stride_arg = cell_dim;
    tmp_deriv_sum_out = AllocBytes(sizeof(double) * (size_t)5 * deriv_sum_out_stride_arg);
    deriv_sum_out_arg = reinterpret_cast<double*>(tmp_deriv_sum_out);
    ZeroBytes(tmp_deriv_sum_out, sizeof(double) * (size_t)5 * deriv_sum_out_stride_arg, mu_stream);
  }}

  if (self_repair_sum_out_arg == nullptr) {{
    self_repair_sum_out_stride_arg = cell_dim;
    tmp_self_repair_sum_out = AllocBytes({scalar_bytes} * (size_t)5 * self_repair_sum_out_stride_arg);
    self_repair_sum_out_arg = reinterpret_cast<{scalar}*>(tmp_self_repair_sum_out);
  }}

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
  const float count_f32 = static_cast<float>(count);
  void* _a22 = (void*)&count_f32;
  void* _args[] = {{
      _a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7, _a8, _a9, _a10,
      _a11, _a12, _a13, _a14, _a15, _a16, _a17, _a18, _a19, _a20, _a21, _a22
  }};
  TRITON_MU_CHECK(muLaunchKernel(
      g_{symbol}_function,
      (unsigned)({gx}), (unsigned)({gy}), (unsigned)({gz}),
      {spec.macro}_NUM_THREADS, 1, 1,
      {shared_mem},
      mu_stream,
      _args,
      nullptr));

  TRITON_MU_CHECK(muStreamSynchronize(mu_stream));

  FreeIfAllocated(tmp_input_deriv);
  FreeIfAllocated(tmp_params_deriv);
  FreeIfAllocated(tmp_value_sum_out);
  FreeIfAllocated(tmp_deriv_sum_out);
  FreeIfAllocated(tmp_self_repair_sum_out);
}}
"""


def _make_launcher(spec: KernelSpec, shared_mem: int) -> str:
    if spec.kind == "forward":
        return _forward_launcher(spec, shared_mem)
    return _backward_launcher(spec, shared_mem)


def _write_combined_launcher(specs: tuple[KernelSpec, ...], headers: list[Path], shared_mem: dict[str, int]) -> Path:
    out_path = OUTPUT_DIR / "triton_lstm.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    bodies = "\n\n".join(_make_launcher(spec, shared_mem[spec.c_name]) for spec in specs)
    out_path.write_text(
        "// AUTO-GENERATED by aot/mtt/compile_lstm.py -- DO NOT EDIT\n"
        "// MUSA Driver API launchers for Triton LSTM kernels.\n\n"
        "#include \"triton_lstm.h\"\n"
        f"{includes}\n\n"
        "#include <musa.h>\n\n"
        "#include <cstdio>\n"
        "#include <cstdlib>\n"
        "#include <cstdint>\n"
        "#include <mutex>\n\n"
        "#define TRITON_MU_CHECK(call)                                         \\\n"
        "  do {                                                                \\\n"
        "    MUresult _err = (call);                                           \\\n"
        "    if (_err != MUSA_SUCCESS) {                                       \\\n"
        "      const char* _err_str = nullptr;                                 \\\n"
        "      muGetErrorString(_err, &_err_str);                              \\\n"
        "      fprintf(stderr, \"[triton_lstm] MUSA Driver error %d: %s at %s:%d\\n\", \\\n"
        "              (int)_err, _err_str ? _err_str : \"unknown\", __FILE__, __LINE__); \\\n"
        "      abort();                                                        \\\n"
        "    }                                                                 \\\n"
        "  } while (0)\n\n"
        "namespace {\n\n"
        "MUdeviceptr AllocBytes(size_t bytes) {\n"
        "  if (bytes == 0) return 0;\n"
        "  MUdeviceptr ptr = 0;\n"
        "  TRITON_MU_CHECK(muMemAlloc(&ptr, bytes));\n"
        "  return ptr;\n"
        "}\n\n"
        "void FreeIfAllocated(MUdeviceptr ptr) {\n"
        "  if (ptr != 0) TRITON_MU_CHECK(muMemFree(ptr));\n"
        "}\n\n"
        "void ZeroBytes(MUdeviceptr ptr, size_t bytes, MUstream stream) {\n"
        "  if (ptr == 0 || bytes == 0) return;\n"
        "  TRITON_MU_CHECK(muMemsetD8Async(ptr, 0, bytes, stream));\n"
        "}\n\n"
        "}  // namespace\n\n"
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
    return OUTPUT_DIR / "triton_lstm.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile LSTM for MTT MUSA")
    parser.add_argument("--arch", type=int, default=DEFAULT_ARCH, help=f"Target MUSA arch (default: {DEFAULT_ARCH})")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; maps to --arch when set")
    parser.add_argument("--kernel", default=None, help="Optional C ABI function name to compile")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.sm is not None:
        args.arch = args.sm

    compile_all = args.kernel in {None, "lstm"}
    selected = [spec for spec in KERNEL_SPECS if compile_all or args.kernel in {spec.c_name, spec.kernel_name}]
    if not selected:
        raise SystemExit(f"Unknown lstm kernel: {args.kernel}")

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
        "module": "lstm",
        "backend": "mtgpu",
        "target_backend": "musa",
        "arch": args.arch,
        "kernel_count": len(KERNEL_SPECS),
        "reference_kernel_count": 2,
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
