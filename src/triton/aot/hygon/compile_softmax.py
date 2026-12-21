#!/usr/bin/env python3
"""AOT compiler for cudamatrix/softmax_norm on the Hygon DTK/HIP platform."""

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

from kernels.cudamatrix.softmax_norm import (
    diff_log_softmax_kernel_f32,
    diff_softmax_kernel_f32,
    log_softmax_kernel_f32,
    normalize_per_row_kernel_f32,
    softmax_kernel_f32,
)

try:
    from triton.compiler.compiler import AttrsDescriptor
except Exception:  # pragma: no cover - Triton version dependent
    AttrsDescriptor = None


OUTPUT_DIR = ROOT / "generated" / "cudamatrix"
DEFAULT_ARCH = "gfx936"
DEFAULT_BLOCK_N = 256


@dataclass(frozen=True)
class KernelSpec:
    c_name: str
    jit_fn: Any
    signature: dict[str, str]
    constants: dict[str, int]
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


def _attrs_descriptor():
    if AttrsDescriptor is None:
        return None
    if hasattr(AttrsDescriptor, "from_hints"):
        return AttrsDescriptor.from_hints({0: 16, 1: 16})
    return AttrsDescriptor(divisible_by_16={0, 1}, equal_to_1=set())


def build_kernel_specs(block_n: int) -> tuple[KernelSpec, ...]:
    softmax_params = (
        ("float*", "out"),
        ("const float*", "inp"),
        ("int", "rows"),
        ("int", "cols"),
        ("int", "in_stride"),
        ("int", "out_stride"),
    )
    softmax_args = ("out", "inp", "rows", "cols", "in_stride", "out_stride")
    diff_softmax_params = (
        ("float*", "out"),
        ("const float*", "value"),
        ("const float*", "diff"),
        ("int", "rows"),
        ("int", "cols"),
        ("int", "val_stride"),
        ("int", "diff_stride"),
        ("int", "out_stride"),
    )
    diff_softmax_args = ("out", "value", "diff", "rows", "cols", "val_stride", "diff_stride", "out_stride")
    diff_log_softmax_params = (
        ("float*", "in_deriv"),
        ("const float*", "out_value"),
        ("const float*", "out_deriv"),
        ("int", "rows"),
        ("int", "cols"),
        ("int", "outval_stride"),
        ("int", "outderiv_stride"),
        ("int", "inderiv_stride"),
    )
    diff_log_softmax_args = (
        "in_deriv",
        "out_value",
        "out_deriv",
        "rows",
        "cols",
        "outval_stride",
        "outderiv_stride",
        "inderiv_stride",
    )
    normalize_params = (
        ("float*", "out"),
        ("const float*", "inp"),
        ("int", "rows"),
        ("int", "cols"),
        ("int", "in_stride"),
        ("int", "out_stride"),
        ("float", "target_rms"),
        ("int", "add_log_stddev"),
    )
    normalize_args = ("out", "inp", "rows", "cols", "in_stride", "out_stride", "target_rms", "add_log_stddev")
    return (
        KernelSpec(
            "triton_softmax_f32",
            softmax_kernel_f32,
            {"out_ptr": "*fp32", "inp_ptr": "*fp32", "rows": "i32", "cols": "i32", "in_stride": "i32", "out_stride": "i32", "BLOCK_N": "constexpr"},
            {"BLOCK_N": block_n},
            softmax_params,
            softmax_args,
            ("rows", "1", "1"),
            "void triton_softmax_f32_init(void);\n"
            "void triton_softmax_f32(float* out, const float* inp,\n"
            "                        int rows, int cols,\n"
            "                        int in_stride, int out_stride,\n"
            "                        CUstream stream);",
        ),
        KernelSpec(
            "triton_log_softmax_f32",
            log_softmax_kernel_f32,
            {"out_ptr": "*fp32", "inp_ptr": "*fp32", "rows": "i32", "cols": "i32", "in_stride": "i32", "out_stride": "i32", "BLOCK_N": "constexpr"},
            {"BLOCK_N": block_n},
            softmax_params,
            softmax_args,
            ("rows", "1", "1"),
            "void triton_log_softmax_f32_init(void);\n"
            "void triton_log_softmax_f32(float* out, const float* inp,\n"
            "                            int rows, int cols,\n"
            "                            int in_stride, int out_stride,\n"
            "                            CUstream stream);",
        ),
        KernelSpec(
            "triton_diff_softmax_f32",
            diff_softmax_kernel_f32,
            {"out_ptr": "*fp32", "value_ptr": "*fp32", "diff_ptr": "*fp32", "rows": "i32", "cols": "i32", "val_stride": "i32", "diff_stride": "i32", "out_stride": "i32", "BLOCK_N": "constexpr"},
            {"BLOCK_N": block_n},
            diff_softmax_params,
            diff_softmax_args,
            ("rows", "1", "1"),
            "void triton_diff_softmax_f32_init(void);\n"
            "void triton_diff_softmax_f32(float* out, const float* value,\n"
            "                             const float* diff,\n"
            "                             int rows, int cols,\n"
            "                             int val_stride, int diff_stride, int out_stride,\n"
            "                             CUstream stream);",
        ),
        KernelSpec(
            "triton_diff_log_softmax_f32",
            diff_log_softmax_kernel_f32,
            {"in_deriv_ptr": "*fp32", "out_value_ptr": "*fp32", "out_deriv_ptr": "*fp32", "rows": "i32", "cols": "i32", "outval_stride": "i32", "outderiv_stride": "i32", "inderiv_stride": "i32", "BLOCK_N": "constexpr"},
            {"BLOCK_N": block_n},
            diff_log_softmax_params,
            diff_log_softmax_args,
            ("rows", "1", "1"),
            "void triton_diff_log_softmax_f32_init(void);\n"
            "void triton_diff_log_softmax_f32(float* in_deriv,\n"
            "                                  const float* out_value,\n"
            "                                  const float* out_deriv,\n"
            "                                  int rows, int cols,\n"
            "                                  int outval_stride, int outderiv_stride,\n"
            "                                  int inderiv_stride,\n"
            "                                  CUstream stream);",
        ),
        KernelSpec(
            "triton_normalize_per_row_f32",
            normalize_per_row_kernel_f32,
            {"out_ptr": "*fp32", "inp_ptr": "*fp32", "rows": "i32", "cols": "i32", "in_stride": "i32", "out_stride": "i32", "target_rms": "fp32", "add_log_stddev": "i32", "BLOCK_N": "constexpr"},
            {"BLOCK_N": block_n},
            normalize_params,
            normalize_args,
            ("rows", "1", "1"),
            "void triton_normalize_per_row_f32_init(void);\n"
            "void triton_normalize_per_row_f32(float* out, const float* inp,\n"
            "                                   int rows, int cols,\n"
            "                                   int in_stride, int out_stride,\n"
            "                                   float target_rms, int add_log_stddev,\n"
            "                                   CUstream stream);",
        ),
    )


def compile_kernel(spec: KernelSpec, arch: str):
    target = GPUTarget("hip", arch, 0)
    backend = backends["amd"].compiler(target)
    options = backend.parse_options({"num_warps": 4, "num_stages": 0, "kernel_name": spec.kernel_name, "opt_level": "O1"})
    source = ASTSource(fn=spec.jit_fn, signature=spec.signature, constants=spec.constants, attrs=_attrs_descriptor())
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
        chunk = hsaco[offset:offset + 16]
        values = ", ".join(f"0x{byte:02x}" for byte in chunk)
        comma = "," if idx < chunks - 1 else ""
        hex_lines.append(f"    {values}{comma}")
    out_path.write_text(
        f"""\
// AUTO-GENERATED by aot/hygon/compile_softmax.py -- DO NOT EDIT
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
    out_path = OUTPUT_DIR / "triton_softmax.h"
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_softmax.py -- DO NOT EDIT\n"
        "// C/C++ callable interface for Triton softmax kernels.\n"
        "#pragma once\n\n"
        "#if defined(HAVE_CUDA) && HAVE_CUDA == 1 && !defined(__IS_HIP_COMPILE__) && !defined(__HIP_PLATFORM_AMD__)\n"
        "#include <cuda.h>\n"
        "#else\n"
        "#ifndef CUstream\n"
        "typedef void* CUstream;\n"
        "#endif\n"
        "#endif\n\n"
        "#ifdef __cplusplus\n"
        "extern \"C\" {\n"
        "#endif\n\n"
        + "\n\n".join(spec.decl for spec in specs)
        + "\n\n#ifdef __cplusplus\n"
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
static hipModule_t g_{symbol}_module = nullptr;
static hipFunction_t g_{symbol}_function = nullptr;
static std::once_flag g_{symbol}_once;

extern "C" void {spec.c_name}_init(void) {{
  std::call_once(g_{symbol}_once, []() {{
    TRITON_HIP_CHECK(hipInit(0));
    TRITON_HIP_CHECK(hipModuleLoadData(&g_{symbol}_module, k{spec.symbol}Hsaco));
    TRITON_HIP_CHECK(hipModuleGetFunction(&g_{symbol}_function,
                                          g_{symbol}_module,
                                          {spec.macro}_KERNEL_NAME));
  }});
  return;
}}

extern "C" void {spec.c_name}(
    {param_str},
    CUstream stream) {{
  {spec.c_name}_init();
  {arg_lines}
  void* _args[] = {{ {arg_array} }};
  TRITON_HIP_CHECK(hipModuleLaunchKernel(
      g_{symbol}_function,
      (unsigned)({gx}), (unsigned)({gy}), (unsigned)({gz}),
      {spec.macro}_NUM_THREADS, 1, 1,
      {shared_mem},
      reinterpret_cast<hipStream_t>(stream),
      _args,
      nullptr));
  return;
}}
"""


def _write_combined_launcher(headers: list[Path], specs: tuple[KernelSpec, ...], shared_mem: dict[str, int]) -> Path:
    out_path = OUTPUT_DIR / "triton_softmax.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    bodies = "\n\n".join(_make_launcher(spec, shared_mem[spec.c_name]) for spec in specs)
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_softmax.py -- DO NOT EDIT\n"
        "// HIP module launchers for Triton softmax kernels.\n\n"
        "#include \"triton_softmax.h\"\n"
        f"{includes}\n\n"
        "#include <hip/hip_runtime_api.h>\n\n"
        "#include <cstdio>\n"
        "#include <cstdlib>\n"
        "#include <mutex>\n\n"
        "#define TRITON_HIP_CHECK(call)                                          \\\n"
        "  do {                                                                  \\\n"
        "    hipError_t _err = (call);                                           \\\n"
        "    if (_err != hipSuccess) {                                           \\\n"
        "      fprintf(stderr, \"[triton_softmax] HIP error %d: %s at %s:%d\\n\", \\\n"
        "              (int)_err, hipGetErrorString(_err), __FILE__, __LINE__); \\\n"
        "      abort();                                                         \\\n"
        "    }                                                                   \\\n"
        "  } while (0)\n\n"
        f"{bodies}",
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
    return OUTPUT_DIR / "triton_softmax.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile softmax_norm for Hygon DTK/HIP")
    parser.add_argument("--arch", default=DEFAULT_ARCH, help=f"Target HIP arch (default: {DEFAULT_ARCH})")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; ignored for HIP")
    parser.add_argument("--block-n", type=int, default=DEFAULT_BLOCK_N)
    parser.add_argument("--kernel", default=None, help="Optional C ABI function name to compile")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    specs = build_kernel_specs(args.block_n)
    selected = [spec for spec in specs if args.kernel in {None, "all", spec.c_name, spec.kernel_name}]
    if not selected:
        raise SystemExit(f"Unknown softmax_norm kernel: {args.kernel}")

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
    if not failed and len(selected) == len(specs):
        c_header = _write_combined_header(specs)
        cc_launcher = _write_combined_launcher(hsaco_headers, specs, shared_mem)
        build = build_shared_object(cc_launcher, output_so)
    elif not failed:
        build = {"status": "ready", "reason": "single-kernel compile requested; module launcher not rebuilt"}

    generated_files = sorted(str(path) for path in OUTPUT_DIR.glob("triton_*softmax*"))
    status = "ready" if not failed and (len(selected) != len(specs) or (build.get("returncode") == 0 and build.get("output_exists"))) else "failed"
    manifest = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "softmax_norm",
        "backend": "amd",
        "target_backend": "hip",
        "arch": args.arch,
        "kernel_count": len(specs),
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
