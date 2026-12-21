#!/usr/bin/env python3
"""AOT compiler for cudamatrix/trace_and_diag on the Hygon DTK/HIP platform."""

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

from kernels.cudamatrix.trace_and_diag import (
    add_diag_mat_mat_MN_kernel_f32,
    add_diag_mat_mat_MNT_kernel_f32,
    add_diag_mat_mat_MTN_kernel_f32,
    add_diag_packed_kernel_f32,
    scale_diag_packed_kernel_f32,
    set_diag_kernel_f32,
    set_diag_packed_kernel_f32,
    trace_mat_mat_kernel_f32,
    trace_mat_mat_trans_kernel_f32,
    vec_copy_diag_from_packed_kernel_f32,
)

try:
    from triton.compiler.compiler import AttrsDescriptor
except Exception:  # pragma: no cover - Triton version dependent
    AttrsDescriptor = None


OUTPUT_DIR = ROOT / "generated" / "cudamatrix"
DEFAULT_ARCH = "gfx936"
BLOCK_M = 16
BLOCK_N = 16
BLOCK_K = 128
BLOCK_D = 64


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


def build_kernel_specs() -> tuple[KernelSpec, ...]:
    trace_params = (
        ("float*", "result"),
        ("const float*", "A"),
        ("const float*", "B"),
        ("int", "rows"),
        ("int", "cols"),
        ("int", "A_stride"),
        ("int", "B_stride"),
    )
    trace_args = ("result", "A", "B", "rows", "cols", "A_stride", "B_stride")
    trace_mat_params = (
        ("float*", "result"),
        ("const float*", "A"),
        ("const float*", "B"),
        ("int", "A_rows"),
        ("int", "A_cols"),
        ("int", "A_stride"),
        ("int", "B_stride"),
    )
    trace_mat_args = ("result", "A", "B", "A_rows", "A_cols", "A_stride", "B_stride")
    add_diag_params = (
        ("float*", "v"),
        ("const float*", "M"),
        ("const float*", "N"),
        ("float", "alpha"),
        ("float", "beta"),
        ("int", "rows"),
        ("int", "cols"),
        ("int", "M_stride"),
        ("int", "N_stride"),
    )
    add_diag_args = ("v", "M", "N", "alpha", "beta", "rows", "cols", "M_stride", "N_stride")
    add_diag_mtn_params = (
        ("float*", "v"),
        ("const float*", "M"),
        ("const float*", "N"),
        ("float", "alpha"),
        ("float", "beta"),
        ("int", "cols"),
        ("int", "rows"),
        ("int", "M_stride"),
        ("int", "N_stride"),
    )
    add_diag_mtn_args = ("v", "M", "N", "alpha", "beta", "cols", "rows", "M_stride", "N_stride")
    set_diag_params = (
        ("float*", "mat"),
        ("float", "value"),
        ("int", "rows"),
        ("int", "cols"),
        ("int", "stride"),
    )
    set_diag_args = ("mat", "value", "rows", "cols", "stride")
    packed_params = (("float*", "mat"), ("float", "value"), ("int", "dim"))
    packed_args = ("mat", "value", "dim")
    vec_copy_params = (("float*", "dst"), ("const float*", "src"), ("int", "dim"))
    vec_copy_args = ("dst", "src", "dim")
    return (
        KernelSpec(
            "triton_trace_mat_mat_trans_f32",
            trace_mat_mat_trans_kernel_f32,
            {"result_ptr": "*fp32", "A_ptr": "*fp32", "B_ptr": "*fp32", "rows": "i32", "cols": "i32", "A_stride": "i32", "B_stride": "i32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr"},
            {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N},
            (0, 1, 2),
            trace_params,
            trace_args,
            (f"(rows + {BLOCK_M - 1}) / {BLOCK_M}", f"(cols + {BLOCK_N - 1}) / {BLOCK_N}", "1"),
            "void triton_trace_mat_mat_trans_f32_init(void);\n"
            "void triton_trace_mat_mat_trans_f32(float* result, const float* A,\n"
            "                                      const float* B,\n"
            "                                      int rows, int cols,\n"
            "                                      int A_stride, int B_stride,\n"
            "                                      CUstream stream);",
        ),
        KernelSpec(
            "triton_trace_mat_mat_f32",
            trace_mat_mat_kernel_f32,
            {"result_ptr": "*fp32", "A_ptr": "*fp32", "B_ptr": "*fp32", "A_rows": "i32", "A_cols": "i32", "A_stride": "i32", "B_stride": "i32", "BLOCK_M": "constexpr", "BLOCK_K": "constexpr", "PARTIAL_COLS": "constexpr"},
            {"BLOCK_M": BLOCK_M, "BLOCK_K": BLOCK_N, "PARTIAL_COLS": 1},
            (0, 1, 2),
            trace_mat_params,
            trace_mat_args,
            (f"(A_rows + {BLOCK_M - 1}) / {BLOCK_M}", f"(A_cols + {BLOCK_N - 1}) / {BLOCK_N}", "1"),
            "void triton_trace_mat_mat_f32_init(void);\n"
            "void triton_trace_mat_mat_f32(float* result, const float* A,\n"
            "                                const float* B,\n"
            "                                int A_rows, int A_cols,\n"
            "                                int A_stride, int B_stride,\n"
            "                                CUstream stream);",
        ),
        KernelSpec(
            "triton_add_diag_mat_mat_MNT_f32",
            add_diag_mat_mat_MNT_kernel_f32,
            {"v_ptr": "*fp32", "M_ptr": "*fp32", "N_ptr": "*fp32", "alpha": "fp32", "beta": "fp32", "rows": "i32", "cols": "i32", "M_stride": "i32", "N_stride": "i32", "BLOCK_K": "constexpr"},
            {"BLOCK_K": BLOCK_K},
            (0, 1, 2),
            add_diag_params,
            add_diag_args,
            ("rows", "1", "1"),
            "void triton_add_diag_mat_mat_MNT_f32_init(void);\n"
            "void triton_add_diag_mat_mat_MNT_f32(float* v, const float* M,\n"
            "                                       const float* N,\n"
            "                                       float alpha, float beta,\n"
            "                                       int rows, int cols,\n"
            "                                       int M_stride, int N_stride,\n"
            "                                       CUstream stream);",
        ),
        KernelSpec(
            "triton_add_diag_mat_mat_MTN_f32",
            add_diag_mat_mat_MTN_kernel_f32,
            {"v_ptr": "*fp32", "M_ptr": "*fp32", "N_ptr": "*fp32", "alpha": "fp32", "beta": "fp32", "cols": "i32", "rows": "i32", "M_stride": "i32", "N_stride": "i32", "BLOCK_K": "constexpr"},
            {"BLOCK_K": BLOCK_K},
            (0, 1, 2),
            add_diag_mtn_params,
            add_diag_mtn_args,
            ("cols", "1", "1"),
            "void triton_add_diag_mat_mat_MTN_f32_init(void);\n"
            "void triton_add_diag_mat_mat_MTN_f32(float* v, const float* M,\n"
            "                                       const float* N,\n"
            "                                       float alpha, float beta,\n"
            "                                       int cols, int rows,\n"
            "                                       int M_stride, int N_stride,\n"
            "                                       CUstream stream);",
        ),
        KernelSpec(
            "triton_add_diag_mat_mat_MN_f32",
            add_diag_mat_mat_MN_kernel_f32,
            {"v_ptr": "*fp32", "M_ptr": "*fp32", "N_ptr": "*fp32", "alpha": "fp32", "beta": "fp32", "out_dim": "i32", "reduce_dim": "i32", "M_stride": "i32", "N_stride": "i32", "BLOCK_K": "constexpr"},
            {"BLOCK_K": BLOCK_K},
            (0, 1, 2),
            add_diag_mtn_params,
            add_diag_mtn_args,
            ("cols", "1", "1"),
            "void triton_add_diag_mat_mat_MN_f32_init(void);\n"
            "void triton_add_diag_mat_mat_MN_f32(float* v, const float* M,\n"
            "                                      const float* N,\n"
            "                                      float alpha, float beta,\n"
            "                                      int cols, int rows,\n"
            "                                      int M_stride, int N_stride,\n"
            "                                      CUstream stream);",
        ),
        KernelSpec(
            "triton_set_diag_f32",
            set_diag_kernel_f32,
            {"mat_ptr": "*fp32", "value": "fp32", "rows": "i32", "cols": "i32", "stride": "i32", "BLOCK": "constexpr"},
            {"BLOCK": BLOCK_D},
            (0,),
            set_diag_params,
            set_diag_args,
            (f"((rows < cols ? rows : cols) + {BLOCK_D - 1}) / {BLOCK_D}", "1", "1"),
            "void triton_set_diag_f32_init(void);\n"
            "void triton_set_diag_f32(float* mat, float value,\n"
            "                         int rows, int cols, int stride,\n"
            "                         CUstream stream);",
        ),
        KernelSpec(
            "triton_set_diag_packed_f32",
            set_diag_packed_kernel_f32,
            {"mat_ptr": "*fp32", "value": "fp32", "dim_size": "i32", "BLOCK": "constexpr"},
            {"BLOCK": BLOCK_D},
            (0,),
            packed_params,
            packed_args,
            (f"(dim + {BLOCK_D - 1}) / {BLOCK_D}", "1", "1"),
            "void triton_set_diag_packed_f32_init(void);\n"
            "void triton_set_diag_packed_f32(float* mat, float value,\n"
            "                                int dim, CUstream stream);",
        ),
        KernelSpec(
            "triton_add_diag_packed_f32",
            add_diag_packed_kernel_f32,
            {"mat_ptr": "*fp32", "value": "fp32", "dim_size": "i32", "BLOCK": "constexpr"},
            {"BLOCK": BLOCK_D},
            (0,),
            packed_params,
            packed_args,
            (f"(dim + {BLOCK_D - 1}) / {BLOCK_D}", "1", "1"),
            "void triton_add_diag_packed_f32_init(void);\n"
            "void triton_add_diag_packed_f32(float* mat, float value,\n"
            "                                int dim, CUstream stream);",
        ),
        KernelSpec(
            "triton_scale_diag_packed_f32",
            scale_diag_packed_kernel_f32,
            {"mat_ptr": "*fp32", "value": "fp32", "dim_size": "i32", "BLOCK": "constexpr"},
            {"BLOCK": BLOCK_D},
            (0,),
            packed_params,
            packed_args,
            (f"(dim + {BLOCK_D - 1}) / {BLOCK_D}", "1", "1"),
            "void triton_scale_diag_packed_f32_init(void);\n"
            "void triton_scale_diag_packed_f32(float* mat, float value,\n"
            "                                  int dim, CUstream stream);",
        ),
        KernelSpec(
            "triton_vec_copy_diag_from_packed_f32",
            vec_copy_diag_from_packed_kernel_f32,
            {"dst_ptr": "*fp32", "src_ptr": "*fp32", "dim_size": "i32", "BLOCK": "constexpr"},
            {"BLOCK": BLOCK_D},
            (0, 1),
            vec_copy_params,
            vec_copy_args,
            (f"(dim + {BLOCK_D - 1}) / {BLOCK_D}", "1", "1"),
            "void triton_vec_copy_diag_from_packed_f32_init(void);\n"
            "void triton_vec_copy_diag_from_packed_f32(float* dst, const float* src,\n"
            "                                          int dim, CUstream stream);",
        ),
    )


def compile_kernel(spec: KernelSpec, arch: str):
    target = GPUTarget("hip", arch, 0)
    backend = backends["amd"].compiler(target)
    options = backend.parse_options({"num_warps": 4, "num_stages": 0, "kernel_name": spec.kernel_name, "opt_level": "O1"})
    source = ASTSource(fn=spec.jit_fn, signature=spec.signature, constants=spec.constants, attrs=_attrs_descriptor(spec.ptr_indices))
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


def _write_bytes_header(spec: KernelSpec, hsaco: bytes, kernel_name: str, arch: str, num_threads: int, shared_mem: int) -> Path:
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
// AUTO-GENERATED by aot/hygon/compile_trace_diag.py -- DO NOT EDIT
// arch={arch}, threads_per_block={num_threads}, shared={shared_mem}
#pragma once

#include <stddef.h>

#define {spec.macro}_KERNEL_NAME  "{kernel_name}"
#define {spec.macro}_ARCH         "{arch}"
#define {spec.macro}_NUM_THREADS  {num_threads}
#define {spec.macro}_SHARED       {shared_mem}

static const unsigned char k{spec.symbol}Hsaco[] = {{
{chr(10).join(hex_lines)}
}};

static const size_t k{spec.symbol}HsacoSize = sizeof(k{spec.symbol}Hsaco);
""",
        encoding="utf-8",
    )
    return out_path


def _write_combined_header(specs: tuple[KernelSpec, ...]) -> Path:
    out_path = OUTPUT_DIR / "triton_trace_diag.h"
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_trace_diag.py -- DO NOT EDIT\n"
        "// C/C++ callable interface for Triton trace and diagonal kernels.\n"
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
    out_path = OUTPUT_DIR / "triton_trace_diag.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    bodies = "\n\n".join(_make_launcher(spec, shared_mem[spec.c_name]) for spec in specs)
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_trace_diag.py -- DO NOT EDIT\n"
        "// HIP module launchers for Triton trace and diagonal kernels.\n\n"
        "#include \"triton_trace_diag.h\"\n"
        f"{includes}\n\n"
        "#include <hip/hip_runtime_api.h>\n\n"
        "#include <cstdio>\n"
        "#include <cstdlib>\n"
        "#include <mutex>\n\n"
        "#define TRITON_HIP_CHECK(call)                                                    \\\n"
        "  do {                                                                            \\\n"
        "    hipError_t _err = (call);                                                     \\\n"
        "    if (_err != hipSuccess) {                                                     \\\n"
        "      fprintf(stderr, \"[triton_trace_diag] HIP error %d: %s at %s:%d\\n\",       \\\n"
        "              (int)_err, hipGetErrorString(_err), __FILE__, __LINE__);           \\\n"
        "      abort();                                                                   \\\n"
        "    }                                                                             \\\n"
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
    return OUTPUT_DIR / "triton_trace_diag.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile trace_and_diag for Hygon DTK/HIP")
    parser.add_argument("--arch", default=DEFAULT_ARCH, help=f"Target HIP arch (default: {DEFAULT_ARCH})")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; ignored for HIP")
    parser.add_argument("--kernel", default=None, help="Optional C ABI function name to compile")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    specs = build_kernel_specs()
    selected = [spec for spec in specs if args.kernel in {None, "all", spec.c_name, spec.kernel_name}]
    if not selected:
        raise SystemExit(f"Unknown trace_and_diag kernel: {args.kernel}")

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
            hsaco_headers.append(_write_bytes_header(spec, hsaco, kernel_name, args.arch, num_threads, kernel_shared))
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

    generated_paths = [*hsaco_headers]
    if c_header:
        generated_paths.append(c_header)
    if cc_launcher:
        generated_paths.append(cc_launcher)
    if output_so.exists():
        generated_paths.append(output_so)
    generated_files = [str(path) for path in generated_paths]
    status = "ready" if not failed and (len(selected) != len(specs) or (build.get("returncode") == 0 and build.get("output_exists"))) else "failed"
    manifest = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "trace_and_diag",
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
