#!/usr/bin/env python3
"""AOT compiler for cudamatrix/indexed_ops on the Hygon DTK/HIP platform."""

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
KERNEL_TEST_SCRIPT = TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-script"
if str(KERNEL_TEST_SCRIPT) not in sys.path:
    sys.path.insert(0, str(KERNEL_TEST_SCRIPT))

from core.platform_env_record import load_platform_env  # noqa: E402

import triton
from triton.backends import backends
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource

from kernels.cudamatrix.indexed_ops import (
    comp_obj_deriv_kernel_f32,
    matrix_add_elements_kernel_f32,
    matrix_add_indexed_values_kernel_f32,
    matrix_add_to_elements_kernel_f32,
    matrix_lookup_kernel_f32,
    sy_add_tr2_kernel_f32,
    vector_copy_elements_kernel_f32,
)

try:
    from triton.compiler.compiler import AttrsDescriptor
except Exception:  # pragma: no cover - Triton version dependent
    AttrsDescriptor = None


OUTPUT_DIR = ROOT / "generated" / "cudamatrix"
DEFAULT_ARCH = "gfx936"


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


KERNEL_SPECS: tuple[KernelSpec, ...] = (
    KernelSpec(
        "triton_matrix_lookup_f32",
        matrix_lookup_kernel_f32,
        {
            "data_ptr": "*fp32",
            "rows": "i32",
            "cols": "i32",
            "stride": "i32",
            "indices_data": "*i32",
            "indices_size": "i32",
            "output_ptr": "*fp32",
        },
        {},
        (0, 4, 6),
        (
            ("const float*", "data"),
            ("int", "rows"),
            ("int", "cols"),
            ("int", "stride"),
            ("const int32_t*", "indices_data"),
            ("int", "indices_size"),
            ("float*", "output"),
        ),
        ("data", "rows", "cols", "stride", "indices_data", "indices_size", "output"),
        ("indices_size", "1", "1"),
        "void triton_matrix_lookup_f32_init(void);\n"
        "// output[ind] = data[indices[ind].first*stride + indices[ind].second]\n"
        "// indices_data: stride-2 int32 [first0, second0, first1, second1, ...]\n"
        "void triton_matrix_lookup_f32(\n"
        "    const float* data, int rows, int cols, int stride,\n"
        "    const int32_t* indices_data, int indices_size,\n"
        "    float* output, CUstream stream);",
    ),
    KernelSpec(
        "triton_comp_obj_deriv_f32",
        comp_obj_deriv_kernel_f32,
        {
            "x_data": "*i32",
            "s": "i32",
            "z_ptr": "*fp32",
            "z_rows": "i32",
            "z_cols": "i32",
            "z_stride": "i32",
            "z2_ptr": "*fp32",
            "z2_rows": "i32",
            "z2_cols": "i32",
            "z2_stride": "i32",
            "t_ptr": "*fp32",
        },
        {},
        (0, 2, 6, 10),
        (
            ("const int32_t*", "x_data"),
            ("int", "s"),
            ("const float*", "z"),
            ("int", "z_rows"),
            ("int", "z_cols"),
            ("int", "z_stride"),
            ("float*", "z2"),
            ("int", "z2_rows"),
            ("int", "z2_cols"),
            ("int", "z2_stride"),
            ("float*", "t"),
        ),
        ("x_data", "s", "z", "z_rows", "z_cols", "z_stride", "z2", "z2_rows", "z2_cols", "z2_stride", "t"),
        ("s", "1", "1"),
        "void triton_comp_obj_deriv_f32_init(void);\n"
        "// x_data: stride-3 int32 [row, col, wbits, ...]; caller must zero t[0:2].\n"
        "void triton_comp_obj_deriv_f32(\n"
        "    const int32_t* x_data, int s,\n"
        "    const float* z, int z_rows, int z_cols, int z_stride,\n"
        "    float* z2, int z2_rows, int z2_cols, int z2_stride,\n"
        "    float* t, CUstream stream);",
    ),
    KernelSpec(
        "triton_matrix_add_elements_f32",
        matrix_add_elements_kernel_f32,
        {
            "data_ptr": "*fp32",
            "rows": "i32",
            "cols": "i32",
            "stride": "i32",
            "alpha": "fp32",
            "x_data": "*i32",
            "num_elements": "i32",
        },
        {},
        (0, 5),
        (
            ("float*", "data"),
            ("int", "rows"),
            ("int", "cols"),
            ("int", "stride"),
            ("float", "alpha"),
            ("const int32_t*", "x_data"),
            ("int", "num_elements"),
        ),
        ("data", "rows", "cols", "stride", "alpha", "x_data", "num_elements"),
        ("num_elements", "1", "1"),
        "void triton_matrix_add_elements_f32_init(void);\n"
        "// data[x[i].row*stride + x[i].col] += alpha * x[i].weight\n"
        "void triton_matrix_add_elements_f32(\n"
        "    float* data, int rows, int cols, int stride, float alpha,\n"
        "    const int32_t* x_data, int num_elements, CUstream stream);",
    ),
    KernelSpec(
        "triton_matrix_add_indexed_values_f32",
        matrix_add_indexed_values_kernel_f32,
        {
            "rows": "i32",
            "cols": "i32",
            "stride": "i32",
            "alpha": "fp32",
            "indices_data": "*i32",
            "x_ptr": "*fp32",
            "s": "i32",
            "data_ptr": "*fp32",
        },
        {},
        (4, 5, 7),
        (
            ("int", "rows"),
            ("int", "cols"),
            ("int", "stride"),
            ("float", "alpha"),
            ("const int32_t*", "indices_data"),
            ("const float*", "x"),
            ("int", "s"),
            ("float*", "data"),
        ),
        ("rows", "cols", "stride", "alpha", "indices_data", "x", "s", "data"),
        ("s", "1", "1"),
        "void triton_matrix_add_indexed_values_f32_init(void);\n"
        "// data[indices[i].first*stride + indices[i].second] += alpha * x[i]\n"
        "void triton_matrix_add_indexed_values_f32(\n"
        "    int rows, int cols, int stride, float alpha,\n"
        "    const int32_t* indices_data, const float* x, int s,\n"
        "    float* data, CUstream stream);",
    ),
    KernelSpec(
        "triton_matrix_add_to_elements_f32",
        matrix_add_to_elements_kernel_f32,
        {
            "alpha": "fp32",
            "mat_ptr": "*fp32",
            "rows": "i32",
            "cols": "i32",
            "stride": "i32",
            "elements": "*i32",
        },
        {},
        (1, 5),
        (
            ("float", "alpha"),
            ("float*", "mat"),
            ("int", "rows"),
            ("int", "cols"),
            ("int", "stride"),
            ("const int32_t*", "elements"),
        ),
        ("alpha", "mat", "rows", "cols", "stride", "elements"),
        ("rows", "1", "1"),
        "void triton_matrix_add_to_elements_f32_init(void);\n"
        "// For each row: col=elements[row]; if col>=0: mat[row*stride+col] += alpha\n"
        "void triton_matrix_add_to_elements_f32(\n"
        "    float alpha, float* mat, int rows, int cols, int stride,\n"
        "    const int32_t* elements, CUstream stream);",
    ),
    KernelSpec(
        "triton_vector_copy_elements_f32",
        vector_copy_elements_kernel_f32,
        {
            "data_ptr": "*fp32",
            "dim": "i32",
            "src_mat_ptr": "*fp32",
            "mat_stride": "i32",
            "transpose": "i32",
            "elements": "*i32",
        },
        {},
        (0, 2, 5),
        (
            ("float*", "data"),
            ("int", "dim"),
            ("const float*", "src_mat"),
            ("int", "mat_stride"),
            ("int32_t", "transpose"),
            ("const int32_t*", "elements"),
        ),
        ("data", "dim", "src_mat", "mat_stride", "transpose", "elements"),
        ("dim", "1", "1"),
        "void triton_vector_copy_elements_f32_init(void);\n"
        "// j=elements[i]; if transpose==0: data[i]=src_mat[j+i*mat_stride]; else data[i]=src_mat[i+j*mat_stride]\n"
        "void triton_vector_copy_elements_f32(\n"
        "    float* data, int dim, const float* src_mat, int mat_stride,\n"
        "    int32_t transpose, const int32_t* elements, CUstream stream);",
    ),
    KernelSpec(
        "triton_sy_add_tr2_f32",
        sy_add_tr2_kernel_f32,
        {
            "alpha": "fp32",
            "beta": "fp32",
            "T_ptr": "*fp32",
            "T_rows": "i32",
            "T_cols": "i32",
            "T_stride": "i32",
            "S_ptr": "*fp32",
            "S_rows": "i32",
            "S_cols": "i32",
            "S_stride": "i32",
        },
        {},
        (2, 6),
        (
            ("float", "alpha"),
            ("float", "beta"),
            ("const float*", "T"),
            ("int", "T_rows"),
            ("int", "T_cols"),
            ("int", "T_stride"),
            ("float*", "S"),
            ("int", "S_rows"),
            ("int", "S_cols"),
            ("int", "S_stride"),
        ),
        ("alpha", "beta", "T", "T_rows", "T_cols", "T_stride", "S", "S_rows", "S_cols", "S_stride"),
        ("T_rows * T_rows", "1", "1"),
        "void triton_sy_add_tr2_f32_init(void);\n"
        "// S = beta*S + alpha*T^T*T where T is lower-triangular.\n"
        "void triton_sy_add_tr2_f32(\n"
        "    float alpha, float beta,\n"
        "    const float* T, int T_rows, int T_cols, int T_stride,\n"
        "    float* S, int S_rows, int S_cols, int S_stride,\n"
        "    CUstream stream);",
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
// AUTO-GENERATED by aot/hygon/compile_indexed_ops.py -- DO NOT EDIT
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
    out_path = OUTPUT_DIR / "triton_indexed_ops.h"
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_indexed_ops.py -- DO NOT EDIT\n"
        "// C/C++ callable interface for Triton indexed_ops kernels.\n"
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
    out_path = OUTPUT_DIR / "triton_indexed_ops.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    bodies = "\n\n".join(_make_launcher(spec, shared_mem[spec.c_name]) for spec in specs)
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_indexed_ops.py -- DO NOT EDIT\n"
        "// HIP module launchers for Triton indexed_ops kernels.\n\n"
        "#include \"triton_indexed_ops.h\"\n"
        f"{includes}\n\n"
        "#include <hip/hip_runtime_api.h>\n\n"
        "#include <cstdio>\n"
        "#include <cstdlib>\n"
        "#include <mutex>\n\n"
        "#define TRITON_HIP_CHECK(call)                                               \\\n"
        "  do {                                                                       \\\n"
        "    hipError_t _err = (call);                                                \\\n"
        "    if (_err != hipSuccess) {                                                \\\n"
        "      fprintf(stderr, \"[triton_indexed_ops] HIP error %d: %s at %s:%d\\n\", \\\n"
        "              (int)_err, hipGetErrorString(_err), __FILE__, __LINE__);      \\\n"
        "      abort();                                                              \\\n"
        "    }                                                                        \\\n"
        "  } while (0)\n\n"
        f"{bodies}",
        encoding="utf-8",
    )
    return out_path


def build_shared_object(source: Path, output_so: Path) -> dict[str, object]:
    payload = load_platform_env("hygon", "compile")
    record_env = dict(payload.get("env", {}))
    toolchain = dict(payload.get("toolchain", {}))
    dtk_root = Path(os.environ.get("DTKROOT") or record_env.get("DTKROOT") or record_env.get("ROCM_PATH") or "/opt/dtk-25.04.2")
    hipcc = Path(os.environ.get("HIPCC") or toolchain.get("hipcc") or str(dtk_root / "bin" / "hipcc"))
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
        "env_record": str(payload.get("record_path") or ""),
    }


def _resolve_output_so(arg_output_so: Path | None) -> Path:
    if arg_output_so is not None:
        return arg_output_so
    expected = os.environ.get("KERNEL_TEST_EXPECTED_ARTIFACT")
    if expected:
        return Path(expected)
    return OUTPUT_DIR / "triton_indexed_ops.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile indexed_ops for Hygon DTK/HIP")
    parser.add_argument("--arch", default=DEFAULT_ARCH, help=f"Target HIP arch (default: {DEFAULT_ARCH})")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; ignored for HIP")
    parser.add_argument("--kernel", default=None, help="Optional C ABI function name to compile")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    selected = [spec for spec in KERNEL_SPECS if args.kernel in {None, "all", spec.c_name, spec.kernel_name}]
    if not selected:
        raise SystemExit(f"Unknown indexed_ops kernel: {args.kernel}")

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

    generated_files = sorted(str(path) for path in OUTPUT_DIR.glob("triton_*indexed_ops*"))
    status = "ready" if not failed and (len(selected) != len(KERNEL_SPECS) or (build.get("returncode") == 0 and build.get("output_exists"))) else "failed"
    manifest = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "indexed_ops",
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
        "env_record": str(load_platform_env("hygon", "compile").get("record_path") or ""),
        "triton_version": getattr(triton, "__version__", "unknown"),
    }
    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0 if status == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
