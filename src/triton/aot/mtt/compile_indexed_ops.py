#!/usr/bin/env python3
"""AOT compiler for cudamatrix/indexed_ops on the MTT MUSA platform."""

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
DEFAULT_ARCH = 31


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
        "void triton_sy_add_tr2_f32(\n"
        "    float alpha, float beta,\n"
        "    const float* T, int T_rows, int T_cols, int T_stride,\n"
        "    float* S, int S_rows, int S_cols, int S_stride,\n"
        "    CUstream stream);",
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
// AUTO-GENERATED by aot/mtt/compile_indexed_ops.py -- DO NOT EDIT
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


def _write_combined_header() -> Path:
    out_path = OUTPUT_DIR / "triton_indexed_ops.h"
    decls = "\n\n".join(spec.decl for spec in KERNEL_SPECS)
    out_path.write_text(
        "// AUTO-GENERATED by aot/mtt/compile_indexed_ops.py -- DO NOT EDIT\n"
        "// C/C++ callable interface for Triton indexed_ops kernels.\n"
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


def _write_combined_launcher(headers: list[Path], shared_mem: dict[str, int]) -> Path:
    out_path = OUTPUT_DIR / "triton_indexed_ops.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    bodies = "\n\n".join(_make_launcher(spec, shared_mem[spec.c_name]) for spec in KERNEL_SPECS)
    out_path.write_text(
        "// AUTO-GENERATED by aot/mtt/compile_indexed_ops.py -- DO NOT EDIT\n"
        "// MUSA Driver API launchers for Triton indexed_ops kernels.\n\n"
        "#include \"triton_indexed_ops.h\"\n"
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
        "      fprintf(stderr, \"[triton_indexed_ops] MUSA Driver error %d: %s at %s:%d\\n\", \\\n"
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
    return OUTPUT_DIR / "triton_indexed_ops.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile indexed_ops for MTT MUSA")
    parser.add_argument("--arch", type=int, default=DEFAULT_ARCH, help=f"Target MUSA arch (default: {DEFAULT_ARCH})")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; maps to --arch when set")
    parser.add_argument("--kernel", default=None, help="Optional C ABI function name to compile")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.sm is not None:
        args.arch = args.sm

    compile_all = args.kernel in {None, "indexed_ops"}
    selected = [spec for spec in KERNEL_SPECS if compile_all or args.kernel in {spec.c_name, spec.kernel_name}]
    if not selected:
        raise SystemExit(f"Unknown indexed_ops kernel: {args.kernel}")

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
        c_header = _write_combined_header()
        cc_launcher = _write_combined_launcher(mubin_headers, shared_mem)
        generated_files.extend([str(c_header), str(cc_launcher)])

    status = "ready" if not failed and (len(selected) != len(KERNEL_SPECS) or cc_launcher is not None) else "failed"
    manifest = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "indexed_ops",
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
