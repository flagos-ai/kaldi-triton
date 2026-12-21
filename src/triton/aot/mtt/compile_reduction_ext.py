#!/usr/bin/env python3
"""AOT compiler for cudamatrix/reduction_ext on the MTT MUSA platform."""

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

from kernels.cudamatrix.reduction_ext import (
    frobenius_norm_kernel_f32,
    group_transform_reduce_kernel_f32,
    transform_reduce_mat_cols_kernel_f32,
    transform_reduce_mat_rows_kernel_f32,
    vec_transform_reduce_kernel_f32,
)

try:
    from triton.compiler.compiler import AttrsDescriptor
except Exception:  # pragma: no cover - Triton version dependent
    AttrsDescriptor = None


OUTPUT_DIR = ROOT / "generated" / "cudamatrix"
DEFAULT_ARCH = 31
DEFAULT_BLOCK_COLS = 128
DEFAULT_BLOCK_ROWS = 128
DEFAULT_BLOCK_VEC = 512
DEFAULT_BLOCK_M = 1
DEFAULT_BLOCK_GS = 32

MODES: tuple[tuple[str, str, int], ...] = (
    ("l0", "L0", 0),
    ("l1", "L1", 1),
    ("l2", "L2", 2),
    ("linf", "LINF", 3),
    ("lp", "LP", 4),
)

REFERENCE_KERNELS = (
    "frobenius_norm_kernel_f32",
    "transform_reduce_mat_cols_kernel_f32",
    "transform_reduce_mat_rows_kernel_f32",
    "group_transform_reduce_kernel_f32",
    "vec_transform_reduce_kernel_f32",
)


@dataclass(frozen=True)
class KernelSpec:
    c_name: str
    header_stem: str
    jit_fn: Any
    signature: dict[str, str]
    constants: dict[str, int]
    ptr_indices: tuple[int, ...]
    params: tuple[tuple[str, str], ...]
    args: tuple[str, ...]
    grid: tuple[str, str, str]
    public_decl: str | None = None

    @property
    def kernel_name(self) -> str:
        return self.header_stem.removeprefix("triton_")

    @property
    def macro(self) -> str:
        return self.header_stem.upper()

    @property
    def symbol(self) -> str:
        return "".join(part.title() for part in self.kernel_name.split("_"))

    @property
    def token(self) -> str:
        return self.c_name.strip("_")


def _attrs_descriptor(ptr_indices: tuple[int, ...]):
    if AttrsDescriptor is None:
        return None
    if hasattr(AttrsDescriptor, "from_hints"):
        return AttrsDescriptor.from_hints({idx: 16 for idx in ptr_indices})
    return AttrsDescriptor(divisible_by_16=set(ptr_indices), equal_to_1=set())


def build_kernel_specs(
    block_cols: int,
    block_rows: int,
    block_vec: int,
    block_m: int,
    block_gs: int,
) -> tuple[KernelSpec, ...]:
    specs: list[KernelSpec] = [
        KernelSpec(
            "triton_frobenius_norm_f32",
            "triton_frobenius_norm_f32",
            frobenius_norm_kernel_f32,
            {
                "result_ptr": "*fp32",
                "mat_ptr": "*fp32",
                "rows": "i32",
                "cols": "i32",
                "mat_stride": "i32",
                "BLOCK_COLS": "constexpr",
            },
            {"BLOCK_COLS": block_cols},
            (0, 1),
            (
                ("float*", "result"),
                ("const float*", "mat"),
                ("int", "rows"),
                ("int", "cols"),
                ("int", "mat_stride"),
            ),
            ("result", "mat", "rows", "cols", "mat_stride"),
            ("rows", "1", "1"),
            "void triton_frobenius_norm_f32(\n"
            "    float* result, const float* mat,\n"
            "    int rows, int cols, int mat_stride, CUstream stream);",
        ),
    ]

    for mode_name, mode_macro, mode_value in MODES:
        specs.extend(
            [
                KernelSpec(
                    f"_triton_matcols_{mode_name}_f32",
                    f"triton_transform_reduce_mat_cols_{mode_name}_f32",
                    transform_reduce_mat_cols_kernel_f32,
                    {
                        "result_ptr": "*fp32",
                        "mat_ptr": "*fp32",
                        "rows": "i32",
                        "cols": "i32",
                        "mat_stride": "i32",
                        "power": "fp32",
                        "MODE": "constexpr",
                        "BLOCK_COLS": "constexpr",
                    },
                    {"MODE": mode_value, "BLOCK_COLS": block_cols},
                    (0, 1),
                    (
                        ("float*", "result"),
                        ("const float*", "mat"),
                        ("int", "rows"),
                        ("int", "cols"),
                        ("int", "mat_stride"),
                        ("float", "power"),
                    ),
                    ("result", "mat", "rows", "cols", "mat_stride", "power"),
                    ("rows", "1", "1"),
                ),
                KernelSpec(
                    f"_triton_matrows_{mode_name}_f32",
                    f"triton_transform_reduce_mat_rows_{mode_name}_f32",
                    transform_reduce_mat_rows_kernel_f32,
                    {
                        "result_ptr": "*fp32",
                        "mat_ptr": "*fp32",
                        "rows": "i32",
                        "cols": "i32",
                        "mat_stride": "i32",
                        "power": "fp32",
                        "MODE": "constexpr",
                        "BLOCK_ROWS": "constexpr",
                    },
                    {"MODE": mode_value, "BLOCK_ROWS": block_rows},
                    (0, 1),
                    (
                        ("float*", "result"),
                        ("const float*", "mat"),
                        ("int", "rows"),
                        ("int", "cols"),
                        ("int", "mat_stride"),
                        ("float", "power"),
                    ),
                    ("result", "mat", "rows", "cols", "mat_stride", "power"),
                    ("cols", "1", "1"),
                ),
                KernelSpec(
                    f"_triton_group_{mode_name if mode_name != 'l0' else 'l0norm'}_f32",
                    f"triton_group_transform_reduce_{mode_name}_f32",
                    group_transform_reduce_kernel_f32,
                    {
                        "y_ptr": "*fp32",
                        "x_ptr": "*fp32",
                        "rows": "i32",
                        "y_cols": "i32",
                        "src_stride": "i32",
                        "y_stride": "i32",
                        "group_size": "i32",
                        "power": "fp32",
                        "MODE": "constexpr",
                        "BLOCK_M": "constexpr",
                        "BLOCK_GS": "constexpr",
                    },
                    {"MODE": mode_value, "BLOCK_M": block_m, "BLOCK_GS": block_gs},
                    (0, 1),
                    (
                        ("float*", "y"),
                        ("const float*", "x"),
                        ("int", "rows"),
                        ("int", "y_cols"),
                        ("int", "src_stride"),
                        ("int", "y_stride"),
                        ("int", "group_size"),
                        ("float", "power"),
                    ),
                    ("y", "x", "rows", "y_cols", "src_stride", "y_stride", "group_size", "power"),
                    (f"(rows + {block_m} - 1) / {block_m}", "y_cols", "1"),
                ),
                KernelSpec(
                    f"_triton_vec_{mode_name}_f32",
                    f"triton_vec_transform_reduce_{mode_name}_f32",
                    vec_transform_reduce_kernel_f32,
                    {
                        "result_ptr": "*fp32",
                        "vec_ptr": "*fp32",
                        "dim": "i32",
                        "power": "fp32",
                        "MODE": "constexpr",
                        "BLOCK": "constexpr",
                    },
                    {"MODE": mode_value, "BLOCK": block_vec},
                    (0, 1),
                    (
                        ("float*", "result"),
                        ("const float*", "vec"),
                        ("int", "dim"),
                        ("float", "power"),
                    ),
                    ("result", "vec", "dim", "power"),
                    (f"(dim + {block_vec} - 1) / {block_vec}", "1", "1"),
                ),
            ]
        )

    return tuple(specs)


PUBLIC_DECLS = (
    "void triton_frobenius_norm_f32(\n"
    "    float* result, const float* mat,\n"
    "    int rows, int cols, int mat_stride, CUstream stream);",
    "void triton_transform_reduce_mat_cols_f32(\n"
    "    float* result, const float* mat,\n"
    "    int rows, int cols, int mat_stride,\n"
    "    float power, CUstream stream);",
    "void triton_transform_reduce_mat_rows_f32(\n"
    "    float* result, const float* mat,\n"
    "    int rows, int cols, int mat_stride,\n"
    "    float power, CUstream stream);",
    "void triton_group_transform_reduce_f32(\n"
    "    float* y, const float* x,\n"
    "    int rows, int y_cols,\n"
    "    int src_stride, int y_stride,\n"
    "    int group_size, float power, CUstream stream);",
    "void triton_vec_transform_reduce_f32(\n"
    "    float* result, const float* vec,\n"
    "    int dim, float power, CUstream stream);",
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
    out_path = OUTPUT_DIR / f"{spec.header_stem}_mubin.h"
    chunks = (len(mubin) + 15) // 16
    hex_lines = []
    for idx, offset in enumerate(range(0, len(mubin), 16)):
        chunk = mubin[offset : offset + 16]
        values = ", ".join(f"0x{byte:02x}" for byte in chunk)
        comma = "," if idx < chunks - 1 else ""
        hex_lines.append(f"    {values}{comma}")
    out_path.write_text(
        f"""\
// AUTO-GENERATED by aot/mtt/compile_reduction_ext.py -- DO NOT EDIT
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
    out_path = OUTPUT_DIR / "triton_reduction_ext.h"
    decls = "\n\n".join(PUBLIC_DECLS)
    out_path.write_text(
        "// AUTO-GENERATED by aot/mtt/compile_reduction_ext.py -- DO NOT EDIT\n"
        "// C/C++ callable interface for Triton reduction_ext kernels.\n"
        "#pragma once\n\n"
        "#ifndef CUstream\n"
        "typedef void* CUstream;\n"
        "#endif\n"
        "\n"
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


def _make_launcher(spec: KernelSpec, shared_mem: int, *, public: bool = False) -> str:
    param_str = ",\n    ".join(f"{ctype} {name}" for ctype, name in spec.params)
    arg_lines = "\n  ".join(f"void* _a{idx} = (void*)&{name};" for idx, name in enumerate(spec.args))
    arg_array = ", ".join(f"_a{idx}" for idx in range(len(spec.args)))
    gx, gy, gz = spec.grid
    var_token = spec.token
    fn_linkage = 'extern "C"' if public else "static"
    return f"""\
static MUmodule g_{var_token}_module = nullptr;
static MUfunction g_{var_token}_function = nullptr;
static std::once_flag g_{var_token}_once;

static void {spec.c_name}_init(void) {{
  std::call_once(g_{var_token}_once, []() {{
    TRITON_MU_CHECK(muInit(0));
    TRITON_MU_CHECK(muModuleLoadData(&g_{var_token}_module, k{spec.symbol}Mubin));
    TRITON_MU_CHECK(muModuleGetFunction(
        &g_{var_token}_function, g_{var_token}_module, {spec.macro}_KERNEL_NAME));
  }});
}}

{fn_linkage} void {spec.c_name}(
    {param_str},
    CUstream stream) {{
  {spec.c_name}_init();
  {arg_lines}
  void* _args[] = {{ {arg_array} }};
  TRITON_MU_CHECK(muLaunchKernel(
      g_{var_token}_function,
      (unsigned)({gx}), (unsigned)({gy}), (unsigned)({gz}),
      {spec.macro}_NUM_THREADS, 1, 1,
      {shared_mem},
      reinterpret_cast<MUstream>(stream),
      _args,
      nullptr));
}}
"""


def _dispatcher_group() -> str:
    return """\
extern "C" void triton_group_transform_reduce_f32(
    float* y, const float* x,
    int rows, int y_cols,
    int src_stride, int y_stride,
    int group_size, float power, CUstream stream) {
  if (power == 0.0f) {
    _triton_group_l0norm_f32(y, x, rows, y_cols, src_stride, y_stride, group_size, power, stream);
  } else if (power == 1.0f) {
    _triton_group_l1_f32(y, x, rows, y_cols, src_stride, y_stride, group_size, power, stream);
  } else if (power == 2.0f) {
    _triton_group_l2_f32(y, x, rows, y_cols, src_stride, y_stride, group_size, power, stream);
  } else if (std::isinf(power)) {
    _triton_group_linf_f32(y, x, rows, y_cols, src_stride, y_stride, group_size, power, stream);
  } else {
    _triton_group_lp_f32(y, x, rows, y_cols, src_stride, y_stride, group_size, power, stream);
  }
}
"""


def _dispatcher_mat_cols() -> str:
    return """\
extern "C" void triton_transform_reduce_mat_cols_f32(
    float* result, const float* mat,
    int rows, int cols, int mat_stride,
    float power, CUstream stream) {
  if (power == 0.0f) {
    _triton_matcols_l0_f32(result, mat, rows, cols, mat_stride, power, stream);
  } else if (power == 1.0f) {
    _triton_matcols_l1_f32(result, mat, rows, cols, mat_stride, power, stream);
  } else if (power == 2.0f) {
    _triton_matcols_l2_f32(result, mat, rows, cols, mat_stride, power, stream);
  } else if (std::isinf(power)) {
    _triton_matcols_linf_f32(result, mat, rows, cols, mat_stride, power, stream);
  } else {
    _triton_matcols_lp_f32(result, mat, rows, cols, mat_stride, power, stream);
  }
}
"""


def _dispatcher_mat_rows() -> str:
    return """\
extern "C" void triton_transform_reduce_mat_rows_f32(
    float* result, const float* mat,
    int rows, int cols, int mat_stride,
    float power, CUstream stream) {
  if (power == 0.0f) {
    _triton_matrows_l0_f32(result, mat, rows, cols, mat_stride, power, stream);
  } else if (power == 1.0f) {
    _triton_matrows_l1_f32(result, mat, rows, cols, mat_stride, power, stream);
  } else if (power == 2.0f) {
    _triton_matrows_l2_f32(result, mat, rows, cols, mat_stride, power, stream);
  } else if (std::isinf(power)) {
    _triton_matrows_linf_f32(result, mat, rows, cols, mat_stride, power, stream);
  } else {
    _triton_matrows_lp_f32(result, mat, rows, cols, mat_stride, power, stream);
  }
}
"""


def _dispatcher_vec() -> str:
    return """\
extern "C" void triton_vec_transform_reduce_f32(
    float* result, const float* vec,
    int dim, float power, CUstream stream) {
  if (power == 0.0f) {
    _triton_vec_l0_f32(result, vec, dim, power, stream);
  } else if (power == 1.0f) {
    _triton_vec_l1_f32(result, vec, dim, power, stream);
  } else if (power == 2.0f) {
    _triton_vec_l2_f32(result, vec, dim, power, stream);
  } else if (std::isinf(power)) {
    _triton_vec_linf_f32(result, vec, dim, power, stream);
  } else {
    _triton_vec_lp_f32(result, vec, dim, power, stream);
  }
}
"""


def _write_combined_launcher(specs: tuple[KernelSpec, ...], headers: list[Path], shared_mem: dict[str, int]) -> Path:
    out_path = OUTPUT_DIR / "triton_reduction_ext.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    bodies: list[str] = []
    for spec in specs:
        bodies.append(_make_launcher(spec, shared_mem[spec.c_name], public=spec.c_name == "triton_frobenius_norm_f32"))
    body_text = "\n\n".join(bodies)
    out_path.write_text(
        "// AUTO-GENERATED by aot/mtt/compile_reduction_ext.py -- DO NOT EDIT\n"
        "// MUSA Driver API launchers for Triton reduction_ext kernels.\n\n"
        "#include \"triton_reduction_ext.h\"\n"
        f"{includes}\n\n"
        "#include <musa.h>\n\n"
        "#include <cmath>\n"
        "#include <cstdio>\n"
        "#include <cstdlib>\n"
        "#include <mutex>\n\n"
        "#define TRITON_MU_CHECK(call)                                         \\\n"
        "  do {                                                                \\\n"
        "    MUresult _err = (call);                                           \\\n"
        "    if (_err != MUSA_SUCCESS) {                                       \\\n"
        "      const char* _err_str = nullptr;                                 \\\n"
        "      muGetErrorString(_err, &_err_str);                              \\\n"
        "      fprintf(stderr, \"[triton_reduction_ext] MUSA Driver error %d: %s at %s:%d\\n\", \\\n"
        "              (int)_err, _err_str ? _err_str : \"unknown\", __FILE__, __LINE__); \\\n"
        "      abort();                                                        \\\n"
        "    }                                                                 \\\n"
        "  } while (0)\n\n"
        f"{body_text}\n\n"
        f"{_dispatcher_group()}\n"
        f"{_dispatcher_mat_cols()}\n"
        f"{_dispatcher_mat_rows()}\n"
        f"{_dispatcher_vec()}",
        encoding="utf-8",
    )
    return out_path


def _resolve_output_so(arg_output_so: Path | None) -> Path:
    if arg_output_so is not None:
        return arg_output_so
    expected = os.environ.get("KERNEL_TEST_EXPECTED_ARTIFACT")
    if expected:
        return Path(expected)
    return OUTPUT_DIR / "triton_reduction_ext.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile reduction_ext for MTT MUSA")
    parser.add_argument("--arch", type=int, default=DEFAULT_ARCH, help=f"Target MUSA arch (default: {DEFAULT_ARCH})")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; maps to --arch when set")
    parser.add_argument("--block-cols", type=int, default=DEFAULT_BLOCK_COLS)
    parser.add_argument("--block-rows", type=int, default=DEFAULT_BLOCK_ROWS)
    parser.add_argument("--block-vec", type=int, default=DEFAULT_BLOCK_VEC)
    parser.add_argument("--block-m", type=int, default=DEFAULT_BLOCK_M)
    parser.add_argument("--block-gs", type=int, default=DEFAULT_BLOCK_GS)
    parser.add_argument("--kernel", default=None, help="Optional C ABI, internal function, or generated header stem to compile")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.sm is not None:
        args.arch = args.sm

    specs = build_kernel_specs(args.block_cols, args.block_rows, args.block_vec, args.block_m, args.block_gs)
    compile_all = args.kernel in {None, "all", "reduction_ext"}
    selected = [
        spec
        for spec in specs
        if compile_all or args.kernel in {spec.c_name, spec.kernel_name, spec.header_stem}
    ]
    if not selected:
        raise SystemExit(f"Unknown reduction_ext kernel: {args.kernel}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stage_dir = args.stage_dir or Path(os.environ.get("KERNEL_TEST_STAGE_DIR", OUTPUT_DIR))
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
                    "header_stem": spec.header_stem,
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
            compiled_records.append(
                {
                    "c_name": spec.c_name,
                    "header_stem": spec.header_stem,
                    "status": "failed",
                    "error": repr(exc),
                }
            )

    c_header = None
    cc_launcher = None
    generated_files = [str(path) for path in mubin_headers]
    if not failed and len(selected) == len(specs):
        c_header = _write_combined_header()
        cc_launcher = _write_combined_launcher(specs, mubin_headers, shared_mem)
        generated_files.extend([str(c_header), str(cc_launcher)])

    status = "ready" if not failed and (len(selected) != len(specs) or cc_launcher is not None) else "failed"
    manifest = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "reduction_ext",
        "backend": "mtgpu",
        "target_backend": "musa",
        "arch": args.arch,
        "reference_kernel_count": len(REFERENCE_KERNELS),
        "reference_kernels": list(REFERENCE_KERNELS),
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
