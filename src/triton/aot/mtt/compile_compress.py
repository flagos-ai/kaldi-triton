#!/usr/bin/env python3
"""AOT compiler for cudamatrix/compress on the MTT MUSA platform."""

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

from kernels.cudamatrix.compress import (
    compress_bounds_check_kernel,
    compress_no_bounds_check_kernel,
    compress_uint8_sign_kernel,
    uncompress_kernel,
)

try:
    from triton.compiler.compiler import AttrsDescriptor
except Exception:  # pragma: no cover - Triton version dependent
    AttrsDescriptor = None


OUTPUT_DIR = ROOT / "generated" / "cudamatrix"
DEFAULT_ARCH = 31
BLOCK_R = 8
BLOCK_C = 32

DTYPE_INT8 = 0
DTYPE_UINT8 = 1
DTYPE_INT16 = 2
DTYPE_UINT16 = 3

DTYPE_SPECS = (
    (DTYPE_INT8, "int8", "int8_t", "*i8", "-128, 127"),
    (DTYPE_UINT8, "uint8", "uint8_t", "*i8", "0, 255"),
    (DTYPE_INT16, "int16", "int16_t", "*i16", "-32768, 32767"),
    (DTYPE_UINT16, "uint16", "uint16_t", "*i16", "0, 65535"),
)


@dataclass(frozen=True)
class KernelSpec:
    c_name: str
    source_kernel: str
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


def _make_specs() -> tuple[KernelSpec, ...]:
    specs: list[KernelSpec] = [
        KernelSpec(
            c_name="triton_compress_uint8_sign",
            source_kernel="compress_uint8_sign_kernel",
            jit_fn=compress_uint8_sign_kernel,
            signature={
                "src_ptr": "*fp32",
                "rows": "i32",
                "cols": "i32",
                "src_stride": "i32",
                "dest_ptr": "*i8",
                "dest_stride": "i32",
                "BLOCK_R": "constexpr",
                "BLOCK_C": "constexpr",
            },
            constants={"BLOCK_R": BLOCK_R, "BLOCK_C": BLOCK_C},
            ptr_indices=(0, 4),
            params=(
                ("const float*", "src"),
                ("int", "rows"),
                ("int", "cols"),
                ("int", "src_stride"),
                ("uint8_t*", "dest"),
                ("int", "dest_stride"),
            ),
            args=("src", "rows", "cols", "src_stride", "dest", "dest_stride"),
            grid=(f"(rows + {BLOCK_R - 1}) / {BLOCK_R}", f"(cols + {BLOCK_C - 1}) / {BLOCK_C}", "1"),
            decl=(
                "void triton_compress_uint8_sign_init(void);\n"
                "// dest[i,j] = (src[i,j] > 0) ? 1 : 0  (uint8 binary sign compression)\n"
                "void triton_compress_uint8_sign(\n"
                "    const float* src, int rows, int cols, int src_stride,\n"
                "    uint8_t* dest, int dest_stride, CUstream stream);"
            ),
        )
    ]

    for dtype_code, short_name, c_type, ptr_type, info in DTYPE_SPECS:
        for prefix, source_name, jit_fn, comment in (
            (
                "triton_compress_bounds_check",
                "compress_bounds_check_kernel",
                compress_bounds_check_kernel,
                f"clamp(round(src[i,j]*inv_scale), [{info}])",
            ),
            (
                "triton_compress_no_bounds_check",
                "compress_no_bounds_check_kernel",
                compress_no_bounds_check_kernel,
                f"({c_type}) round(src[i,j]*inv_scale)  (no bounds check)",
            ),
        ):
            fn = f"{prefix}_{short_name}"
            specs.append(
                KernelSpec(
                    c_name=fn,
                    source_kernel=source_name,
                    jit_fn=jit_fn,
                    signature={
                        "src_ptr": "*fp32",
                        "rows": "i32",
                        "cols": "i32",
                        "src_stride": "i32",
                        "dest_ptr": ptr_type,
                        "dest_stride": "i32",
                        "inv_scale": "fp32",
                        "DTYPE": "constexpr",
                        "BLOCK_R": "constexpr",
                        "BLOCK_C": "constexpr",
                    },
                    constants={"DTYPE": dtype_code, "BLOCK_R": BLOCK_R, "BLOCK_C": BLOCK_C},
                    ptr_indices=(0, 4),
                    params=(
                        ("const float*", "src"),
                        ("int", "rows"),
                        ("int", "cols"),
                        ("int", "src_stride"),
                        (f"{c_type}*", "dest"),
                        ("int", "dest_stride"),
                        ("float", "inv_scale"),
                    ),
                    args=("src", "rows", "cols", "src_stride", "dest", "dest_stride", "inv_scale"),
                    grid=(f"(rows + {BLOCK_R - 1}) / {BLOCK_R}", f"(cols + {BLOCK_C - 1}) / {BLOCK_C}", "1"),
                    decl=(
                        f"void {fn}_init(void);\n"
                        f"// dest[i,j] = {comment}\n"
                        f"void {fn}(\n"
                        f"    const float* src, int rows, int cols, int src_stride,\n"
                        f"    {c_type}* dest, int dest_stride, float inv_scale, CUstream stream);"
                    ),
                )
            )

    for dtype_code, short_name, c_type, ptr_type, _info in DTYPE_SPECS:
        fn = f"triton_uncompress_{short_name}"
        specs.append(
            KernelSpec(
                c_name=fn,
                source_kernel="uncompress_kernel",
                jit_fn=uncompress_kernel,
                signature={
                    "dest_ptr": "*fp32",
                    "rows": "i32",
                    "cols": "i32",
                    "dest_stride": "i32",
                    "src_ptr": ptr_type,
                    "src_stride": "i32",
                    "scale": "fp32",
                    "DTYPE": "constexpr",
                    "BLOCK_R": "constexpr",
                    "BLOCK_C": "constexpr",
                },
                constants={"DTYPE": dtype_code, "BLOCK_R": BLOCK_R, "BLOCK_C": BLOCK_C},
                ptr_indices=(0, 4),
                params=(
                    ("float*", "dest"),
                    ("int", "rows"),
                    ("int", "cols"),
                    ("int", "dest_stride"),
                    (f"const {c_type}*", "src"),
                    ("int", "src_stride"),
                    ("float", "scale"),
                ),
                args=("dest", "rows", "cols", "dest_stride", "src", "src_stride", "scale"),
                grid=(f"(rows + {BLOCK_R - 1}) / {BLOCK_R}", f"(cols + {BLOCK_C - 1}) / {BLOCK_C}", "1"),
                decl=(
                    f"void {fn}_init(void);\n"
                    f"// dest[i,j] = float(src[i,j]) * scale  ({c_type} -> float)\n"
                    f"void {fn}(\n"
                    f"    float* dest, int rows, int cols, int dest_stride,\n"
                    f"    const {c_type}* src, int src_stride, float scale, CUstream stream);"
                ),
            )
        )

    return tuple(specs)


KERNEL_SPECS = _make_specs()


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
// AUTO-GENERATED by aot/mtt/compile_compress.py -- DO NOT EDIT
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
    out_path = OUTPUT_DIR / "triton_compress.h"
    decls = "\n\n".join(spec.decl for spec in specs)
    out_path.write_text(
        "// AUTO-GENERATED by aot/mtt/compile_compress.py -- DO NOT EDIT\n"
        "// C/C++ callable interface for Triton compress kernels.\n"
        "// Type naming exception: no _f32 suffix; integer type names are used directly.\n"
        "#pragma once\n\n"
        "typedef void* CUstream;\n"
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
    out_path = OUTPUT_DIR / "triton_compress.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    bodies = "\n\n".join(_make_launcher(spec, shared_mem[spec.c_name]) for spec in specs)
    out_path.write_text(
        "// AUTO-GENERATED by aot/mtt/compile_compress.py -- DO NOT EDIT\n"
        "// MUSA Driver API launchers for Triton compress kernels.\n\n"
        "#include \"triton_compress.h\"\n"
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
        "      fprintf(stderr, \"[triton_compress] MUSA Driver error %d: %s at %s:%d\\n\", \\\n"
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
    return OUTPUT_DIR / "triton_compress.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile compress for MTT MUSA")
    parser.add_argument("--arch", type=int, default=DEFAULT_ARCH, help=f"Target MUSA arch (default: {DEFAULT_ARCH})")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; maps to --arch when set")
    parser.add_argument("--kernel", default=None, help="Optional C ABI function name to compile")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.sm is not None:
        args.arch = args.sm

    compile_all = args.kernel in {None, "compress"}
    selected = [
        spec
        for spec in KERNEL_SPECS
        if compile_all or args.kernel in {spec.c_name, spec.kernel_name, spec.source_kernel}
    ]
    if not selected:
        raise SystemExit(f"Unknown compress kernel: {args.kernel}")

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
                    "source_kernel": spec.source_kernel,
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
                    "source_kernel": spec.source_kernel,
                    "status": "failed",
                    "error": repr(exc),
                }
            )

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
        "module": "compress",
        "backend": "mtgpu",
        "target_backend": "musa",
        "arch": args.arch,
        "kernel_count": len(KERNEL_SPECS),
        "reference_kernel_count": 4,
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
