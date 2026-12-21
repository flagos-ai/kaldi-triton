#!/usr/bin/env python3
"""AOT compiler for cudamatrix/trace_and_diag on the MTT MUSA platform."""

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
DEFAULT_ARCH = 31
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
        ("float*", "partial"),
        ("const float*", "A"),
        ("const float*", "B"),
        ("int", "A_rows"),
        ("int", "A_cols"),
        ("int", "A_stride"),
        ("int", "B_stride"),
    )
    trace_mat_args = ("partial", "A", "B", "A_rows", "A_cols", "A_stride", "B_stride")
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
            {
                "result_ptr": "*fp32",
                "A_ptr": "*fp32",
                "B_ptr": "*fp32",
                "rows": "i32",
                "cols": "i32",
                "A_stride": "i32",
                "B_stride": "i32",
                "BLOCK_M": "constexpr",
                "BLOCK_N": "constexpr",
            },
            {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N},
            (0, 1, 2),
            trace_params,
            trace_args,
            (f"(rows + {BLOCK_M - 1}) / {BLOCK_M}", f"(cols + {BLOCK_N - 1}) / {BLOCK_N}", "1"),
        ),
        KernelSpec(
            "triton_trace_mat_mat_f32",
            trace_mat_mat_kernel_f32,
            {
                "partial_ptr": "*fp32",
                "A_ptr": "*fp32",
                "B_ptr": "*fp32",
                "A_rows": "i32",
                "A_cols": "i32",
                "A_stride": "i32",
                "B_stride": "i32",
                "BLOCK_M": "constexpr",
                "BLOCK_K": "constexpr",
                "PARTIAL_COLS": "constexpr",
            },
            {"BLOCK_M": BLOCK_M, "BLOCK_K": BLOCK_N, "PARTIAL_COLS": BLOCK_N},
            (0, 1, 2),
            trace_mat_params,
            trace_mat_args,
            (f"(A_rows + {BLOCK_M - 1}) / {BLOCK_M}", f"(A_cols + {BLOCK_N - 1}) / {BLOCK_N}", "1"),
        ),
        KernelSpec(
            "triton_add_diag_mat_mat_MNT_f32",
            add_diag_mat_mat_MNT_kernel_f32,
            {
                "v_ptr": "*fp32",
                "M_ptr": "*fp32",
                "N_ptr": "*fp32",
                "alpha": "fp32",
                "beta": "fp32",
                "rows": "i32",
                "cols": "i32",
                "M_stride": "i32",
                "N_stride": "i32",
                "BLOCK_K": "constexpr",
            },
            {"BLOCK_K": BLOCK_K},
            (0, 1, 2),
            add_diag_params,
            add_diag_args,
            ("rows", "1", "1"),
        ),
        KernelSpec(
            "triton_add_diag_mat_mat_MTN_f32",
            add_diag_mat_mat_MTN_kernel_f32,
            {
                "v_ptr": "*fp32",
                "M_ptr": "*fp32",
                "N_ptr": "*fp32",
                "alpha": "fp32",
                "beta": "fp32",
                "cols": "i32",
                "rows": "i32",
                "M_stride": "i32",
                "N_stride": "i32",
                "BLOCK_K": "constexpr",
            },
            {"BLOCK_K": BLOCK_K},
            (0, 1, 2),
            add_diag_mtn_params,
            add_diag_mtn_args,
            ("cols", "1", "1"),
        ),
        KernelSpec(
            "triton_add_diag_mat_mat_MN_f32",
            add_diag_mat_mat_MN_kernel_f32,
            {
                "v_ptr": "*fp32",
                "M_ptr": "*fp32",
                "N_ptr": "*fp32",
                "alpha": "fp32",
                "beta": "fp32",
                "out_dim": "i32",
                "reduce_dim": "i32",
                "M_stride": "i32",
                "N_stride": "i32",
                "BLOCK_K": "constexpr",
            },
            {"BLOCK_K": BLOCK_K},
            (0, 1, 2),
            add_diag_mtn_params,
            add_diag_mtn_args,
            ("cols", "1", "1"),
        ),
        KernelSpec(
            "triton_set_diag_f32",
            set_diag_kernel_f32,
            {
                "mat_ptr": "*fp32",
                "value": "fp32",
                "rows": "i32",
                "cols": "i32",
                "stride": "i32",
                "BLOCK": "constexpr",
            },
            {"BLOCK": BLOCK_D},
            (0,),
            set_diag_params,
            set_diag_args,
            (f"((rows < cols ? rows : cols) + {BLOCK_D - 1}) / {BLOCK_D}", "1", "1"),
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
// AUTO-GENERATED by aot/mtt/compile_trace_diag.py -- DO NOT EDIT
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
    decls = []
    for spec in specs:
        param_str = ", ".join(f"{ctype} {name}" for ctype, name in spec.params)
        decls.append(f"void {spec.c_name}_init(void);\nvoid {spec.c_name}({param_str}, CUstream stream);")
    out_path = OUTPUT_DIR / "triton_trace_diag.h"
    out_path.write_text(
        "// AUTO-GENERATED by aot/mtt/compile_trace_diag.py -- DO NOT EDIT\n"
        "// C/C++ callable interface for Triton trace_and_diag kernels.\n"
        "#pragma once\n\n"
        "#if defined(HAVE_CUDA) && HAVE_CUDA == 1\n"
        "#include <cuda.h>\n"
        "#else\n"
        "#ifndef CUstream\n"
        "typedef void* CUstream;\n"
        "#endif\n"
        "#endif\n\n"
        "#ifdef __cplusplus\n"
        "extern \"C\" {\n"
        "#endif\n\n"
        + "\n\n".join(decls)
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
    out_path = OUTPUT_DIR / "triton_trace_diag.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    bodies = "\n\n".join(_make_launcher(spec, shared_mem[spec.c_name]) for spec in specs)
    out_path.write_text(
        "// AUTO-GENERATED by aot/mtt/compile_trace_diag.py -- DO NOT EDIT\n"
        "// MUSA Driver API launchers for Triton trace_and_diag kernels.\n\n"
        "#include \"triton_trace_diag.h\"\n"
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
        "      fprintf(stderr, \"[triton_trace_diag] MUSA Driver error %d: %s at %s:%d\\n\", \\\n"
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
    return OUTPUT_DIR / "triton_trace_diag.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile trace_and_diag for MTT MUSA")
    parser.add_argument("--arch", type=int, default=DEFAULT_ARCH, help=f"Target MUSA arch (default: {DEFAULT_ARCH})")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; maps to --arch when set")
    parser.add_argument("--kernel", default=None, help="Optional C ABI function name to compile")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    specs = build_kernel_specs()
    selected = [spec for spec in specs if args.kernel in {None, spec.c_name, spec.kernel_name}]
    if not selected:
        raise SystemExit(f"Unknown trace_and_diag kernel: {args.kernel}")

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

    generated_files = sorted(str(path) for path in OUTPUT_DIR.glob("triton_*trace*_mubin.h"))
    generated_files += sorted(str(path) for path in OUTPUT_DIR.glob("triton_*diag*_mubin.h"))
    generated_files += sorted(str(path) for path in OUTPUT_DIR.glob("triton_trace_diag*"))
    status = "ready" if not failed and (len(selected) != len(specs) or cc_launcher is not None) else "failed"
    manifest = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "trace_and_diag",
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
