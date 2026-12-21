#!/usr/bin/env python3
"""AOT compiler for cudamatrix/compress on the Hygon DTK/HIP platform."""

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

import torch
import triton
from triton.backends import backends
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource

from kernels.cudamatrix.compress import (
    BLOCK_C,
    BLOCK_R,
    compress_bounds_check_kernel,
    compress_no_bounds_check_kernel,
    compress_uint8_sign_kernel,
    uncompress_kernel,
)

try:
    from triton.compiler.compiler import AttrsDescriptor
except Exception:  # pragma: no cover
    AttrsDescriptor = None


OUTPUT_DIR = ROOT / "generated" / "cudamatrix"
DEFAULT_ARCH = "gfx936"
DTYPE_INFO_STR = {
    0: "-128, 127",
    1: "0, 255",
    2: "-32768, 32767",
    3: "0, 65535",
}
DTYPE_VARIANTS = (
    (0, "*i8", "int8_t", "int8", torch.int8),
    (1, "*i8", "uint8_t", "uint8", torch.uint8),
    (2, "*i16", "int16_t", "int16", torch.int16),
    (3, "*i16", "uint16_t", "uint16", torch.int16),
)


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
    warmup: Any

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


def _build_warmup_inputs() -> dict[str, torch.Tensor]:
    rows = BLOCK_R
    cols = 16
    return {
        "src_f32": torch.randn(rows, cols, device="cuda", dtype=torch.float32),
        "dest_f32": torch.zeros(rows, cols, device="cuda", dtype=torch.float32),
        "dest_uint8": torch.zeros(rows, cols, device="cuda", dtype=torch.uint8),
        "dest_int8": torch.zeros(rows, cols, device="cuda", dtype=torch.int8),
        "dest_int16": torch.zeros(rows, cols, device="cuda", dtype=torch.int16),
    }


def _make_specs() -> tuple[KernelSpec, ...]:
    inputs = _build_warmup_inputs()
    rows = BLOCK_R
    cols = 16
    grid = ("(rows + 7) / 8", "(cols + 31) / 32", "1")
    specs: list[KernelSpec] = [
        KernelSpec(
            c_name="triton_compress_uint8_sign",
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
            grid=grid,
            decl=(
                "void triton_compress_uint8_sign_init(void);\n"
                "// dest[i,j] = (src[i,j] > 0) ? 1 : 0  (uint8 binary sign compression)\n"
                "void triton_compress_uint8_sign(\n"
                "    const float* src, int rows, int cols, int src_stride,\n"
                "    uint8_t* dest, int dest_stride, CUstream stream);"
            ),
            warmup=lambda: compress_uint8_sign_kernel[(1, 1)](
                inputs["src_f32"].flatten(),
                rows,
                cols,
                cols,
                inputs["dest_uint8"].flatten(),
                cols,
                BLOCK_R=BLOCK_R,
                BLOCK_C=BLOCK_C,
            ),
        )
    ]

    for dtype_code, ptr_sig, c_type, short_name, torch_dtype in DTYPE_VARIANTS:
        dest_tensor = inputs["dest_int8"] if dtype_code == 0 else (inputs["dest_uint8"] if dtype_code == 1 else inputs["dest_int16"])
        specs.append(
            KernelSpec(
                c_name=f"triton_compress_bounds_check_{short_name}",
                jit_fn=compress_bounds_check_kernel,
                signature={
                    "src_ptr": "*fp32",
                    "rows": "i32",
                    "cols": "i32",
                    "src_stride": "i32",
                    "dest_ptr": ptr_sig,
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
                grid=grid,
                decl=(
                    f"void triton_compress_bounds_check_{short_name}_init(void);\n"
                    f"// dest[i,j] = clamp(round(src[i,j]*inv_scale), [{DTYPE_INFO_STR[dtype_code]}]) as {c_type}\n"
                    f"void triton_compress_bounds_check_{short_name}(\n"
                    f"    const float* src, int rows, int cols, int src_stride,\n"
                    f"    {c_type}* dest, int dest_stride, float inv_scale, CUstream stream);"
                ),
                warmup=lambda dtype_code=dtype_code, dest_tensor=dest_tensor: compress_bounds_check_kernel[(1, 1)](
                    inputs["src_f32"].flatten(),
                    rows,
                    cols,
                    cols,
                    dest_tensor.flatten(),
                    cols,
                    1.0,
                    DTYPE=dtype_code,
                    BLOCK_R=BLOCK_R,
                    BLOCK_C=BLOCK_C,
                ),
            )
        )
        specs.append(
            KernelSpec(
                c_name=f"triton_compress_no_bounds_check_{short_name}",
                jit_fn=compress_no_bounds_check_kernel,
                signature={
                    "src_ptr": "*fp32",
                    "rows": "i32",
                    "cols": "i32",
                    "src_stride": "i32",
                    "dest_ptr": ptr_sig,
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
                grid=grid,
                decl=(
                    f"void triton_compress_no_bounds_check_{short_name}_init(void);\n"
                    f"// dest[i,j] = ({c_type}) round(src[i,j]*inv_scale)  (no bounds check)\n"
                    f"void triton_compress_no_bounds_check_{short_name}(\n"
                    f"    const float* src, int rows, int cols, int src_stride,\n"
                    f"    {c_type}* dest, int dest_stride, float inv_scale, CUstream stream);"
                ),
                warmup=lambda dtype_code=dtype_code, dest_tensor=dest_tensor: compress_no_bounds_check_kernel[(1, 1)](
                    inputs["src_f32"].flatten(),
                    rows,
                    cols,
                    cols,
                    dest_tensor.flatten(),
                    cols,
                    1.0,
                    DTYPE=dtype_code,
                    BLOCK_R=BLOCK_R,
                    BLOCK_C=BLOCK_C,
                ),
            )
        )
        specs.append(
            KernelSpec(
                c_name=f"triton_uncompress_{short_name}",
                jit_fn=uncompress_kernel,
                signature={
                    "dest_ptr": "*fp32",
                    "rows": "i32",
                    "cols": "i32",
                    "dest_stride": "i32",
                    "src_ptr": ptr_sig,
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
                grid=grid,
                decl=(
                    f"void triton_uncompress_{short_name}_init(void);\n"
                    f"// dest[i,j] = float(src[i,j]) * scale  ({c_type} -> float)\n"
                    f"void triton_uncompress_{short_name}(\n"
                    f"    float* dest, int rows, int cols, int dest_stride,\n"
                    f"    const {c_type}* src, int src_stride, float scale, CUstream stream);"
                ),
                warmup=lambda dtype_code=dtype_code, dest_tensor=dest_tensor: uncompress_kernel[(1, 1)](
                    inputs["dest_f32"].flatten(),
                    rows,
                    cols,
                    cols,
                    dest_tensor.flatten(),
                    cols,
                    1.0,
                    DTYPE=dtype_code,
                    BLOCK_R=BLOCK_R,
                    BLOCK_C=BLOCK_C,
                ),
            )
        )
    return tuple(specs)


KERNEL_SPECS = _make_specs()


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
    spec.warmup()
    torch.cuda.synchronize()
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
// AUTO-GENERATED by aot/hygon/compile_compress.py -- DO NOT EDIT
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
    out_path = OUTPUT_DIR / "triton_compress.h"
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_compress.py -- DO NOT EDIT\n"
        "// C/C++ callable interface for Triton compress kernels.\n"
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
    out_path = OUTPUT_DIR / "triton_compress.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    bodies = "\n\n".join(_make_launcher(spec, shared_mem[spec.c_name]) for spec in specs)
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_compress.py -- DO NOT EDIT\n"
        "// HIP module launchers for Triton compress kernels.\n\n"
        "#include \"triton_compress.h\"\n"
        f"{includes}\n\n"
        "#include <hip/hip_runtime_api.h>\n\n"
        "#include <cstdio>\n"
        "#include <cstdlib>\n"
        "#include <mutex>\n\n"
        "#define TRITON_HIP_CHECK(call)                                            \\\n"
        "  do {                                                                    \\\n"
        "    hipError_t _err = (call);                                             \\\n"
        "    if (_err != hipSuccess) {                                             \\\n"
        "      fprintf(stderr, \"[triton_compress] HIP error %d: %s at %s:%d\\n\", \\\n"
        "              (int)_err, hipGetErrorString(_err), __FILE__, __LINE__);   \\\n"
        "      abort();                                                            \\\n"
        "    }                                                                     \\\n"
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
    return OUTPUT_DIR / "triton_compress.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile compress for Hygon DTK/HIP")
    parser.add_argument("--arch", default=DEFAULT_ARCH, help=f"Target HIP arch (default: {DEFAULT_ARCH})")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; ignored for HIP")
    parser.add_argument("--kernel", default=None, help="Optional C ABI function name to compile")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    selected = [spec for spec in KERNEL_SPECS if args.kernel in {None, "all", spec.c_name, spec.kernel_name}]
    if not selected:
        raise SystemExit(f"Unknown compress kernel: {args.kernel}")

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

    generated_files = sorted(str(path) for path in OUTPUT_DIR.glob("triton_*compress*"))
    status = "ready" if not failed and (len(selected) != len(KERNEL_SPECS) or (build.get("returncode") == 0 and build.get("output_exists"))) else "failed"
    manifest = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "compress",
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
