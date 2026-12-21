#!/usr/bin/env python3
"""Build the Hygon/HIP AOT C ABI for cudamatrix fused operators.

The Hygon backend uses Triton's AMD code generator to produce HSACO and a
small HIP module launcher.  Keeping the launcher in the generated shared
object gives Kaldi the same ABI as the other migrated accelerator backends;
no Python/Triton runtime is required by the decoder.
"""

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

from kernels.cudamatrix.fused_ops import (
    matmul_bias_relu_kernel_f32,
    reorder_matmul_kernel_f32,
    residual_add_relu_kernel_f32,
    scale_bias_kernel_f32,
)

try:
    from triton.compiler.compiler import AttrsDescriptor
except Exception:  # pragma: no cover - Triton version dependent
    AttrsDescriptor = None


OUTPUT_DIR = ROOT / "generated" / "cudamatrix"
DEFAULT_ARCH = "gfx936"
BLOCK_M = 16
BLOCK_N = 16
BLOCK_K = 16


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
    matmul_sig = {
        "a_ptr": "*fp32", "b_ptr": "*fp32", "bias_ptr": "*fp32", "c_ptr": "*fp32",
        "M": "i32", "N": "i32", "K": "i32", "lda": "i32", "ldb": "i32",
        "ldc": "i32", "relu": "i32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr",
        "BLOCK_K": "constexpr",
    }
    scale_sig = {
        "x_ptr": "*fp32", "scale_ptr": "*fp32", "bias_ptr": "*fp32", "y_ptr": "*fp32",
        "rows": "i32", "cols": "i32", "x_stride": "i32", "y_stride": "i32",
        "vec_stride": "i32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr",
    }
    residual_sig = {
        "x_ptr": "*fp32", "residual_ptr": "*fp32", "y_ptr": "*fp32",
        "rows": "i32", "cols": "i32", "x_stride": "i32", "residual_stride": "i32",
        "y_stride": "i32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr",
    }
    reorder_sig = {
        "a_ptr": "*fp32", "order_ptr": "*i32", "b_ptr": "*fp32", "c_ptr": "*fp32",
        "M": "i32", "N": "i32", "K": "i32", "lda": "i32", "lorder": "i32",
        "ldb": "i32", "ldc": "i32", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr",
        "BLOCK_K": "constexpr",
    }
    return (
        KernelSpec(
            "triton_matmul_bias_relu_f32", matmul_bias_relu_kernel_f32, matmul_sig,
            {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N, "BLOCK_K": BLOCK_K}, (0, 1, 2, 3),
            (("const float*", "a"), ("const float*", "b"), ("const float*", "bias"),
             ("float*", "c"), ("int", "M"), ("int", "N"), ("int", "K"),
             ("int", "lda"), ("int", "ldb"), ("int", "ldc"), ("int", "relu")),
            ("a", "b", "bias", "c", "M", "N", "K", "lda", "ldb", "ldc", "relu"),
            ("(M + 15) / 16", "(N + 15) / 16", "1"),
        ),
        KernelSpec(
            "triton_scale_bias_f32", scale_bias_kernel_f32, scale_sig,
            {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N}, (0, 1, 2, 3),
            (("const float*", "x"), ("const float*", "scale"), ("const float*", "bias"),
             ("float*", "y"), ("int", "rows"), ("int", "cols"), ("int", "x_stride"),
             ("int", "y_stride"), ("int", "vec_stride")),
            ("x", "scale", "bias", "y", "rows", "cols", "x_stride", "y_stride", "vec_stride"),
            ("(rows + 15) / 16", "(cols + 15) / 16", "1"),
        ),
        KernelSpec(
            "triton_residual_add_relu_f32", residual_add_relu_kernel_f32, residual_sig,
            {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N}, (0, 1, 2),
            (("const float*", "x"), ("const float*", "residual"), ("float*", "y"),
             ("int", "rows"), ("int", "cols"), ("int", "x_stride"),
             ("int", "residual_stride"), ("int", "y_stride")),
            ("x", "residual", "y", "rows", "cols", "x_stride", "residual_stride", "y_stride"),
            ("(rows + 15) / 16", "(cols + 15) / 16", "1"),
        ),
        KernelSpec(
            "triton_reorder_matmul_f32", reorder_matmul_kernel_f32, reorder_sig,
            {"BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N, "BLOCK_K": BLOCK_K}, (0, 1, 2, 3),
            (("const float*", "a"), ("const int32_t*", "order"), ("const float*", "b"),
             ("float*", "c"), ("int", "M"), ("int", "N"), ("int", "K"),
             ("int", "lda"), ("int", "lorder"), ("int", "ldb"), ("int", "ldc")),
            ("a", "order", "b", "c", "M", "N", "K", "lda", "lorder", "ldb", "ldc"),
            ("(M + 15) / 16", "(N + 15) / 16", "1"),
        ),
    )


KERNEL_SPECS = build_kernel_specs()


def compile_kernel(spec: KernelSpec, arch: str):
    target = GPUTarget("hip", arch, 0)
    backend = backends["amd"].compiler(target)
    options = backend.parse_options({
        "num_warps": 4,
        "num_stages": 0,
        "kernel_name": spec.kernel_name,
        "opt_level": "O1",
    })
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
        raise RuntimeError(f"{spec.c_name}: no HSACO emitted; asm keys={sorted(compiled.asm)}")
    num_warps = getattr(compiled.metadata, "num_warps", 4)
    shared_mem = getattr(compiled.metadata, "shared", 0)
    return compiled, bytes(hsaco), str(kernel_name), int(num_warps) * 64, int(shared_mem)


def _write_bytes_header(spec: KernelSpec, hsaco: bytes, kernel_name: str, arch: str,
                        num_threads: int, shared_mem: int) -> Path:
    out_path = OUTPUT_DIR / f"{spec.c_name}_hsaco.h"
    lines = []
    for offset in range(0, len(hsaco), 16):
        chunk = hsaco[offset:offset + 16]
        lines.append("    " + ", ".join(f"0x{byte:02x}" for byte in chunk))
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_fused_ops.py -- DO NOT EDIT\n"
        f"// arch={arch}, threads_per_block={num_threads}, shared={shared_mem}\n"
        "#pragma once\n#include <stddef.h>\n\n"
        f"#define {spec.macro}_KERNEL_NAME \"{kernel_name}\"\n"
        f"#define {spec.macro}_ARCH \"{arch}\"\n"
        f"#define {spec.macro}_NUM_THREADS {num_threads}\n"
        f"#define {spec.macro}_SHARED {shared_mem}\n\n"
        f"static const unsigned char k{spec.symbol}Hsaco[] = {{\n"
        + ",\n".join(lines) + "\n};\n"
        f"static const size_t k{spec.symbol}HsacoSize = sizeof(k{spec.symbol}Hsaco);\n",
        encoding="utf-8",
    )
    return out_path


def _write_stage_files(spec: KernelSpec, compiled: Any, stage_dir: Path) -> list[str]:
    out = stage_dir / spec.kernel_name
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, payload in compiled.asm.items():
        path = out / f"{spec.kernel_name}.{name}"
        if isinstance(payload, bytes):
            path.write_bytes(payload)
        else:
            path.write_text(str(payload), encoding="utf-8")
        written.append(str(path))
    return written


def _write_combined_header() -> Path:
    decls = []
    for spec in KERNEL_SPECS:
        params = ", ".join(f"{ctype} {name}" for ctype, name in spec.params)
        decls.append(f"void {spec.c_name}_init(void);\nvoid {spec.c_name}({params}, CUstream stream);")
    path = OUTPUT_DIR / "triton_fused_ops.h"
    path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_fused_ops.py -- DO NOT EDIT\n"
        "#pragma once\n\n"
        "#if defined(HAVE_CUDA) && HAVE_CUDA == 1 && !defined(__IS_HIP_COMPILE__) && !defined(__HIP_PLATFORM_AMD__)\n"
        "#include <cuda.h>\n#else\n#ifndef CUstream\ntypedef void* CUstream;\n#endif\n#endif\n"
        "#include <stdint.h>\n#ifdef __cplusplus\nextern \"C\" {\n#endif\n\n"
        + "\n\n".join(decls)
        + "\n\n#ifdef __cplusplus\n}\n#endif\n",
        encoding="utf-8",
    )
    return path


def _make_launcher(spec: KernelSpec, shared_mem: int) -> str:
    params = ",\n    ".join(f"{ctype} {name}" for ctype, name in spec.params)
    arg_lines = "\n  ".join(f"void* _a{i} = (void*)&{name};" for i, name in enumerate(spec.args))
    arg_array = ", ".join(f"_a{i}" for i in range(len(spec.args)))
    gx, gy, gz = spec.grid
    return f"""\
static hipModule_t g_{spec.c_name}_module = nullptr;
static hipFunction_t g_{spec.c_name}_function = nullptr;
static std::once_flag g_{spec.c_name}_once;
extern \"C\" void {spec.c_name}_init(void) {{
  std::call_once(g_{spec.c_name}_once, []() {{
    TRITON_HIP_CHECK(hipInit(0));
    TRITON_HIP_CHECK(hipModuleLoadData(&g_{spec.c_name}_module, k{spec.symbol}Hsaco));
    TRITON_HIP_CHECK(hipModuleGetFunction(&g_{spec.c_name}_function,
                                          g_{spec.c_name}_module,
                                          {spec.macro}_KERNEL_NAME));
  }});
  return;
}}
extern \"C\" void {spec.c_name}(
    {params}, CUstream stream) {{
  {spec.c_name}_init();
  {arg_lines}
  void* _args[] = {{ {arg_array} }};
  TRITON_HIP_CHECK(hipModuleLaunchKernel(g_{spec.c_name}_function,
      (unsigned)({gx}), (unsigned)({gy}), (unsigned)({gz}),
      {spec.macro}_NUM_THREADS, 1, 1, {shared_mem},
      reinterpret_cast<hipStream_t>(stream), _args, nullptr));
  return;
}}
"""


def _write_combined_launcher(headers: list[Path], shared_mem: dict[str, int]) -> Path:
    path = OUTPUT_DIR / "triton_fused_ops.cc"
    includes = "\n".join(f'#include "{header.name}"' for header in headers)
    bodies = "\n\n".join(_make_launcher(spec, shared_mem[spec.c_name]) for spec in KERNEL_SPECS)
    path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_fused_ops.py -- DO NOT EDIT\n"
        "#include \"triton_fused_ops.h\"\n" + includes + "\n\n"
        "#include <hip/hip_runtime_api.h>\n#include <cstdio>\n#include <cstdlib>\n#include <mutex>\n\n"
        "#define TRITON_HIP_CHECK(call) do { hipError_t _err = (call); \\\n        if (_err != hipSuccess) { fprintf(stderr, \"[triton_fused_ops] HIP error %d: %s at %s:%d\\n\", (int)_err, hipGetErrorString(_err), __FILE__, __LINE__); abort(); } \\\n      } while (0)\n\n" + bodies,
        encoding="utf-8",
    )
    return path


def build_shared_object(source: Path, output_so: Path) -> dict[str, object]:
    dtk_root = Path(os.environ.get("DTKROOT", "/opt/dtk-26.04.rc4"))
    hipcc = Path(os.environ.get("HIPCC", str(dtk_root / "bin" / "hipcc")))
    if output_so.exists():
        output_so.unlink()
    command = [str(hipcc), "-shared", "-fPIC", "-std=c++17", "-I", str(source.parent),
               "-I", str(dtk_root / "hip" / "include"), "-I", str(dtk_root / "include"),
               str(source), "-o", str(output_so)]
    output_so.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    return {"command": shlex.join(command), "returncode": result.returncode,
            "stdout": result.stdout, "stderr": result.stderr,
            "output_so": str(output_so), "output_exists": output_so.exists()}


def _resolve_output_so(path: Path | None) -> Path:
    if path is not None:
        return path
    expected = os.environ.get("KERNEL_TEST_EXPECTED_ARTIFACT")
    return Path(expected) if expected else OUTPUT_DIR / "triton_fused_ops.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile fused_ops for Hygon DTK/HIP")
    parser.add_argument("--arch", default=DEFAULT_ARCH)
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility")
    parser.add_argument("--kernel", default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)
    selected = [spec for spec in KERNEL_SPECS if args.kernel in {None, "all", spec.c_name, spec.kernel_name}]
    if not selected:
        raise SystemExit(f"Unknown fused_ops kernel: {args.kernel}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stage_dir = args.stage_dir or OUTPUT_DIR / "triton_fused_ops_obj"
    output_so = _resolve_output_so(args.output_so)
    records: list[dict[str, Any]] = []
    stage_files: list[str] = []
    headers: list[Path] = []
    shared_mem: dict[str, int] = {}
    failed: list[str] = []
    for spec in selected:
        try:
            compiled, hsaco, kernel_name, threads, shared = compile_kernel(spec, args.arch)
            stage_files.extend(_write_stage_files(spec, compiled, stage_dir))
            header = _write_bytes_header(spec, hsaco, kernel_name, args.arch, threads, shared)
            headers.append(header)
            shared_mem[spec.c_name] = shared
            records.append({"c_name": spec.c_name, "kernel_name": kernel_name,
                            "hsaco_header": str(header), "num_threads": threads,
                            "shared_mem": shared, "status": "ready"})
        except Exception as exc:  # preserve all kernel diagnostics in manifest
            failed.append(spec.c_name)
            records.append({"c_name": spec.c_name, "status": "failed", "error": repr(exc)})
    build: dict[str, object] = {"status": "skipped", "reason": "compile failures present"}
    c_header = None
    launcher = None
    if not failed and len(selected) == len(KERNEL_SPECS):
        c_header = _write_combined_header()
        launcher = _write_combined_launcher(headers, shared_mem)
        build = build_shared_object(launcher, output_so)
    elif not failed:
        build = {"status": "ready", "reason": "single-kernel compile requested; launcher not rebuilt"}
    generated = sorted(str(path) for path in OUTPUT_DIR.glob("triton_fused_ops*"))
    status = "ready" if not failed and (len(selected) != len(KERNEL_SPECS) or
                                         (build.get("returncode") == 0 and build.get("output_exists"))) else "failed"
    manifest = {
        "schema_version": "1.0", "platform": "hygon", "module": "fused_ops",
        "backend": "amd", "target_backend": "hip", "arch": args.arch,
        "kernel_count": len(KERNEL_SPECS), "selected_count": len(selected),
        "compiled_count": sum(record.get("status") == "ready" for record in records),
        "failed_count": len(failed), "status": status, "stage_dir": str(stage_dir),
        "kernels": records, "stage_files": stage_files,
        "headers": [str(path) for path in headers] + ([str(c_header)] if c_header else []),
        "launcher": str(launcher) if launcher else "", "output_so": str(output_so),
        "generated_files": generated, "build": build,
        "triton_version": getattr(triton, "__version__", "unknown"),
    }
    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0 if status == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
