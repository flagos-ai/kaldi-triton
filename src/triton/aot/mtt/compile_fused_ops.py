#!/usr/bin/env python3
"""AOT compiler for cudamatrix/fused_ops on the MTT MUSA platform.

Produces the complete C-ABI artifact set used by HAVE_TRITON_FUSED_OPS:
  generated/cudamatrix/triton_<kernel>_f32_mubin.h  (embedded MUSA binaries)
  generated/cudamatrix/triton_fused_ops.h           (C ABI declarations)
  generated/cudamatrix/triton_fused_ops.cc          (MUSA Driver API launchers)
  generated/cudamatrix/triton_fused_ops.so          (linked shared object)
  generated/cudamatrix/triton_fused_ops_manifest.json

Mirrors aot/mtt/compile_elementwise.py (mtgpu backend, mubin headers, driver
launchers) but links the shared object in-script so compile_all.sh yields a
complete artifact, matching aot/cambricon/compile_fused_ops.py semantics.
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
DEFAULT_ARCH = 31


@dataclass(frozen=True)
class KernelSpec:
    c_name: str
    jit_fn: Any
    signature: dict[str, str]
    constants: dict[str, int]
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


def _attrs_descriptor():
    if AttrsDescriptor is None:
        return None
    if hasattr(AttrsDescriptor, "from_hints"):
        return AttrsDescriptor.from_hints({0: 16, 1: 16})
    return AttrsDescriptor(divisible_by_16={0, 1}, equal_to_1=set())


_MATMUL_SIG = {
    "a_ptr": "*fp32",
    "b_ptr": "*fp32",
    "bias_ptr": "*fp32",
    "c_ptr": "*fp32",
    "M": "i32",
    "N": "i32",
    "K": "i32",
    "lda": "i32",
    "ldb": "i32",
    "ldc": "i32",
    "relu": "i32",
    "BLOCK_M": "constexpr",
    "BLOCK_N": "constexpr",
    "BLOCK_K": "constexpr",
}

_SCALE_BIAS_SIG = {
    "x_ptr": "*fp32",
    "scale_ptr": "*fp32",
    "bias_ptr": "*fp32",
    "y_ptr": "*fp32",
    "rows": "i32",
    "cols": "i32",
    "x_stride": "i32",
    "y_stride": "i32",
    "vec_stride": "i32",
    "BLOCK_M": "constexpr",
    "BLOCK_N": "constexpr",
}

_RESIDUAL_SIG = {
    "x_ptr": "*fp32",
    "residual_ptr": "*fp32",
    "y_ptr": "*fp32",
    "rows": "i32",
    "cols": "i32",
    "x_stride": "i32",
    "residual_stride": "i32",
    "y_stride": "i32",
    "BLOCK_M": "constexpr",
    "BLOCK_N": "constexpr",
}

_REORDER_SIG = {
    "a_ptr": "*fp32",
    "order_ptr": "*i32",
    "b_ptr": "*fp32",
    "c_ptr": "*fp32",
    "M": "i32",
    "N": "i32",
    "K": "i32",
    "lda": "i32",
    "lorder": "i32",
    "ldb": "i32",
    "ldc": "i32",
    "BLOCK_M": "constexpr",
    "BLOCK_N": "constexpr",
    "BLOCK_K": "constexpr",
}

KERNEL_SPECS: tuple[KernelSpec, ...] = (
    KernelSpec(
        "triton_matmul_bias_relu_f32", matmul_bias_relu_kernel_f32, _MATMUL_SIG,
        {"BLOCK_M": 16, "BLOCK_N": 16, "BLOCK_K": 16},
        (
            ("const float*", "a"), ("const float*", "b"), ("const float*", "bias"),
            ("float*", "c"), ("int", "M"), ("int", "N"), ("int", "K"),
            ("int", "lda"), ("int", "ldb"), ("int", "ldc"), ("int", "relu"),
        ),
        ("a", "b", "bias", "c", "M", "N", "K", "lda", "ldb", "ldc", "relu"),
        ("(M + 15) / 16", "(N + 15) / 16", "1"),
    ),
    KernelSpec(
        "triton_scale_bias_f32", scale_bias_kernel_f32, _SCALE_BIAS_SIG,
        {"BLOCK_M": 16, "BLOCK_N": 16},
        (
            ("const float*", "x"), ("const float*", "scale"), ("const float*", "bias"),
            ("float*", "y"), ("int", "rows"), ("int", "cols"),
            ("int", "x_stride"), ("int", "y_stride"), ("int", "vec_stride"),
        ),
        ("x", "scale", "bias", "y", "rows", "cols", "x_stride", "y_stride", "vec_stride"),
        ("(rows + 15) / 16", "(cols + 15) / 16", "1"),
    ),
    KernelSpec(
        "triton_residual_add_relu_f32", residual_add_relu_kernel_f32, _RESIDUAL_SIG,
        {"BLOCK_M": 16, "BLOCK_N": 16},
        (
            ("const float*", "x"), ("const float*", "residual"), ("float*", "y"),
            ("int", "rows"), ("int", "cols"),
            ("int", "x_stride"), ("int", "residual_stride"), ("int", "y_stride"),
        ),
        ("x", "residual", "y", "rows", "cols", "x_stride", "residual_stride", "y_stride"),
        ("(rows + 15) / 16", "(cols + 15) / 16", "1"),
    ),
    KernelSpec(
        "triton_reorder_matmul_f32", reorder_matmul_kernel_f32, _REORDER_SIG,
        {"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 32},
        (
            ("const float*", "a"), ("const int*", "order"), ("const float*", "b"),
            ("float*", "c"), ("int", "M"), ("int", "N"), ("int", "K"),
            ("int", "lda"), ("int", "lorder"), ("int", "ldb"), ("int", "ldc"),
        ),
        ("a", "order", "b", "c", "M", "N", "K", "lda", "lorder", "ldb", "ldc"),
        ("(M + 31) / 32", "(N + 31) / 32", "1"),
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
    source = ASTSource(fn=spec.jit_fn, signature=spec.signature, constants=spec.constants, attrs=_attrs_descriptor())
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


def _write_bytes_header(spec: KernelSpec, mubin: bytes, kernel_name: str, arch: int, num_threads: int) -> Path:
    out_path = OUTPUT_DIR / f"{spec.c_name}_mubin.h"
    chunks = (len(mubin) + 15) // 16
    hex_lines = []
    for idx, offset in enumerate(range(0, len(mubin), 16)):
        chunk = mubin[offset:offset + 16]
        values = ", ".join(f"0x{byte:02x}" for byte in chunk)
        comma = "," if idx < chunks - 1 else ""
        hex_lines.append(f"    {values}{comma}")
    content = f"""\
// AUTO-GENERATED by aot/mtt/compile_fused_ops.py -- DO NOT EDIT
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
"""
    out_path.write_text(content, encoding="utf-8")
    return out_path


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


def _write_combined_header() -> Path:
    decls = []
    for spec in KERNEL_SPECS:
        param_str = ", ".join(f"{ctype} {name}" for ctype, name in spec.params)
        decls.append(f"void {spec.c_name}_init(void);\nvoid {spec.c_name}({param_str}, CUstream stream);")
    out_path = OUTPUT_DIR / "triton_fused_ops.h"
    out_path.write_text(
        "// AUTO-GENERATED by aot/mtt/compile_fused_ops.py -- DO NOT EDIT\n"
        "// C/C++ callable interface for Triton fused inference kernels.\n"
        "#pragma once\n\n"
        "#if defined(HAVE_CUDA) && HAVE_CUDA == 1\n"
        "#include <cuda.h>\n"
        "#else\n"
        "#ifndef CUstream\n"
        "typedef void* CUstream;\n"
        "#endif\n"
        "#endif\n\n"
        "#ifdef __cplusplus\n"
        'extern "C" {\n'
        "#endif\n\n"
        + "\n\n".join(decls)
        + "\n\n#ifdef __cplusplus\n"
        '}  // extern "C"\n'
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
  return;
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
  return;
}}
"""


def _write_combined_launcher(headers: list[Path], shared_mem: dict[str, int]) -> Path:
    out_path = OUTPUT_DIR / "triton_fused_ops.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    bodies = "\n\n".join(_make_launcher(spec, shared_mem[spec.c_name]) for spec in KERNEL_SPECS)
    preamble = (
        "// AUTO-GENERATED by aot/mtt/compile_fused_ops.py -- DO NOT EDIT\n"
        "// MUSA Driver API launchers for Triton fused inference kernels.\n\n"
        '#include "triton_fused_ops.h"\n'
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
        '      fprintf(stderr, "[triton_fused_ops] MUSA Driver error %d: %s at %s:%d\\n", \\\n'
        '              (int)_err, _err_str ? _err_str : "unknown", __FILE__, __LINE__); \\\n'
        "      abort();                                                          \\\n"
        "    }                                                                    \\\n"
        "  } while (0)\n\n"
    )
    out_path.write_text(preamble + bodies, encoding="utf-8")
    return out_path


def _link_shared_object(output_so: Path, cc_launcher: Path, env: dict[str, str]) -> dict[str, Any]:
    """Link the generated launcher into the C-ABI shared object.

    Uses the same compiler contract as the kernel-test invoke_aot post-build
    step for MTT: -DHAVE_CUDA=1 selects the CUDA-compat header path through
    src/musa-compat, and the MUSA driver library is resolved through the
    system loader path (never the mismatched 4.3.6 driver_lib rpath).
    """
    cxx = os.environ.get("CXX") or "c++"
    musa_home = Path(os.environ.get("MUSA_HOME", "/usr/local/musa"))
    # The launcher must see musa.h plus the crt/ headers pulled in by
    # musa_runtime.h (via src/musa-compat/cuda.h).  The toolkits include tree
    # ships no crt/ on this host, while /usr/local/musa does.
    link_include = Path("/usr/local/musa/include")
    if not link_include.is_dir():
        link_include = musa_home / "include"
    command = [
        cxx,
        "-shared",
        "-fPIC",
        "-std=c++17",
        "-DHAVE_CUDA=1",
        "-DKALDI_DOUBLEPRECISION=0",
        "-I", str(cc_launcher.parent),
        "-I", str(ROOT.parent),
        "-I", str(ROOT.parent / "musa-compat"),
        "-I", str(link_include),
        str(cc_launcher),
        "-o", str(output_so),
        "-Wl,-soname," + output_so.name,
        "-L", str(musa_home / "lib"),
        "-lmusa",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False, env=env)
    return {
        "command": shlex.join(command),
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile fused_ops for MTT MUSA")
    parser.add_argument("--arch", type=int, default=DEFAULT_ARCH, help=f"Target MUSA arch (default: {DEFAULT_ARCH})")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; maps to --arch when set")
    parser.add_argument("--kernel", default=None, help="Optional C ABI function name to compile")
    parser.add_argument("--manifest", type=Path, default=OUTPUT_DIR / "triton_fused_ops_manifest.json")
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=OUTPUT_DIR / "triton_fused_ops.so")
    parser.add_argument("--no-link", action="store_true", help="Skip in-script .so linking (kernel-test post-build style)")
    args = parser.parse_args(argv)

    selected = [spec for spec in KERNEL_SPECS if args.kernel in {None, spec.c_name, spec.kernel_name}]
    if not selected:
        raise SystemExit(f"Unknown fused_ops kernel: {args.kernel}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stage_dir = args.stage_dir or OUTPUT_DIR
    if args.sm is not None:
        args.arch = args.sm
    if args.kernel is not None and args.output_so == OUTPUT_DIR / "triton_fused_ops.so":
        # A single-kernel run must not clobber the combined artifacts.
        args.output_so = OUTPUT_DIR / f"{args.kernel}_partial.so"
        args.manifest = OUTPUT_DIR / f"{args.kernel}_partial_manifest.json"
    output_so = args.output_so.resolve()
    # Agent-isolation-test passes an --output-so under a per-agent lib/ dir
    # that does not exist yet; create it like the manifest parent (same
    # requirement the cambricon compile_fused_ops.py records).
    output_so.parent.mkdir(parents=True, exist_ok=True)

    compiled_records: list[dict[str, Any]] = []
    stage_files: list[str] = []
    mubin_headers: list[Path] = []
    shared_mem: dict[str, int] = {}
    failed: list[str] = []

    for spec in selected:
        try:
            compiled, mubin, kernel_name, num_threads, kernel_shared = compile_kernel(spec, args.arch)
            stage_files.extend(_write_stage_files(spec, compiled, stage_dir))
            mubin_headers.append(_write_bytes_header(spec, mubin, kernel_name, args.arch, num_threads))
            shared_mem[spec.c_name] = kernel_shared
            compiled_records.append(
                {
                    "c_name": spec.c_name,
                    "kernel_name": kernel_name,
                    "mubin_header": str(mubin_headers[-1]),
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
    link_status: dict[str, Any] = {"status": "skipped", "reason": "not all kernels compiled"}
    if not failed and len(selected) == len(KERNEL_SPECS):
        c_header = _write_combined_header()
        cc_launcher = _write_combined_launcher(mubin_headers, shared_mem)
        if not args.no_link:
            env = {k: v for k, v in os.environ.items()}
            env.pop("MKL_THREADING_LAYER", None)
            link_status = _link_shared_object(output_so, cc_launcher, env)
            link_status["status"] = "ok" if link_status.get("returncode") == 0 else "failed"
        else:
            link_status = {"status": "deferred", "reason": "--no-link requested"}

    generated_files = sorted(str(path) for path in OUTPUT_DIR.glob("triton_fused*"))
    status = (
        "ready"
        if not failed and (len(selected) != len(KERNEL_SPECS) or (cc_launcher is not None and link_status.get("status") in {"ok", "deferred"}))
        else "failed"
    )
    manifest = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "fused_ops",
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
        "link": link_status,
        "output_so": str(output_so),
        "generated_files": generated_files,
        "triton_version": getattr(triton, "__version__", "unknown"),
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0 if status == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
