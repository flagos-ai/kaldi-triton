#!/usr/bin/env python3
"""AOT compiler for chain/chain_hmm on the Hygon DTK/HIP platform."""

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

from kernels.chain.chain_hmm import (
    chain_hmm_backward_kernel,
    chain_hmm_forward_kernel,
    penalize_out_of_range_kernel,
)

try:
    from triton.compiler.compiler import AttrsDescriptor
except Exception:  # pragma: no cover - Triton version dependent
    AttrsDescriptor = None


OUTPUT_DIR = ROOT / "generated" / "chain"
DEFAULT_ARCH = "gfx936"
BLOCK_S = 32
PENALIZE_BLOCK_M = 16
PENALIZE_BLOCK_N = 8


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
    return (
        KernelSpec(
            "triton_chain_hmm_forward_f32",
            chain_hmm_forward_kernel,
            {
                "bt_first_ptr": "*i32",
                "bt_second_ptr": "*i32",
                "trans_hmm_state_ptr": "*i32",
                "trans_pdf_id_ptr": "*i32",
                "trans_prob_ptr": "*fp32",
                "num_sequences": "i32",
                "num_hmm_states": "i32",
                "probs_ptr": "*fp32",
                "prob_stride": "i32",
                "prev_alpha_ptr": "*fp32",
                "this_alpha_ptr": "*fp32",
                "BLOCK_S": "constexpr",
            },
            {"BLOCK_S": BLOCK_S},
            (0, 1, 2, 3, 4, 7, 9, 10),
            (
                ("const int*", "bt_first"),
                ("const int*", "bt_second"),
                ("const int*", "trans_hmm_state"),
                ("const int*", "trans_pdf_id"),
                ("const float*", "trans_prob"),
                ("int", "num_sequences"),
                ("int", "num_hmm_states"),
                ("const float*", "probs"),
                ("int", "prob_stride"),
                ("const float*", "prev_alpha"),
                ("float*", "this_alpha"),
            ),
            (
                "bt_first",
                "bt_second",
                "trans_hmm_state",
                "trans_pdf_id",
                "trans_prob",
                "num_sequences",
                "num_hmm_states",
                "probs",
                "prob_stride",
                "prev_alpha",
                "this_alpha",
            ),
            (f"(num_sequences + {BLOCK_S - 1}) / {BLOCK_S}", "num_hmm_states", "1"),
            "void triton_chain_hmm_forward_f32_init(void);\n"
            "void triton_chain_hmm_forward_f32(\n"
            "    const int* bt_first, const int* bt_second,\n"
            "    const int* trans_hmm_state, const int* trans_pdf_id, const float* trans_prob,\n"
            "    int num_sequences, int num_hmm_states,\n"
            "    const float* probs, int prob_stride,\n"
            "    const float* prev_alpha, float* this_alpha,\n"
            "    CUstream stream);",
        ),
        KernelSpec(
            "triton_chain_hmm_backward_f32",
            chain_hmm_backward_kernel,
            {
                "ft_first_ptr": "*i32",
                "ft_second_ptr": "*i32",
                "trans_hmm_state_ptr": "*i32",
                "trans_pdf_id_ptr": "*i32",
                "trans_prob_ptr": "*fp32",
                "num_sequences": "i32",
                "num_hmm_states": "i32",
                "probs_ptr": "*fp32",
                "prob_stride": "i32",
                "this_alpha_ptr": "*fp32",
                "next_beta_ptr": "*fp32",
                "this_beta_ptr": "*fp32",
                "log_prob_deriv_ptr": "*fp32",
                "log_prob_deriv_stride": "i32",
                "BLOCK_S": "constexpr",
            },
            {"BLOCK_S": BLOCK_S},
            (0, 1, 2, 3, 4, 7, 9, 10, 11, 12),
            (
                ("const int*", "ft_first"),
                ("const int*", "ft_second"),
                ("const int*", "trans_hmm_state"),
                ("const int*", "trans_pdf_id"),
                ("const float*", "trans_prob"),
                ("int", "num_sequences"),
                ("int", "num_hmm_states"),
                ("const float*", "probs"),
                ("int", "prob_stride"),
                ("const float*", "this_alpha"),
                ("const float*", "next_beta"),
                ("float*", "this_beta"),
                ("float*", "log_prob_deriv"),
                ("int", "log_prob_deriv_stride"),
            ),
            (
                "ft_first",
                "ft_second",
                "trans_hmm_state",
                "trans_pdf_id",
                "trans_prob",
                "num_sequences",
                "num_hmm_states",
                "probs",
                "prob_stride",
                "this_alpha",
                "next_beta",
                "this_beta",
                "log_prob_deriv",
                "log_prob_deriv_stride",
            ),
            (f"(num_sequences + {BLOCK_S - 1}) / {BLOCK_S}", "num_hmm_states", "1"),
            "void triton_chain_hmm_backward_f32_init(void);\n"
            "void triton_chain_hmm_backward_f32(\n"
            "    const int* ft_first, const int* ft_second,\n"
            "    const int* trans_hmm_state, const int* trans_pdf_id, const float* trans_prob,\n"
            "    int num_sequences, int num_hmm_states,\n"
            "    const float* probs, int prob_stride,\n"
            "    const float* this_alpha, const float* next_beta,\n"
            "    float* this_beta, float* log_prob_deriv,\n"
            "    int log_prob_deriv_stride, CUstream stream);",
        ),
        KernelSpec(
            "triton_penalize_out_of_range_f32",
            penalize_out_of_range_kernel,
            {
                "in_data_ptr": "*fp32",
                "rows": "i32",
                "cols": "i32",
                "in_stride": "i32",
                "limit": "fp32",
                "scale": "fp32",
                "out_deriv_ptr": "*fp32",
                "out_stride": "i32",
                "BLOCK_M": "constexpr",
                "BLOCK_N": "constexpr",
            },
            {"BLOCK_M": PENALIZE_BLOCK_M, "BLOCK_N": PENALIZE_BLOCK_N},
            (0, 6),
            (
                ("const float*", "in_data"),
                ("int", "rows"),
                ("int", "cols"),
                ("int", "in_stride"),
                ("float", "limit"),
                ("float", "scale"),
                ("float*", "out_deriv"),
                ("int", "out_stride"),
            ),
            ("in_data", "rows", "cols", "in_stride", "limit", "scale", "out_deriv", "out_stride"),
            (
                f"(rows + {PENALIZE_BLOCK_M - 1}) / {PENALIZE_BLOCK_M}",
                f"(cols + {PENALIZE_BLOCK_N - 1}) / {PENALIZE_BLOCK_N}",
                "1",
            ),
            "void triton_penalize_out_of_range_f32_init(void);\n"
            "void triton_penalize_out_of_range_f32(\n"
            "    const float* in_data, int rows, int cols, int in_stride,\n"
            "    float limit, float scale,\n"
            "    float* out_deriv, int out_stride, CUstream stream);",
        ),
    )


def compile_kernel(spec: KernelSpec, arch: str):
    target = GPUTarget("hip", arch, 0)
    backend = backends["amd"].compiler(target)
    options = backend.parse_options(
        {"num_warps": 4, "num_stages": 0, "kernel_name": spec.kernel_name, "opt_level": "O1"}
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


def _write_bytes_header(spec: KernelSpec, hsaco: bytes, kernel_name: str, arch: str, num_threads: int, shared_mem: int) -> Path:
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
// AUTO-GENERATED by aot/hygon/compile_chain.py -- DO NOT EDIT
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
    out_path = OUTPUT_DIR / "triton_chain_hmm.h"
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_chain.py -- DO NOT EDIT\n"
        "// C/C++ callable interface for Triton Chain HMM kernels.\n"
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
    out_path = OUTPUT_DIR / "triton_chain_hmm.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    bodies = "\n\n".join(_make_launcher(spec, shared_mem[spec.c_name]) for spec in specs)
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_chain.py -- DO NOT EDIT\n"
        "// HIP module launchers for Triton Chain HMM kernels.\n\n"
        "#include \"triton_chain_hmm.h\"\n"
        f"{includes}\n\n"
        "#include <hip/hip_runtime_api.h>\n\n"
        "#include <cstdio>\n"
        "#include <cstdlib>\n"
        "#include <mutex>\n"
        "#include <stdint.h>\n\n"
        "#define TRITON_HIP_CHECK(call)                                                    \\\n"
        "  do {                                                                            \\\n"
        "    hipError_t _err = (call);                                                     \\\n"
        "    if (_err != hipSuccess) {                                                     \\\n"
        "      fprintf(stderr, \"[triton_chain_hmm] HIP error %d: %s at %s:%d\\n\",         \\\n"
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
    return OUTPUT_DIR / "triton_chain_hmm.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile chain_hmm for Hygon DTK/HIP")
    parser.add_argument("--arch", default=DEFAULT_ARCH, help=f"Target HIP arch (default: {DEFAULT_ARCH})")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; ignored for HIP")
    parser.add_argument("--block-s", type=int, default=BLOCK_S, help="Accepted for NVIDIA compatibility; Hygon uses 32")
    parser.add_argument("--kernel", default=None, help="Optional C ABI function name to compile")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.block_s != BLOCK_S:
        raise SystemExit(f"Hygon chain_hmm currently supports --block-s {BLOCK_S}, got {args.block_s}")

    specs = build_kernel_specs()
    selected = [spec for spec in specs if args.kernel in {None, "all", spec.c_name, spec.kernel_name}]
    if not selected:
        raise SystemExit(f"Unknown chain_hmm kernel: {args.kernel}")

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
    status = "ready" if not failed and (len(selected) != len(specs) or (build.get("returncode") == 0 and build.get("output_exists"))) else "failed"
    manifest = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "chain_hmm",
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
        "generated_files": [str(path) for path in generated_paths],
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
