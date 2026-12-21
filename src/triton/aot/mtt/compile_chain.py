#!/usr/bin/env python3
"""AOT compiler for chain/chain_hmm on the MTT MUSA platform."""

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
if str(TRITON_ROOT) not in sys.path:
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
DEFAULT_ARCH = 31
DEFAULT_BLOCK_S = 32
DEFAULT_BLOCK_M = 16
DEFAULT_BLOCK_N = 16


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


def build_kernel_specs(block_s: int, block_m: int, block_n: int) -> tuple[KernelSpec, ...]:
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
            {"BLOCK_S": block_s},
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
            (f"(num_sequences + {block_s} - 1) / {block_s}", "num_hmm_states", "1"),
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
            {"BLOCK_S": block_s},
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
            (f"(num_sequences + {block_s} - 1) / {block_s}", "num_hmm_states", "1"),
            "void triton_chain_hmm_backward_f32_init(void);\n"
            "void triton_chain_hmm_backward_f32(\n"
            "    const int* ft_first, const int* ft_second,\n"
            "    const int* trans_hmm_state, const int* trans_pdf_id, const float* trans_prob,\n"
            "    int num_sequences, int num_hmm_states,\n"
            "    const float* probs, int prob_stride,\n"
            "    const float* this_alpha, const float* next_beta,\n"
            "    float* this_beta,\n"
            "    float* log_prob_deriv, int log_prob_deriv_stride,\n"
            "    CUstream stream);",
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
            {"BLOCK_M": block_m, "BLOCK_N": block_n},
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
            (f"(rows + {block_m} - 1) / {block_m}", f"(cols + {block_n} - 1) / {block_n}", "1"),
            "void triton_penalize_out_of_range_f32_init(void);\n"
            "void triton_penalize_out_of_range_f32(\n"
            "    const float* in_data, int rows, int cols, int in_stride,\n"
            "    float limit, float scale,\n"
            "    float* out_deriv, int out_stride,\n"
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
        chunk = mubin[offset:offset + 16]
        values = ", ".join(f"0x{byte:02x}" for byte in chunk)
        comma = "," if idx < chunks - 1 else ""
        hex_lines.append(f"    {values}{comma}")
    out_path.write_text(
        f"""\
// AUTO-GENERATED by aot/mtt/compile_chain.py -- DO NOT EDIT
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
    out_path = OUTPUT_DIR / "triton_chain_hmm.h"
    decls = "\n\n".join(spec.decl for spec in specs)
    out_path.write_text(
        "// AUTO-GENERATED by aot/mtt/compile_chain.py -- DO NOT EDIT\n"
        "// C/C++ callable interface for Triton chain_hmm kernels.\n"
        "#pragma once\n\n"
        "#ifndef CUstream\n"
        "typedef void* CUstream;\n"
        "#endif\n\n"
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
    out_path = OUTPUT_DIR / "triton_chain_hmm.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    bodies = "\n\n".join(_make_launcher(spec, shared_mem[spec.c_name]) for spec in specs)
    out_path.write_text(
        "// AUTO-GENERATED by aot/mtt/compile_chain.py -- DO NOT EDIT\n"
        "// MUSA Driver API launchers for Triton chain_hmm kernels.\n\n"
        "#include \"triton_chain_hmm.h\"\n"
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
        "      fprintf(stderr, \"[triton_chain_hmm] MUSA Driver error %d: %s at %s:%d\\n\", \\\n"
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
    return OUTPUT_DIR / "triton_chain_hmm.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile chain_hmm for MTT MUSA")
    parser.add_argument("--arch", type=int, default=DEFAULT_ARCH, help=f"Target MUSA arch (default: {DEFAULT_ARCH})")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; maps to --arch when set")
    parser.add_argument("--block-s", type=int, default=DEFAULT_BLOCK_S)
    parser.add_argument("--block-m", type=int, default=DEFAULT_BLOCK_M)
    parser.add_argument("--block-n", type=int, default=DEFAULT_BLOCK_N)
    parser.add_argument("--kernel", default=None, help="Optional C ABI function name to compile")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    specs = build_kernel_specs(args.block_s, args.block_m, args.block_n)
    selected = [spec for spec in specs if args.kernel in {None, spec.c_name, spec.kernel_name}]
    if not selected:
        raise SystemExit(f"Unknown chain_hmm kernel: {args.kernel}")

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

    generated_files = sorted(str(path) for path in OUTPUT_DIR.glob("triton_*chain_hmm*")) + sorted(
        str(path) for path in OUTPUT_DIR.glob("triton_penalize_out_of_range_f32_mubin.h")
    )
    status = "ready" if not failed and (len(selected) != len(specs) or cc_launcher is not None) else "failed"
    manifest = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "chain_hmm",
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
