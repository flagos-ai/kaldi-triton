#!/usr/bin/env python3
"""AOT compiler for cudadecoder/batched_nnet3 on the MTT MUSA platform."""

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

from kernels.cudadecoder.batched_nnet3 import (
    build_batch_with_context_context_flush_kernel_f32,
    build_batch_with_context_kernel_f32,
    save_context_from_batch_kernel_f32,
)

try:
    from triton.compiler.compiler import AttrsDescriptor
except Exception:  # pragma: no cover - Triton version dependent
    AttrsDescriptor = None


OUTPUT_DIR = ROOT / "generated" / "cudadecoder"
DEFAULT_ARCH = 31
BLOCK_D = 128


@dataclass(frozen=True)
class KernelSpec:
    c_name: str
    jit_fn: Any
    signature: dict[str, str]
    constants: dict[str, int]
    ptr_indices: tuple[int, ...]
    params: tuple[tuple[str, str], ...]
    args: tuple[str, ...]
    preamble: str
    grid: tuple[str, str, str]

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
        "triton_build_batch_with_context_f32",
        build_batch_with_context_kernel_f32,
        {
            "d_batch_slot_assignement": "*i64",
            "d_all_context_frames": "*fp32",
            "d_batch_with_context": "*fp32",
            "d_batch_ivectors": "*fp32",
            "batch_size": "i32",
            "input_dim": "i32",
            "ivector_dim": "i32",
            "total_nnet_left_context": "i32",
            "d_all_context_frames_channel_stride": "i32",
            "d_all_context_frames_frame_stride": "i32",
            "d_batch_with_context_batch_stride": "i32",
            "d_batch_with_context_frame_stride": "i32",
            "d_features_frame_stride": "i32",
            "d_batch_ivectors_stride": "i32",
            "max_frames": "i32",
            "BLOCK_D": "constexpr",
        },
        {"BLOCK_D": BLOCK_D},
        (0, 1, 2, 3),
        (
            ("const int64_t*", "d_batch_slot_assignement"),
            ("const float*", "d_all_context_frames"),
            ("float*", "d_batch_with_context"),
            ("float*", "d_batch_ivectors"),
            ("int", "batch_size"),
            ("int", "input_dim"),
            ("int", "ivector_dim"),
            ("int", "total_nnet_left_context"),
            ("int", "d_all_context_frames_channel_stride"),
            ("int", "d_all_context_frames_frame_stride"),
            ("int", "d_batch_with_context_batch_stride"),
            ("int", "d_batch_with_context_frame_stride"),
            ("int", "d_features_frame_stride"),
            ("int", "d_batch_ivectors_stride"),
        ),
        (
            "d_batch_slot_assignement",
            "d_all_context_frames",
            "d_batch_with_context",
            "d_batch_ivectors",
            "batch_size",
            "input_dim",
            "ivector_dim",
            "total_nnet_left_context",
            "d_all_context_frames_channel_stride",
            "d_all_context_frames_frame_stride",
            "d_batch_with_context_batch_stride",
            "d_batch_with_context_frame_stride",
            "d_features_frame_stride",
            "d_batch_ivectors_stride",
            "max_frames",
        ),
        """int max_frames = batch_size == 0 ? 0 : total_nnet_left_context +
      d_batch_with_context_batch_stride / d_batch_with_context_frame_stride;
  int max_dim = input_dim > ivector_dim ? input_dim : ivector_dim;""",
        ("((max_dim + 127) / 128)", "max_frames", "batch_size"),
    ),
    KernelSpec(
        "triton_build_batch_with_context_context_flush_f32",
        build_batch_with_context_context_flush_kernel_f32,
        {
            "d_batch_slot_assignement": "*i64",
            "d_all_context_frames": "*fp32",
            "d_batch_with_context": "*fp32",
            "d_batch_ivectors": "*fp32",
            "batch_size": "i32",
            "input_dim": "i32",
            "ivector_dim": "i32",
            "total_nnet_right_context": "i32",
            "d_all_context_frames_channel_stride": "i32",
            "d_all_context_frames_frame_stride": "i32",
            "d_batch_with_context_batch_stride": "i32",
            "d_batch_with_context_frame_stride": "i32",
            "d_batch_ivectors_stride": "i32",
            "max_frames": "i32",
            "BLOCK_D": "constexpr",
        },
        {"BLOCK_D": BLOCK_D},
        (0, 1, 2, 3),
        (
            ("const int64_t*", "d_batch_slot_assignement"),
            ("const float*", "d_all_context_frames"),
            ("float*", "d_batch_with_context"),
            ("float*", "d_batch_ivectors"),
            ("int", "batch_size"),
            ("int", "input_dim"),
            ("int", "ivector_dim"),
            ("int", "total_nnet_right_context"),
            ("int", "d_all_context_frames_channel_stride"),
            ("int", "d_all_context_frames_frame_stride"),
            ("int", "d_batch_with_context_batch_stride"),
            ("int", "d_batch_with_context_frame_stride"),
            ("int", "d_batch_ivectors_stride"),
        ),
        (
            "d_batch_slot_assignement",
            "d_all_context_frames",
            "d_batch_with_context",
            "d_batch_ivectors",
            "batch_size",
            "input_dim",
            "ivector_dim",
            "total_nnet_right_context",
            "d_all_context_frames_channel_stride",
            "d_all_context_frames_frame_stride",
            "d_batch_with_context_batch_stride",
            "d_batch_with_context_frame_stride",
            "d_batch_ivectors_stride",
            "max_frames",
        ),
        """int max_frames = batch_size == 0 ? 0 : total_nnet_right_context +
      d_batch_with_context_batch_stride / d_batch_with_context_frame_stride;
  int max_dim = input_dim > ivector_dim ? input_dim : ivector_dim;""",
        ("((max_dim + 127) / 128)", "max_frames", "batch_size"),
    ),
    KernelSpec(
        "triton_save_context_from_batch_f32",
        save_context_from_batch_kernel_f32,
        {
            "d_batch_slot_assignement": "*i64",
            "d_all_context_frames": "*fp32",
            "d_batch_with_context": "*fp32",
            "batch_size": "i32",
            "input_dim": "i32",
            "total_nnet_left_context": "i32",
            "total_nnet_right_context": "i32",
            "total_nnet_context": "i32",
            "d_all_context_frames_channel_stride": "i32",
            "d_all_context_frames_frame_stride": "i32",
            "d_batch_with_context_batch_stride": "i32",
            "d_batch_with_context_frame_stride": "i32",
            "max_frames": "i32",
            "BLOCK_D": "constexpr",
        },
        {"BLOCK_D": BLOCK_D},
        (0, 1, 2),
        (
            ("const int64_t*", "d_batch_slot_assignement"),
            ("float*", "d_all_context_frames"),
            ("const float*", "d_batch_with_context"),
            ("int", "batch_size"),
            ("int", "input_dim"),
            ("int", "total_nnet_left_context"),
            ("int", "total_nnet_right_context"),
            ("int", "total_nnet_context"),
            ("int", "d_all_context_frames_channel_stride"),
            ("int", "d_all_context_frames_frame_stride"),
            ("int", "d_batch_with_context_batch_stride"),
            ("int", "d_batch_with_context_frame_stride"),
        ),
        (
            "d_batch_slot_assignement",
            "d_all_context_frames",
            "d_batch_with_context",
            "batch_size",
            "input_dim",
            "total_nnet_left_context",
            "total_nnet_right_context",
            "total_nnet_context",
            "d_all_context_frames_channel_stride",
            "d_all_context_frames_frame_stride",
            "d_batch_with_context_batch_stride",
            "d_batch_with_context_frame_stride",
            "max_frames",
        ),
        "int max_frames = total_nnet_context;",
        ("((input_dim + 127) / 128)", "max_frames", "batch_size"),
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
// AUTO-GENERATED by aot/mtt/compile_batched_nnet3.py -- DO NOT EDIT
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
    out_path = OUTPUT_DIR / "triton_batched_nnet3.h"
    out_path.write_text(
        """// AUTO-GENERATED by aot/mtt/compile_batched_nnet3.py -- DO NOT EDIT
// C/C++ callable interface for Triton batched_nnet3 kernels.
#pragma once

#include <stdint.h>

#ifndef CUstream
typedef void* CUstream;
#endif

#ifdef __cplusplus
extern "C" {
#endif

void triton_build_batch_with_context_f32_init(void);
void triton_build_batch_with_context_f32(
    const int64_t* d_batch_slot_assignement,
    const float* d_all_context_frames,
    float* d_batch_with_context,
    float* d_batch_ivectors,
    int batch_size,
    int input_dim,
    int ivector_dim,
    int total_nnet_left_context,
    int d_all_context_frames_channel_stride,
    int d_all_context_frames_frame_stride,
    int d_batch_with_context_batch_stride,
    int d_batch_with_context_frame_stride,
    int d_features_frame_stride,
    int d_batch_ivectors_stride,
    CUstream stream);

void triton_build_batch_with_context_context_flush_f32_init(void);
void triton_build_batch_with_context_context_flush_f32(
    const int64_t* d_batch_slot_assignement,
    const float* d_all_context_frames,
    float* d_batch_with_context,
    float* d_batch_ivectors,
    int batch_size,
    int input_dim,
    int ivector_dim,
    int total_nnet_right_context,
    int d_all_context_frames_channel_stride,
    int d_all_context_frames_frame_stride,
    int d_batch_with_context_batch_stride,
    int d_batch_with_context_frame_stride,
    int d_batch_ivectors_stride,
    CUstream stream);

void triton_save_context_from_batch_f32_init(void);
void triton_save_context_from_batch_f32(
    const int64_t* d_batch_slot_assignement,
    float* d_all_context_frames,
    const float* d_batch_with_context,
    int batch_size,
    int input_dim,
    int total_nnet_left_context,
    int total_nnet_right_context,
    int total_nnet_context,
    int d_all_context_frames_channel_stride,
    int d_all_context_frames_frame_stride,
    int d_batch_with_context_batch_stride,
    int d_batch_with_context_frame_stride,
    CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif
""",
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
  {spec.preamble}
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
    out_path = OUTPUT_DIR / "triton_batched_nnet3.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    bodies = "\n\n".join(_make_launcher(spec, shared_mem[spec.c_name]) for spec in KERNEL_SPECS)
    out_path.write_text(
        "// AUTO-GENERATED by aot/mtt/compile_batched_nnet3.py -- DO NOT EDIT\n"
        "// MUSA Driver API launchers for Triton batched_nnet3 kernels.\n\n"
        "#include \"triton_batched_nnet3.h\"\n"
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
        "      fprintf(stderr, \"[triton_batched_nnet3] MUSA Driver error %d: %s at %s:%d\\n\", \\\n"
        "              (int)_err, _err_str ? _err_str : \"unknown\", __FILE__, __LINE__); \\\n"
        "      abort();                                                       \\\n"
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
    return OUTPUT_DIR / "triton_batched_nnet3.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile batched_nnet3 for MTT MUSA")
    parser.add_argument("--arch", type=int, default=DEFAULT_ARCH, help=f"Target MUSA arch (default: {DEFAULT_ARCH})")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; maps to --arch when set")
    parser.add_argument("--kernel", default=None, help="Optional C ABI function name to compile")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.sm is not None:
        args.arch = args.sm

    compile_all = args.kernel in {None, "all", "batched_nnet3"}
    selected = [spec for spec in KERNEL_SPECS if compile_all or args.kernel in {spec.c_name, spec.kernel_name}]
    if not selected:
        raise SystemExit(f"Unknown batched_nnet3 kernel: {args.kernel}")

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
    if not failed and len(selected) == len(KERNEL_SPECS):
        c_header = _write_combined_header()
        cc_launcher = _write_combined_launcher(mubin_headers, shared_mem)

    generated_files = [str(path) for path in mubin_headers]
    if c_header:
        generated_files.append(str(c_header))
    if cc_launcher:
        generated_files.append(str(cc_launcher))
    if output_so.exists():
        generated_files.append(str(output_so))

    status = "ready" if not failed and (len(selected) != len(KERNEL_SPECS) or cc_launcher is not None) else "failed"
    manifest = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "batched_nnet3",
        "submodules": ["cudadecoder/batched_nnet3"],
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
