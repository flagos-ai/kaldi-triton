#!/usr/bin/env python3
"""AOT compiler for cudadecoder/batched_nnet3 on the Hygon DTK/HIP platform."""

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
DEFAULT_ARCH = "gfx936"
BLOCK_D = 128


@dataclass(frozen=True)
class KernelSpec:
    c_name: str
    jit_fn: Any
    signature: dict[str, str]
    ptr_indices: tuple[int, ...]
    params: tuple[tuple[str, str], ...]
    args: tuple[str, ...]
    grid: tuple[str, str, str]
    decl: str
    # Args the kernel requires but the cross-platform C ABI does not expose
    # (matching the nvidia generator's contract): computed inside the
    # launcher from the exported parameters instead of passed by callers.
    derived: tuple[tuple[str, str], ...] = ()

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
        (
            "((input_dim > ivector_dim ? input_dim : ivector_dim) + 127) / 128",
            "batch_size == 0 ? 0 : total_nnet_left_context + d_batch_with_context_batch_stride / d_batch_with_context_frame_stride",
            "batch_size",
        ),
        "void triton_build_batch_with_context_f32_init(void);\n"
        "void triton_build_batch_with_context_f32(const int64_t* d_batch_slot_assignement, const float* d_all_context_frames, float* d_batch_with_context, float* d_batch_ivectors, int batch_size, int input_dim, int ivector_dim, int total_nnet_left_context, int d_all_context_frames_channel_stride, int d_all_context_frames_frame_stride, int d_batch_with_context_batch_stride, int d_batch_with_context_frame_stride, int d_features_frame_stride, int d_batch_ivectors_stride, CUstream stream);",
        derived=(("max_frames", "batch_size == 0 ? 0 : d_batch_with_context_batch_stride / d_batch_with_context_frame_stride"),),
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
        (
            "((input_dim > ivector_dim ? input_dim : ivector_dim) + 127) / 128",
            "batch_size == 0 ? 0 : total_nnet_right_context + d_batch_with_context_batch_stride / d_batch_with_context_frame_stride",
            "batch_size",
        ),
        "void triton_build_batch_with_context_context_flush_f32_init(void);\n"
        "void triton_build_batch_with_context_context_flush_f32(const int64_t* d_batch_slot_assignement, const float* d_all_context_frames, float* d_batch_with_context, float* d_batch_ivectors, int batch_size, int input_dim, int ivector_dim, int total_nnet_right_context, int d_all_context_frames_channel_stride, int d_all_context_frames_frame_stride, int d_batch_with_context_batch_stride, int d_batch_with_context_frame_stride, int d_batch_ivectors_stride, CUstream stream);",
        derived=(("max_frames", "batch_size == 0 ? 0 : d_batch_with_context_batch_stride / d_batch_with_context_frame_stride"),),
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
        ("(input_dim + 127) / 128", "total_nnet_context", "batch_size"),
        "void triton_save_context_from_batch_f32_init(void);\n"
        "void triton_save_context_from_batch_f32(const int64_t* d_batch_slot_assignement, float* d_all_context_frames, const float* d_batch_with_context, int batch_size, int input_dim, int total_nnet_left_context, int total_nnet_right_context, int total_nnet_context, int d_all_context_frames_channel_stride, int d_all_context_frames_frame_stride, int d_batch_with_context_batch_stride, int d_batch_with_context_frame_stride, CUstream stream);",
        derived=(("max_frames", "total_nnet_context"),),
    ),
)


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
        constants={"BLOCK_D": BLOCK_D},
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
// AUTO-GENERATED by aot/hygon/compile_batched_nnet3.py -- DO NOT EDIT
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
    out_path = OUTPUT_DIR / "triton_batched_nnet3.h"
    decls = "\n\n".join(spec.decl for spec in KERNEL_SPECS)
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_batched_nnet3.py -- DO NOT EDIT\n"
        "// C/C++ callable interface for Triton batched_nnet3 kernels.\n"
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
        f"{decls}\n\n"
        "#ifdef __cplusplus\n"
        "}  // extern \"C\"\n"
        "#endif\n",
        encoding="utf-8",
    )
    return out_path


def _make_launcher(spec: KernelSpec, shared_mem: int) -> str:
    param_str = ",\n    ".join(f"{ctype} {name}" for ctype, name in spec.params)
    derived_lines = "\n  ".join(
        f"int {name} = ({expr});" for name, expr in spec.derived
    )
    if derived_lines:
        derived_lines += "\n  "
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
  {derived_lines}{arg_lines}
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


def _write_combined_launcher(headers: list[Path], shared_mem: dict[str, int]) -> Path:
    out_path = OUTPUT_DIR / "triton_batched_nnet3.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    bodies = "\n\n".join(_make_launcher(spec, shared_mem[spec.c_name]) for spec in KERNEL_SPECS)
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_batched_nnet3.py -- DO NOT EDIT\n"
        "// HIP module launchers for Triton batched_nnet3 kernels.\n\n"
        "#include \"triton_batched_nnet3.h\"\n"
        f"{includes}\n\n"
        "#include <hip/hip_runtime_api.h>\n\n"
        "#include <cstdio>\n"
        "#include <cstdlib>\n"
        "#include <mutex>\n\n"
        "#define TRITON_HIP_CHECK(call)                                                   \\\n"
        "  do {                                                                           \\\n"
        "    hipError_t _err = (call);                                                    \\\n"
        "    if (_err != hipSuccess) {                                                    \\\n"
        "      fprintf(stderr, \"[triton_batched_nnet3] HIP error %d: %s at %s:%d\\n\",     \\\n"
        "              (int)_err, hipGetErrorString(_err), __FILE__, __LINE__);          \\\n"
        "      abort();                                                                  \\\n"
        "    }                                                                            \\\n"
        "  } while (0)\n\n"
        f"{bodies}",
        encoding="utf-8",
    )
    return out_path


def _host_cxx_paths() -> tuple[list[Path], list[Path]]:
    try:
        version = subprocess.check_output(["g++", "-dumpversion"], text=True).strip()
    except Exception:
        version = ""
    include_paths: list[Path] = []
    library_paths: list[Path] = []
    if version:
        include_paths.extend(
            [
                Path("/usr/include/c++") / version,
                Path("/usr/include/x86_64-linux-gnu/c++") / version,
                Path("/usr/lib/gcc/x86_64-linux-gnu") / version / "include",
            ]
        )
        library_paths.append(Path("/usr/lib/gcc/x86_64-linux-gnu") / version)
    return [path for path in include_paths if path.exists()], [path for path in library_paths if path.exists()]


def build_shared_object(source: Path, output_so: Path, arch: str) -> dict[str, object]:
    dtk_root = Path(os.environ.get("DTKROOT", "/opt/dtk-25.04.2"))
    hipcc = Path(os.environ.get("HIPCC", str(dtk_root / "bin" / "hipcc")))
    host_includes, host_libs = _host_cxx_paths()
    if output_so.exists():
        output_so.unlink()
    command = [
        str(hipcc),
        f"--offload-arch={arch}",
        f"--rocm-path={dtk_root}",
        "-shared",
        "-fPIC",
        "-std=c++17",
    ]
    for include_path in host_includes:
        command.extend(["-isystem", str(include_path)])
    command.extend(
        [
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
    )
    for library_path in host_libs:
        command.extend(["-L", str(library_path)])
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
    return OUTPUT_DIR / "triton_batched_nnet3.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile batched_nnet3 for Hygon DTK/HIP")
    parser.add_argument("--arch", default=DEFAULT_ARCH, help=f"Target HIP arch (default: {DEFAULT_ARCH})")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; ignored for HIP")
    parser.add_argument("--kernel", default=None, help="Optional kernel selector; 'batched_nnet3' or 'all' builds the full module")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.kernel in {None, "all", "batched_nnet3"}:
        selected = list(KERNEL_SPECS)
    else:
        selected = [spec for spec in KERNEL_SPECS if args.kernel in {spec.c_name, spec.kernel_name}]
    if not selected:
        raise SystemExit(f"Unknown batched_nnet3 kernel selector: {args.kernel}")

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
        c_header = _write_combined_header()
        cc_launcher = _write_combined_launcher(hsaco_headers, shared_mem)
        build = build_shared_object(cc_launcher, output_so, args.arch)
    elif not failed:
        build = {"status": "ready", "reason": "single-kernel compile requested; module launcher not rebuilt"}

    generated_files = sorted(str(path) for path in OUTPUT_DIR.glob("triton_batched_nnet3*"))
    status = "ready" if not failed and (len(selected) != len(KERNEL_SPECS) or (build.get("returncode") == 0 and build.get("output_exists"))) else "failed"
    manifest = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "batched_nnet3",
        "backend": "amd",
        "target_backend": "hip",
        "arch": args.arch,
        "kernel_count": len(KERNEL_SPECS),
        "selected_count": len(selected),
        "compiled_count": len([record for record in compiled_records if record.get("status") == "ready"]),
        "failed_count": len(failed),
        "status": status,
        "artifact_key": os.environ.get("KERNEL_TEST_ARTIFACT_KEY", "module.batched_nnet3"),
        "submodules": ["cudadecoder/batched_nnet3"],
        "source_files": [str(ROOT / "kernels" / "cudadecoder" / "batched_nnet3.py")],
        "generated_header": str(c_header) if c_header else "",
        "generated_launcher": str(cc_launcher) if cc_launcher else "",
        "generated_files": generated_files,
        "shared_library": str(output_so),
        "build": build,
        "compiled_kernels": compiled_records,
        "failed_kernels": failed,
        "stage_dir": str(stage_dir),
        "stage_files": stage_files,
    }
    manifest_path = args.manifest or output_so.with_suffix(".json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if build.get("stdout"):
        print(build["stdout"], end="")
    if build.get("stderr"):
        print(build["stderr"], end="", file=sys.stderr)
    print(f"[hygon batched_nnet3] status={status} manifest={manifest_path}")
    return 0 if status == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
