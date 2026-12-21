#!/usr/bin/env python3
"""AOT compiler for cudafeat/spectral on the Hygon DTK/HIP platform."""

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

from kernels.cudafeat.spectral import (
    apply_lifter_and_floor_energy_kernel,
    dot_log_kernel,
    extract_window_kernel,
    mel_banks_compute_kernel,
    power_spectrum_kernel_f32,
    process_window_kernel,
)

try:
    from triton.compiler.compiler import AttrsDescriptor
except Exception:  # pragma: no cover - Triton version dependent
    AttrsDescriptor = None


OUTPUT_DIR = ROOT / "generated" / "cudafeat"
DEFAULT_ARCH = "gfx936"
BLOCK = 256
BLOCK_POWER = 128
BLOCK_F = 64


@dataclass(frozen=True)
class KernelSpec:
    c_name: str
    jit_fn: Any
    signature: dict[str, str]
    constants: dict[str, Any]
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
            "triton_apply_lifter_and_floor_energy_f32",
            apply_lifter_and_floor_energy_kernel,
            {
                "features_ptr": "*fp32",
                "lifter_coeffs_ptr": "*fp32",
                "log_energy_ptr": "*fp32",
                "num_frames": "i32",
                "num_cols": "i32",
                "cepstral_lifter": "fp32",
                "use_energy": "constexpr",
                "energy_floor": "fp32",
                "ldf": "i32",
                "BLOCK": "constexpr",
            },
            {"use_energy": True, "BLOCK": BLOCK},
            (0, 1, 2),
            (
                ("float*", "features"),
                ("const float*", "lifter_coeffs"),
                ("const float*", "log_energy"),
                ("int", "num_frames"),
                ("int", "num_cols"),
                ("float", "cepstral_lifter"),
                ("float", "energy_floor"),
                ("int", "ldf"),
            ),
            ("features", "lifter_coeffs", "log_energy", "num_frames", "num_cols", "cepstral_lifter", "energy_floor", "ldf"),
            ("num_frames", "1", "1"),
            "void triton_apply_lifter_and_floor_energy_f32_init(void);\n"
            "void triton_apply_lifter_and_floor_energy_f32(float* features, const float* lifter_coeffs, const float* log_energy, int num_frames, int num_cols, float cepstral_lifter, float energy_floor, int ldf, CUstream stream);",
        ),
        KernelSpec(
            "triton_power_spectrum_f32",
            power_spectrum_kernel_f32,
            {
                "A_in_ptr": "*fp32",
                "A_out_ptr": "*fp32",
                "row_length": "i32",
                "ldi": "i32",
                "ldo": "i32",
                "use_power": "constexpr",
                "BLOCK": "constexpr",
            },
            {"use_power": True, "BLOCK": BLOCK_POWER},
            (0, 1),
            (
                ("float*", "A_in"),
                ("float*", "A_out"),
                ("int", "num_rows"),
                ("int", "row_length"),
                ("int", "ldi"),
                ("int", "ldo"),
            ),
            ("A_in", "A_out", "row_length", "ldi", "ldo"),
            ("num_rows", "1", "1"),
            "void triton_power_spectrum_f32_init(void);\n"
            "void triton_power_spectrum_f32(float* A_in, float* A_out, int num_rows, int row_length, int ldi, int ldo, CUstream stream);",
        ),
        KernelSpec(
            "triton_mel_banks_compute_f32",
            mel_banks_compute_kernel,
            {
                "feats_ptr": "*fp32",
                "mels_ptr": "*fp32",
                "offsets_ptr": "*i32",
                "sizes_ptr": "*i32",
                "vecs_flat_ptr": "*fp32",
                "vec_offsets_ptr": "*i32",
                "num_frames": "i32",
                "num_bins": "i32",
                "energy_floor": "fp32",
                "ldf": "i32",
                "ldm": "i32",
                "use_log": "constexpr",
                "BLOCK_F": "constexpr",
            },
            {"use_log": True, "BLOCK_F": BLOCK_F},
            (0, 1, 2, 3, 4, 5),
            (
                ("const float*", "feats"),
                ("float*", "mels"),
                ("const int*", "offsets"),
                ("const int*", "sizes"),
                ("const float*", "vecs_flat"),
                ("const int*", "vec_offsets"),
                ("int", "num_frames"),
                ("int", "num_bins"),
                ("float", "energy_floor"),
                ("int", "ldf"),
                ("int", "ldm"),
            ),
            ("feats", "mels", "offsets", "sizes", "vecs_flat", "vec_offsets", "num_frames", "num_bins", "energy_floor", "ldf", "ldm"),
            ("num_bins", "num_frames", "1"),
            "void triton_mel_banks_compute_f32_init(void);\n"
            "void triton_mel_banks_compute_f32(const float* feats, float* mels, const int* offsets, const int* sizes, const float* vecs_flat, const int* vec_offsets, int num_frames, int num_bins, float energy_floor, int ldf, int ldm, CUstream stream);",
        ),
        KernelSpec(
            "triton_process_window_f32",
            process_window_kernel,
            {
                "windows_ptr": "*fp32",
                "tmp_windows_ptr": "*fp32",
                "windowing_ptr": "*fp32",
                "log_energy_ptr": "*fp32",
                "num_frames": "i32",
                "frame_length": "i32",
                "dither": "fp32",
                "energy_floor": "fp32",
                "remove_dc_offset": "constexpr",
                "preemph_coeff": "fp32",
                "need_raw_log_energy": "constexpr",
                "compute_log_energy": "constexpr",
                "ldt": "i32",
                "ldw": "i32",
                "BLOCK": "constexpr",
            },
            {
                "remove_dc_offset": True,
                "need_raw_log_energy": True,
                "compute_log_energy": True,
                "BLOCK": BLOCK,
            },
            (0, 1, 2, 3),
            (
                ("float*", "windows"),
                ("float*", "tmp_windows"),
                ("const float*", "windowing"),
                ("float*", "log_energy"),
                ("int", "num_frames"),
                ("int", "frame_length"),
                ("float", "dither"),
                ("float", "energy_floor"),
                ("float", "preemph_coeff"),
                ("int", "ldt"),
                ("int", "ldw"),
            ),
            ("windows", "tmp_windows", "windowing", "log_energy", "num_frames", "frame_length", "dither", "energy_floor", "preemph_coeff", "ldt", "ldw"),
            ("num_frames", "1", "1"),
            "void triton_process_window_f32_init(void);\n"
            "void triton_process_window_f32(float* windows, float* tmp_windows, const float* windowing, float* log_energy, int num_frames, int frame_length, float dither, float energy_floor, float preemph_coeff, int ldt, int ldw, CUstream stream);",
        ),
        KernelSpec(
            "triton_extract_window_f32",
            extract_window_kernel,
            {
                "wave_ptr": "*fp32",
                "windows_ptr": "*fp32",
                "frame_shift": "i32",
                "frame_length": "i32",
                "frame_length_padded": "i32",
                "window_size": "i32",
                "snip_edges": "constexpr",
                "sample_offset": "i32",
                "wave_dim": "i32",
                "wlda": "i32",
                "BLOCK": "constexpr",
            },
            {"snip_edges": True, "BLOCK": BLOCK},
            (0, 1),
            (
                ("const float*", "wave"),
                ("float*", "windows"),
                ("int", "num_frames"),
                ("int", "frame_shift"),
                ("int", "frame_length"),
                ("int", "frame_length_padded"),
                ("int", "window_size"),
                ("int", "sample_offset"),
                ("int", "wave_dim"),
                ("int", "wlda"),
            ),
            ("wave", "windows", "frame_shift", "frame_length", "frame_length_padded", "window_size", "sample_offset", "wave_dim", "wlda"),
            ("num_frames", "1", "1"),
            "void triton_extract_window_f32_init(void);\n"
            "void triton_extract_window_f32(const float* wave, float* windows, int num_frames, int frame_shift, int frame_length, int frame_length_padded, int window_size, int sample_offset, int wave_dim, int wlda, CUstream stream);",
        ),
        KernelSpec(
            "triton_dot_log_f32",
            dot_log_kernel,
            {
                "signal_frame_ptr": "*fp32",
                "signal_log_energy_ptr": "*fp32",
                "num_frames": "i32",
                "frame_length": "i32",
                "lds": "i32",
                "BLOCK": "constexpr",
            },
            {"BLOCK": BLOCK},
            (0, 1),
            (
                ("float*", "signal_frame"),
                ("float*", "signal_log_energy"),
                ("int", "num_frames"),
                ("int", "frame_length"),
                ("int", "lds"),
            ),
            ("signal_frame", "signal_log_energy", "num_frames", "frame_length", "lds"),
            ("num_frames", "1", "1"),
            "void triton_dot_log_f32_init(void);\n"
            "void triton_dot_log_f32(float* signal_frame, float* signal_log_energy, int num_frames, int frame_length, int lds, CUstream stream);",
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
// AUTO-GENERATED by aot/hygon/compile_spectral.py -- DO NOT EDIT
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
    out_path = OUTPUT_DIR / "triton_spectral.h"
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_spectral.py -- DO NOT EDIT\n"
        "// C/C++ callable interface for Triton spectral kernels.\n"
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
    out_path = OUTPUT_DIR / "triton_spectral.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    bodies = "\n\n".join(_make_launcher(spec, shared_mem[spec.c_name]) for spec in specs)
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_spectral.py -- DO NOT EDIT\n"
        "// HIP module launchers for Triton spectral kernels.\n\n"
        "#include \"triton_spectral.h\"\n"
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
        "      fprintf(stderr, \"[triton_spectral] HIP error %d: %s at %s:%d\\n\",          \\\n"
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
    return OUTPUT_DIR / "triton_spectral.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile spectral for Hygon DTK/HIP")
    parser.add_argument("--arch", default=DEFAULT_ARCH, help=f"Target HIP arch (default: {DEFAULT_ARCH})")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; ignored for HIP")
    parser.add_argument("--kernel", default=None, help="Optional C ABI function name to compile")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    specs = build_kernel_specs()
    selected = [spec for spec in specs if args.kernel in {None, "all", spec.c_name, spec.kernel_name}]
    if not selected:
        raise SystemExit(f"Unknown spectral kernel: {args.kernel}")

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
        "module": "spectral",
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
    manifest_path = args.manifest or OUTPUT_DIR / "triton_spectral_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0 if status == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
