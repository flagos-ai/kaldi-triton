#!/usr/bin/env python3
"""AOT compiler for cudafeat/spectral on the MTT MUSA platform."""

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

from kernels.cudafeat.spectral import (
    apply_lifter_and_floor_energy_kernel,
    dot_log_kernel,
    extract_window_kernel,
    mel_banks_compute_kernel,
    power_spectrum_kernel,
    process_window_kernel,
)

try:
    from triton.compiler.compiler import AttrsDescriptor
except Exception:  # pragma: no cover - Triton version dependent
    AttrsDescriptor = None


OUTPUT_DIR = ROOT / "generated" / "cudafeat"
DEFAULT_ARCH = 31
DEFAULT_BLOCK = 256
DEFAULT_BLOCK_F = 64


@dataclass(frozen=True)
class KernelSpec:
    c_name: str
    jit_fn: Any
    signature: dict[str, str]
    constants: dict[str, int | bool]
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


def build_kernel_specs(block: int, block_f: int) -> tuple[KernelSpec, ...]:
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
            {"use_energy": True, "BLOCK": block},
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
            "void triton_apply_lifter_and_floor_energy_f32(\n"
            "    float* features, const float* lifter_coeffs, const float* log_energy,\n"
            "    int num_frames, int num_cols, float cepstral_lifter,\n"
            "    float energy_floor, int ldf, CUstream stream);",
        ),
        KernelSpec(
            "triton_power_spectrum_f32",
            power_spectrum_kernel,
            {
                "A_in_ptr": "*fp32",
                "A_out_ptr": "*fp32",
                "row_length": "i32",
                "ldi": "i32",
                "ldo": "i32",
                "use_power": "constexpr",
                "BLOCK": "constexpr",
            },
            {"use_power": True, "BLOCK": 128},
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
            "void triton_power_spectrum_f32(\n"
            "    float* A_in, float* A_out,\n"
            "    int num_rows, int row_length, int ldi, int ldo, CUstream stream);",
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
            {"use_log": True, "BLOCK_F": block_f},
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
            "void triton_mel_banks_compute_f32(\n"
            "    const float* feats, float* mels,\n"
            "    const int* offsets, const int* sizes, const float* vecs_flat,\n"
            "    const int* vec_offsets,\n"
            "    int num_frames, int num_bins, float energy_floor,\n"
            "    int ldf, int ldm, CUstream stream);",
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
                "BLOCK": block,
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
            "void triton_process_window_f32(\n"
            "    float* windows, float* tmp_windows, const float* windowing,\n"
            "    float* log_energy, int num_frames, int frame_length,\n"
            "    float dither, float energy_floor, float preemph_coeff,\n"
            "    int ldt, int ldw, CUstream stream);",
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
            {"snip_edges": True, "BLOCK": block},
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
            "void triton_extract_window_f32(\n"
            "    const float* wave, float* windows,\n"
            "    int num_frames, int frame_shift, int frame_length,\n"
            "    int frame_length_padded, int window_size,\n"
            "    int sample_offset, int wave_dim, int wlda, CUstream stream);",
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
            {"BLOCK": block},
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
            "void triton_dot_log_f32(\n"
            "    float* signal_frame, float* signal_log_energy,\n"
            "    int num_frames, int frame_length, int lds, CUstream stream);",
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
// AUTO-GENERATED by aot/mtt/compile_spectral.py -- DO NOT EDIT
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
    out_path = OUTPUT_DIR / "triton_spectral.h"
    decls = "\n\n".join(spec.decl for spec in specs)
    out_path.write_text(
        "// AUTO-GENERATED by aot/mtt/compile_spectral.py -- DO NOT EDIT\n"
        "// C/C++ callable interface for Triton spectral kernels.\n"
        "#pragma once\n\n"
        "#ifndef CUstream\n"
        "typedef void* CUstream;\n"
        "#endif\n"
        "\n"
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
    out_path = OUTPUT_DIR / "triton_spectral.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    bodies = "\n\n".join(_make_launcher(spec, shared_mem[spec.c_name]) for spec in specs)
    out_path.write_text(
        "// AUTO-GENERATED by aot/mtt/compile_spectral.py -- DO NOT EDIT\n"
        "// MUSA Driver API launchers for Triton spectral kernels.\n\n"
        "#include \"triton_spectral.h\"\n"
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
        "      fprintf(stderr, \"[triton_spectral] MUSA Driver error %d: %s at %s:%d\\n\", \\\n"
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
    return OUTPUT_DIR / "triton_spectral.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile spectral for MTT MUSA")
    parser.add_argument("--arch", type=int, default=DEFAULT_ARCH)
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; maps to --arch when set")
    parser.add_argument("--block", type=int, default=DEFAULT_BLOCK)
    parser.add_argument("--block-f", type=int, default=DEFAULT_BLOCK_F)
    parser.add_argument("--kernel", default=None, help="Optional C ABI function name to compile")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    specs = build_kernel_specs(args.block, args.block_f)
    selected = [spec for spec in specs if args.kernel in {None, spec.c_name, spec.kernel_name}]
    if not selected:
        raise SystemExit(f"Unknown spectral kernel: {args.kernel}")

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

    generated_files = sorted(str(path) for path in OUTPUT_DIR.glob("triton_*spectral*"))
    status = "ready" if not failed and (len(selected) != len(specs) or cc_launcher is not None) else "failed"
    manifest = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "spectral",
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
