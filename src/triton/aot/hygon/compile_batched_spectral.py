#!/usr/bin/env python3
"""AOT compiler for cudafeat/batched_spectral on the Hygon DTK/HIP platform."""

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

from kernels.cudafeat.batched_spectral import (
    batched_apply_lifter_and_floor_energy_kernel_f32,
    batched_dot_log_kernel_f32,
    batched_extract_window_kernel_f32,
    batched_mel_banks_compute_kernel_f32,
    batched_power_spectrum_kernel_f32,
    batched_process_window_kernel_f32,
    batched_update_stash_kernel_f32,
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
    public_name: str
    jit_fn: Any
    signature: dict[str, str]
    constants: dict[str, Any]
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


def _power_spec(use_power: bool) -> KernelSpec:
    c_name = f"triton_batched_power_spectrum_f32_use_power_{int(use_power)}"
    return KernelSpec(
        c_name,
        "triton_batched_power_spectrum_f32",
        batched_power_spectrum_kernel_f32,
        {
            "A_in_ptr": "*fp32",
            "A_out_ptr": "*fp32",
            "row_length": "i32",
            "ldi": "i32",
            "ldo": "i32",
            "use_power": "constexpr",
            "BLOCK": "constexpr",
        },
        {"use_power": use_power, "BLOCK": BLOCK_POWER},
        (0, 1),
        (
            ("float*", "A_in"),
            ("float*", "A_out"),
            ("int", "total_rows"),
            ("int", "row_length"),
            ("int", "ldi"),
            ("int", "ldo"),
        ),
        ("A_in", "A_out", "row_length", "ldi", "ldo"),
        ("total_rows", "1", "1"),
    )


def _apply_lifter_spec(use_energy: bool) -> KernelSpec:
    c_name = f"triton_batched_apply_lifter_and_floor_energy_f32_use_energy_{int(use_energy)}"
    return KernelSpec(
        c_name,
        "triton_batched_apply_lifter_and_floor_energy_f32",
        batched_apply_lifter_and_floor_energy_kernel_f32,
        {
            "lanes_data_ptr": "*i32",
            "num_lanes": "i32",
            "max_chunk_frames": "i32",
            "num_cols": "i32",
            "cepstral_lifter": "fp32",
            "energy_floor": "fp32",
            "log_energy_ptr": "*fp32",
            "ldl": "i32",
            "lifter_coeffs_ptr": "*fp32",
            "features_ptr": "*fp32",
            "ldf": "i32",
            "use_energy": "constexpr",
            "BLOCK": "constexpr",
        },
        {"use_energy": use_energy, "BLOCK": BLOCK},
        (0, 6, 8, 9),
        (
            ("const int32_t*", "lanes_data"),
            ("int", "num_lanes"),
            ("int", "max_chunk_frames"),
            ("int", "num_cols"),
            ("float", "cepstral_lifter"),
            ("float", "energy_floor"),
            ("float*", "log_energy"),
            ("int", "ldl"),
            ("const float*", "lifter_coeffs"),
            ("float*", "features"),
            ("int", "ldf"),
        ),
        (
            "lanes_data",
            "num_lanes",
            "max_chunk_frames",
            "num_cols",
            "cepstral_lifter",
            "energy_floor",
            "log_energy",
            "ldl",
            "lifter_coeffs",
            "features",
            "ldf",
        ),
        ("max_chunk_frames", "num_lanes", "1"),
    )


def _mel_banks_spec(use_log: bool) -> KernelSpec:
    c_name = f"triton_batched_mel_banks_compute_f32_use_log_{int(use_log)}"
    return KernelSpec(
        c_name,
        "triton_batched_mel_banks_compute_f32",
        batched_mel_banks_compute_kernel_f32,
        {
            "lanes_data_ptr": "*i32",
            "num_lanes": "i32",
            "max_chunk_frames": "i32",
            "feats_ptr": "*fp32",
            "mels_ptr": "*fp32",
            "offsets_ptr": "*i32",
            "sizes_ptr": "*i32",
            "vecs_flat_ptr": "*fp32",
            "vec_offsets_ptr": "*i32",
            "num_bins": "i32",
            "energy_floor": "fp32",
            "ldf": "i32",
            "ldm": "i32",
            "use_log": "constexpr",
            "BLOCK_F": "constexpr",
        },
        {"use_log": use_log, "BLOCK_F": BLOCK_F},
        (0, 3, 4, 5, 6, 7, 8),
        (
            ("const int32_t*", "lanes_data"),
            ("int", "num_lanes"),
            ("int", "max_chunk_frames"),
            ("const float*", "feats"),
            ("float*", "mels"),
            ("const int*", "offsets"),
            ("const int*", "sizes"),
            ("const float*", "vecs_flat"),
            ("const int*", "vec_offsets"),
            ("int", "num_bins"),
            ("float", "energy_floor"),
            ("int", "ldf"),
            ("int", "ldm"),
        ),
        (
            "lanes_data",
            "num_lanes",
            "max_chunk_frames",
            "feats",
            "mels",
            "offsets",
            "sizes",
            "vecs_flat",
            "vec_offsets",
            "num_bins",
            "energy_floor",
            "ldf",
            "ldm",
        ),
        ("num_bins", "max_chunk_frames", "num_lanes"),
    )


def _process_window_spec(remove_dc_offset: bool, need_raw_log_energy: bool, compute_log_energy: bool, has_dither: bool, has_preemph: bool) -> KernelSpec:
    c_name = (
        "triton_batched_process_window_f32_"
        f"rd_{int(remove_dc_offset)}_"
        f"nr_{int(need_raw_log_energy)}_"
        f"cl_{int(compute_log_energy)}_"
        f"d_{int(has_dither)}_"
        f"p_{int(has_preemph)}"
    )
    return KernelSpec(
        c_name,
        "triton_batched_process_window_f32",
        batched_process_window_kernel_f32,
        {
            "lanes_data_ptr": "*i32",
            "num_lanes": "i32",
            "max_chunk_frames": "i32",
            "frame_length": "i32",
            "dither": "fp32",
            "energy_floor": "fp32",
            "preemph_coeff": "fp32",
            "log_energy_ptr": "*fp32",
            "lde": "i32",
            "windowing_ptr": "*fp32",
            "tmp_windows_ptr": "*fp32",
            "ldt": "i32",
            "windows_ptr": "*fp32",
            "ldw": "i32",
            "remove_dc_offset": "constexpr",
            "need_raw_log_energy": "constexpr",
            "compute_log_energy": "constexpr",
            "has_dither": "constexpr",
            "has_preemph": "constexpr",
            "BLOCK": "constexpr",
        },
        {
            "remove_dc_offset": remove_dc_offset,
            "need_raw_log_energy": need_raw_log_energy,
            "compute_log_energy": compute_log_energy,
            "has_dither": has_dither,
            "has_preemph": has_preemph,
            "BLOCK": BLOCK,
        },
        (0, 7, 9, 10, 12),
        (
            ("const int32_t*", "lanes_data"),
            ("int", "num_lanes"),
            ("int", "max_chunk_frames"),
            ("int", "frame_length"),
            ("float", "dither"),
            ("float", "energy_floor"),
            ("float", "preemph_coeff"),
            ("float*", "log_energy"),
            ("int", "lde"),
            ("const float*", "windowing"),
            ("float*", "tmp_windows"),
            ("int", "ldt"),
            ("float*", "windows"),
            ("int", "ldw"),
        ),
        (
            "lanes_data",
            "num_lanes",
            "max_chunk_frames",
            "frame_length",
            "dither",
            "energy_floor",
            "preemph_coeff",
            "log_energy",
            "lde",
            "windowing",
            "tmp_windows",
            "ldt",
            "windows",
            "ldw",
        ),
        ("max_chunk_frames", "num_lanes", "1"),
    )


def _extract_window_spec(snip_edges: bool) -> KernelSpec:
    c_name = f"triton_batched_extract_window_f32_snip_{int(snip_edges)}"
    return KernelSpec(
        c_name,
        "triton_batched_extract_window_f32",
        batched_extract_window_kernel_f32,
        {
            "lanes_data_ptr": "*i32",
            "num_lanes": "i32",
            "max_chunk_frames": "i32",
            "frame_shift": "i32",
            "frame_length": "i32",
            "frame_length_padded": "i32",
            "window_size": "i32",
            "snip_edges": "constexpr",
            "wave_ptr": "*fp32",
            "ldw": "i32",
            "windows_ptr": "*fp32",
            "window_size_wlda": "i32",
            "wlda": "i32",
            "stash_ptr": "*fp32",
            "ssize": "i32",
            "lds": "i32",
            "BLOCK": "constexpr",
        },
        {"snip_edges": snip_edges, "BLOCK": BLOCK},
        (0, 8, 10, 13),
        (
            ("const int32_t*", "lanes_data"),
            ("int", "num_lanes"),
            ("int", "max_chunk_frames"),
            ("int", "frame_shift"),
            ("int", "frame_length"),
            ("int", "frame_length_padded"),
            ("int", "window_size"),
            ("const float*", "wave"),
            ("int", "ldw"),
            ("float*", "windows"),
            ("int", "wlda"),
            ("float*", "stash"),
            ("int", "ssize"),
            ("int", "lds"),
        ),
        (
            "lanes_data",
            "num_lanes",
            "max_chunk_frames",
            "frame_shift",
            "frame_length",
            "frame_length_padded",
            "window_size",
            "wave",
            "ldw",
            "windows",
            "wlda",
            "wlda",
            "stash",
            "ssize",
            "lds",
        ),
        ("max_chunk_frames", "num_lanes", "1"),
    )


def build_kernel_specs() -> tuple[KernelSpec, ...]:
    specs: list[KernelSpec] = [
        _power_spec(False),
        _power_spec(True),
        KernelSpec(
            "triton_batched_update_stash_f32",
            "triton_batched_update_stash_f32",
            batched_update_stash_kernel_f32,
            {
                "lanes_data_ptr": "*i32",
                "num_lanes": "i32",
                "wave_ptr": "*fp32",
                "ldw": "i32",
                "stash_ptr": "*fp32",
                "num_stash": "i32",
                "lds": "i32",
                "BLOCK": "constexpr",
            },
            {"BLOCK": BLOCK},
            (0, 2, 4),
            (
                ("const int32_t*", "lanes_data"),
                ("int", "num_lanes"),
                ("const float*", "wave"),
                ("int", "ldw"),
                ("float*", "stash"),
                ("int", "num_stash"),
                ("int", "lds"),
            ),
            ("lanes_data", "num_lanes", "wave", "ldw", "stash", "num_stash", "lds"),
            ("num_lanes", "1", "1"),
        ),
        KernelSpec(
            "triton_batched_dot_log_f32",
            "triton_batched_dot_log_f32",
            batched_dot_log_kernel_f32,
            {
                "signal_frame_ptr": "*fp32",
                "signal_log_energy_ptr": "*fp32",
                "max_chunk_frames": "i32",
                "frame_length": "i32",
                "lds": "i32",
                "lde": "i32",
                "BLOCK": "constexpr",
            },
            {"BLOCK": BLOCK},
            (0, 1),
            (
                ("float*", "signal_frame"),
                ("float*", "signal_log_energy"),
                ("int", "max_chunk_frames"),
                ("int", "num_lanes"),
                ("int", "frame_length"),
                ("int", "lds"),
                ("int", "lde"),
            ),
            ("signal_frame", "signal_log_energy", "max_chunk_frames", "frame_length", "lds", "lde"),
            ("max_chunk_frames", "num_lanes", "1"),
        ),
        _apply_lifter_spec(False),
        _apply_lifter_spec(True),
        _mel_banks_spec(False),
        _mel_banks_spec(True),
    ]
    for remove_dc_offset in (False, True):
        for need_raw_log_energy in (False, True):
            for compute_log_energy in (False, True):
                for has_dither in (False, True):
                    for has_preemph in (False, True):
                        specs.append(
                            _process_window_spec(
                                remove_dc_offset,
                                need_raw_log_energy,
                                compute_log_energy,
                                has_dither,
                                has_preemph,
                            )
                        )
    specs.extend([_extract_window_spec(False), _extract_window_spec(True)])
    return tuple(specs)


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
// AUTO-GENERATED by aot/hygon/compile_batched_spectral.py -- DO NOT EDIT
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


def _write_combined_header() -> Path:
    out_path = OUTPUT_DIR / "triton_batched_spectral.h"
    out_path.write_text(
        """\
// AUTO-GENERATED by aot/hygon/compile_batched_spectral.py -- DO NOT EDIT
// C/C++ callable interface for Triton batched spectral feature kernels.
#pragma once

#if defined(HAVE_CUDA) && HAVE_CUDA == 1 && !defined(__IS_HIP_COMPILE__) && !defined(__HIP_PLATFORM_AMD__)
#include <cuda.h>
#else
#ifndef CUstream
typedef void* CUstream;
#endif
#endif
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void triton_batched_power_spectrum_f32_init(void);
void triton_batched_power_spectrum_f32(float* A_in, float* A_out, int total_rows, int row_length, int ldi, int ldo, bool use_power, CUstream stream);

void triton_batched_update_stash_f32_init(void);
void triton_batched_update_stash_f32(const int32_t* lanes_data, int num_lanes, const float* wave, int ldw, float* stash, int num_stash, int lds, CUstream stream);

void triton_batched_dot_log_f32_init(void);
void triton_batched_dot_log_f32(float* signal_frame, float* signal_log_energy, int max_chunk_frames, int num_lanes, int frame_length, int lds, int lde, CUstream stream);

void triton_batched_apply_lifter_and_floor_energy_f32_init(void);
void triton_batched_apply_lifter_and_floor_energy_f32(const int32_t* lanes_data, int num_lanes, int max_chunk_frames, int num_cols, float cepstral_lifter, float energy_floor, float* log_energy, int ldl, const float* lifter_coeffs, float* features, int ldf, bool use_energy, CUstream stream);

void triton_batched_mel_banks_compute_f32_init(void);
void triton_batched_mel_banks_compute_f32(const int32_t* lanes_data, int num_lanes, int max_chunk_frames, const float* feats, float* mels, const int* offsets, const int* sizes, const float* vecs_flat, const int* vec_offsets, int num_bins, float energy_floor, int ldf, int ldm, bool use_log, CUstream stream);

void triton_batched_process_window_f32_init(void);
void triton_batched_process_window_f32(const int32_t* lanes_data, int num_lanes, int max_chunk_frames, int frame_length, float dither, float energy_floor, float preemph_coeff, float* log_energy, int lde, const float* windowing, float* tmp_windows, int ldt, float* windows, int ldw, bool remove_dc_offset, bool need_raw_log_energy, bool compute_log_energy, bool has_dither, bool has_preemph, CUstream stream);

void triton_batched_extract_window_f32_init(void);
void triton_batched_extract_window_f32(const int32_t* lanes_data, int num_lanes, int max_chunk_frames, int frame_shift, int frame_length, int frame_length_padded, int window_size, const float* wave, int ldw, float* windows, int wlda, float* stash, int ssize, int lds, bool snip_edges, CUstream stream);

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


def _dispatch_bool(public_fn: str, false_fn: str, true_fn: str, signature: str, call_args: str, flag_name: str) -> str:
    return f"""\
extern "C" void {public_fn}({signature}, bool {flag_name}, CUstream stream) {{
  if ({flag_name}) {{
    {true_fn}({call_args}, stream);
  }} else {{
    {false_fn}({call_args}, stream);
  }}
  return;
}}
"""


def _dispatch_process_window(variant_map: dict[tuple[bool, bool, bool, bool, bool], str]) -> str:
    names = ["remove_dc_offset", "need_raw_log_energy", "compute_log_energy", "has_dither", "has_preemph"]
    signature = (
        "const int32_t* lanes_data, int num_lanes, int max_chunk_frames, int frame_length, "
        "float dither, float energy_floor, float preemph_coeff, float* log_energy, int lde, "
        "const float* windowing, float* tmp_windows, int ldt, float* windows, int ldw"
    )
    call_args = (
        "lanes_data, num_lanes, max_chunk_frames, frame_length, dither, energy_floor, "
        "preemph_coeff, log_energy, lde, windowing, tmp_windows, ldt, windows, ldw"
    )
    lines = [f'extern "C" void triton_batched_process_window_f32({signature}, bool {", bool ".join(names)}, CUstream stream) {{']
    for idx, key in enumerate(sorted(variant_map.keys(), key=lambda item: tuple(int(value) for value in item))):
        cond = " && ".join(name if value else f"!{name}" for name, value in zip(names, key))
        prefix = "if" if idx == 0 else "else if"
        lines.append(f"  {prefix} ({cond}) {{")
        lines.append(f"    {variant_map[key]}({call_args}, stream);")
        lines.append("  }")
    lines.append("  else {")
    lines.append('    fprintf(stderr, "[triton_batched_spectral] unsupported process_window flag combination\\n");')
    lines.append("    abort();")
    lines.append("  }")
    lines.append("  return;")
    lines.append("}")
    return "\n".join(lines)


def _init_all(public_fn: str, variant_names: list[str]) -> str:
    calls = "\n".join(f"  {name}_init();" for name in variant_names)
    return f"""\
extern "C" void {public_fn}_init(void) {{
{calls}
  return;
}}
"""


def _write_combined_launcher(headers: list[Path], specs: tuple[KernelSpec, ...], shared_mem: dict[str, int]) -> Path:
    out_path = OUTPUT_DIR / "triton_batched_spectral.cc"
    includes = "\n".join(f'#include "{path.name}"' for path in headers)
    bodies = "\n\n".join(_make_launcher(spec, shared_mem[spec.c_name]) for spec in specs)
    by_public: dict[str, list[str]] = {}
    for spec in specs:
        by_public.setdefault(spec.public_name, []).append(spec.c_name)
    process_map = {
        (
            bool(spec.constants["remove_dc_offset"]),
            bool(spec.constants["need_raw_log_energy"]),
            bool(spec.constants["compute_log_energy"]),
            bool(spec.constants["has_dither"]),
            bool(spec.constants["has_preemph"]),
        ): spec.c_name
        for spec in specs
        if spec.public_name == "triton_batched_process_window_f32"
    }
    dispatchers = [
        _init_all("triton_batched_power_spectrum_f32", by_public["triton_batched_power_spectrum_f32"]),
        _dispatch_bool(
            "triton_batched_power_spectrum_f32",
            "triton_batched_power_spectrum_f32_use_power_0",
            "triton_batched_power_spectrum_f32_use_power_1",
            "float* A_in, float* A_out, int total_rows, int row_length, int ldi, int ldo",
            "A_in, A_out, total_rows, row_length, ldi, ldo",
            "use_power",
        ),
        _init_all("triton_batched_apply_lifter_and_floor_energy_f32", by_public["triton_batched_apply_lifter_and_floor_energy_f32"]),
        _dispatch_bool(
            "triton_batched_apply_lifter_and_floor_energy_f32",
            "triton_batched_apply_lifter_and_floor_energy_f32_use_energy_0",
            "triton_batched_apply_lifter_and_floor_energy_f32_use_energy_1",
            "const int32_t* lanes_data, int num_lanes, int max_chunk_frames, int num_cols, float cepstral_lifter, float energy_floor, float* log_energy, int ldl, const float* lifter_coeffs, float* features, int ldf",
            "lanes_data, num_lanes, max_chunk_frames, num_cols, cepstral_lifter, energy_floor, log_energy, ldl, lifter_coeffs, features, ldf",
            "use_energy",
        ),
        _init_all("triton_batched_mel_banks_compute_f32", by_public["triton_batched_mel_banks_compute_f32"]),
        _dispatch_bool(
            "triton_batched_mel_banks_compute_f32",
            "triton_batched_mel_banks_compute_f32_use_log_0",
            "triton_batched_mel_banks_compute_f32_use_log_1",
            "const int32_t* lanes_data, int num_lanes, int max_chunk_frames, const float* feats, float* mels, const int* offsets, const int* sizes, const float* vecs_flat, const int* vec_offsets, int num_bins, float energy_floor, int ldf, int ldm",
            "lanes_data, num_lanes, max_chunk_frames, feats, mels, offsets, sizes, vecs_flat, vec_offsets, num_bins, energy_floor, ldf, ldm",
            "use_log",
        ),
        _init_all("triton_batched_process_window_f32", by_public["triton_batched_process_window_f32"]),
        _dispatch_process_window(process_map),
        _init_all("triton_batched_extract_window_f32", by_public["triton_batched_extract_window_f32"]),
        _dispatch_bool(
            "triton_batched_extract_window_f32",
            "triton_batched_extract_window_f32_snip_0",
            "triton_batched_extract_window_f32_snip_1",
            "const int32_t* lanes_data, int num_lanes, int max_chunk_frames, int frame_shift, int frame_length, int frame_length_padded, int window_size, const float* wave, int ldw, float* windows, int wlda, float* stash, int ssize, int lds",
            "lanes_data, num_lanes, max_chunk_frames, frame_shift, frame_length, frame_length_padded, window_size, wave, ldw, windows, wlda, stash, ssize, lds",
            "snip_edges",
        ),
    ]
    out_path.write_text(
        "// AUTO-GENERATED by aot/hygon/compile_batched_spectral.py -- DO NOT EDIT\n"
        "// HIP module launchers for Triton batched spectral kernels.\n\n"
        "#include \"triton_batched_spectral.h\"\n"
        f"{includes}\n\n"
        "#include <hip/hip_runtime_api.h>\n\n"
        "#include <cstdio>\n"
        "#include <cstdlib>\n"
        "#include <mutex>\n"
        "#include <stdint.h>\n\n"
        "#define TRITON_HIP_CHECK(call)                                                       \\\n"
        "  do {                                                                               \\\n"
        "    hipError_t _err = (call);                                                        \\\n"
        "    if (_err != hipSuccess) {                                                        \\\n"
        "      fprintf(stderr, \"[triton_batched_spectral] HIP error %d: %s at %s:%d\\n\",      \\\n"
        "              (int)_err, hipGetErrorString(_err), __FILE__, __LINE__);              \\\n"
        "      abort();                                                                       \\\n"
        "    }                                                                                \\\n"
        "  } while (0)\n\n"
        f"{bodies}\n\n"
        + "\n\n".join(dispatchers)
        + "\n",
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
    return OUTPUT_DIR / "triton_batched_spectral.so"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AOT compile batched_spectral for Hygon DTK/HIP")
    parser.add_argument("--arch", default=DEFAULT_ARCH, help=f"Target HIP arch (default: {DEFAULT_ARCH})")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for shared runner compatibility; ignored for HIP")
    parser.add_argument("--kernel", default=None, help="Optional kernel selector; 'batched_spectral' or 'all' builds the full module")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    args = parser.parse_args(argv)

    specs = build_kernel_specs()
    if args.kernel in {None, "all", "batched_spectral"}:
        selected = list(specs)
    else:
        selected = [spec for spec in specs if args.kernel in {spec.c_name, spec.kernel_name, spec.public_name}]
    if not selected:
        raise SystemExit(f"Unknown batched_spectral kernel selector: {args.kernel}")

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
                    "public_name": spec.public_name,
                    "kernel_name": kernel_name,
                    "hsaco_header": str(hsaco_headers[-1]),
                    "num_threads": num_threads,
                    "shared_mem": kernel_shared,
                    "constants": spec.constants,
                    "status": "ready",
                }
            )
        except Exception as exc:
            failed.append(spec.c_name)
            compiled_records.append({"c_name": spec.c_name, "public_name": spec.public_name, "status": "failed", "error": repr(exc)})

    build: dict[str, object] = {"status": "skipped", "reason": "compile failures present"}
    c_header = None
    cc_launcher = None
    if not failed and len(selected) == len(specs):
        c_header = _write_combined_header()
        cc_launcher = _write_combined_launcher(hsaco_headers, specs, shared_mem)
        build = build_shared_object(cc_launcher, output_so)
    elif not failed:
        build = {"status": "ready", "reason": "single-kernel compile requested; module launcher not rebuilt"}

    generated_files = sorted(str(path) for path in OUTPUT_DIR.glob("triton_batched_spectral*"))
    status = "ready" if not failed and (len(selected) != len(specs) or (build.get("returncode") == 0 and build.get("output_exists"))) else "failed"
    manifest = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "batched_spectral",
        "backend": "amd",
        "target_backend": "hip",
        "arch": args.arch,
        "logical_kernel_count": 7,
        "kernel_count": len(specs),
        "selected_count": len(selected),
        "compiled_count": len([record for record in compiled_records if record.get("status") == "ready"]),
        "failed_count": len(failed),
        "status": status,
        "artifact_key": os.environ.get("KERNEL_TEST_ARTIFACT_KEY", "module.batched_spectral"),
        "submodules": ["cudafeat/batched_spectral"],
        "source_files": [str(ROOT / "kernels" / "cudafeat" / "batched_spectral.py")],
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
    print(f"[hygon batched_spectral] status={status} manifest={manifest_path}")
    return 0 if status == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
