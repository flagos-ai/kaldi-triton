#!/usr/bin/env python3
"""Cambricon MLU AOT compiler for cudafeat/batched_spectral kernels."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


TRITON_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from compile_elementwise import (  # noqa: E402
    _build_env,
    _compile_launcher_object,
    _file_record,
    _link_shared_object,
)


OUTPUT_DIR = TRITON_ROOT / "generated" / "cudafeat"
DEFAULT_STAGE_DIR = OUTPUT_DIR / "triton_batched_spectral_obj"
DEFAULT_SO = OUTPUT_DIR / "triton_batched_spectral.so"
DEFAULT_MANIFEST = OUTPUT_DIR / "triton_batched_spectral_manifest.json"
SOURCE = TRITON_ROOT / "kernels" / "cudafeat" / "batched_spectral.py"


@dataclass(frozen=True)
class VariantSpec:
    object_name: str
    kernel_name: str
    device_name: str
    signature: str
    family: str


def _variant_specs() -> tuple[VariantSpec, ...]:
    specs: list[VariantSpec] = []
    for flag in (0, 1):
        specs.append(VariantSpec(
            f"batched_power_spectrum_kernel_f32_use_power_{flag}",
            "batched_power_spectrum_kernel_f32",
            f"batched_power_spectrum_kernel_f32_use_power_{flag}_dev",
            f"*fp32,*fp32,i32,i32,i32,{flag},128",
            "batched_power_spectrum_kernel_f32",
        ))
    specs.extend([
        VariantSpec(
            "batched_update_stash_kernel_f32",
            "batched_update_stash_kernel_f32",
            "batched_update_stash_kernel_f32_dev",
            "*i32,i32,*fp32,i32,*fp32,i32,i32,256",
            "batched_update_stash_kernel_f32",
        ),
        VariantSpec(
            "batched_dot_log_kernel_f32",
            "batched_dot_log_kernel_f32",
            "batched_dot_log_kernel_f32_dev",
            "*fp32,*fp32,i32,i32,i32,i32,256",
            "batched_dot_log_kernel_f32",
        ),
    ])
    for flag in (0, 1):
        specs.append(VariantSpec(
            f"batched_apply_lifter_and_floor_energy_kernel_f32_use_energy_{flag}",
            "batched_apply_lifter_and_floor_energy_kernel_f32",
            f"batched_apply_lifter_and_floor_energy_kernel_f32_use_energy_{flag}_dev",
            f"*i32,i32,i32,i32,fp32,fp32,*fp32,i32,*fp32,*fp32,i32,{flag},256",
            "batched_apply_lifter_and_floor_energy_kernel_f32",
        ))
    for flag in (0, 1):
        specs.append(VariantSpec(
            f"batched_mel_banks_compute_kernel_f32_use_log_{flag}",
            "batched_mel_banks_compute_kernel_f32",
            f"batched_mel_banks_compute_kernel_f32_use_log_{flag}_dev",
            f"*i32,i32,i32,*fp32,*fp32,*i32,*i32,*fp32,*i32,i32,fp32,i32,i32,{flag},64",
            "batched_mel_banks_compute_kernel_f32",
        ))
    for remove_dc_offset in (0, 1):
        for need_raw_log_energy in (0, 1):
            for compute_log_energy in (0, 1):
                for has_dither in (0, 1):
                    for has_preemph in (0, 1):
                        suffix = (
                            f"rd_{remove_dc_offset}_nr_{need_raw_log_energy}_"
                            f"cl_{compute_log_energy}_d_{has_dither}_p_{has_preemph}"
                        )
                        specs.append(VariantSpec(
                            f"batched_process_window_kernel_f32_{suffix}",
                            "batched_process_window_kernel_f32",
                            f"batched_process_window_kernel_f32_{suffix}_dev",
                            "*i32,i32,i32,i32,fp32,fp32,fp32,*fp32,i32,*fp32,*fp32,i32,*fp32,i32,"
                            f"{remove_dc_offset},{need_raw_log_energy},{compute_log_energy},{has_dither},{has_preemph},256",
                            "batched_process_window_kernel_f32",
                        ))
    for flag in (0, 1):
        specs.append(VariantSpec(
            f"batched_extract_window_kernel_f32_snip_{flag}",
            "batched_extract_window_kernel_f32",
            f"batched_extract_window_kernel_f32_snip_{flag}_dev",
            f"*i32,i32,i32,i32,i32,i32,i32,{flag},*fp32,i32,*fp32,i32,i32,*fp32,i32,i32,256",
            "batched_extract_window_kernel_f32",
        ))
    return tuple(specs)


KERNEL_SPECS = _variant_specs()


def _compile_variant(
    *,
    spec: VariantSpec,
    stage_dir: Path,
    arch: str,
    num_warps: int,
    num_stages: int,
    python_executable: Path,
    env: dict[str, str],
    source: Path,
) -> dict[str, Any]:
    out_path = stage_dir / spec.object_name
    command = [
        str(python_executable),
        "-m",
        "triton.tools.mlu_compile",
        str(source),
        "--kernel-name",
        spec.object_name,
        "--device-kernel-name",
        spec.device_name,
        "--num-warps",
        str(num_warps),
        "--num-stages",
        str(num_stages),
        "--signature",
        spec.signature,
        "--type",
        "obj",
        "--archs",
        arch,
        "--out-path",
        str(out_path),
    ]
    completed = subprocess.run(command, cwd=TRITON_ROOT, env=env, capture_output=True, text=True, check=False)
    header = out_path.with_suffix(".h")
    obj = out_path.with_suffix(".o")
    return {
        "name": spec.object_name,
        "kernel_name": spec.kernel_name,
        "device_name": spec.device_name,
        "family": spec.family,
        "source_file": str(SOURCE),
        "compile_source_file": str(source),
        "signature": spec.signature,
        "command": shlex.join(command),
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "header": _file_record(header),
        "object": _file_record(obj),
        "status": "ready" if completed.returncode == 0 and header.exists() and obj.exists() else "failed",
    }


def _prepare_mlu_source(stage_dir: Path, spec: VariantSpec) -> Path:
    """Create a transient source with MLU lowering workarounds.

    The shared kernel stays untouched.  The rewrite only changes scalar
    `if active: store(...)` guards to semantically equivalent masked stores,
    which avoids a Cambricon MLU AOT symbol redefinition failure.
    """
    source_text = SOURCE.read_text(encoding="utf-8")
    source_text = source_text.replace(
        '_COMPAT_PATH = Path(__file__).resolve().parents[1] / "compat.py"',
        f'_COMPAT_PATH = Path("{TRITON_ROOT / "kernels" / "compat.py"}")',
    )
    energy_guard_pattern = """    if use_energy:
        if active:
            energy    = tl.load(log_energy_ptr + frame + lane * ldl)
            # A non-positive floor disables flooring in the native CUDA path.
            if energy_floor > 0.0:
                log_floor = tl.log(energy_floor)
                energy    = tl.maximum(energy, log_floor)
            tl.store(feats_base, energy)
"""
    if energy_guard_pattern not in source_text:
        raise RuntimeError(
            "unable to apply MLU lowering rewrite to the use_energy guard; "
            "the shared kernel source changed"
        )
    source_text = source_text.replace(
        energy_guard_pattern,
        """    if use_energy:
        energy    = tl.load(log_energy_ptr + frame + lane * ldl, mask=active, other=0.0)
        # A non-positive floor disables flooring in the native CUDA path.
        if energy_floor > 0.0:
            log_floor = tl.log(energy_floor)
            energy    = tl.maximum(energy, log_floor)
        tl.store(feats_base, energy, mask=active)
""",
    )
    source_text = source_text.replace(
        """        if active:
            tl.store(log_energy_ptr + frame + lane * lde, tl.log(energy))
""",
        """        tl.store(log_energy_ptr + frame + lane * lde, tl.log(energy), mask=active)
""",
    )
    source_text = source_text.replace(
        f"def {spec.kernel_name}(",
        f"def {spec.object_name}(",
        1,
    )
    out = stage_dir / f"{spec.object_name}_mlu_aot.py"
    out.write_text(source_text, encoding="utf-8")
    return out


def _write_combined_header(path: Path) -> None:
    path.write_text(
        """// AUTO-GENERATED -- DO NOT EDIT
// Cambricon MLU launcher declarations for cudafeat/batched_spectral.
#pragma once

#if defined(HAVE_CUDA) && HAVE_CUDA == 1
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


def _launcher_source() -> str:
    include_block = "\n".join(f'#include "{spec.object_name}.h"' for spec in KERNEL_SPECS)
    return f'''
// AUTO-GENERATED -- DO NOT EDIT
#include <cnrt.h>
#include <cstdlib>
#include <stdint.h>

{include_block}

namespace {{
inline cnrtQueue_t queue_from_stream(void* stream) {{
  return reinterpret_cast<cnrtQueue_t>(stream);
}}

inline cnrtDim3_t grid3(int x, int y = 1, int z = 1) {{
  cnrtDim3_t dim = {{
      static_cast<unsigned int>(x > 0 ? x : 1),
      static_cast<unsigned int>(y > 0 ? y : 1),
      static_cast<unsigned int>(z > 0 ? z : 1)}};
  return dim;
}}

[[noreturn]] void unsupported_flags() {{
  abort();
}}
}}  // namespace

extern "C" void triton_batched_power_spectrum_f32_init(void) {{}}
extern "C" void triton_batched_update_stash_f32_init(void) {{}}
extern "C" void triton_batched_dot_log_f32_init(void) {{}}
extern "C" void triton_batched_apply_lifter_and_floor_energy_f32_init(void) {{}}
extern "C" void triton_batched_mel_banks_compute_f32_init(void) {{}}
extern "C" void triton_batched_process_window_f32_init(void) {{}}
extern "C" void triton_batched_extract_window_f32_init(void) {{}}

extern "C" void triton_batched_power_spectrum_f32(float* A_in, float* A_out, int total_rows, int row_length, int ldi, int ldo, bool use_power, void* stream) {{
  cnrtDim3_t dim = grid3(total_rows);
  if (use_power) {{
    batched_power_spectrum_kernel_f32_use_power_1(queue_from_stream(stream), &dim, A_in, A_out, row_length, ldi, ldo);
  }} else {{
    batched_power_spectrum_kernel_f32_use_power_0(queue_from_stream(stream), &dim, A_in, A_out, row_length, ldi, ldo);
  }}
}}

extern "C" void triton_batched_update_stash_f32(const int32_t* lanes_data, int num_lanes, const float* wave, int ldw, float* stash, int num_stash, int lds, void* stream) {{
  cnrtDim3_t dim = grid3(num_lanes);
  batched_update_stash_kernel_f32(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, const_cast<float*>(wave), ldw, stash, num_stash, lds);
}}

extern "C" void triton_batched_dot_log_f32(float* signal_frame, float* signal_log_energy, int max_chunk_frames, int num_lanes, int frame_length, int lds, int lde, void* stream) {{
  cnrtDim3_t dim = grid3(max_chunk_frames, num_lanes);
  batched_dot_log_kernel_f32(queue_from_stream(stream), &dim, signal_frame, signal_log_energy, max_chunk_frames, frame_length, lds, lde);
}}

extern "C" void triton_batched_apply_lifter_and_floor_energy_f32(const int32_t* lanes_data, int num_lanes, int max_chunk_frames, int num_cols, float cepstral_lifter, float energy_floor, float* log_energy, int ldl, const float* lifter_coeffs, float* features, int ldf, bool use_energy, void* stream) {{
  cnrtDim3_t dim = grid3(max_chunk_frames, num_lanes);
  if (use_energy) {{
    batched_apply_lifter_and_floor_energy_kernel_f32_use_energy_1(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, num_cols, cepstral_lifter, energy_floor, log_energy, ldl, const_cast<float*>(lifter_coeffs), features, ldf);
  }} else {{
    batched_apply_lifter_and_floor_energy_kernel_f32_use_energy_0(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, num_cols, cepstral_lifter, energy_floor, log_energy, ldl, const_cast<float*>(lifter_coeffs), features, ldf);
  }}
}}

extern "C" void triton_batched_mel_banks_compute_f32(const int32_t* lanes_data, int num_lanes, int max_chunk_frames, const float* feats, float* mels, const int* offsets, const int* sizes, const float* vecs_flat, const int* vec_offsets, int num_bins, float energy_floor, int ldf, int ldm, bool use_log, void* stream) {{
  cnrtDim3_t dim = grid3(num_bins, max_chunk_frames, num_lanes);
  if (use_log) {{
    batched_mel_banks_compute_kernel_f32_use_log_1(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, const_cast<float*>(feats), mels, const_cast<int*>(offsets), const_cast<int*>(sizes), const_cast<float*>(vecs_flat), const_cast<int*>(vec_offsets), num_bins, energy_floor, ldf, ldm);
  }} else {{
    batched_mel_banks_compute_kernel_f32_use_log_0(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, const_cast<float*>(feats), mels, const_cast<int*>(offsets), const_cast<int*>(sizes), const_cast<float*>(vecs_flat), const_cast<int*>(vec_offsets), num_bins, energy_floor, ldf, ldm);
  }}
}}

extern "C" void triton_batched_process_window_f32(const int32_t* lanes_data, int num_lanes, int max_chunk_frames, int frame_length, float dither, float energy_floor, float preemph_coeff, float* log_energy, int lde, const float* windowing, float* tmp_windows, int ldt, float* windows, int ldw, bool remove_dc_offset, bool need_raw_log_energy, bool compute_log_energy, bool has_dither, bool has_preemph, void* stream) {{
  cnrtDim3_t dim = grid3(max_chunk_frames, num_lanes);
  if (!remove_dc_offset && !need_raw_log_energy && !compute_log_energy && !has_dither && !has_preemph) {{ batched_process_window_kernel_f32_rd_0_nr_0_cl_0_d_0_p_0(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (!remove_dc_offset && !need_raw_log_energy && !compute_log_energy && !has_dither && has_preemph) {{ batched_process_window_kernel_f32_rd_0_nr_0_cl_0_d_0_p_1(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (!remove_dc_offset && !need_raw_log_energy && !compute_log_energy && has_dither && !has_preemph) {{ batched_process_window_kernel_f32_rd_0_nr_0_cl_0_d_1_p_0(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (!remove_dc_offset && !need_raw_log_energy && !compute_log_energy && has_dither && has_preemph) {{ batched_process_window_kernel_f32_rd_0_nr_0_cl_0_d_1_p_1(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (!remove_dc_offset && !need_raw_log_energy && compute_log_energy && !has_dither && !has_preemph) {{ batched_process_window_kernel_f32_rd_0_nr_0_cl_1_d_0_p_0(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (!remove_dc_offset && !need_raw_log_energy && compute_log_energy && !has_dither && has_preemph) {{ batched_process_window_kernel_f32_rd_0_nr_0_cl_1_d_0_p_1(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (!remove_dc_offset && !need_raw_log_energy && compute_log_energy && has_dither && !has_preemph) {{ batched_process_window_kernel_f32_rd_0_nr_0_cl_1_d_1_p_0(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (!remove_dc_offset && !need_raw_log_energy && compute_log_energy && has_dither && has_preemph) {{ batched_process_window_kernel_f32_rd_0_nr_0_cl_1_d_1_p_1(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (!remove_dc_offset && need_raw_log_energy && !compute_log_energy && !has_dither && !has_preemph) {{ batched_process_window_kernel_f32_rd_0_nr_1_cl_0_d_0_p_0(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (!remove_dc_offset && need_raw_log_energy && !compute_log_energy && !has_dither && has_preemph) {{ batched_process_window_kernel_f32_rd_0_nr_1_cl_0_d_0_p_1(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (!remove_dc_offset && need_raw_log_energy && !compute_log_energy && has_dither && !has_preemph) {{ batched_process_window_kernel_f32_rd_0_nr_1_cl_0_d_1_p_0(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (!remove_dc_offset && need_raw_log_energy && !compute_log_energy && has_dither && has_preemph) {{ batched_process_window_kernel_f32_rd_0_nr_1_cl_0_d_1_p_1(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (!remove_dc_offset && need_raw_log_energy && compute_log_energy && !has_dither && !has_preemph) {{ batched_process_window_kernel_f32_rd_0_nr_1_cl_1_d_0_p_0(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (!remove_dc_offset && need_raw_log_energy && compute_log_energy && !has_dither && has_preemph) {{ batched_process_window_kernel_f32_rd_0_nr_1_cl_1_d_0_p_1(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (!remove_dc_offset && need_raw_log_energy && compute_log_energy && has_dither && !has_preemph) {{ batched_process_window_kernel_f32_rd_0_nr_1_cl_1_d_1_p_0(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (!remove_dc_offset && need_raw_log_energy && compute_log_energy && has_dither && has_preemph) {{ batched_process_window_kernel_f32_rd_0_nr_1_cl_1_d_1_p_1(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (remove_dc_offset && !need_raw_log_energy && !compute_log_energy && !has_dither && !has_preemph) {{ batched_process_window_kernel_f32_rd_1_nr_0_cl_0_d_0_p_0(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (remove_dc_offset && !need_raw_log_energy && !compute_log_energy && !has_dither && has_preemph) {{ batched_process_window_kernel_f32_rd_1_nr_0_cl_0_d_0_p_1(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (remove_dc_offset && !need_raw_log_energy && !compute_log_energy && has_dither && !has_preemph) {{ batched_process_window_kernel_f32_rd_1_nr_0_cl_0_d_1_p_0(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (remove_dc_offset && !need_raw_log_energy && !compute_log_energy && has_dither && has_preemph) {{ batched_process_window_kernel_f32_rd_1_nr_0_cl_0_d_1_p_1(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (remove_dc_offset && !need_raw_log_energy && compute_log_energy && !has_dither && !has_preemph) {{ batched_process_window_kernel_f32_rd_1_nr_0_cl_1_d_0_p_0(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (remove_dc_offset && !need_raw_log_energy && compute_log_energy && !has_dither && has_preemph) {{ batched_process_window_kernel_f32_rd_1_nr_0_cl_1_d_0_p_1(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (remove_dc_offset && !need_raw_log_energy && compute_log_energy && has_dither && !has_preemph) {{ batched_process_window_kernel_f32_rd_1_nr_0_cl_1_d_1_p_0(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (remove_dc_offset && !need_raw_log_energy && compute_log_energy && has_dither && has_preemph) {{ batched_process_window_kernel_f32_rd_1_nr_0_cl_1_d_1_p_1(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (remove_dc_offset && need_raw_log_energy && !compute_log_energy && !has_dither && !has_preemph) {{ batched_process_window_kernel_f32_rd_1_nr_1_cl_0_d_0_p_0(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (remove_dc_offset && need_raw_log_energy && !compute_log_energy && !has_dither && has_preemph) {{ batched_process_window_kernel_f32_rd_1_nr_1_cl_0_d_0_p_1(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (remove_dc_offset && need_raw_log_energy && !compute_log_energy && has_dither && !has_preemph) {{ batched_process_window_kernel_f32_rd_1_nr_1_cl_0_d_1_p_0(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (remove_dc_offset && need_raw_log_energy && !compute_log_energy && has_dither && has_preemph) {{ batched_process_window_kernel_f32_rd_1_nr_1_cl_0_d_1_p_1(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (remove_dc_offset && need_raw_log_energy && compute_log_energy && !has_dither && !has_preemph) {{ batched_process_window_kernel_f32_rd_1_nr_1_cl_1_d_0_p_0(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (remove_dc_offset && need_raw_log_energy && compute_log_energy && !has_dither && has_preemph) {{ batched_process_window_kernel_f32_rd_1_nr_1_cl_1_d_0_p_1(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (remove_dc_offset && need_raw_log_energy && compute_log_energy && has_dither && !has_preemph) {{ batched_process_window_kernel_f32_rd_1_nr_1_cl_1_d_1_p_0(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  if (remove_dc_offset && need_raw_log_energy && compute_log_energy && has_dither && has_preemph) {{ batched_process_window_kernel_f32_rd_1_nr_1_cl_1_d_1_p_1(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_length, dither, energy_floor, preemph_coeff, log_energy, lde, const_cast<float*>(windowing), tmp_windows, ldt, windows, ldw); return; }}
  unsupported_flags();
}}

extern "C" void triton_batched_extract_window_f32(const int32_t* lanes_data, int num_lanes, int max_chunk_frames, int frame_shift, int frame_length, int frame_length_padded, int window_size, const float* wave, int ldw, float* windows, int wlda, float* stash, int ssize, int lds, bool snip_edges, void* stream) {{
  cnrtDim3_t dim = grid3(max_chunk_frames, num_lanes);
  if (snip_edges) {{
    batched_extract_window_kernel_f32_snip_1(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_shift, frame_length, frame_length_padded, window_size, const_cast<float*>(wave), ldw, windows, wlda, wlda, stash, ssize, lds);
  }} else {{
    batched_extract_window_kernel_f32_snip_0(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), num_lanes, max_chunk_frames, frame_shift, frame_length, frame_length_padded, window_size, const_cast<float*>(wave), ldw, windows, wlda, wlda, stash, ssize, lds);
  }}
}}
'''


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="mtp_592")
    parser.add_argument("--sm", type=int, default=None, help="Accepted for wrapper compatibility; maps to mtp_<sm>")
    parser.add_argument("--num-warps", type=int, default=1)
    parser.add_argument("--num-stages", type=int, default=0)
    parser.add_argument("--kernel", default="all")
    parser.add_argument("--stage-dir", type=Path, default=None)
    parser.add_argument("--output-so", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--python-executable", type=Path, default=Path(sys.executable))
    args = parser.parse_args(argv)

    arch = f"mtp_{args.sm}" if args.sm is not None else args.arch
    stage_dir = args.stage_dir
    if stage_dir is None and os.environ.get("KERNEL_TEST_STAGE_DIR"):
        stage_dir = Path(os.environ["KERNEL_TEST_STAGE_DIR"])
    stage_dir = (stage_dir or DEFAULT_STAGE_DIR).resolve()

    output_so = args.output_so
    if output_so is None and os.environ.get("KERNEL_TEST_EXPECTED_ARTIFACT"):
        output_so = Path(os.environ["KERNEL_TEST_EXPECTED_ARTIFACT"])
    output_so = (output_so or DEFAULT_SO).resolve()

    manifest_path = args.manifest or output_so.with_suffix(".json")
    if args.manifest is None and output_so == DEFAULT_SO:
        manifest_path = DEFAULT_MANIFEST
    manifest_path = manifest_path.resolve()

    selected = list(KERNEL_SPECS)
    if args.kernel != "all":
        selected = [item for item in selected if item.object_name == args.kernel or item.family == args.kernel]
        if not selected:
            raise ValueError(f"Unknown kernel: {args.kernel}")

    stage_dir.mkdir(parents=True, exist_ok=True)
    output_so.parent.mkdir(parents=True, exist_ok=True)
    env = _build_env()

    print(f"[MLU AOT] target={arch} variants={len(selected)} output={output_so}")
    kernel_records = []
    for spec in selected:
        compile_source = _prepare_mlu_source(stage_dir, spec)
        record = _compile_variant(
            spec=spec,
            stage_dir=stage_dir,
            arch=arch,
            num_warps=args.num_warps,
            num_stages=args.num_stages,
            python_executable=args.python_executable,
            env=env,
            source=compile_source,
        )
        kernel_records.append(record)
        print(f"[MLU AOT] {record['status'].upper()} {spec.object_name}: {record['object']['path']}")

    ready_objects = [
        Path(record["object"]["path"])
        for record in kernel_records
        if record["status"] == "ready"
    ]
    combined_header = output_so.with_suffix(".h")
    if len(ready_objects) == len(selected):
        _write_combined_header(combined_header)
        launcher_record = _compile_launcher_object(
            source_text=_launcher_source(),
            stage_dir=stage_dir,
            object_name="triton_batched_spectral_launcher",
            env=env,
        )
        link_objects = [*ready_objects]
        if launcher_record["status"] == "ready":
            link_objects.append(Path(launcher_record["object"]["path"]))
        link_record = _link_shared_object(output_so=output_so, object_paths=link_objects, env=env)
    else:
        launcher_record = {"status": "skipped", "reason": "one or more kernel objects failed"}
        link_record = {"status": "skipped", "reason": "one or more kernel objects failed", "artifact": _file_record(output_so)}

    failures = [record for record in kernel_records if record["status"] != "ready"]
    if launcher_record["status"] != "ready":
        failures.append({"name": "launcher", "status": launcher_record["status"], "stderr": launcher_record.get("stderr", "")})
    if link_record["status"] != "ready":
        failures.append({"name": "link", "status": link_record["status"], "stderr": link_record.get("stderr", "")})

    families = sorted({record["family"] for record in kernel_records})
    payload = {
        "schema_version": "1.0",
        "kind": "cambricon-mlu-cabi-shared-lib",
        "platform": "cambricon",
        "runtime_device": "mlu",
        "module": "batched_spectral",
        "submodules": ["cudafeat/batched_spectral"],
        "artifact_key": os.environ.get("KERNEL_TEST_ARTIFACT_KEY", "module.batched_spectral"),
        "source_files": [str(SOURCE)],
        "compile_source_files": [str(stage_dir)],
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "environment": {
            "NEUWARE_HOME": env.get("NEUWARE_HOME", ""),
            "python_executable": str(args.python_executable),
            "arch": arch,
        },
        "stage_dir": str(stage_dir),
        "combined_header": _file_record(combined_header),
        "shared_library": _file_record(output_so),
        "launcher": launcher_record,
        "link": link_record,
        "kernel_count": len(families),
        "compiled_count": len(families) if not failures else 0,
        "variant_count": len(selected),
        "compiled_variant_count": len([record for record in kernel_records if record["status"] == "ready"]),
        "failed_count": len(failures),
        "kernels": kernel_records,
        "failures": failures,
        "status": "ready" if not failures else "failed",
        "note": "Built with triton.tools.mlu_compile --type obj; bool constexpr families are compiled as specialized C ABI variants.",
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[MLU AOT] wrote manifest: {manifest_path}")
    print(f"[MLU AOT] shared library: {output_so}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
