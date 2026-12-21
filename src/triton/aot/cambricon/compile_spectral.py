#!/usr/bin/env python3
"""Cambricon MLU AOT compiler for cudafeat/spectral kernels."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


TRITON_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from compile_elementwise import (  # noqa: E402
    KernelSpec,
    _build_env,
    _compile_kernel,
    _compile_launcher_object,
    _file_record,
    _link_shared_object,
)


OUTPUT_DIR = TRITON_ROOT / "generated" / "cudafeat"
DEFAULT_STAGE_DIR = OUTPUT_DIR / "triton_spectral_obj"
DEFAULT_SO = OUTPUT_DIR / "triton_spectral.so"
DEFAULT_MANIFEST = OUTPUT_DIR / "triton_spectral_manifest.json"
SOURCE = TRITON_ROOT / "kernels" / "cudafeat" / "spectral.py"


KERNEL_SPECS = (
    KernelSpec("apply_lifter_and_floor_energy_kernel", "apply_lifter_and_floor_energy_kernel_dev", SOURCE, "*fp32,*fp32,*fp32,i32,i32,fp32,fp32,i32,256"),
    KernelSpec("power_spectrum_kernel_f32", "power_spectrum_kernel_f32_dev", SOURCE, "*fp32,*fp32,i32,i32,i32,128"),
    KernelSpec("mel_banks_compute_kernel", "mel_banks_compute_kernel_dev", SOURCE, "*fp32,*fp32,*i32,*i32,*fp32,*i32,i32,i32,fp32,i32,i32,64"),
    KernelSpec("process_window_kernel", "process_window_kernel_dev", SOURCE, "*fp32,*fp32,*fp32,*fp32,i32,i32,fp32,fp32,fp32,i32,i32,256"),
    KernelSpec("extract_window_kernel", "extract_window_kernel_dev", SOURCE, "*fp32,*fp32,i32,i32,i32,i32,i32,i32,i32,256"),
    KernelSpec("dot_log_kernel", "dot_log_kernel_dev", SOURCE, "*fp32,*fp32,i32,i32,i32,256"),
)


def _compile_source_for(stage_dir: Path) -> Path:
    adapter_source = stage_dir / "spectral_mlu_compile_adapter.py"
    if adapter_source.exists():
        return adapter_source

    text = SOURCE.read_text(encoding="utf-8")
    replacements = [
        ('_COMPAT_PATH = Path(__file__).resolve().parents[1] / "compat.py"', f'_COMPAT_PATH = Path("{TRITON_ROOT / "kernels" / "compat.py"}")'),
        ("    use_energy: tl.constexpr,  # bool: whether to apply energy floor\n", ""),
        ("    use_power: tl.constexpr,\n", ""),
        ("    use_log: tl.constexpr,     # bool: apply log to mel energy\n", ""),
        ("    remove_dc_offset: tl.constexpr,      # bool\n", ""),
        ("    need_raw_log_energy: tl.constexpr,  # bool\n", ""),
        ("    compute_log_energy: tl.constexpr,   # bool: whether log_energy_ptr is valid\n", ""),
        ("    snip_edges: tl.constexpr,  # bool\n", ""),
        ("    if use_energy:\n", "    if True:\n"),
        ("val if use_power else tl.sqrt(val)", "val"),
        ("real_dc * real_dc if use_power else tl.abs(real_dc)", "real_dc * real_dc"),
        ("real_ny * real_ny if use_power else tl.abs(real_ny)", "real_ny * real_ny"),
        ("    if use_log:\n", "    if True:\n"),
        ("    if remove_dc_offset:\n", "    if True:\n"),
        ("        if not remove_dc_offset and preemph_coeff == 0.0:\n", "        if False:\n"),
        # The Cambricon adapter specializes constexpr flags away.  Compound
        # conditions still referenced the removed names and caused Triton
        # NameError during AOT lowering.
        ("            if remove_dc_offset and preemph_coeff != 0.0:\n", "            if True and preemph_coeff != 0.0:\n"),
        ("        if need_raw_log_energy:\n", "        if True:\n"),
        ("    if compute_log_energy:\n", "    if True:\n"),
        ("    if snip_edges:\n", "    if True:\n"),
    ]
    for old, new in replacements:
        text = text.replace(old, new)
    adapter_source.write_text(text, encoding="utf-8")
    return adapter_source


def _write_combined_header(path: Path, kernel_records: list[dict[str, Any]]) -> None:
    path.write_text(
        """// AUTO-GENERATED -- DO NOT EDIT
// Cambricon MLU launcher declarations for cudafeat/spectral.
#pragma once

#if defined(HAVE_CUDA) && HAVE_CUDA == 1
#include <cuda.h>
#else
#ifndef CUstream
typedef void* CUstream;
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

void triton_apply_lifter_and_floor_energy_f32_init(void);
void triton_apply_lifter_and_floor_energy_f32(float* features, const float* lifter_coeffs, const float* log_energy, int num_frames, int num_cols, float cepstral_lifter, float energy_floor, int ldf, CUstream stream);

void triton_power_spectrum_f32_init(void);
void triton_power_spectrum_f32(float* A_in, float* A_out, int num_rows, int row_length, int ldi, int ldo, CUstream stream);

void triton_mel_banks_compute_f32_init(void);
void triton_mel_banks_compute_f32(const float* feats, float* mels, const int* offsets, const int* sizes, const float* vecs_flat, const int* vec_offsets, int num_frames, int num_bins, float energy_floor, int ldf, int ldm, CUstream stream);

void triton_process_window_f32_init(void);
void triton_process_window_f32(float* windows, float* tmp_windows, const float* windowing, float* log_energy, int num_frames, int frame_length, float dither, float energy_floor, float preemph_coeff, int ldt, int ldw, CUstream stream);

void triton_extract_window_f32_init(void);
void triton_extract_window_f32(const float* wave, float* windows, int num_frames, int frame_shift, int frame_length, int frame_length_padded, int window_size, int sample_offset, int wave_dim, int wlda, CUstream stream);

void triton_dot_log_f32_init(void);
void triton_dot_log_f32(float* signal_frame, float* signal_log_energy, int num_frames, int frame_length, int lds, CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif
""",
        encoding="utf-8",
    )


def _launcher_source() -> str:
    return r'''
// AUTO-GENERATED -- DO NOT EDIT
#include <cnrt.h>

#include "apply_lifter_and_floor_energy_kernel.h"
#include "power_spectrum_kernel_f32.h"
#include "mel_banks_compute_kernel.h"
#include "process_window_kernel.h"
#include "extract_window_kernel.h"
#include "dot_log_kernel.h"

namespace {
inline cnrtQueue_t queue_from_stream(void* stream) {
  return reinterpret_cast<cnrtQueue_t>(stream);
}

inline cnrtDim3_t grid3(int x, int y = 1, int z = 1) {
  cnrtDim3_t dim = {
      static_cast<unsigned int>(x > 0 ? x : 1),
      static_cast<unsigned int>(y > 0 ? y : 1),
      static_cast<unsigned int>(z > 0 ? z : 1)};
  return dim;
}
}  // namespace

extern "C" void triton_apply_lifter_and_floor_energy_f32_init(void) {}
extern "C" void triton_power_spectrum_f32_init(void) {}
extern "C" void triton_mel_banks_compute_f32_init(void) {}
extern "C" void triton_process_window_f32_init(void) {}
extern "C" void triton_extract_window_f32_init(void) {}
extern "C" void triton_dot_log_f32_init(void) {}

extern "C" void triton_apply_lifter_and_floor_energy_f32(float* features, const float* lifter_coeffs, const float* log_energy, int num_frames, int num_cols, float cepstral_lifter, float energy_floor, int ldf, void* stream) {
  cnrtDim3_t dim = grid3(num_frames);
  apply_lifter_and_floor_energy_kernel(queue_from_stream(stream), &dim, features, const_cast<float*>(lifter_coeffs), const_cast<float*>(log_energy), num_frames, num_cols, cepstral_lifter, energy_floor, ldf);
}

extern "C" void triton_power_spectrum_f32(float* A_in, float* A_out, int num_rows, int row_length, int ldi, int ldo, void* stream) {
  cnrtDim3_t dim = grid3(num_rows);
  power_spectrum_kernel_f32(queue_from_stream(stream), &dim, A_in, A_out, row_length, ldi, ldo);
}

extern "C" void triton_mel_banks_compute_f32(const float* feats, float* mels, const int* offsets, const int* sizes, const float* vecs_flat, const int* vec_offsets, int num_frames, int num_bins, float energy_floor, int ldf, int ldm, void* stream) {
  cnrtDim3_t dim = grid3(num_bins, num_frames);
  mel_banks_compute_kernel(queue_from_stream(stream), &dim, const_cast<float*>(feats), mels, const_cast<int*>(offsets), const_cast<int*>(sizes), const_cast<float*>(vecs_flat), const_cast<int*>(vec_offsets), num_frames, num_bins, energy_floor, ldf, ldm);
}

extern "C" void triton_process_window_f32(float* windows, float* tmp_windows, const float* windowing, float* log_energy, int num_frames, int frame_length, float dither, float energy_floor, float preemph_coeff, int ldt, int ldw, void* stream) {
  cnrtDim3_t dim = grid3(num_frames);
  process_window_kernel(queue_from_stream(stream), &dim, windows, tmp_windows, const_cast<float*>(windowing), log_energy, num_frames, frame_length, dither, energy_floor, preemph_coeff, ldt, ldw);
}

extern "C" void triton_extract_window_f32(const float* wave, float* windows, int num_frames, int frame_shift, int frame_length, int frame_length_padded, int window_size, int sample_offset, int wave_dim, int wlda, void* stream) {
  cnrtDim3_t dim = grid3(num_frames);
  extract_window_kernel(queue_from_stream(stream), &dim, const_cast<float*>(wave), windows, frame_shift, frame_length, frame_length_padded, window_size, sample_offset, wave_dim, wlda);
}

extern "C" void triton_dot_log_f32(float* signal_frame, float* signal_log_energy, int num_frames, int frame_length, int lds, void* stream) {
  cnrtDim3_t dim = grid3(num_frames);
  dot_log_kernel(queue_from_stream(stream), &dim, signal_frame, signal_log_energy, num_frames, frame_length, lds);
}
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
        selected = [item for item in selected if item.name == args.kernel]
        if not selected:
            raise ValueError(f"Unknown kernel: {args.kernel}")

    stage_dir.mkdir(parents=True, exist_ok=True)
    output_so.parent.mkdir(parents=True, exist_ok=True)
    env = _build_env()

    print(f"[MLU AOT] target={arch} kernels={len(selected)} output={output_so}")
    compile_source = _compile_source_for(stage_dir)
    kernel_records = []
    for spec in selected:
        compile_spec = KernelSpec(spec.name, spec.device_name, compile_source, spec.signature)
        record = _compile_kernel(
            spec=compile_spec,
            stage_dir=stage_dir,
            arch=arch,
            num_warps=args.num_warps,
            num_stages=args.num_stages,
            python_executable=args.python_executable,
            env=env,
        )
        kernel_records.append(record)
        print(f"[MLU AOT] {record['status'].upper()} {spec.name}: {record['object']['path']}")

    ready_objects = [
        Path(record["object"]["path"])
        for record in kernel_records
        if record["status"] == "ready"
    ]
    combined_header = output_so.with_suffix(".h")
    if len(ready_objects) == len(selected):
        _write_combined_header(combined_header, kernel_records)
        launcher_record = _compile_launcher_object(
            source_text=_launcher_source(),
            stage_dir=stage_dir,
            object_name="triton_spectral_launcher",
            env=env,
        )
        link_objects = [*ready_objects]
        if launcher_record["status"] == "ready":
            link_objects.append(Path(launcher_record["object"]["path"]))
        link_record = _link_shared_object(output_so=output_so, object_paths=link_objects, env=env)
    else:
        launcher_record = {"status": "skipped", "reason": "one or more kernel objects failed"}
        link_record = {
            "status": "skipped",
            "reason": "one or more kernel objects failed",
            "artifact": _file_record(output_so),
        }

    failures = [record for record in kernel_records if record["status"] != "ready"]
    if launcher_record["status"] != "ready":
        failures.append({"name": "launcher", "status": launcher_record["status"], "stderr": launcher_record.get("stderr", "")})
    if link_record["status"] != "ready":
        failures.append({"name": "link", "status": link_record["status"], "stderr": link_record.get("stderr", "")})

    payload = {
        "schema_version": "1.0",
        "kind": "cambricon-mlu-cabi-shared-lib",
        "platform": "cambricon",
        "runtime_device": "mlu",
        "module": "spectral",
        "submodules": ["cudafeat/spectral"],
        "artifact_key": os.environ.get("KERNEL_TEST_ARTIFACT_KEY", "module.spectral"),
        "source_files": [str(SOURCE)],
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "environment": {
            "NEUWARE_HOME": env.get("NEUWARE_HOME", ""),
            "python_executable": str(args.python_executable),
            "arch": arch,
        },
        "stage_dir": str(stage_dir),
        "combined_header": _file_record(combined_header),
        "launcher": launcher_record,
        "shared_library": _file_record(output_so),
        "link": link_record,
        "kernel_count": len(kernel_records),
        "compiled_count": len([record for record in kernel_records if record["status"] == "ready"]),
        "failed_count": len(failures),
        "kernels": kernel_records,
        "failures": failures,
        "status": "ready" if not failures else "failed",
        "note": "Built with triton.tools.mlu_compile --type obj.",
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[MLU AOT] wrote manifest: {manifest_path}")
    print(f"[MLU AOT] shared library: {output_so}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
