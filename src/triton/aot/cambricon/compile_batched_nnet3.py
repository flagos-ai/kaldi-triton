#!/usr/bin/env python3
"""Cambricon MLU AOT compiler for cudadecoder/batched_nnet3 kernels."""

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


OUTPUT_DIR = TRITON_ROOT / "generated" / "cudadecoder"
DEFAULT_STAGE_DIR = OUTPUT_DIR / "triton_batched_nnet3_obj"
DEFAULT_SO = OUTPUT_DIR / "triton_batched_nnet3.so"
DEFAULT_MANIFEST = OUTPUT_DIR / "triton_batched_nnet3_manifest.json"
SOURCE = TRITON_ROOT / "kernels" / "cudadecoder" / "batched_nnet3.py"


KERNEL_SPECS = (
    KernelSpec(
        "build_batch_with_context_kernel_f32",
        "build_batch_with_context_kernel_f32_dev",
        SOURCE,
        "*i64,*fp32,*fp32,*fp32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,128",
    ),
    KernelSpec(
        "build_batch_with_context_context_flush_kernel_f32",
        "build_batch_with_context_context_flush_kernel_f32_dev",
        SOURCE,
        "*i64,*fp32,*fp32,*fp32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,128",
    ),
    KernelSpec(
        "save_context_from_batch_kernel_f32",
        "save_context_from_batch_kernel_f32_dev",
        SOURCE,
        "*i64,*fp32,*fp32,i32,i32,i32,i32,i32,i32,i32,i32,i32,i32,128",
    ),
)


def _write_combined_header(path: Path) -> None:
    path.write_text(
        """// AUTO-GENERATED -- DO NOT EDIT
// Cambricon MLU launcher declarations for cudadecoder/batched_nnet3.
#pragma once

#if defined(HAVE_CUDA) && HAVE_CUDA == 1
#include <cuda.h>
#else
#ifndef CUstream
typedef void* CUstream;
#endif
#endif
#include <stdint.h>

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


def _launcher_source() -> str:
    return """
// AUTO-GENERATED -- DO NOT EDIT
#include <cnrt.h>
#include <stdint.h>

#include "build_batch_with_context_kernel_f32.h"
#include "build_batch_with_context_context_flush_kernel_f32.h"
#include "save_context_from_batch_kernel_f32.h"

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

extern "C" void triton_build_batch_with_context_f32_init(void) {}
extern "C" void triton_build_batch_with_context_context_flush_f32_init(void) {}
extern "C" void triton_save_context_from_batch_f32_init(void) {}

extern "C" void triton_build_batch_with_context_f32(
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
    void* stream) {
  int max_frames = batch_size == 0 ? 0 : total_nnet_left_context +
      d_batch_with_context_batch_stride / d_batch_with_context_frame_stride;
  int max_dim = input_dim > ivector_dim ? input_dim : ivector_dim;
  cnrtDim3_t dim = grid3((max_dim + 127) / 128, max_frames, batch_size);
  build_batch_with_context_kernel_f32(
      queue_from_stream(stream), &dim,
      const_cast<int64_t*>(d_batch_slot_assignement),
      const_cast<float*>(d_all_context_frames),
      d_batch_with_context,
      d_batch_ivectors,
      batch_size,
      input_dim,
      ivector_dim,
      total_nnet_left_context,
      d_all_context_frames_channel_stride,
      d_all_context_frames_frame_stride,
      d_batch_with_context_batch_stride,
      d_batch_with_context_frame_stride,
      d_features_frame_stride,
      d_batch_ivectors_stride,
      max_frames);
}

extern "C" void triton_build_batch_with_context_context_flush_f32(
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
    void* stream) {
  int max_frames = batch_size == 0 ? 0 : total_nnet_right_context +
      d_batch_with_context_batch_stride / d_batch_with_context_frame_stride;
  int max_dim = input_dim > ivector_dim ? input_dim : ivector_dim;
  cnrtDim3_t dim = grid3((max_dim + 127) / 128, max_frames, batch_size);
  build_batch_with_context_context_flush_kernel_f32(
      queue_from_stream(stream), &dim,
      const_cast<int64_t*>(d_batch_slot_assignement),
      const_cast<float*>(d_all_context_frames),
      d_batch_with_context,
      d_batch_ivectors,
      batch_size,
      input_dim,
      ivector_dim,
      total_nnet_right_context,
      d_all_context_frames_channel_stride,
      d_all_context_frames_frame_stride,
      d_batch_with_context_batch_stride,
      d_batch_with_context_frame_stride,
      d_batch_ivectors_stride,
      max_frames);
}

extern "C" void triton_save_context_from_batch_f32(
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
    void* stream) {
  cnrtDim3_t dim = grid3((input_dim + 127) / 128, total_nnet_context, batch_size);
  save_context_from_batch_kernel_f32(
      queue_from_stream(stream), &dim,
      const_cast<int64_t*>(d_batch_slot_assignement),
      d_all_context_frames,
      const_cast<float*>(d_batch_with_context),
      batch_size,
      input_dim,
      total_nnet_left_context,
      total_nnet_right_context,
      total_nnet_context,
      d_all_context_frames_channel_stride,
      d_all_context_frames_frame_stride,
      d_batch_with_context_batch_stride,
      d_batch_with_context_frame_stride,
      total_nnet_context);
}
"""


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
    kernel_records = []
    for spec in selected:
        record = _compile_kernel(
            spec=spec,
            stage_dir=stage_dir,
            arch=arch,
            num_warps=args.num_warps,
            num_stages=args.num_stages,
            python_executable=args.python_executable,
            env=env,
        )
        kernel_records.append(record)
        print(f"[MLU AOT] {record['status'].upper()} {spec.name}: {record['object']['path']}")

    ready_objects = [Path(record["object"]["path"]) for record in kernel_records if record["status"] == "ready"]
    combined_header = output_so.with_suffix(".h")
    if len(ready_objects) == len(selected):
        _write_combined_header(combined_header)
        launcher_record = _compile_launcher_object(
            source_text=_launcher_source(),
            stage_dir=stage_dir,
            object_name="triton_batched_nnet3_launcher",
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

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "kind": "cambricon-mlu-cabi-shared-lib",
        "platform": "cambricon",
        "runtime_device": "mlu",
        "module": "batched_nnet3",
        "submodules": ["cudadecoder/batched_nnet3"],
        "artifact_key": os.environ.get("KERNEL_TEST_ARTIFACT_KEY", "module.batched_nnet3"),
        "source_files": [str(SOURCE)],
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
        "kernel_count": len(selected),
        "compiled_count": len([record for record in kernel_records if record["status"] == "ready"]),
        "failed_count": len(failures),
        "kernels": kernel_records,
        "failures": failures,
        "status": "ready" if not failures else "failed",
        "note": "Built with triton.tools.mlu_compile --type obj and linked into a C ABI shared library.",
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[MLU AOT] wrote manifest: {manifest_path}")
    print(f"[MLU AOT] shared library: {output_so}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
