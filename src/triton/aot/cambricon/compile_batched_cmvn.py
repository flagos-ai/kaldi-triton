#!/usr/bin/env python3
"""Cambricon MLU AOT compiler for cudafeat/batched_cmvn kernels."""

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
DEFAULT_STAGE_DIR = OUTPUT_DIR / "triton_batched_cmvn_obj"
DEFAULT_SO = OUTPUT_DIR / "triton_batched_cmvn.so"
DEFAULT_MANIFEST = OUTPUT_DIR / "triton_batched_cmvn_manifest.json"
SOURCE = TRITON_ROOT / "kernels" / "cudafeat" / "batched_cmvn.py"

KERNEL_SPECS = (
    KernelSpec(
        "batched_compute_cmvn_stats_kernel_f32",
        "batched_compute_cmvn_stats_kernel_f32_dev",
        SOURCE,
        "*i32,*fp32,i32,i32,*fp32,i32,i32,i32,i32,i32,i32,i32,128",
    ),
    KernelSpec(
        "batched_apply_cmvn_kernel_f32",
        "batched_apply_cmvn_kernel_f32_dev",
        SOURCE,
        "*i32,*fp32,i32,i32,*fp32,i32,*fp32,i32,i32,i32,i32,i32,i32,i32,i32,1,1,64",
    ),
)


def _write_combined_header(path: Path, kernel_records: list[dict[str, Any]]) -> None:
    path.write_text(
        """// AUTO-GENERATED -- DO NOT EDIT
// Cambricon MLU launcher declarations for cudafeat/batched_cmvn.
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

void triton_batched_compute_cmvn_stats_f32_init(void);
void triton_batched_compute_cmvn_stats_f32(
    const int32_t* lanes_data,
    const float* in_data, int ldi, int stridei,
    float* stats_data, int lds,
    int feat_dim, int chunk_size, int stats_coarsening_factor,
    int cmn_window, int num_fragments, int num_lanes,
    CUstream stream);

void triton_batched_apply_cmvn_f32_init(void);
void triton_batched_apply_cmvn_f32(
    const int32_t* lanes_data,
    const float* in_data, int ldi, int stridei,
    const float* stats_data, int lds,
    float* out_data, int ldo, int strideo,
    int cmvn_window, int feat_dim, int chunk_size,
    int stats_coarsening_factor, int num_fragments, int num_lanes,
    CUstream stream);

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
#include <stdint.h>

#include "batched_compute_cmvn_stats_kernel_f32.h"
#include "batched_apply_cmvn_kernel_f32.h"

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

extern "C" void triton_batched_compute_cmvn_stats_f32_init(void) {}
extern "C" void triton_batched_apply_cmvn_f32_init(void) {}

extern "C" void triton_batched_compute_cmvn_stats_f32(const int32_t* lanes_data, const float* in_data, int ldi, int stridei, float* stats_data, int lds, int feat_dim, int chunk_size, int stats_coarsening_factor, int cmn_window, int num_fragments, int num_lanes, void* stream) {
  cnrtDim3_t dim = grid3(feat_dim, num_lanes);
  batched_compute_cmvn_stats_kernel_f32(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), const_cast<float*>(in_data), ldi, stridei, stats_data, lds, feat_dim, chunk_size, stats_coarsening_factor, cmn_window, num_fragments, num_lanes);
}

extern "C" void triton_batched_apply_cmvn_f32(const int32_t* lanes_data, const float* in_data, int ldi, int stridei, const float* stats_data, int lds, float* out_data, int ldo, int strideo, int cmvn_window, int feat_dim, int chunk_size, int stats_coarsening_factor, int num_fragments, int num_lanes, void* stream) {
  cnrtDim3_t dim = grid3(chunk_size, num_lanes);
  batched_apply_cmvn_kernel_f32(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), const_cast<float*>(in_data), ldi, stridei, const_cast<float*>(stats_data), lds, out_data, ldo, strideo, cmvn_window, feat_dim, chunk_size, stats_coarsening_factor, num_fragments, num_lanes);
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
            object_name="triton_batched_cmvn_launcher",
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

    payload = {
        "schema_version": "1.0",
        "kind": "cambricon-mlu-cabi-shared-lib",
        "platform": "cambricon",
        "runtime_device": "mlu",
        "module": "batched_cmvn",
        "submodules": ["cudafeat/batched_cmvn"],
        "artifact_key": os.environ.get("KERNEL_TEST_ARTIFACT_KEY", "module.batched_cmvn"),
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
