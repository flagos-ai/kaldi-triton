#!/usr/bin/env python3
"""Cambricon MLU AOT compiler for cudamatrix/mat_copy_ext kernels."""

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


OUTPUT_DIR = TRITON_ROOT / "generated" / "cudamatrix"
DEFAULT_STAGE_DIR = OUTPUT_DIR / "triton_mat_copy_ext_obj"
DEFAULT_SO = OUTPUT_DIR / "triton_mat_copy_ext.so"
DEFAULT_MANIFEST = OUTPUT_DIR / "triton_mat_copy_ext_manifest.json"
SOURCE = TRITON_ROOT / "kernels" / "cudamatrix" / "mat_copy_ext.py"


KERNEL_SPECS = (
    KernelSpec("copy_from_mat_kernel_f32", "copy_from_mat_kernel_f32_dev", SOURCE, "*fp32,*fp32,i32,i32,i32,i32,16,16"),
    KernelSpec("copy_from_mat_trans_kernel_f32", "copy_from_mat_trans_kernel_f32_dev", SOURCE, "*fp32,*fp32,i32,i32,i32,i32,16,16"),
    KernelSpec("add_mat_trans_kernel_f32", "add_mat_trans_kernel_f32_dev", SOURCE, "*fp32,*fp32,i32,i32,i32,i32,fp32,16,16"),
    KernelSpec("add_mat_blocks_kernel_f32", "add_mat_blocks_kernel_f32_dev", SOURCE, "*fp32,*fp32,i32,i32,i32,i32,i32,i32,fp32,16,16"),
    KernelSpec("add_mat_blocks_trans_kernel_f32", "add_mat_blocks_trans_kernel_f32_dev", SOURCE, "*fp32,*fp32,i32,i32,i32,i32,i32,i32,fp32,16,16"),
    KernelSpec("add_mat_repeated_kernel_f32", "add_mat_repeated_kernel_f32_dev", SOURCE, "*fp32,*fp32,i32,i32,i32,i32,i32,i32,fp32,16,16"),
    KernelSpec("mat_copy_range_clamped_kernel_f32", "mat_copy_range_clamped_kernel_f32_dev", SOURCE, "*fp32,*fp32,i32,i32,i32,i32,i32,i32,i32,16,16"),
    KernelSpec("add_mat_blockmat_kernel_f32", "add_mat_blockmat_kernel_f32_dev", SOURCE, "*fp32,*fp32,*fp32,i32,i32,i32,i32,i32,i32,i32,i32,fp32,fp32,16,16,16"),
    KernelSpec("add_mat_blockmat_trans_kernel_f32", "add_mat_blockmat_trans_kernel_f32_dev", SOURCE, "*fp32,*fp32,*fp32,i32,i32,i32,i32,i32,i32,i32,i32,fp32,fp32,16,16,16"),
    KernelSpec("block_add_mat_mat_kernel_f32", "block_add_mat_mat_kernel_f32_dev", SOURCE, "*fp32,*fp32,*fp32,i32,i32,i32,i32,i32,i32,i32,i32,fp32,fp32,16,16,16"),
)

DISPATCH_COVERAGE_RECORDS = (
    {
        "name": "batch_copy_mats_kernel_f32",
        "device_name": "batch_copy_mats_kernel_f32_dev",
        "source_file": str(SOURCE),
        "signature": "",
        "returncode": 0,
        "stdout": "",
        "stderr": "",
        "header": {"path": "", "exists": False, "bytes": 0, "sha256": ""},
        "object": {"path": "", "exists": False, "bytes": 0, "sha256": ""},
        "status": "covered_by_dispatch_loop",
        "covered_by": "triton_copy_from_mat_f32",
        "note": "Matches the NVIDIA path: cuda_batched_copy_mats<float> loops in cu-kernels.h and calls triton_copy_from_mat_f32 for each matrix.",
    },
)


def _write_combined_header(path: Path) -> None:
    path.write_text(
        """// AUTO-GENERATED -- DO NOT EDIT
// Cambricon MLU launcher declarations for cudamatrix/mat_copy_ext.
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

void triton_copy_from_mat_f32_init(void);
void triton_copy_from_mat_f32(float* dst, const float* src, int rows, int cols, int dst_stride, int src_stride, CUstream stream);
void triton_copy_from_mat_trans_f32_init(void);
void triton_copy_from_mat_trans_f32(float* dst, const float* src, int src_rows, int src_cols, int dst_stride, int src_stride, CUstream stream);
void triton_add_mat_trans_f32_init(void);
void triton_add_mat_trans_f32(float* dst, const float* src, int rows, int cols, int dst_stride, int src_stride, float alpha, CUstream stream);
void triton_add_mat_blocks_f32_init(void);
void triton_add_mat_blocks_f32(float* dst, const float* src, int rows, int cols, int dst_stride, int src_stride, int num_row_blocks, int num_col_blocks, float alpha, CUstream stream);
void triton_add_mat_blocks_trans_f32_init(void);
void triton_add_mat_blocks_trans_f32(float* dst, const float* src, int rows, int cols, int dst_stride, int src_stride, int num_row_blocks, int num_col_blocks, float alpha, CUstream stream);
void triton_add_mat_repeated_f32_init(void);
void triton_add_mat_repeated_f32(float* dst, const float* src, int dst_rows, int dst_cols, int dst_stride, int src_rows, int src_cols, int src_stride, float alpha, CUstream stream);
void triton_mat_copy_range_clamped_f32_init(void);
void triton_mat_copy_range_clamped_f32(float* dst, const float* src, int row_start, int row_end, int num_cols, int dst_stride, int src_stride, int clamp_low, int clamp_high, CUstream stream);
void triton_add_mat_blockmat_f32_init(void);
void triton_add_mat_blockmat_f32(float* C, const float* A, const float* B, int C_rows, int C_cols, int C_stride, int A_row_stride, int A_col_stride, int B_rows, int B_cols, int B_stride, float alpha, float beta, CUstream stream);
void triton_add_mat_blockmat_trans_f32_init(void);
void triton_add_mat_blockmat_trans_f32(float* C, const float* A, const float* B, int C_rows, int C_cols, int C_stride, int A_row_stride, int A_col_stride, int B_rows, int B_cols, int B_stride, float alpha, float beta, CUstream stream);
void triton_block_add_mat_mat_f32_init(void);
void triton_block_add_mat_mat_f32(float* B, const float* C, const float* D, int B_rows, int B_cols, int B_stride, int C_row_stride, int C_col_stride, int D_row_stride, int D_col_stride, int K, float alpha, float beta, CUstream stream);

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

#include "copy_from_mat_kernel_f32.h"
#include "copy_from_mat_trans_kernel_f32.h"
#include "add_mat_trans_kernel_f32.h"
#include "add_mat_blocks_kernel_f32.h"
#include "add_mat_blocks_trans_kernel_f32.h"
#include "add_mat_repeated_kernel_f32.h"
#include "mat_copy_range_clamped_kernel_f32.h"
#include "add_mat_blockmat_kernel_f32.h"
#include "add_mat_blockmat_trans_kernel_f32.h"
#include "block_add_mat_mat_kernel_f32.h"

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

extern "C" void triton_copy_from_mat_f32_init(void) {}
extern "C" void triton_copy_from_mat_trans_f32_init(void) {}
extern "C" void triton_add_mat_trans_f32_init(void) {}
extern "C" void triton_add_mat_blocks_f32_init(void) {}
extern "C" void triton_add_mat_blocks_trans_f32_init(void) {}
extern "C" void triton_add_mat_repeated_f32_init(void) {}
extern "C" void triton_mat_copy_range_clamped_f32_init(void) {}
extern "C" void triton_add_mat_blockmat_f32_init(void) {}
extern "C" void triton_add_mat_blockmat_trans_f32_init(void) {}
extern "C" void triton_block_add_mat_mat_f32_init(void) {}

extern "C" void triton_copy_from_mat_f32(float* dst, const float* src, int rows, int cols, int dst_stride, int src_stride, void* stream) {
  cnrtDim3_t dim = grid3((rows + 15) / 16, (cols + 15) / 16);
  copy_from_mat_kernel_f32(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), rows, cols, dst_stride, src_stride);
}

extern "C" void triton_copy_from_mat_trans_f32(float* dst, const float* src, int src_rows, int src_cols, int dst_stride, int src_stride, void* stream) {
  cnrtDim3_t dim = grid3((src_cols + 15) / 16, (src_rows + 15) / 16);
  copy_from_mat_trans_kernel_f32(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), src_rows, src_cols, dst_stride, src_stride);
}

extern "C" void triton_add_mat_trans_f32(float* dst, const float* src, int rows, int cols, int dst_stride, int src_stride, float alpha, void* stream) {
  cnrtDim3_t dim = grid3((rows + 15) / 16, (cols + 15) / 16);
  add_mat_trans_kernel_f32(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), rows, cols, dst_stride, src_stride, alpha);
}

extern "C" void triton_add_mat_blocks_f32(float* dst, const float* src, int rows, int cols, int dst_stride, int src_stride, int num_row_blocks, int num_col_blocks, float alpha, void* stream) {
  cnrtDim3_t dim = grid3((rows + 15) / 16, (cols + 15) / 16);
  add_mat_blocks_kernel_f32(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), rows, cols, dst_stride, src_stride, num_row_blocks, num_col_blocks, alpha);
}

extern "C" void triton_add_mat_blocks_trans_f32(float* dst, const float* src, int rows, int cols, int dst_stride, int src_stride, int num_row_blocks, int num_col_blocks, float alpha, void* stream) {
  cnrtDim3_t dim = grid3((rows + 15) / 16, (cols + 15) / 16);
  add_mat_blocks_trans_kernel_f32(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), rows, cols, dst_stride, src_stride, num_row_blocks, num_col_blocks, alpha);
}

extern "C" void triton_add_mat_repeated_f32(float* dst, const float* src, int dst_rows, int dst_cols, int dst_stride, int src_rows, int src_cols, int src_stride, float alpha, void* stream) {
  cnrtDim3_t dim = grid3((dst_rows + 15) / 16, (dst_cols + 15) / 16);
  add_mat_repeated_kernel_f32(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), dst_rows, dst_cols, dst_stride, src_rows, src_cols, src_stride, alpha);
}

extern "C" void triton_mat_copy_range_clamped_f32(float* dst, const float* src, int row_start, int row_end, int num_cols, int dst_stride, int src_stride, int clamp_low, int clamp_high, void* stream) {
  cnrtDim3_t dim = grid3((row_end - row_start + 15) / 16, (num_cols + 15) / 16);
  mat_copy_range_clamped_kernel_f32(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), row_start, row_end, num_cols, dst_stride, src_stride, clamp_low, clamp_high);
}

extern "C" void triton_add_mat_blockmat_f32(float* C, const float* A, const float* B, int C_rows, int C_cols, int C_stride, int A_row_stride, int A_col_stride, int B_rows, int B_cols, int B_stride, float alpha, float beta, void* stream) {
  cnrtDim3_t dim = grid3((C_rows + 15) / 16, (C_cols + 15) / 16);
  add_mat_blockmat_kernel_f32(queue_from_stream(stream), &dim, C, const_cast<float*>(A), const_cast<float*>(B), C_rows, C_cols, C_stride, A_row_stride, A_col_stride, B_rows, B_cols, B_stride, alpha, beta);
}

extern "C" void triton_add_mat_blockmat_trans_f32(float* C, const float* A, const float* B, int C_rows, int C_cols, int C_stride, int A_row_stride, int A_col_stride, int B_rows, int B_cols, int B_stride, float alpha, float beta, void* stream) {
  cnrtDim3_t dim = grid3((C_rows + 15) / 16, (C_cols + 15) / 16);
  add_mat_blockmat_trans_kernel_f32(queue_from_stream(stream), &dim, C, const_cast<float*>(A), const_cast<float*>(B), C_rows, C_cols, C_stride, A_row_stride, A_col_stride, B_rows, B_cols, B_stride, alpha, beta);
}

extern "C" void triton_block_add_mat_mat_f32(float* B, const float* C, const float* D, int B_rows, int B_cols, int B_stride, int C_row_stride, int C_col_stride, int D_row_stride, int D_col_stride, int K, float alpha, float beta, void* stream) {
  cnrtDim3_t dim = grid3((B_rows + 15) / 16, (B_cols + 15) / 16);
  block_add_mat_mat_kernel_f32(queue_from_stream(stream), &dim, B, const_cast<float*>(C), const_cast<float*>(D), B_rows, B_cols, B_stride, C_row_stride, C_col_stride, D_row_stride, D_col_stride, K, alpha, beta);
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
    kernel_records: list[dict[str, Any]] = []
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
    kernel_records.extend(DISPATCH_COVERAGE_RECORDS)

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
            object_name="triton_mat_copy_ext_launcher",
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

    failures = [record for record in kernel_records if record["status"] not in {"ready", "covered_by_dispatch_loop"}]
    dispatch_covered = [record for record in kernel_records if record["status"] == "covered_by_dispatch_loop"]
    if launcher_record["status"] != "ready":
        failures.append({"name": "launcher", "status": launcher_record["status"], "stderr": launcher_record.get("stderr", "")})
    if link_record["status"] != "ready":
        failures.append({"name": "link", "status": link_record["status"], "stderr": link_record.get("stderr", "")})

    payload = {
        "schema_version": "1.0",
        "kind": "cambricon-mlu-cabi-shared-lib",
        "platform": "cambricon",
        "runtime_device": "mlu",
        "module": "mat_copy_ext",
        "submodules": ["cudamatrix/mat_copy_ext"],
        "artifact_key": os.environ.get("KERNEL_TEST_ARTIFACT_KEY", "module.mat_copy_ext"),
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
        "dispatch_covered_count": len(dispatch_covered),
        "failed_count": len(failures),
        "kernels": kernel_records,
        "failures": failures,
        "status": "ready" if not failures else "failed",
        "note": "Built with triton.tools.mlu_compile --type obj. batch_copy_mats follows the shared NVIDIA dispatch-loop implementation over triton_copy_from_mat_f32.",
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[MLU AOT] wrote manifest: {manifest_path}")
    print(f"[MLU AOT] shared library: {output_so}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
