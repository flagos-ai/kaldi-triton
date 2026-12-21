#!/usr/bin/env python3
"""Cambricon MLU AOT compiler for cudamatrix/sparse_ops kernels."""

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
DEFAULT_STAGE_DIR = OUTPUT_DIR / "triton_sparse_ops_obj"
DEFAULT_SO = OUTPUT_DIR / "triton_sparse_ops.so"
DEFAULT_MANIFEST = OUTPUT_DIR / "triton_sparse_ops_manifest.json"
SOURCE = TRITON_ROOT / "kernels" / "cudamatrix" / "sparse_ops.py"


KERNEL_SPECS = (
    KernelSpec("copy_from_smat_kernel_f32", "copy_from_smat_kernel_f32_dev", SOURCE, "*fp32,i32,i32,i32,*i32,*i32,*fp32"),
    KernelSpec("copy_from_smat_trans_kernel_f32", "copy_from_smat_trans_kernel_f32_dev", SOURCE, "*fp32,i32,i32,i32,*i32,*i32,*fp32"),
    KernelSpec("add_smat_kernel_f32", "add_smat_kernel_f32_dev", SOURCE, "*fp32,i32,i32,i32,fp32,*i32,*i32,*fp32"),
    KernelSpec("add_smat_trans_kernel_f32", "add_smat_trans_kernel_f32_dev", SOURCE, "*fp32,i32,i32,i32,fp32,*i32,*i32,*fp32"),
    KernelSpec("trace_mat_smat_kernel_f32", "trace_mat_smat_kernel_f32_dev", SOURCE, "*fp32,i32,i32,i32,*i32,*i32,*fp32,*fp32"),
    KernelSpec("trace_mat_smat_trans_kernel_f32", "trace_mat_smat_trans_kernel_f32_dev", SOURCE, "*fp32,i32,i32,i32,*i32,*i32,*fp32,*fp32"),
    KernelSpec("select_rows_kernel_f32", "select_rows_kernel_f32_dev", SOURCE, "*i32,*i32,*fp32,*i32,i32,*i32,*i32,*fp32"),
)


def _write_combined_header(path: Path, kernel_records: list[dict[str, Any]]) -> None:
    path.write_text(
        """// AUTO-GENERATED -- DO NOT EDIT
// Cambricon MLU launcher declarations for cudamatrix/sparse_ops.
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

void triton_copy_from_smat_f32_init(void);
void triton_copy_from_smat_f32(float* mat, int rows, int cols, int stride, const int* smat_row_ptr, const int* smat_col_idx, const float* smat_val, CUstream stream);
void triton_copy_from_smat_trans_f32_init(void);
void triton_copy_from_smat_trans_f32(float* mat, int smat_rows, int mat_rows, int stride, const int* smat_row_ptr, const int* smat_col_idx, const float* smat_val, CUstream stream);
void triton_add_smat_f32_init(void);
void triton_add_smat_f32(float* mat, int rows, int cols, int stride, float alpha, const int* smat_row_ptr, const int* smat_col_idx, const float* smat_val, CUstream stream);
void triton_add_smat_trans_f32_init(void);
void triton_add_smat_trans_f32(float* mat, int smat_rows, int mat_rows, int stride, float alpha, const int* smat_row_ptr, const int* smat_col_idx, const float* smat_val, CUstream stream);
void triton_trace_mat_smat_f32_init(void);
void triton_trace_mat_smat_f32(const float* mat, int smat_rows, int mat_rows, int stride, const int* smat_row_ptr, const int* smat_col_idx, const float* smat_val, float* trace_vec, CUstream stream);
void triton_trace_mat_smat_trans_f32_init(void);
void triton_trace_mat_smat_trans_f32(const float* mat, int smat_rows, int mat_cols, int stride, const int* smat_row_ptr, const int* smat_col_idx, const float* smat_val, float* trace_vec, CUstream stream);
void triton_select_rows_f32_init(void);
void triton_select_rows_f32(const int* out_row_ptr, int* out_col_idx, float* out_val, const int* row_indexes, int num_selected_rows, const int* in_row_ptr, const int* in_col_idx, const float* in_val, CUstream stream);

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

#include "copy_from_smat_kernel_f32.h"
#include "copy_from_smat_trans_kernel_f32.h"
#include "add_smat_kernel_f32.h"
#include "add_smat_trans_kernel_f32.h"
#include "trace_mat_smat_kernel_f32.h"
#include "trace_mat_smat_trans_kernel_f32.h"
#include "select_rows_kernel_f32.h"

namespace {
inline cnrtQueue_t queue_from_stream(void* stream) {
  return reinterpret_cast<cnrtQueue_t>(stream);
}

inline cnrtDim3_t grid1(int x) {
  cnrtDim3_t dim = {static_cast<unsigned int>(x > 0 ? x : 1), 1, 1};
  return dim;
}
}  // namespace

extern "C" void triton_copy_from_smat_f32_init(void) {}
extern "C" void triton_copy_from_smat_trans_f32_init(void) {}
extern "C" void triton_add_smat_f32_init(void) {}
extern "C" void triton_add_smat_trans_f32_init(void) {}
extern "C" void triton_trace_mat_smat_f32_init(void) {}
extern "C" void triton_trace_mat_smat_trans_f32_init(void) {}
extern "C" void triton_select_rows_f32_init(void) {}

extern "C" void triton_copy_from_smat_f32(float* mat, int rows, int cols, int stride, const int* smat_row_ptr, const int* smat_col_idx, const float* smat_val, void* stream) {
  cnrtDim3_t dim = grid1(rows);
  copy_from_smat_kernel_f32(queue_from_stream(stream), &dim, mat, rows, cols, stride, const_cast<int*>(smat_row_ptr), const_cast<int*>(smat_col_idx), const_cast<float*>(smat_val));
}

extern "C" void triton_copy_from_smat_trans_f32(float* mat, int smat_rows, int mat_rows, int stride, const int* smat_row_ptr, const int* smat_col_idx, const float* smat_val, void* stream) {
  cnrtDim3_t dim = grid1(smat_rows);
  copy_from_smat_trans_kernel_f32(queue_from_stream(stream), &dim, mat, smat_rows, mat_rows, stride, const_cast<int*>(smat_row_ptr), const_cast<int*>(smat_col_idx), const_cast<float*>(smat_val));
}

extern "C" void triton_add_smat_f32(float* mat, int rows, int cols, int stride, float alpha, const int* smat_row_ptr, const int* smat_col_idx, const float* smat_val, void* stream) {
  cnrtDim3_t dim = grid1(rows);
  add_smat_kernel_f32(queue_from_stream(stream), &dim, mat, rows, cols, stride, alpha, const_cast<int*>(smat_row_ptr), const_cast<int*>(smat_col_idx), const_cast<float*>(smat_val));
}

extern "C" void triton_add_smat_trans_f32(float* mat, int smat_rows, int mat_rows, int stride, float alpha, const int* smat_row_ptr, const int* smat_col_idx, const float* smat_val, void* stream) {
  cnrtDim3_t dim = grid1(smat_rows);
  add_smat_trans_kernel_f32(queue_from_stream(stream), &dim, mat, smat_rows, mat_rows, stride, alpha, const_cast<int*>(smat_row_ptr), const_cast<int*>(smat_col_idx), const_cast<float*>(smat_val));
}

extern "C" void triton_trace_mat_smat_f32(const float* mat, int smat_rows, int mat_rows, int stride, const int* smat_row_ptr, const int* smat_col_idx, const float* smat_val, float* trace_vec, void* stream) {
  cnrtDim3_t dim = grid1(smat_rows);
  trace_mat_smat_kernel_f32(queue_from_stream(stream), &dim, const_cast<float*>(mat), smat_rows, mat_rows, stride, const_cast<int*>(smat_row_ptr), const_cast<int*>(smat_col_idx), const_cast<float*>(smat_val), trace_vec);
}

extern "C" void triton_trace_mat_smat_trans_f32(const float* mat, int smat_rows, int mat_cols, int stride, const int* smat_row_ptr, const int* smat_col_idx, const float* smat_val, float* trace_vec, void* stream) {
  cnrtDim3_t dim = grid1(smat_rows);
  trace_mat_smat_trans_kernel_f32(queue_from_stream(stream), &dim, const_cast<float*>(mat), smat_rows, mat_cols, stride, const_cast<int*>(smat_row_ptr), const_cast<int*>(smat_col_idx), const_cast<float*>(smat_val), trace_vec);
}

extern "C" void triton_select_rows_f32(const int* out_row_ptr, int* out_col_idx, float* out_val, const int* row_indexes, int num_selected_rows, const int* in_row_ptr, const int* in_col_idx, const float* in_val, void* stream) {
  cnrtDim3_t dim = grid1(num_selected_rows);
  select_rows_kernel_f32(queue_from_stream(stream), &dim, const_cast<int*>(out_row_ptr), out_col_idx, out_val, const_cast<int*>(row_indexes), num_selected_rows, const_cast<int*>(in_row_ptr), const_cast<int*>(in_col_idx), const_cast<float*>(in_val));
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
            object_name="triton_sparse_ops_launcher",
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
        "module": "sparse_ops",
        "submodules": ["cudamatrix/sparse_ops"],
        "artifact_key": os.environ.get("KERNEL_TEST_ARTIFACT_KEY", "module.sparse_ops"),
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
        "unsupported_count": 0,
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
