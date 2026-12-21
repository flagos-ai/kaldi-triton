#!/usr/bin/env python3
"""Cambricon MLU AOT compiler for cudamatrix/trace_and_diag kernels."""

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
DEFAULT_STAGE_DIR = OUTPUT_DIR / "triton_trace_diag_obj"
DEFAULT_SO = OUTPUT_DIR / "triton_trace_diag.so"
DEFAULT_MANIFEST = OUTPUT_DIR / "triton_trace_diag_manifest.json"
SOURCE = TRITON_ROOT / "kernels" / "cudamatrix" / "trace_and_diag.py"


KERNEL_SPECS = (
    KernelSpec("trace_mat_mat_trans_kernel_f32", "trace_mat_mat_trans_kernel_f32_dev", SOURCE, "*fp32,*fp32,*fp32,i32,i32,i32,i32,16,16"),
    # The kernel has three constexpr parameters (BLOCK_M, BLOCK_K and
    # PARTIAL_COLS).  Omitting PARTIAL_COLS makes Triton's AOT frontend fail
    # with NameError while lowering the store index.
    KernelSpec("trace_mat_mat_kernel_f32", "trace_mat_mat_kernel_f32_dev", SOURCE, "*fp32,*fp32,*fp32,i32,i32,i32,i32,16,16,16"),
    KernelSpec("add_diag_mat_mat_MNT_kernel_f32", "add_diag_mat_mat_MNT_kernel_f32_dev", SOURCE, "*fp32,*fp32,*fp32,fp32,fp32,i32,i32,i32,i32,128"),
    KernelSpec("add_diag_mat_mat_MTN_kernel_f32", "add_diag_mat_mat_MTN_kernel_f32_dev", SOURCE, "*fp32,*fp32,*fp32,fp32,fp32,i32,i32,i32,i32,128"),
    KernelSpec("add_diag_mat_mat_MN_kernel_f32", "add_diag_mat_mat_MN_kernel_f32_dev", SOURCE, "*fp32,*fp32,*fp32,fp32,fp32,i32,i32,i32,i32,128"),
    KernelSpec("set_diag_kernel_f32", "set_diag_kernel_f32_dev", SOURCE, "*fp32,fp32,i32,i32,i32,64"),
    KernelSpec("set_diag_packed_kernel_f32", "set_diag_packed_kernel_f32_dev", SOURCE, "*fp32,fp32,i32,64"),
    KernelSpec("add_diag_packed_kernel_f32", "add_diag_packed_kernel_f32_dev", SOURCE, "*fp32,fp32,i32,64"),
    KernelSpec("scale_diag_packed_kernel_f32", "scale_diag_packed_kernel_f32_dev", SOURCE, "*fp32,fp32,i32,64"),
    KernelSpec("vec_copy_diag_from_packed_kernel_f32", "vec_copy_diag_from_packed_kernel_f32_dev", SOURCE, "*fp32,*fp32,i32,64"),
)


def _write_combined_header(path: Path, kernel_records: list[dict[str, Any]]) -> None:
    path.write_text(
        "// AUTO-GENERATED -- DO NOT EDIT\n"
        "// Cambricon MLU launcher declarations for cudamatrix/trace_and_diag.\n"
        "#pragma once\n\n"
        "#if defined(HAVE_CUDA) && HAVE_CUDA == 1\n"
        "#include <cuda.h>\n"
        "#else\n"
        "#ifndef CUstream\n"
        "typedef void* CUstream;\n"
        "#endif\n"
        "#endif\n\n"
        "#ifdef __cplusplus\n"
        "extern \"C\" {\n"
        "#endif\n\n"
        "void triton_trace_mat_mat_trans_f32_init(void);\n"
        "void triton_trace_mat_mat_trans_f32(float* result, const float* A, const float* B, int rows, int cols, int A_stride, int B_stride, CUstream stream);\n\n"
        "void triton_trace_mat_mat_f32_init(void);\n"
        "void triton_trace_mat_mat_f32(float* result, const float* A, const float* B, int A_rows, int A_cols, int A_stride, int B_stride, CUstream stream);\n\n"
        "void triton_add_diag_mat_mat_MNT_f32_init(void);\n"
        "void triton_add_diag_mat_mat_MNT_f32(float* v, const float* M, const float* N, float alpha, float beta, int rows, int cols, int M_stride, int N_stride, CUstream stream);\n\n"
        "void triton_add_diag_mat_mat_MTN_f32_init(void);\n"
        "void triton_add_diag_mat_mat_MTN_f32(float* v, const float* M, const float* N, float alpha, float beta, int cols, int rows, int M_stride, int N_stride, CUstream stream);\n\n"
        "void triton_add_diag_mat_mat_MN_f32_init(void);\n"
        "void triton_add_diag_mat_mat_MN_f32(float* v, const float* M, const float* N, float alpha, float beta, int out_dim, int reduce_dim, int M_stride, int N_stride, CUstream stream);\n\n"
        "void triton_set_diag_f32_init(void);\n"
        "void triton_set_diag_f32(float* mat, float value, int rows, int cols, int stride, CUstream stream);\n\n"
        "void triton_set_diag_packed_f32_init(void);\n"
        "void triton_set_diag_packed_f32(float* mat, float value, int dim, CUstream stream);\n\n"
        "void triton_add_diag_packed_f32_init(void);\n"
        "void triton_add_diag_packed_f32(float* mat, float value, int dim, CUstream stream);\n\n"
        "void triton_scale_diag_packed_f32_init(void);\n"
        "void triton_scale_diag_packed_f32(float* mat, float value, int dim, CUstream stream);\n\n"
        "void triton_vec_copy_diag_from_packed_f32_init(void);\n"
        "void triton_vec_copy_diag_from_packed_f32(float* dst, const float* src, int dim, CUstream stream);\n\n"
        "#ifdef __cplusplus\n"
        "}  // extern \"C\"\n"
        "#endif\n",
        encoding="utf-8",
    )


def _launcher_source() -> str:
    return r'''
// AUTO-GENERATED -- DO NOT EDIT
#include <cnrt.h>
#include <stdint.h>

#include "trace_mat_mat_trans_kernel_f32.h"
#include "trace_mat_mat_kernel_f32.h"
#include "add_diag_mat_mat_MNT_kernel_f32.h"
#include "add_diag_mat_mat_MTN_kernel_f32.h"
#include "add_diag_mat_mat_MN_kernel_f32.h"
#include "set_diag_kernel_f32.h"
#include "set_diag_packed_kernel_f32.h"
#include "add_diag_packed_kernel_f32.h"
#include "scale_diag_packed_kernel_f32.h"
#include "vec_copy_diag_from_packed_kernel_f32.h"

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

extern "C" void triton_trace_mat_mat_trans_f32_init(void) {}
extern "C" void triton_trace_mat_mat_f32_init(void) {}
extern "C" void triton_add_diag_mat_mat_MNT_f32_init(void) {}
extern "C" void triton_add_diag_mat_mat_MTN_f32_init(void) {}
extern "C" void triton_add_diag_mat_mat_MN_f32_init(void) {}
extern "C" void triton_set_diag_f32_init(void) {}
extern "C" void triton_set_diag_packed_f32_init(void) {}
extern "C" void triton_add_diag_packed_f32_init(void) {}
extern "C" void triton_scale_diag_packed_f32_init(void) {}
extern "C" void triton_vec_copy_diag_from_packed_f32_init(void) {}

extern "C" void triton_trace_mat_mat_trans_f32(float* result, const float* A, const float* B, int rows, int cols, int A_stride, int B_stride, void* stream) {
  cnrtDim3_t dim = grid3((rows + 15) / 16, (cols + 15) / 16);
  trace_mat_mat_trans_kernel_f32(queue_from_stream(stream), &dim, result, const_cast<float*>(A), const_cast<float*>(B), rows, cols, A_stride, B_stride);
}

extern "C" void triton_trace_mat_mat_f32(float* result, const float* A, const float* B, int A_rows, int A_cols, int A_stride, int B_stride, void* stream) {
  cnrtDim3_t dim = grid3((A_rows + 15) / 16, (A_cols + 15) / 16);
  trace_mat_mat_kernel_f32(queue_from_stream(stream), &dim, result, const_cast<float*>(A), const_cast<float*>(B), A_rows, A_cols, A_stride, B_stride);
}

extern "C" void triton_add_diag_mat_mat_MNT_f32(float* v, const float* M, const float* N, float alpha, float beta, int rows, int cols, int M_stride, int N_stride, void* stream) {
  cnrtDim3_t dim = grid3(rows);
  add_diag_mat_mat_MNT_kernel_f32(queue_from_stream(stream), &dim, v, const_cast<float*>(M), const_cast<float*>(N), alpha, beta, rows, cols, M_stride, N_stride);
}

extern "C" void triton_add_diag_mat_mat_MTN_f32(float* v, const float* M, const float* N, float alpha, float beta, int cols, int rows, int M_stride, int N_stride, void* stream) {
  cnrtDim3_t dim = grid3(cols);
  add_diag_mat_mat_MTN_kernel_f32(queue_from_stream(stream), &dim, v, const_cast<float*>(M), const_cast<float*>(N), alpha, beta, cols, rows, M_stride, N_stride);
}

extern "C" void triton_add_diag_mat_mat_MN_f32(float* v, const float* M, const float* N, float alpha, float beta, int out_dim, int reduce_dim, int M_stride, int N_stride, void* stream) {
  cnrtDim3_t dim = grid3(out_dim);
  add_diag_mat_mat_MN_kernel_f32(queue_from_stream(stream), &dim, v, const_cast<float*>(M), const_cast<float*>(N), alpha, beta, out_dim, reduce_dim, M_stride, N_stride);
}

extern "C" void triton_set_diag_f32(float* mat, float value, int rows, int cols, int stride, void* stream) {
  int min_dim = rows < cols ? rows : cols;
  cnrtDim3_t dim = grid3((min_dim + 63) / 64);
  set_diag_kernel_f32(queue_from_stream(stream), &dim, mat, value, rows, cols, stride);
}

extern "C" void triton_set_diag_packed_f32(float* mat, float value, int dim_size, void* stream) {
  cnrtDim3_t dim = grid3((dim_size + 63) / 64);
  set_diag_packed_kernel_f32(queue_from_stream(stream), &dim, mat, value, dim_size);
}

extern "C" void triton_add_diag_packed_f32(float* mat, float value, int dim_size, void* stream) {
  cnrtDim3_t dim = grid3((dim_size + 63) / 64);
  add_diag_packed_kernel_f32(queue_from_stream(stream), &dim, mat, value, dim_size);
}

extern "C" void triton_scale_diag_packed_f32(float* mat, float value, int dim_size, void* stream) {
  cnrtDim3_t dim = grid3((dim_size + 63) / 64);
  scale_diag_packed_kernel_f32(queue_from_stream(stream), &dim, mat, value, dim_size);
}

extern "C" void triton_vec_copy_diag_from_packed_f32(float* dst, const float* src, int dim_size, void* stream) {
  cnrtDim3_t dim = grid3((dim_size + 63) / 64);
  vec_copy_diag_from_packed_kernel_f32(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), dim_size);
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
            object_name="triton_trace_diag_launcher",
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
        "module": "trace_and_diag",
        "submodules": ["cudamatrix/trace_and_diag"],
        "artifact_key": os.environ.get("KERNEL_TEST_ARTIFACT_KEY", "module.trace_and_diag"),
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
        "kernel_count": len(selected),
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
