#!/usr/bin/env python3
"""Cambricon MLU AOT compiler for cudamatrix/vec_seq_ops kernels."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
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
DEFAULT_STAGE_DIR = OUTPUT_DIR / "triton_vec_seq_ops_obj"
DEFAULT_SO = OUTPUT_DIR / "triton_vec_seq_ops.so"
DEFAULT_MANIFEST = OUTPUT_DIR / "triton_vec_seq_ops_manifest.json"
SOURCE = TRITON_ROOT / "kernels" / "cudamatrix" / "vec_seq_ops.py"

KERNEL_SPECS = (
    KernelSpec("vec_set_one_kernel_f32", "vec_set_one_kernel_f32_dev", SOURCE, "*fp32,i32,256"),
    KernelSpec("sequence_kernel_f32", "sequence_kernel_f32_dev", SOURCE, "*fp32,i32,fp32,256"),
    KernelSpec("splice_kernel_f32", "splice_kernel_f32_dev", SOURCE, "*fp32,*fp32,*i32,i32,i32,i32,i32,i32,i32,16,16"),
    KernelSpec("randomize_kernel_f32", "randomize_kernel_f32_dev", SOURCE, "*fp32,*fp32,*i32,i32,i32,i32,i32,i32,i32,16,16"),
    KernelSpec("vec_apply_ceiling_kernel_f32", "vec_apply_ceiling_kernel_f32_dev", SOURCE, "*fp32,fp32,*fp32,i32,256"),
    KernelSpec("vec_apply_floor_kernel_f32", "vec_apply_floor_kernel_f32_dev", SOURCE, "*fp32,fp32,*fp32,i32,256"),
    KernelSpec("add_row_ranges_kernel_f32", "add_row_ranges_kernel_f32_dev", SOURCE, "*fp32,i32,i32,i32,*fp32,i32,i32,i32,*i32,16,16"),
    KernelSpec("add_to_rows_kernel_f32", "add_to_rows_kernel_f32_dev", SOURCE, "fp32,*fp32,*fp32,*i32,i32,i32,i32,i32,1,16"),
    KernelSpec("copy_to_rows_kernel_f32", "copy_to_rows_kernel_f32_dev", SOURCE, "*fp32,*fp32,i32,i32,i32,i32,16,16"),
    KernelSpec("sum_column_ranges_kernel_f32", "sum_column_ranges_kernel_f32_dev", SOURCE, "*fp32,i32,i32,i32,*fp32,i32,i32,i32,*i32,16,16"),
    KernelSpec("apply_mask_kernel_f32", "apply_mask_kernel_f32_dev", SOURCE, "*fp32,*i8,i32,i32,i32,i32,16,16"),
    KernelSpec("equal_element_mask_kernel_f32", "equal_element_mask_kernel_f32_dev", SOURCE, "*fp32,*fp32,*fp32,i32,i32,i32,i32,i32,16,16"),
    KernelSpec("mul_rows_kernel_f32", "mul_rows_kernel_f32_dev", SOURCE, "*fp32,*fp32,*i32,i32,i32,i32,i32,16,16"),
    KernelSpec("set_mat_mat_div_mat_kernel_f32", "set_mat_mat_div_mat_kernel_f32_dev", SOURCE, "*fp32,*fp32,*fp32,*fp32,i32,i32,i32,i32,i32,i32,16,16"),
)

DIM_PARAMETER_CONFLICTS = {
    "vec_apply_ceiling_kernel_f32",
    "vec_apply_floor_kernel_f32",
}


def _compile_kernel_with_patched_wrapper(
    *,
    spec: KernelSpec,
    stage_dir: Path,
    arch: str,
    num_warps: int,
    num_stages: int,
    python_executable: Path,
    env: dict[str, str],
) -> dict[str, Any]:
    out_path = stage_dir / spec.name
    fatbin_command = [
        str(python_executable),
        "-m",
        "triton.tools.mlu_compile",
        str(spec.source),
        "--kernel-name",
        spec.name,
        "--device-kernel-name",
        spec.device_name,
        "--num-warps",
        str(num_warps),
        "--num-stages",
        str(num_stages),
        "--signature",
        spec.signature,
        "--type",
        "fatbin",
        "--archs",
        arch,
        "--out-path",
        str(out_path),
    ]
    fatbin_proc = subprocess.run(fatbin_command, cwd=TRITON_ROOT, env=env, capture_output=True, text=True, check=False)
    header = out_path.with_suffix(".h")
    fatbin = out_path.with_suffix(".cnfatbin")
    mlu_source = out_path.with_suffix(".mlu")
    obj = out_path.with_suffix(".o")
    compile_stdout = ""
    compile_stderr = ""
    compile_returncode = 1

    if fatbin_proc.returncode == 0 and mlu_source.exists() and fatbin.exists():
        text = mlu_source.read_text(encoding="utf-8")
        text = text.replace(f"cnrtDim3_t* dim, void*", f"cnrtDim3_t* launch_dim, void*", 1)
        text = text.replace("cnrtDim3_t dim_with_num_warps = {1*dim->x, dim->y, dim->z};", "cnrtDim3_t dim_with_num_warps = {1*launch_dim->x, launch_dim->y, launch_dim->z};")
        mlu_source.write_text(text, encoding="utf-8")
        if header.exists():
            header_text = header.read_text(encoding="utf-8")
            header_text = header_text.replace(f"cnrtDim3_t* dim, void*", f"cnrtDim3_t* launch_dim, void*", 1)
            header.write_text(header_text, encoding="utf-8")
        neuware_home = Path(env.get("NEUWARE_HOME", "/usr/local/neuware"))
        compile_command = [
            str(neuware_home / "bin" / "cncc"),
            str(mlu_source),
            "-fPIC",
            "-Werror",
            "-Wall",
            "-std=c++11",
            "--bang-host-only",
            "-Xclang",
            "-fbang-include-mlubinary",
            "-Xclang",
            str(fatbin),
            "-c",
            "-o",
            str(obj),
        ]
        compile_proc = subprocess.run(compile_command, cwd=TRITON_ROOT, env=env, capture_output=True, text=True, check=False)
        compile_stdout = compile_proc.stdout
        compile_stderr = compile_proc.stderr
        compile_returncode = compile_proc.returncode
    else:
        compile_command = []

    return {
        "name": spec.name,
        "device_name": spec.device_name,
        "source_file": str(spec.source),
        "signature": spec.signature,
        "command": shlex.join(fatbin_command),
        "postprocess": "renamed generated host-wrapper launch parameter dim to launch_dim",
        "compile_command": shlex.join(compile_command) if compile_command else "",
        "returncode": compile_returncode if fatbin_proc.returncode == 0 else fatbin_proc.returncode,
        "stdout": fatbin_proc.stdout + compile_stdout,
        "stderr": fatbin_proc.stderr + compile_stderr,
        "header": _file_record(header),
        "fatbin": _file_record(fatbin),
        "mlu_source": _file_record(mlu_source),
        "object": _file_record(obj),
        "status": "ready" if fatbin_proc.returncode == 0 and compile_returncode == 0 and header.exists() and obj.exists() else "failed",
    }


def _write_combined_header(path: Path) -> None:
    path.write_text(
        """// AUTO-GENERATED -- DO NOT EDIT
// Cambricon MLU launcher declarations for cudamatrix/vec_seq_ops.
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

void triton_vec_set_one_f32_init(void);
void triton_vec_set_one_f32(float* data, int n, CUstream stream);
void triton_sequence_f32_init(void);
void triton_sequence_f32(float* data, int n, float base, CUstream stream);
void triton_splice_f32_init(void);
void triton_splice_f32(float* y, const float* x, const int32_t* off, int out_rows, int out_cols, int out_stride, int in_rows, int in_cols, int in_stride, CUstream stream);
void triton_randomize_f32_init(void);
void triton_randomize_f32(float* y, const float* x, const int32_t* copy_from, int out_rows, int out_cols, int out_stride, int in_rows, int in_cols, int in_stride, CUstream stream);
void triton_vec_apply_ceiling_f32_init(void);
void triton_vec_apply_ceiling_f32(float* v, float ceiling_val, float* count, int dim, CUstream stream);
void triton_vec_apply_floor_f32_init(void);
void triton_vec_apply_floor_f32(float* v, float floor_val, float* count, int dim, CUstream stream);
void triton_add_row_ranges_f32_init(void);
void triton_add_row_ranges_f32(float* data, int rows, int cols, int stride, const float* src, int src_rows, int src_cols, int src_stride, const int32_t* indices, CUstream stream);
void triton_add_to_rows_f32_init(void);
void triton_add_to_rows_f32(float alpha, float* dst, const float* src, const int32_t* reorder, int src_rows, int src_cols, int src_stride, int dst_stride, CUstream stream);
void triton_copy_to_rows_f32_init(void);
void triton_copy_to_rows_f32(float* dst, const float* src, int src_rows, int src_cols, int src_stride, int dst_stride, CUstream stream);
void triton_sum_column_ranges_f32_init(void);
void triton_sum_column_ranges_f32(float* data, int rows, int cols, int stride, const float* src, int src_rows, int src_cols, int src_stride, const int32_t* indices, CUstream stream);
void triton_apply_mask_f32_init(void);
void triton_apply_mask_f32(float* mat, const int8_t* mask, int mat_rows, int mat_cols, int mat_stride, int mask_stride, CUstream stream);
void triton_equal_element_mask_f32_init(void);
void triton_equal_element_mask_f32(const float* mat1, const float* mat2, float* mask, int rows, int cols, int mat1_stride, int mat2_stride, int mask_stride, CUstream stream);
void triton_mul_rows_f32_init(void);
void triton_mul_rows_f32(float* dst, const float* src, const int32_t* reorder, int dst_rows, int dst_cols, int dst_stride, int src_stride, CUstream stream);
void triton_set_mat_mat_div_mat_f32_init(void);
void triton_set_mat_mat_div_mat_f32(const float* A, const float* B, const float* C, float* dst, int rows, int cols, int dst_stride, int a_stride, int b_stride, int c_stride, CUstream stream);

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

#include "vec_set_one_kernel_f32.h"
#include "sequence_kernel_f32.h"
#include "splice_kernel_f32.h"
#include "randomize_kernel_f32.h"
#include "vec_apply_ceiling_kernel_f32.h"
#include "vec_apply_floor_kernel_f32.h"
#include "add_row_ranges_kernel_f32.h"
#include "add_to_rows_kernel_f32.h"
#include "copy_to_rows_kernel_f32.h"
#include "sum_column_ranges_kernel_f32.h"
#include "apply_mask_kernel_f32.h"
#include "equal_element_mask_kernel_f32.h"
#include "mul_rows_kernel_f32.h"
#include "set_mat_mat_div_mat_kernel_f32.h"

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

extern "C" void triton_vec_set_one_f32_init(void) {}
extern "C" void triton_sequence_f32_init(void) {}
extern "C" void triton_splice_f32_init(void) {}
extern "C" void triton_randomize_f32_init(void) {}
extern "C" void triton_vec_apply_ceiling_f32_init(void) {}
extern "C" void triton_vec_apply_floor_f32_init(void) {}
extern "C" void triton_add_row_ranges_f32_init(void) {}
extern "C" void triton_add_to_rows_f32_init(void) {}
extern "C" void triton_copy_to_rows_f32_init(void) {}
extern "C" void triton_sum_column_ranges_f32_init(void) {}
extern "C" void triton_apply_mask_f32_init(void) {}
extern "C" void triton_equal_element_mask_f32_init(void) {}
extern "C" void triton_mul_rows_f32_init(void) {}
extern "C" void triton_set_mat_mat_div_mat_f32_init(void) {}

extern "C" void triton_vec_set_one_f32(float* data, int n, void* stream) {
  cnrtDim3_t dim = grid3((n + 255) / 256);
  vec_set_one_kernel_f32(queue_from_stream(stream), &dim, data, n);
}

extern "C" void triton_sequence_f32(float* data, int n, float base, void* stream) {
  cnrtDim3_t dim = grid3((n + 255) / 256);
  sequence_kernel_f32(queue_from_stream(stream), &dim, data, n, base);
}

extern "C" void triton_splice_f32(float* y, const float* x, const int32_t* off, int out_rows, int out_cols, int out_stride, int in_rows, int in_cols, int in_stride, void* stream) {
  cnrtDim3_t dim = grid3((out_rows + 15) / 16, (out_cols + 15) / 16);
  splice_kernel_f32(queue_from_stream(stream), &dim, y, const_cast<float*>(x), const_cast<int32_t*>(off), out_rows, out_cols, out_stride, in_rows, in_cols, in_stride);
}

extern "C" void triton_randomize_f32(float* y, const float* x, const int32_t* copy_from, int out_rows, int out_cols, int out_stride, int in_rows, int in_cols, int in_stride, void* stream) {
  cnrtDim3_t dim = grid3((out_rows + 15) / 16, (out_cols + 15) / 16);
  randomize_kernel_f32(queue_from_stream(stream), &dim, y, const_cast<float*>(x), const_cast<int32_t*>(copy_from), out_rows, out_cols, out_stride, in_rows, in_cols, in_stride);
}

extern "C" void triton_vec_apply_ceiling_f32(float* v, float ceiling_val, float* count, int dim_arg, void* stream) {
  cnrtDim3_t dim = grid3((dim_arg + 255) / 256);
  vec_apply_ceiling_kernel_f32(queue_from_stream(stream), &dim, v, ceiling_val, count, dim_arg);
}

extern "C" void triton_vec_apply_floor_f32(float* v, float floor_val, float* count, int dim_arg, void* stream) {
  cnrtDim3_t dim = grid3((dim_arg + 255) / 256);
  vec_apply_floor_kernel_f32(queue_from_stream(stream), &dim, v, floor_val, count, dim_arg);
}

extern "C" void triton_add_row_ranges_f32(float* data, int rows, int cols, int stride, const float* src, int src_rows, int src_cols, int src_stride, const int32_t* indices, void* stream) {
  cnrtDim3_t dim = grid3((rows + 15) / 16, (cols + 15) / 16);
  add_row_ranges_kernel_f32(queue_from_stream(stream), &dim, data, rows, cols, stride, const_cast<float*>(src), src_rows, src_cols, src_stride, const_cast<int32_t*>(indices));
}

extern "C" void triton_add_to_rows_f32(float alpha, float* dst, const float* src, const int32_t* reorder, int src_rows, int src_cols, int src_stride, int dst_stride, void* stream) {
  cnrtDim3_t dim = grid3(src_rows, (src_cols + 15) / 16);
  add_to_rows_kernel_f32(queue_from_stream(stream), &dim, alpha, dst, const_cast<float*>(src), const_cast<int32_t*>(reorder), src_rows, src_cols, src_stride, dst_stride);
}

extern "C" void triton_copy_to_rows_f32(float* dst, const float* src, int src_rows, int src_cols, int src_stride, int dst_stride, void* stream) {
  cnrtDim3_t dim = grid3((src_rows + 15) / 16, (src_cols + 15) / 16);
  copy_to_rows_kernel_f32(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), src_rows, src_cols, src_stride, dst_stride);
}

extern "C" void triton_sum_column_ranges_f32(float* data, int rows, int cols, int stride, const float* src, int src_rows, int src_cols, int src_stride, const int32_t* indices, void* stream) {
  cnrtDim3_t dim = grid3((rows + 15) / 16, (cols + 15) / 16);
  sum_column_ranges_kernel_f32(queue_from_stream(stream), &dim, data, rows, cols, stride, const_cast<float*>(src), src_rows, src_cols, src_stride, const_cast<int32_t*>(indices));
}

extern "C" void triton_apply_mask_f32(float* mat, const int8_t* mask, int mat_rows, int mat_cols, int mat_stride, int mask_stride, void* stream) {
  cnrtDim3_t dim = grid3((mat_rows + 15) / 16, (mat_cols + 15) / 16);
  apply_mask_kernel_f32(queue_from_stream(stream), &dim, mat, const_cast<int8_t*>(mask), mat_rows, mat_cols, mat_stride, mask_stride);
}

extern "C" void triton_equal_element_mask_f32(const float* mat1, const float* mat2, float* mask, int rows, int cols, int mat1_stride, int mat2_stride, int mask_stride, void* stream) {
  cnrtDim3_t dim = grid3((rows + 15) / 16, (cols + 15) / 16);
  equal_element_mask_kernel_f32(queue_from_stream(stream), &dim, const_cast<float*>(mat1), const_cast<float*>(mat2), mask, rows, cols, mat1_stride, mat2_stride, mask_stride);
}

extern "C" void triton_mul_rows_f32(float* dst, const float* src, const int32_t* reorder, int dst_rows, int dst_cols, int dst_stride, int src_stride, void* stream) {
  cnrtDim3_t dim = grid3((dst_rows + 15) / 16, (dst_cols + 15) / 16);
  mul_rows_kernel_f32(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), const_cast<int32_t*>(reorder), dst_rows, dst_cols, dst_stride, src_stride);
}

extern "C" void triton_set_mat_mat_div_mat_f32(const float* A, const float* B, const float* C, float* dst, int rows, int cols, int dst_stride, int a_stride, int b_stride, int c_stride, void* stream) {
  cnrtDim3_t dim = grid3((rows + 15) / 16, (cols + 15) / 16);
  set_mat_mat_div_mat_kernel_f32(queue_from_stream(stream), &dim, const_cast<float*>(A), const_cast<float*>(B), const_cast<float*>(C), dst, rows, cols, dst_stride, a_stride, b_stride, c_stride);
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
        if spec.name in DIM_PARAMETER_CONFLICTS:
            record = _compile_kernel_with_patched_wrapper(
                spec=spec,
                stage_dir=stage_dir,
                arch=arch,
                num_warps=args.num_warps,
                num_stages=args.num_stages,
                python_executable=args.python_executable,
                env=env,
            )
        else:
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
        _write_combined_header(combined_header)
        launcher_record = _compile_launcher_object(
            source_text=_launcher_source(),
            stage_dir=stage_dir,
            object_name="triton_vec_seq_ops_launcher",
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
        "module": "vec_seq_ops",
        "submodules": ["cudamatrix/vec_seq_ops"],
        "artifact_key": os.environ.get("KERNEL_TEST_ARTIFACT_KEY", "module.vec_seq_ops"),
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
    print(f"[MLU AOT] manifest={manifest_path} status={payload['status']}")
    return 0 if payload["status"] == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
