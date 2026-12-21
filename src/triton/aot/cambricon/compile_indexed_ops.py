#!/usr/bin/env python3
"""Cambricon MLU AOT compiler for cudamatrix/indexed_ops kernels."""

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
DEFAULT_STAGE_DIR = OUTPUT_DIR / "triton_indexed_ops_obj"
DEFAULT_SO = OUTPUT_DIR / "triton_indexed_ops.so"
DEFAULT_MANIFEST = OUTPUT_DIR / "triton_indexed_ops_manifest.json"
SOURCE = TRITON_ROOT / "kernels" / "cudamatrix" / "indexed_ops.py"

KERNEL_SPECS = (
    KernelSpec("matrix_lookup_kernel_f32", "matrix_lookup_kernel_f32_dev", SOURCE, "*fp32,i32,i32,i32,*i32,i32,*fp32"),
    KernelSpec("comp_obj_deriv_kernel_f32", "comp_obj_deriv_kernel_f32_dev", SOURCE, "*i32,i32,*fp32,i32,i32,i32,*fp32,i32,i32,i32,*fp32"),
    KernelSpec("matrix_add_elements_kernel_f32", "matrix_add_elements_kernel_f32_dev", SOURCE, "*fp32,i32,i32,i32,fp32,*i32,i32"),
    KernelSpec("matrix_add_indexed_values_kernel_f32", "matrix_add_indexed_values_kernel_f32_dev", SOURCE, "i32,i32,i32,fp32,*i32,*fp32,i32,*fp32"),
    KernelSpec("matrix_add_to_elements_kernel_f32", "matrix_add_to_elements_kernel_f32_dev", SOURCE, "fp32,*fp32,i32,i32,i32,*i32"),
    KernelSpec("vector_copy_elements_kernel_f32", "vector_copy_elements_kernel_f32_dev", SOURCE, "*fp32,i32,*fp32,i32,i32,*i32"),
    KernelSpec("sy_add_tr2_kernel_f32", "sy_add_tr2_kernel_f32_dev", SOURCE, "fp32,fp32,*fp32,i32,i32,i32,*fp32,i32,i32,i32"),
)
DIM_PARAMETER_CONFLICTS = {"vector_copy_elements_kernel_f32"}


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
    compile_command: list[str] = []
    compile_stdout = ""
    compile_stderr = ""
    compile_returncode = 1

    if fatbin_proc.returncode == 0 and mlu_source.exists() and fatbin.exists():
        text = mlu_source.read_text(encoding="utf-8")
        text = text.replace("cnrtDim3_t* dim, void* data_ptr, int32_t dim,", "cnrtDim3_t* launch_dim, void* data_ptr, int32_t dim,", 1)
        text = text.replace("cnrtDim3_t dim_with_num_warps = {1*dim->x, dim->y, dim->z};", "cnrtDim3_t dim_with_num_warps = {1*launch_dim->x, launch_dim->y, launch_dim->z};")
        mlu_source.write_text(text, encoding="utf-8")
        if header.exists():
            header_text = header.read_text(encoding="utf-8")
            header_text = header_text.replace("cnrtDim3_t* dim, void* data_ptr, int32_t dim,", "cnrtDim3_t* launch_dim, void* data_ptr, int32_t dim,", 1)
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
// Cambricon MLU launcher declarations for cudamatrix/indexed_ops.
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

void triton_matrix_lookup_f32_init(void);
void triton_matrix_lookup_f32(
    const float* data, int rows, int cols, int stride,
    const int32_t* indices_data, int indices_size,
    float* output, CUstream stream);

void triton_comp_obj_deriv_f32_init(void);
void triton_comp_obj_deriv_f32(
    const int32_t* x_data, int s,
    const float* z, int z_rows, int z_cols, int z_stride,
    float* z2, int z2_rows, int z2_cols, int z2_stride,
    float* t, CUstream stream);

void triton_matrix_add_elements_f32_init(void);
void triton_matrix_add_elements_f32(
    float* data, int rows, int cols, int stride, float alpha,
    const int32_t* x_data, int num_elements, CUstream stream);

void triton_matrix_add_indexed_values_f32_init(void);
void triton_matrix_add_indexed_values_f32(
    int rows, int cols, int stride, float alpha,
    const int32_t* indices_data, const float* x, int s,
    float* data, CUstream stream);

void triton_matrix_add_to_elements_f32_init(void);
void triton_matrix_add_to_elements_f32(
    float alpha, float* mat, int rows, int cols, int stride,
    const int32_t* elements, CUstream stream);

void triton_vector_copy_elements_f32_init(void);
void triton_vector_copy_elements_f32(
    float* data, int dim, const float* src_mat, int mat_stride,
    int32_t transpose, const int32_t* elements, CUstream stream);

void triton_sy_add_tr2_f32_init(void);
void triton_sy_add_tr2_f32(
    float alpha, float beta,
    const float* T, int T_rows, int T_cols, int T_stride,
    float* S, int S_rows, int S_cols, int S_stride,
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

#include "matrix_lookup_kernel_f32.h"
#include "comp_obj_deriv_kernel_f32.h"
#include "matrix_add_elements_kernel_f32.h"
#include "matrix_add_indexed_values_kernel_f32.h"
#include "matrix_add_to_elements_kernel_f32.h"
#include "vector_copy_elements_kernel_f32.h"
#include "sy_add_tr2_kernel_f32.h"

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

extern "C" void triton_matrix_lookup_f32_init(void) {}
extern "C" void triton_comp_obj_deriv_f32_init(void) {}
extern "C" void triton_matrix_add_elements_f32_init(void) {}
extern "C" void triton_matrix_add_indexed_values_f32_init(void) {}
extern "C" void triton_matrix_add_to_elements_f32_init(void) {}
extern "C" void triton_vector_copy_elements_f32_init(void) {}
extern "C" void triton_sy_add_tr2_f32_init(void) {}

extern "C" void triton_matrix_lookup_f32(
    const float* data, int rows, int cols, int stride,
    const int32_t* indices_data, int indices_size,
    float* output, void* stream) {
  cnrtDim3_t dim = grid3(indices_size);
  matrix_lookup_kernel_f32(
      queue_from_stream(stream), &dim,
      const_cast<float*>(data), rows, cols, stride,
      const_cast<int32_t*>(indices_data), indices_size, output);
}

extern "C" void triton_comp_obj_deriv_f32(
    const int32_t* x_data, int s,
    const float* z, int z_rows, int z_cols, int z_stride,
    float* z2, int z2_rows, int z2_cols, int z2_stride,
    float* t, void* stream) {
  cnrtDim3_t dim = grid3(s);
  comp_obj_deriv_kernel_f32(
      queue_from_stream(stream), &dim,
      const_cast<int32_t*>(x_data), s,
      const_cast<float*>(z), z_rows, z_cols, z_stride,
      z2, z2_rows, z2_cols, z2_stride, t);
}

extern "C" void triton_matrix_add_elements_f32(
    float* data, int rows, int cols, int stride, float alpha,
    const int32_t* x_data, int num_elements, void* stream) {
  cnrtDim3_t dim = grid3(num_elements);
  matrix_add_elements_kernel_f32(
      queue_from_stream(stream), &dim,
      data, rows, cols, stride, alpha, const_cast<int32_t*>(x_data), num_elements);
}

extern "C" void triton_matrix_add_indexed_values_f32(
    int rows, int cols, int stride, float alpha,
    const int32_t* indices_data, const float* x, int s,
    float* data, void* stream) {
  cnrtDim3_t dim = grid3(s);
  matrix_add_indexed_values_kernel_f32(
      queue_from_stream(stream), &dim,
      rows, cols, stride, alpha,
      const_cast<int32_t*>(indices_data), const_cast<float*>(x), s, data);
}

extern "C" void triton_matrix_add_to_elements_f32(
    float alpha, float* mat, int rows, int cols, int stride,
    const int32_t* elements, void* stream) {
  cnrtDim3_t dim = grid3(rows);
  matrix_add_to_elements_kernel_f32(
      queue_from_stream(stream), &dim,
      alpha, mat, rows, cols, stride, const_cast<int32_t*>(elements));
}

extern "C" void triton_vector_copy_elements_f32(
    float* data, int dim, const float* src_mat, int mat_stride,
    int32_t transpose, const int32_t* elements, void* stream) {
  cnrtDim3_t grid = grid3(dim);
  vector_copy_elements_kernel_f32(
      queue_from_stream(stream), &grid,
      data, dim, const_cast<float*>(src_mat), mat_stride,
      transpose, const_cast<int32_t*>(elements));
}

extern "C" void triton_sy_add_tr2_f32(
    float alpha, float beta,
    const float* T, int T_rows, int T_cols, int T_stride,
    float* S, int S_rows, int S_cols, int S_stride,
    void* stream) {
  cnrtDim3_t dim = grid3(T_rows * T_rows);
  sy_add_tr2_kernel_f32(
      queue_from_stream(stream), &dim,
      alpha, beta,
      const_cast<float*>(T), T_rows, T_cols, T_stride,
      S, S_rows, S_cols, S_stride);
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
        compile_fn = _compile_kernel_with_patched_wrapper if spec.name in DIM_PARAMETER_CONFLICTS else _compile_kernel
        record = compile_fn(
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
            object_name="triton_indexed_ops_launcher",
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

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "kind": "cambricon-mlu-cabi-shared-lib",
        "platform": "cambricon",
        "runtime_device": "mlu",
        "module": "indexed_ops",
        "submodules": ["cudamatrix/indexed_ops"],
        "artifact_key": os.environ.get("KERNEL_TEST_ARTIFACT_KEY", "module.indexed_ops"),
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
