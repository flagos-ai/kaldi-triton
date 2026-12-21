#!/usr/bin/env python3
"""Cambricon MLU AOT compiler for cudamatrix/reduction_ext kernels."""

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
    KernelSpec,
    _build_env,
    _compile_kernel,
    _compile_launcher_object,
    _file_record,
    _link_shared_object,
)


OUTPUT_DIR = TRITON_ROOT / "generated" / "cudamatrix"
DEFAULT_STAGE_DIR = OUTPUT_DIR / "triton_reduction_ext_obj"
DEFAULT_SO = OUTPUT_DIR / "triton_reduction_ext.so"
DEFAULT_MANIFEST = OUTPUT_DIR / "triton_reduction_ext_manifest.json"
SOURCE = TRITON_ROOT / "kernels" / "cudamatrix" / "reduction_ext.py"
BLOCK_COLS = 128
BLOCK_ROWS = 128
BLOCK_VEC = 512
BLOCK_M = 1
BLOCK_GS = 32

MODES = (
    ("l0", 0),
    ("l1", 1),
    ("l2", 2),
    ("linf", 3),
    ("lp", 4),
)


@dataclass(frozen=True)
class ReductionExtSpec:
    name: str
    source_kernel: str
    signature: str
    device_name: str


def _make_specs() -> tuple[ReductionExtSpec, ...]:
    specs = [
        ReductionExtSpec(
            "frobenius_norm_kernel_f32",
            "frobenius_norm_kernel_f32",
            f"*fp32,*fp32,i32,i32,i32,{BLOCK_COLS}",
            "frobenius_norm_kernel_f32_dev",
        )
    ]
    for mode_name, mode_value in MODES:
        specs.extend(
            [
                ReductionExtSpec(
                    f"transform_reduce_mat_cols_{mode_name}_kernel_f32",
                    "transform_reduce_mat_cols_kernel_f32",
                    f"*fp32,*fp32,i32,i32,i32,fp32,{mode_value},{BLOCK_COLS}",
                    f"transform_reduce_mat_cols_{mode_name}_kernel_f32_dev",
                ),
                ReductionExtSpec(
                    f"transform_reduce_mat_rows_{mode_name}_kernel_f32",
                    "transform_reduce_mat_rows_kernel_f32",
                    f"*fp32,*fp32,i32,i32,i32,fp32,{mode_value},{BLOCK_ROWS}",
                    f"transform_reduce_mat_rows_{mode_name}_kernel_f32_dev",
                ),
                ReductionExtSpec(
                    f"group_transform_reduce_{mode_name}_kernel_f32",
                    "group_transform_reduce_kernel_f32",
                    f"*fp32,*fp32,i32,i32,i32,i32,i32,fp32,{mode_value},{BLOCK_M},{BLOCK_GS}",
                    f"group_transform_reduce_{mode_name}_kernel_f32_dev",
                ),
                ReductionExtSpec(
                    f"vec_transform_reduce_{mode_name}_kernel_f32",
                    "vec_transform_reduce_kernel_f32",
                    f"*fp32,*fp32,i32,fp32,{mode_value},{BLOCK_VEC}",
                    f"vec_transform_reduce_{mode_name}_kernel_f32_dev",
                ),
            ]
        )
    return tuple(specs)


REDUCTION_EXT_SPECS = _make_specs()
DIM_PARAMETER_CONFLICTS = {
    "vec_transform_reduce_l0_kernel_f32",
    "vec_transform_reduce_l1_kernel_f32",
    "vec_transform_reduce_l2_kernel_f32",
    "vec_transform_reduce_linf_kernel_f32",
    "vec_transform_reduce_lp_kernel_f32",
}


def _write_alias_sources(stage_dir: Path) -> dict[str, Path]:
    alias_dir = stage_dir / "aliases"
    alias_dir.mkdir(parents=True, exist_ok=True)
    alias_paths: dict[str, Path] = {}
    for spec in REDUCTION_EXT_SPECS:
        alias_path = alias_dir / f"{spec.name}.py"
        alias_path.write_text(
            "import sys\n"
            f"sys.path.insert(0, {str(TRITON_ROOT)!r})\n"
            f"from kernels.cudamatrix.reduction_ext import {spec.source_kernel} as {spec.name}\n",
            encoding="utf-8",
        )
        alias_paths[spec.name] = alias_path
    return alias_paths


def _write_combined_header(path: Path) -> None:
    path.write_text(
        """// AUTO-GENERATED -- DO NOT EDIT
// Cambricon MLU launcher declarations for cudamatrix/reduction_ext.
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

void triton_frobenius_norm_f32_init(void);
void triton_frobenius_norm_f32(
    float* result, const float* mat,
    int rows, int cols, int mat_stride, CUstream stream);

void triton_transform_reduce_mat_cols_f32_init(void);
void triton_transform_reduce_mat_cols_f32(
    float* result, const float* mat,
    int rows, int cols, int mat_stride,
    float power, CUstream stream);

void triton_transform_reduce_mat_rows_f32_init(void);
void triton_transform_reduce_mat_rows_f32(
    float* result, const float* mat,
    int rows, int cols, int mat_stride,
    float power, CUstream stream);

void triton_group_transform_reduce_f32_init(void);
void triton_group_transform_reduce_f32(
    float* y, const float* x,
    int rows, int y_cols,
    int src_stride, int y_stride,
    int group_size, float power, CUstream stream);

void triton_vec_transform_reduce_f32_init(void);
void triton_vec_transform_reduce_f32(
    float* result, const float* vec,
    int dim, float power, CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif
""",
        encoding="utf-8",
    )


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
        text = text.replace(
            "cnrtDim3_t* dim, void* result_ptr, void* vec_ptr, int32_t dim, float power",
            "cnrtDim3_t* launch_dim, void* result_ptr, void* vec_ptr, int32_t dim, float power",
            1,
        )
        text = text.replace("cnrtDim3_t dim_with_num_warps = {1*dim->x, dim->y, dim->z};", "cnrtDim3_t dim_with_num_warps = {1*launch_dim->x, launch_dim->y, launch_dim->z};")
        mlu_source.write_text(text, encoding="utf-8")
        if header.exists():
            header_text = header.read_text(encoding="utf-8")
            header_text = header_text.replace(
                "cnrtDim3_t* dim, void* result_ptr, void* vec_ptr, int32_t dim, float power",
                "cnrtDim3_t* launch_dim, void* result_ptr, void* vec_ptr, int32_t dim, float power",
                1,
            )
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


def _launcher_source() -> str:
    includes = "\n".join(f'#include "{spec.name}.h"' for spec in REDUCTION_EXT_SPECS)
    return f'''
// AUTO-GENERATED -- DO NOT EDIT
#include <cmath>
#include <cnrt.h>
#include <stdint.h>

{includes}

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

inline int mode_from_power(float power) {{
  if (power == 0.0f) return 0;
  if (power == 1.0f) return 1;
  if (power == 2.0f) return 2;
  if (std::isinf(power)) return 3;
  return 4;
}}
}}  // namespace

extern "C" void triton_frobenius_norm_f32_init(void) {{}}
extern "C" void triton_transform_reduce_mat_cols_f32_init(void) {{}}
extern "C" void triton_transform_reduce_mat_rows_f32_init(void) {{}}
extern "C" void triton_group_transform_reduce_f32_init(void) {{}}
extern "C" void triton_vec_transform_reduce_f32_init(void) {{}}

extern "C" void triton_frobenius_norm_f32(
    float* result, const float* mat,
    int rows, int cols, int mat_stride, void* stream) {{
  cnrtDim3_t dim = grid3(rows);
  frobenius_norm_kernel_f32(
      queue_from_stream(stream), &dim,
      result, const_cast<float*>(mat), rows, cols, mat_stride);
}}

#define DISPATCH_MAT_COLS(mode, suffix) \\
  if ((mode) == 0) {{ \\
    cnrtDim3_t dim = grid3(rows); \\
    transform_reduce_mat_cols_l0_kernel_f32(queue_from_stream(stream), &dim, result, const_cast<float*>(mat), rows, cols, mat_stride, power); \\
  }} else if ((mode) == 1) {{ \\
    cnrtDim3_t dim = grid3(rows); \\
    transform_reduce_mat_cols_l1_kernel_f32(queue_from_stream(stream), &dim, result, const_cast<float*>(mat), rows, cols, mat_stride, power); \\
  }} else if ((mode) == 2) {{ \\
    cnrtDim3_t dim = grid3(rows); \\
    transform_reduce_mat_cols_l2_kernel_f32(queue_from_stream(stream), &dim, result, const_cast<float*>(mat), rows, cols, mat_stride, power); \\
  }} else if ((mode) == 3) {{ \\
    cnrtDim3_t dim = grid3(rows); \\
    transform_reduce_mat_cols_linf_kernel_f32(queue_from_stream(stream), &dim, result, const_cast<float*>(mat), rows, cols, mat_stride, power); \\
  }} else {{ \\
    cnrtDim3_t dim = grid3(rows); \\
    transform_reduce_mat_cols_lp_kernel_f32(queue_from_stream(stream), &dim, result, const_cast<float*>(mat), rows, cols, mat_stride, power); \\
  }}

extern "C" void triton_transform_reduce_mat_cols_f32(
    float* result, const float* mat,
    int rows, int cols, int mat_stride,
    float power, void* stream) {{
  int mode = mode_from_power(power);
  DISPATCH_MAT_COLS(mode, unused);
}}

#define DISPATCH_MAT_ROWS(mode, suffix) \\
  if ((mode) == 0) {{ \\
    cnrtDim3_t dim = grid3(cols); \\
    transform_reduce_mat_rows_l0_kernel_f32(queue_from_stream(stream), &dim, result, const_cast<float*>(mat), rows, cols, mat_stride, power); \\
  }} else if ((mode) == 1) {{ \\
    cnrtDim3_t dim = grid3(cols); \\
    transform_reduce_mat_rows_l1_kernel_f32(queue_from_stream(stream), &dim, result, const_cast<float*>(mat), rows, cols, mat_stride, power); \\
  }} else if ((mode) == 2) {{ \\
    cnrtDim3_t dim = grid3(cols); \\
    transform_reduce_mat_rows_l2_kernel_f32(queue_from_stream(stream), &dim, result, const_cast<float*>(mat), rows, cols, mat_stride, power); \\
  }} else if ((mode) == 3) {{ \\
    cnrtDim3_t dim = grid3(cols); \\
    transform_reduce_mat_rows_linf_kernel_f32(queue_from_stream(stream), &dim, result, const_cast<float*>(mat), rows, cols, mat_stride, power); \\
  }} else {{ \\
    cnrtDim3_t dim = grid3(cols); \\
    transform_reduce_mat_rows_lp_kernel_f32(queue_from_stream(stream), &dim, result, const_cast<float*>(mat), rows, cols, mat_stride, power); \\
  }}

extern "C" void triton_transform_reduce_mat_rows_f32(
    float* result, const float* mat,
    int rows, int cols, int mat_stride,
    float power, void* stream) {{
  int mode = mode_from_power(power);
  DISPATCH_MAT_ROWS(mode, unused);
}}

#define DISPATCH_GROUP(mode, suffix) \\
  if ((mode) == 0) {{ \\
    cnrtDim3_t dim = grid3(rows, y_cols); \\
    group_transform_reduce_l0_kernel_f32(queue_from_stream(stream), &dim, y, const_cast<float*>(x), rows, y_cols, src_stride, y_stride, group_size, power); \\
  }} else if ((mode) == 1) {{ \\
    cnrtDim3_t dim = grid3(rows, y_cols); \\
    group_transform_reduce_l1_kernel_f32(queue_from_stream(stream), &dim, y, const_cast<float*>(x), rows, y_cols, src_stride, y_stride, group_size, power); \\
  }} else if ((mode) == 2) {{ \\
    cnrtDim3_t dim = grid3(rows, y_cols); \\
    group_transform_reduce_l2_kernel_f32(queue_from_stream(stream), &dim, y, const_cast<float*>(x), rows, y_cols, src_stride, y_stride, group_size, power); \\
  }} else if ((mode) == 3) {{ \\
    cnrtDim3_t dim = grid3(rows, y_cols); \\
    group_transform_reduce_linf_kernel_f32(queue_from_stream(stream), &dim, y, const_cast<float*>(x), rows, y_cols, src_stride, y_stride, group_size, power); \\
  }} else {{ \\
    cnrtDim3_t dim = grid3(rows, y_cols); \\
    group_transform_reduce_lp_kernel_f32(queue_from_stream(stream), &dim, y, const_cast<float*>(x), rows, y_cols, src_stride, y_stride, group_size, power); \\
  }}

extern "C" void triton_group_transform_reduce_f32(
    float* y, const float* x,
    int rows, int y_cols,
    int src_stride, int y_stride,
    int group_size, float power, void* stream) {{
  int mode = mode_from_power(power);
  DISPATCH_GROUP(mode, unused);
}}

#define DISPATCH_VEC(mode, suffix) \\
  if ((mode) == 0) {{ \\
    cnrtDim3_t dim = grid3((dim_size + {BLOCK_VEC} - 1) / {BLOCK_VEC}); \\
    vec_transform_reduce_l0_kernel_f32(queue_from_stream(stream), &dim, result, const_cast<float*>(vec), dim_size, power); \\
  }} else if ((mode) == 1) {{ \\
    cnrtDim3_t dim = grid3((dim_size + {BLOCK_VEC} - 1) / {BLOCK_VEC}); \\
    vec_transform_reduce_l1_kernel_f32(queue_from_stream(stream), &dim, result, const_cast<float*>(vec), dim_size, power); \\
  }} else if ((mode) == 2) {{ \\
    cnrtDim3_t dim = grid3((dim_size + {BLOCK_VEC} - 1) / {BLOCK_VEC}); \\
    vec_transform_reduce_l2_kernel_f32(queue_from_stream(stream), &dim, result, const_cast<float*>(vec), dim_size, power); \\
  }} else if ((mode) == 3) {{ \\
    cnrtDim3_t dim = grid3((dim_size + {BLOCK_VEC} - 1) / {BLOCK_VEC}); \\
    vec_transform_reduce_linf_kernel_f32(queue_from_stream(stream), &dim, result, const_cast<float*>(vec), dim_size, power); \\
  }} else {{ \\
    cnrtDim3_t dim = grid3((dim_size + {BLOCK_VEC} - 1) / {BLOCK_VEC}); \\
    vec_transform_reduce_lp_kernel_f32(queue_from_stream(stream), &dim, result, const_cast<float*>(vec), dim_size, power); \\
  }}

extern "C" void triton_vec_transform_reduce_f32(
    float* result, const float* vec,
    int dim_size, float power, void* stream) {{
  int mode = mode_from_power(power);
  DISPATCH_VEC(mode, unused);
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

    selected = list(REDUCTION_EXT_SPECS)
    if args.kernel != "all":
        selected = [item for item in selected if item.name == args.kernel or item.source_kernel == args.kernel]
        if not selected:
            raise ValueError(f"Unknown kernel: {args.kernel}")

    stage_dir.mkdir(parents=True, exist_ok=True)
    output_so.parent.mkdir(parents=True, exist_ok=True)
    env = _build_env()
    alias_paths = _write_alias_sources(stage_dir)

    print(f"[MLU AOT] target={arch} kernels={len(selected)} output={output_so}")
    kernel_records = []
    for item in selected:
        spec = KernelSpec(item.name, item.device_name, alias_paths[item.name], item.signature)
        compile_fn = _compile_kernel_with_patched_wrapper if item.name in DIM_PARAMETER_CONFLICTS else _compile_kernel
        record = compile_fn(
            spec=spec,
            stage_dir=stage_dir,
            arch=arch,
            num_warps=args.num_warps,
            num_stages=args.num_stages,
            python_executable=args.python_executable,
            env=env,
        )
        record["source_kernel"] = item.source_kernel
        kernel_records.append(record)
        print(f"[MLU AOT] {record['status'].upper()} {item.name}: {record['object']['path']}")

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
            object_name="triton_reduction_ext_launcher",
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
        "module": "reduction_ext",
        "submodules": ["cudamatrix/reduction_ext"],
        "artifact_key": os.environ.get("KERNEL_TEST_ARTIFACT_KEY", "module.reduction_ext"),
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
        "reference_kernel_count": 5,
        "kernel_count": len(kernel_records),
        "compiled_count": len([record for record in kernel_records if record["status"] == "ready"]),
        "failed_count": len(failures),
        "kernels": kernel_records,
        "failures": failures,
        "status": "ready" if not failures else "failed",
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[MLU AOT] manifest={manifest_path} status={payload['status']}")
    return 0 if payload["status"] == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
