#!/usr/bin/env python3
"""Cambricon MLU AOT compiler for cudamatrix/lstm kernels."""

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
DEFAULT_STAGE_DIR = OUTPUT_DIR / "triton_lstm_obj"
DEFAULT_SO = OUTPUT_DIR / "triton_lstm.so"
DEFAULT_MANIFEST = OUTPUT_DIR / "triton_lstm_manifest.json"
SOURCE = TRITON_ROOT / "kernels" / "cudamatrix" / "lstm.py"

FWD_BLOCK_M = 4
FWD_BLOCK_N = 128
BWD_BLOCK_M = 8
BWD_BLOCK_N = 64

KERNEL_SPECS = (
    KernelSpec(
        "lstm_nonlinearity_kernel_f32",
        "lstm_nonlinearity_kernel_f32_dev",
        SOURCE,
        f"*fp32,*fp32,*fp32,i32,i32,i32,i32,i32,i32,{FWD_BLOCK_M},{FWD_BLOCK_N}",
    ),
)

UNSUPPORTED_KERNEL_RECORDS = (
    {
        "name": "diff_lstm_nonlinearity_kernel_f32",
        "device_name": "diff_lstm_nonlinearity_kernel_f32_dev",
        "source_file": str(SOURCE),
        "signature": (
            "*fp32,*fp32,*fp32,*fp32,*fp64,*fp32,fp64,*fp32,*fp32,*fp64,*fp64,*fp32,"
            "i32,i32,i32,i32,i32,i32,i32,i32,i32,8,64"
        ),
        "returncode": 1,
        "stdout": "",
        "stderr": "Cambricon Triton MLU backend rejects tl.float64 used by deriv/value sum buffers.",
        "header": {"path": "", "exists": False, "bytes": 0, "sha256": ""},
        "object": {"path": "", "exists": False, "bytes": 0, "sha256": ""},
        "status": "unsupported",
        "reason": (
            "Kernel uses fp64 deriv/value sum buffers internally; Cambricon MLU "
            "Triton AOT does not support fp64 operations."
        ),
    },
    {
        "name": "lstm_nonlinearity_kernel_f64",
        "device_name": "lstm_nonlinearity_kernel_f64_dev",
        "source_file": str(SOURCE),
        "signature": f"*fp64,*fp64,*fp64,i32,i32,i32,i32,i32,i32,{FWD_BLOCK_M},{FWD_BLOCK_N}",
        "returncode": 1,
        "stdout": "",
        "stderr": "Cambricon Triton MLU backend rejects tl.float64.",
        "header": {"path": "", "exists": False, "bytes": 0, "sha256": ""},
        "object": {"path": "", "exists": False, "bytes": 0, "sha256": ""},
        "status": "unsupported",
        "reason": "Cambricon MLU Triton AOT does not support fp64 kernels.",
    },
    {
        "name": "diff_lstm_nonlinearity_kernel_f64",
        "device_name": "diff_lstm_nonlinearity_kernel_f64_dev",
        "source_file": str(SOURCE),
        "signature": (
            "*fp64,*fp64,*fp64,*fp64,*fp64,*fp64,fp64,*fp64,*fp64,*fp64,*fp64,*fp64,"
            "i32,i32,i32,i32,i32,i32,i32,i32,i32,8,64"
        ),
        "returncode": 1,
        "stdout": "",
        "stderr": "Cambricon Triton MLU backend rejects tl.float64.",
        "header": {"path": "", "exists": False, "bytes": 0, "sha256": ""},
        "object": {"path": "", "exists": False, "bytes": 0, "sha256": ""},
        "status": "unsupported",
        "reason": "Cambricon MLU Triton AOT does not support fp64 kernels.",
    },
)


def _write_combined_header(path: Path) -> None:
    path.write_text(
        """// AUTO-GENERATED -- DO NOT EDIT
// Cambricon MLU launcher declarations for cudamatrix/lstm.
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

void triton_lstm_nonlinearity_f32_init(void);
void triton_lstm_nonlinearity_f32(
    const float* in, int in_stride,
    const float* params, int params_stride,
    int out_stride, int cell_dim,
    int have_dropout_mask, int num_rows,
    float* out, CUstream stream);

void triton_diff_lstm_nonlinearity_f32_init(void);
void triton_diff_lstm_nonlinearity_f32(
    int cell_dim, int have_dropout_mask, int num_rows,
    const float* input, int input_stride,
    const float* params, int params_stride,
    const float* output_deriv, int output_deriv_stride,
    const double* deriv_sum_in, int deriv_sum_in_stride,
    const float* self_repair_config, double count,
    float* input_deriv, int input_deriv_stride,
    float* params_deriv, int params_deriv_stride,
    double* value_sum_out, int value_sum_out_stride,
    double* deriv_sum_out, int deriv_sum_out_stride,
    float* self_repair_sum_out, int self_repair_sum_out_stride,
    CUstream stream);

void triton_lstm_nonlinearity_f64_init(void);
void triton_lstm_nonlinearity_f64(
    const double* in, int in_stride,
    const double* params, int params_stride,
    int out_stride, int cell_dim,
    int have_dropout_mask, int num_rows,
    double* out, CUstream stream);

void triton_diff_lstm_nonlinearity_f64_init(void);
void triton_diff_lstm_nonlinearity_f64(
    int cell_dim, int have_dropout_mask, int num_rows,
    const double* input, int input_stride,
    const double* params, int params_stride,
    const double* output_deriv, int output_deriv_stride,
    const double* deriv_sum_in, int deriv_sum_in_stride,
    const double* self_repair_config, double count,
    double* input_deriv, int input_deriv_stride,
    double* params_deriv, int params_deriv_stride,
    double* value_sum_out, int value_sum_out_stride,
    double* deriv_sum_out, int deriv_sum_out_stride,
    double* self_repair_sum_out, int self_repair_sum_out_stride,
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
#include <stdio.h>
#include <stdlib.h>

#include "lstm_nonlinearity_kernel_f32.h"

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

[[noreturn]] void unsupported_f64(const char* symbol) {
  fprintf(stderr, "[triton_lstm][cambricon] %s is unsupported: MLU Triton AOT does not support fp64 kernels.\n", symbol);
  abort();
}
}  // namespace

extern "C" void triton_lstm_nonlinearity_f32_init(void) {}
extern "C" void triton_diff_lstm_nonlinearity_f32_init(void) {}
extern "C" void triton_lstm_nonlinearity_f64_init(void) {}
extern "C" void triton_diff_lstm_nonlinearity_f64_init(void) {}

extern "C" void triton_lstm_nonlinearity_f32(
    const float* in, int in_stride,
    const float* params, int params_stride,
    int out_stride, int cell_dim,
    int have_dropout_mask, int num_rows,
    float* out, void* stream) {
  cnrtDim3_t dim = grid3(
      (num_rows + 3) / 4,
      (cell_dim + 127) / 128);
  lstm_nonlinearity_kernel_f32(
      queue_from_stream(stream), &dim,
      const_cast<float*>(in), const_cast<float*>(params), out,
      num_rows, cell_dim, in_stride, params_stride, out_stride, have_dropout_mask);
}

extern "C" void triton_diff_lstm_nonlinearity_f32(
    int cell_dim, int have_dropout_mask, int num_rows,
    const float* input, int input_stride,
    const float* params, int params_stride,
    const float* output_deriv, int output_deriv_stride,
    const double* deriv_sum_in, int deriv_sum_in_stride,
    const float* self_repair_config, double count,
    float* input_deriv, int input_deriv_stride,
    float* params_deriv, int params_deriv_stride,
    double* value_sum_out, int value_sum_out_stride,
    double* deriv_sum_out, int deriv_sum_out_stride,
    float* self_repair_sum_out, int self_repair_sum_out_stride,
    void* stream) {
  unsupported_f64("triton_diff_lstm_nonlinearity_f32");
}

extern "C" void triton_lstm_nonlinearity_f64(
    const double*, int, const double*, int, int, int, int, int, double*, void*) {
  unsupported_f64("triton_lstm_nonlinearity_f64");
}

extern "C" void triton_diff_lstm_nonlinearity_f64(
    int, int, int, const double*, int, const double*, int, const double*, int,
    const double*, int, const double*, double, double*, int, double*, int,
    double*, int, double*, int, double*, int, void*) {
  unsupported_f64("triton_diff_lstm_nonlinearity_f64");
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
            object_name="triton_lstm_launcher",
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

    unsupported_records = list(UNSUPPORTED_KERNEL_RECORDS)
    manifest_kernel_records = [*kernel_records, *unsupported_records]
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
        "module": "lstm",
        "submodules": ["cudamatrix/lstm"],
        "artifact_key": os.environ.get("KERNEL_TEST_ARTIFACT_KEY", "module.lstm"),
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
        "kernel_count": len(manifest_kernel_records),
        "compiled_count": len([record for record in kernel_records if record["status"] == "ready"]),
        "unsupported_count": len(unsupported_records),
        "unsupported_optional_count": len(unsupported_records),
        "failed_count": len(failures),
        "kernels": manifest_kernel_records,
        "unsupported": unsupported_records,
        "failures": failures,
        "status": "ready_with_unsupported" if unsupported_records and not failures else "ready" if not failures else "failed",
        "note": "Built f32 forward LSTM kernel with triton.tools.mlu_compile --type obj. Backward f32 and fp64 C ABI symbols are exported as explicit unsupported stubs because the MLU backend rejects fp64 operations used by those paths.",
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[MLU AOT] manifest={manifest_path} status={payload['status']}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
