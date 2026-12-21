#!/usr/bin/env python3
"""Cambricon MLU AOT compiler for cudafeat/batched_ivector kernels."""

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
DEFAULT_STAGE_DIR = OUTPUT_DIR / "triton_batched_ivector_obj"
DEFAULT_SO = OUTPUT_DIR / "triton_batched_ivector.so"
DEFAULT_MANIFEST = OUTPUT_DIR / "triton_batched_ivector_manifest.json"
SOURCE = TRITON_ROOT / "kernels" / "cudafeat" / "batched_ivector.py"


KERNEL_SPECS = (
    KernelSpec("batched_square_matrix_kernel_f32", "batched_square_matrix_kernel_f32_dev", SOURCE, "*fp32,i32,i32,*fp32,i32,i32,i32,i32,i32,32,32"),
    KernelSpec("batched_zero_invalid_posteriors_kernel_f32", "batched_zero_invalid_posteriors_kernel_f32_dev", SOURCE, "*i32,*fp32,i32,i32,i32,i32,i32,i32,32,32"),
    KernelSpec("batched_splice_features_kernel_f32", "batched_splice_features_kernel_f32_dev", SOURCE, "*i32,*fp32,i32,i32,*fp32,i32,i32,*fp32,i32,i32,i32,i32,i32,i32,i32,32"),
    KernelSpec("batched_shift_feats_kernel_f32", "batched_shift_feats_kernel_f32_dev", SOURCE, "*i32,*fp32,i32,i32,*fp32,i32,i32,i32,i32,i32,i32,32"),
    KernelSpec("batched_stash_feats_kernel_f32", "batched_stash_feats_kernel_f32_dev", SOURCE, "*i32,*fp32,i32,i32,*fp32,i32,i32,i32,i32,i32,i32,32"),
    KernelSpec("batched_update_linear_quadratic_kernel_f32", "batched_update_linear_quadratic_kernel_f32_dev", SOURCE, "*i32,*fp32,i32,i32,*fp32,i32,i32,fp32,fp32,i32,i32,128"),
    KernelSpec("batched_compute_linear_term_kernel_f32", "batched_compute_linear_term_kernel_f32_dev", SOURCE, "*fp32,i32,*fp32,i32,i32,*fp32,i32,i32,i32,i32,i32,128,16"),
    KernelSpec("batched_convert_sp_to_dense_kernel_f32", "batched_convert_sp_to_dense_kernel_f32_dev", SOURCE, "*i32,*fp32,i32,*fp32,i32,i32,i32,i32,32,32"),
    KernelSpec("batched_sum_posteriors_kernel_f32", "batched_sum_posteriors_kernel_f32_dev", SOURCE, "*i32,*fp32,i32,i32,*fp32,i32,i32,i32,fp32,i32,128"),
    KernelSpec("batched_initialize_channels_kernel_f32", "batched_initialize_channels_kernel_f32_dev", SOURCE, "*i32,*fp32,i32,*fp32,i32,i32,i32,i32,i32,32,32"),
    KernelSpec("batched_apply_and_update_stash_kernel_f32", "batched_apply_and_update_stash_kernel_f32_dev", SOURCE, "*i32,*fp32,*fp32,i32,*fp32,i32,i32,*fp32,i32,i32,i32,i32,i32,32,32"),
)


def _write_combined_header(path: Path) -> None:
    path.write_text(
        """// AUTO-GENERATED -- DO NOT EDIT
// Cambricon MLU launcher declarations for cudafeat/batched_ivector.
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

void triton_batched_square_matrix_f32_init(void);
void triton_batched_square_matrix_f32(const float* feats, int ldf, int stridef, float* feats_sq, int lds, int strides, int chunk_frames, int num_cols, int num_lanes, CUstream stream);
void triton_batched_zero_invalid_posteriors_f32_init(void);
void triton_batched_zero_invalid_posteriors_f32(const int32_t* lanes_data, float* posteriors, int ldp, int stridep, int chunk_size, int num_gauss, int right, int num_lanes, CUstream stream);
void triton_batched_splice_features_f32_init(void);
void triton_batched_splice_features_f32(const int32_t* lanes_data, const float* feats_in, int ldi, int stridei, const float* feats_stash, int ldst, int stridest, float* feats_out, int ldo, int strideo, int chunk_size, int feat_dim, int left, int right, int num_lanes, CUstream stream);
void triton_batched_shift_feats_f32_init(void);
void triton_batched_shift_feats_f32(const int32_t* lanes_data, const float* feats, int ldf, int stridef, float* stash, int ssize, int lds, int strides, int chunk_size, int feat_dim, int num_lanes, CUstream stream);
void triton_batched_stash_feats_f32_init(void);
void triton_batched_stash_feats_f32(const int32_t* lanes_data, const float* feats, int ldf, int stridef, float* stash, int ssize, int lds, int strides, int chunk_size, int feat_dim, int num_lanes, CUstream stream);
void triton_batched_update_linear_quadratic_f32_init(void);
void triton_batched_update_linear_quadratic_f32(const int32_t* lanes_data, float* quadratic, int ldq, int strideq, float* linear, int stridel, int ivector_dim, float prior_offset, float posterior_scale, int max_count, int num_lanes, CUstream stream);
void triton_batched_compute_linear_term_f32_init(void);
void triton_batched_compute_linear_term_f32(const float* sigma, int lds, const float* X, int ldx, int stridex, float* linear, int stridel, int num_gauss, int feat_dim, int ivector_dim, int num_lanes, CUstream stream);
void triton_batched_convert_sp_to_dense_f32_init(void);
void triton_batched_convert_sp_to_dense_f32(const int32_t* lanes_data, const float* A_sp, int strides, float* A, int lda, int stridea, int n, int num_lanes, CUstream stream);
void triton_batched_sum_posteriors_f32_init(void);
void triton_batched_sum_posteriors_f32(const int32_t* lanes_data, const float* posteriors, int ldp, int stridep, float* gamma, int strideg, int chunk_size, int num_gauss, float post_scale, int num_lanes, CUstream stream);
void triton_batched_initialize_channels_f32_init(void);
void triton_batched_initialize_channels_f32(const int32_t* lanes_data, float* gamma, int strideg, float* X, int ldx, int stridex, int num_gauss, int feat_dim, int num_lanes, CUstream stream);
void triton_batched_apply_and_update_stash_f32_init(void);
void triton_batched_apply_and_update_stash_f32(const int32_t* lanes_data, float* gamma, float* gamma_stash, int strideg, float* X, int ldx, int stridex, float* X_stash, int lds, int strides, int num_gauss, int feat_dim, int num_lanes, CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif
""",
        encoding="utf-8",
    )


def _launcher_source() -> str:
    include_block = "\n".join(f'#include "{spec.name}.h"' for spec in KERNEL_SPECS)
    return f'''
// AUTO-GENERATED -- DO NOT EDIT
#include <cnrt.h>
#include <stdint.h>

{include_block}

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
}}  // namespace

extern "C" void triton_batched_square_matrix_f32_init(void) {{}}
extern "C" void triton_batched_zero_invalid_posteriors_f32_init(void) {{}}
extern "C" void triton_batched_splice_features_f32_init(void) {{}}
extern "C" void triton_batched_shift_feats_f32_init(void) {{}}
extern "C" void triton_batched_stash_feats_f32_init(void) {{}}
extern "C" void triton_batched_update_linear_quadratic_f32_init(void) {{}}
extern "C" void triton_batched_compute_linear_term_f32_init(void) {{}}
extern "C" void triton_batched_convert_sp_to_dense_f32_init(void) {{}}
extern "C" void triton_batched_sum_posteriors_f32_init(void) {{}}
extern "C" void triton_batched_initialize_channels_f32_init(void) {{}}
extern "C" void triton_batched_apply_and_update_stash_f32_init(void) {{}}

extern "C" void triton_batched_square_matrix_f32(const float* feats, int ldf, int stridef, float* feats_sq, int lds, int strides, int chunk_frames, int num_cols, int num_lanes, void* stream) {{
  cnrtDim3_t dim = grid3((chunk_frames + 31) / 32, (num_cols + 31) / 32, num_lanes);
  batched_square_matrix_kernel_f32(queue_from_stream(stream), &dim, const_cast<float*>(feats), ldf, stridef, feats_sq, lds, strides, chunk_frames, num_cols, num_lanes);
}}

extern "C" void triton_batched_zero_invalid_posteriors_f32(const int32_t* lanes_data, float* posteriors, int ldp, int stridep, int chunk_size, int num_gauss, int right, int num_lanes, void* stream) {{
  cnrtDim3_t dim = grid3((num_gauss + 31) / 32, (chunk_size + 31) / 32, num_lanes);
  batched_zero_invalid_posteriors_kernel_f32(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), posteriors, ldp, stridep, chunk_size, num_gauss, right, num_lanes);
}}

extern "C" void triton_batched_splice_features_f32(const int32_t* lanes_data, const float* feats_in, int ldi, int stridei, const float* feats_stash, int ldst, int stridest, float* feats_out, int ldo, int strideo, int chunk_size, int feat_dim, int left, int right, int num_lanes, void* stream) {{
  cnrtDim3_t dim = grid3(chunk_size, num_lanes);
  batched_splice_features_kernel_f32(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), const_cast<float*>(feats_in), ldi, stridei, const_cast<float*>(feats_stash), ldst, stridest, feats_out, ldo, strideo, chunk_size, feat_dim, left, right, num_lanes);
}}

extern "C" void triton_batched_shift_feats_f32(const int32_t* lanes_data, const float* feats, int ldf, int stridef, float* stash, int ssize, int lds, int strides, int chunk_size, int feat_dim, int num_lanes, void* stream) {{
  cnrtDim3_t dim = grid3(num_lanes, ssize);
  batched_shift_feats_kernel_f32(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), const_cast<float*>(feats), ldf, stridef, stash, ssize, lds, strides, chunk_size, feat_dim, num_lanes);
}}

extern "C" void triton_batched_stash_feats_f32(const int32_t* lanes_data, const float* feats, int ldf, int stridef, float* stash, int ssize, int lds, int strides, int chunk_size, int feat_dim, int num_lanes, void* stream) {{
  cnrtDim3_t dim = grid3(ssize, num_lanes);
  batched_stash_feats_kernel_f32(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), const_cast<float*>(feats), ldf, stridef, stash, ssize, lds, strides, chunk_size, feat_dim, num_lanes);
}}

extern "C" void triton_batched_update_linear_quadratic_f32(const int32_t* lanes_data, float* quadratic, int ldq, int strideq, float* linear, int stridel, int ivector_dim, float prior_offset, float posterior_scale, int max_count, int num_lanes, void* stream) {{
  cnrtDim3_t dim = grid3(num_lanes);
  batched_update_linear_quadratic_kernel_f32(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), quadratic, ldq, strideq, linear, stridel, ivector_dim, prior_offset, posterior_scale, max_count, num_lanes);
}}

extern "C" void triton_batched_compute_linear_term_f32(const float* sigma, int lds, const float* X, int ldx, int stridex, float* linear, int stridel, int num_gauss, int feat_dim, int ivector_dim, int num_lanes, void* stream) {{
  cnrtDim3_t dim = grid3(num_gauss);
  batched_compute_linear_term_kernel_f32(queue_from_stream(stream), &dim, const_cast<float*>(sigma), lds, const_cast<float*>(X), ldx, stridex, linear, stridel, num_gauss, feat_dim, ivector_dim, num_lanes);
}}

extern "C" void triton_batched_convert_sp_to_dense_f32(const int32_t* lanes_data, const float* A_sp, int strides, float* A, int lda, int stridea, int n, int num_lanes, void* stream) {{
  cnrtDim3_t dim = grid3((n + 31) / 32, (n + 31) / 32, num_lanes);
  batched_convert_sp_to_dense_kernel_f32(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), const_cast<float*>(A_sp), strides, A, lda, stridea, n, num_lanes);
}}

extern "C" void triton_batched_sum_posteriors_f32(const int32_t* lanes_data, const float* posteriors, int ldp, int stridep, float* gamma, int strideg, int chunk_size, int num_gauss, float post_scale, int num_lanes, void* stream) {{
  cnrtDim3_t dim = grid3((num_gauss + 127) / 128, num_lanes);
  batched_sum_posteriors_kernel_f32(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), const_cast<float*>(posteriors), ldp, stridep, gamma, strideg, chunk_size, num_gauss, post_scale, num_lanes);
}}

extern "C" void triton_batched_initialize_channels_f32(const int32_t* lanes_data, float* gamma, int strideg, float* X, int ldx, int stridex, int num_gauss, int feat_dim, int num_lanes, void* stream) {{
  cnrtDim3_t dim = grid3(num_lanes);
  batched_initialize_channels_kernel_f32(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), gamma, strideg, X, ldx, stridex, num_gauss, feat_dim, num_lanes);
}}

extern "C" void triton_batched_apply_and_update_stash_f32(const int32_t* lanes_data, float* gamma, float* gamma_stash, int strideg, float* X, int ldx, int stridex, float* X_stash, int lds, int strides, int num_gauss, int feat_dim, int num_lanes, void* stream) {{
  cnrtDim3_t dim = grid3(num_lanes);
  batched_apply_and_update_stash_kernel_f32(queue_from_stream(stream), &dim, const_cast<int32_t*>(lanes_data), gamma, gamma_stash, strideg, X, ldx, stridex, X_stash, lds, strides, num_gauss, feat_dim, num_lanes);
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
            object_name="triton_batched_ivector_launcher",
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
        "module": "batched_ivector",
        "submodules": ["cudafeat/batched_ivector"],
        "artifact_key": os.environ.get("KERNEL_TEST_ARTIFACT_KEY", "module.batched_ivector"),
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
