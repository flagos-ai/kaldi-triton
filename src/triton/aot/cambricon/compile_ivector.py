#!/usr/bin/env python3
"""Cambricon MLU AOT compiler for cudafeat/ivector kernels."""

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
if str(TRITON_ROOT) not in sys.path:
    sys.path.insert(0, str(TRITON_ROOT))

from compile_elementwise import (  # noqa: E402
    KernelSpec,
    _build_env,
    _compile_kernel,
    _compile_launcher_object,
    _file_record,
    _link_shared_object,
)
from kernels.cudafeat.ivector import MATMUL_NT_T_TUNED_CONFIGS  # noqa: E402


OUTPUT_DIR = TRITON_ROOT / "generated" / "cudafeat"
DEFAULT_STAGE_DIR = OUTPUT_DIR / "triton_ivector_obj"
DEFAULT_SO = OUTPUT_DIR / "triton_ivector.so"
DEFAULT_MANIFEST = OUTPUT_DIR / "triton_ivector_manifest.json"
SOURCE = TRITON_ROOT / "kernels" / "cudafeat" / "ivector.py"

# GEMM uses 32x32x32 tiles. Keep the C ABI launch grid below in sync.
KERNEL_SPECS = (
    KernelSpec("square_matrix_kernel", "square_matrix_kernel_dev", SOURCE, "*fp32,*fp32,i32,i32,i32,i32,32,32"),
    KernelSpec("splice_features_kernel", "splice_features_kernel_dev", SOURCE, "*fp32,*fp32,i32,i32,i32,i32,i32,i32,128"),
    KernelSpec("batched_gemv_reduce_kernel", "batched_gemv_reduce_kernel_dev", SOURCE, "*fp32,*fp32,*fp32,i32,i32,i32,i32,i32,64,32"),
    KernelSpec("get_matrix_sum_double_buffer_kernel", "get_matrix_sum_double_buffer_kernel_dev", SOURCE, "*fp32,*fp32,i32,i32,i32,i32,fp32,4,32"),
    KernelSpec("update_linear_and_quadratic_terms_kernel", "update_linear_and_quadratic_terms_kernel_dev", SOURCE, "i32,fp32,fp32,*fp32,i32,*fp32,*fp32,1024"),
    KernelSpec("matmul_nt_t_kernel", "matmul_nt_t_kernel_dev", SOURCE, "*fp32,*fp32,*fp32,i32,i32,i32,i32,i32,i32,fp32,fp32,32,32,32"),
    KernelSpec("matmul_t_nt_kernel", "matmul_t_nt_kernel_dev", SOURCE, "*fp32,*fp32,*fp32,i32,i32,i32,i32,i32,i32,fp32,fp32,32,32,32"),
    KernelSpec("matvec_t_kernel", "matvec_t_kernel_dev", SOURCE, "*fp32,*fp32,*fp32,i32,i32,i32,fp32,fp32,64,32"),
)


# ---------------------------------------------------------------------------
# Shape-specialized matmul_nt_t grouped variants (MLU tuned table)
# ---------------------------------------------------------------------------
# Each distinct (BLOCK geometry, num_warps, num_stages) becomes one compiled
# MLU object with a unique device-kernel name; the C launcher matches the
# GEMM weight structure (N, K) at runtime and falls back to the generic
# 16x16x16 kernel otherwise.  Mirrors kernels/cudafeat/ivector.py
# MATMUL_NT_T_TUNED_CONFIGS["mlu"].

def _build_matmul_variants():
    entries = MATMUL_NT_T_TUNED_CONFIGS.get("mlu", {})
    variants = []
    index_by_geom = {}
    # mlu_compile names the host-side launcher symbol after the triton
    # kernel function, so only ONE grouped variant object can be linked
    # into the module.  If the table carries several launch geometries,
    # keep the first and drop the rest (with a warning); per-shape entry
    # differences below that granularity fall back to this single variant.
    distinct_geoms = {
        (c["BLOCK_M"], c["BLOCK_N"], c["BLOCK_K"], c["GROUP_M"],
         c.get("num_warps", 1), c.get("num_stages", 0))
        for c in entries.values()
    }
    if len(distinct_geoms) > 1:
        print(f"[MLU AOT] WARNING: {len(distinct_geoms)} distinct grouped "
              f"geometries in the MLU tuned table; linking only the first "
              f"(MLU host symbols follow the kernel name).")
    for (n_key, k_key), cfg in sorted(entries.items()):
        if len(variants) >= 1:
            # Single-variant restriction (see comment above): every (N, K)
            # entry dispatches to the one linked grouped object.
            variants[0]["matches"].append((n_key, k_key))
            continue
        geom = (cfg["BLOCK_M"], cfg["BLOCK_N"], cfg["BLOCK_K"], cfg["GROUP_M"],
                cfg.get("num_warps", 1), cfg.get("num_stages", 0))
        warps, stages = geom[4], geom[5]
        dev = f"matmul_nt_t_grouped_w{warps}s{stages}_dev"
        out_name = f"matmul_nt_t_grouped_w{warps}s{stages}"
        variants.append({
            "spec": KernelSpec(
                "matmul_nt_t_grouped_kernel", dev, SOURCE,
                f"*fp32,*fp32,*fp32,i32,i32,i32,i32,i32,i32,fp32,fp32,"
                f"{geom[0]},{geom[1]},{geom[2]},{geom[3]}",
                out_name=out_name),
            "num_warps": warps,
            "num_stages": stages,
            "block_m": geom[0],
            "block_n": geom[1],
            "matches": [(n_key, k_key)],
            "kernel": "matmul_nt_t_grouped_kernel",
            "dev": dev,
            "out_name": out_name,
        })
    return variants


MATMUL_VARIANTS = _build_matmul_variants()


def _write_combined_header(path: Path, kernel_records: list[dict[str, Any]]) -> None:
    path.write_text(
        """// AUTO-GENERATED -- DO NOT EDIT
// Cambricon MLU launcher declarations for cudafeat/ivector.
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

void triton_square_matrix_f32_init(void);
void triton_square_matrix_f32(const float* feats, float* feats_sq,
                               int num_rows, int num_cols,
                               int ldf, int lds,
                               CUstream stream);

void triton_splice_features_f32_init(void);
void triton_splice_features_f32(const float* feats, float* sfeats,
                                  int num_frames, int feat_dim,
                                  int left, int size,
                                  int ldf, int lds,
                                  CUstream stream);

void triton_batched_gemv_reduce_f32_init(void);
void triton_batched_gemv_reduce_f32(const float* A, const float* X, float* C,
                                     int rows, int cols,
                                     int lda, int ldx,
                                     int batch_size,
                                     CUstream stream);

void triton_get_matrix_sum_double_buffer_f32_init(void);
void triton_get_matrix_sum_double_buffer_f32(float* A, float* retval,
                                              int b,
                                              int num_rows, int num_cols,
                                              int lda, float scale,
                                              CUstream stream);

void triton_update_linear_and_quadratic_terms_f32_init(void);
void triton_update_linear_and_quadratic_terms_f32(int n,
                                                   float old_num_frames,
                                                   float prior_offset,
                                                   float* cur_tot_weight,
                                                   int max_count,
                                                   float* quadratic,
                                                   float* linear,
                                                   CUstream stream);

void triton_matmul_nt_t_f32_init(void);
void triton_matmul_nt_t_f32(const float* A, const float* B, float* C,
                             int M, int N, int K,
                             int lda, int ldb, int ldc,
                             float alpha, float beta,
                             CUstream stream);

void triton_matmul_t_nt_f32_init(void);
void triton_matmul_t_nt_f32(const float* A, const float* B, float* C,
                             int M, int N, int K,
                             int lda, int ldb, int ldc,
                             float alpha, float beta,
                             CUstream stream);

void triton_matvec_t_f32_init(void);
void triton_matvec_t_f32(const float* A, const float* x, float* y,
                          int rows, int cols,
                          int lda,
                          float alpha, float beta,
                          CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif
""",
        encoding="utf-8",
    )


def _launcher_source() -> str:
    # mlu_compile emits one header per compiled object at
    # stage_dir/<out_name>.h; the variant objects are staged under unique
    # out names (per launch geometry) while sharing the triton kernel name.
    variant_includes = "\n".join(
        f'#include "{v["out_name"]}.h"' for v in MATMUL_VARIANTS)
    dispatch_cases = []
    for v in MATMUL_VARIANTS:
        conds = " || ".join(f"(N == {n} && K == {k})" for (n, k) in v["matches"])
        bm, bn = v["block_m"], v["block_n"]
        dispatch_cases.append(f"""  if (({conds}) && M >= {bm}) {{
    cnrtDim3_t dim = grid3(((M + {bm - 1}) / {bm}) * ((N + {bn - 1}) / {bn}));
    {v["kernel"]}(queue_from_stream(stream), &dim, const_cast<float*>(A), const_cast<float*>(B), C, M, N, K, lda, ldb, ldc, alpha, beta);
    return;
  }}""")
    dispatch_cases = "\n".join(dispatch_cases)
    return r'''
// AUTO-GENERATED -- DO NOT EDIT
#include <cnrt.h>

#include "square_matrix_kernel.h"
#include "splice_features_kernel.h"
#include "batched_gemv_reduce_kernel.h"
#include "get_matrix_sum_double_buffer_kernel.h"
#include "update_linear_and_quadratic_terms_kernel.h"
#include "matmul_nt_t_kernel.h"
#include "matmul_t_nt_kernel.h"
#include "matvec_t_kernel.h"
''' + variant_includes + r'''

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

extern "C" void triton_square_matrix_f32_init(void) {}
extern "C" void triton_splice_features_f32_init(void) {}
extern "C" void triton_batched_gemv_reduce_f32_init(void) {}
extern "C" void triton_get_matrix_sum_double_buffer_f32_init(void) {}
extern "C" void triton_update_linear_and_quadratic_terms_f32_init(void) {}
extern "C" void triton_matmul_nt_t_f32_init(void) {}
extern "C" void triton_matmul_t_nt_f32_init(void) {}
extern "C" void triton_matvec_t_f32_init(void) {}

extern "C" void triton_square_matrix_f32(const float* feats, float* feats_sq, int num_rows, int num_cols, int ldf, int lds, void* stream) {
  cnrtDim3_t dim = grid3((num_rows + 31) / 32, (num_cols + 31) / 32);
  square_matrix_kernel(queue_from_stream(stream), &dim, const_cast<float*>(feats), feats_sq, num_rows, num_cols, ldf, lds);
}

extern "C" void triton_splice_features_f32(const float* feats, float* sfeats, int num_frames, int feat_dim, int left, int size, int ldf, int lds, void* stream) {
  cnrtDim3_t dim = grid3(num_frames);
  splice_features_kernel(queue_from_stream(stream), &dim, const_cast<float*>(feats), sfeats, num_frames, feat_dim, left, size, ldf, lds);
}

extern "C" void triton_batched_gemv_reduce_f32(const float* A, const float* X, float* C, int rows, int cols, int lda, int ldx, int batch_size, void* stream) {
  // One program per output-column tile; each program walks all batches
  // (single writer per column tile, C must be pre-zeroed).
  cnrtDim3_t dim = grid3((cols + 63) / 64);
  batched_gemv_reduce_kernel(queue_from_stream(stream), &dim, const_cast<float*>(A), const_cast<float*>(X), C, rows, cols, lda, ldx, batch_size);
}

extern "C" void triton_get_matrix_sum_double_buffer_f32(float* A, float* retval, int b, int num_rows, int num_cols, int lda, float scale, void* stream) {
  cnrtDim3_t dim = grid3((num_rows + 3) / 4, (num_cols + 31) / 32);
  get_matrix_sum_double_buffer_kernel(queue_from_stream(stream), &dim, A, retval, b, num_rows, num_cols, lda, scale);
}

extern "C" void triton_update_linear_and_quadratic_terms_f32(int n, float old_num_frames, float prior_offset, float* cur_tot_weight, int max_count, float* quadratic, float* linear, void* stream) {
  cnrtDim3_t dim = grid3(1);
  update_linear_and_quadratic_terms_kernel(queue_from_stream(stream), &dim, n, old_num_frames, prior_offset, cur_tot_weight, max_count, quadratic, linear);
}

extern "C" void triton_matmul_nt_t_f32(const float* A, const float* B, float* C, int M, int N, int K, int lda, int ldb, int ldc, float alpha, float beta, void* stream) {
  /* Shape-specialized grouped variants: exact (N, K) match, M >= BLOCK_M. */
''' + dispatch_cases + r'''
  cnrtDim3_t dim = grid3((M + 31) / 32, (N + 31) / 32);
  matmul_nt_t_kernel(queue_from_stream(stream), &dim, const_cast<float*>(A), const_cast<float*>(B), C, M, N, K, lda, ldb, ldc, alpha, beta);
}

extern "C" void triton_matmul_t_nt_f32(const float* A, const float* B, float* C, int M, int N, int K, int lda, int ldb, int ldc, float alpha, float beta, void* stream) {
  cnrtDim3_t dim = grid3((M + 31) / 32, (N + 31) / 32);
  matmul_t_nt_kernel(queue_from_stream(stream), &dim, const_cast<float*>(A), const_cast<float*>(B), C, M, N, K, lda, ldb, ldc, alpha, beta);
}

extern "C" void triton_matvec_t_f32(const float* A, const float* x, float* y, int rows, int cols, int lda, float alpha, float beta, void* stream) {
  cnrtDim3_t dim = grid3((cols + 63) / 64);
  matvec_t_kernel(queue_from_stream(stream), &dim, const_cast<float*>(A), const_cast<float*>(x), y, rows, cols, lda, alpha, beta);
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
    variant_by_out = {v["spec"].out_name: v for v in MATMUL_VARIANTS}
    if args.kernel != "all":
        selected = [item for item in selected if item.name == args.kernel]
        if not selected:
            raise ValueError(f"Unknown kernel: {args.kernel}")
    else:
        # Shape-specialized grouped matmul variants ride along with the
        # full module build (they share the module's C ABI entry point).
        selected += [v["spec"] for v in MATMUL_VARIANTS]

    stage_dir.mkdir(parents=True, exist_ok=True)
    output_so.parent.mkdir(parents=True, exist_ok=True)
    env = _build_env()

    print(f"[MLU AOT] target={arch} kernels={len(selected)} output={output_so}")
    kernel_records = []
    for spec in selected:
        variant = variant_by_out.get(getattr(spec, "out_name", ""))
        record = _compile_kernel(
            spec=spec,
            stage_dir=stage_dir,
            arch=arch,
            num_warps=variant["num_warps"] if variant else args.num_warps,
            num_stages=variant["num_stages"] if variant else args.num_stages,
            python_executable=args.python_executable,
            env=env,
        )
        kernel_records.append(record)
        print(f"[MLU AOT] {record['status'].upper()} {spec.out_name or spec.name}: {record['object']['path']}")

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
            object_name="triton_ivector_launcher",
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
        "module": "ivector",
        "submodules": ["cudafeat/ivector"],
        "artifact_key": os.environ.get("KERNEL_TEST_ARTIFACT_KEY", "module.ivector"),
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
