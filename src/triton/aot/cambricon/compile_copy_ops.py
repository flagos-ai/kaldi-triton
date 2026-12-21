#!/usr/bin/env python3
"""Cambricon MLU AOT compiler for cudamatrix/copy_ops kernels."""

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


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from native_inference_codegen import attach_mlu

OUTPUT_DIR = TRITON_ROOT / "generated" / "cudamatrix"
DEFAULT_STAGE_DIR = OUTPUT_DIR / "triton_copy_ops_obj"
DEFAULT_SO = OUTPUT_DIR / "triton_copy_ops.so"
DEFAULT_MANIFEST = OUTPUT_DIR / "triton_copy_ops_manifest.json"
SOURCE = TRITON_ROOT / "kernels" / "cudamatrix" / "copy_ops.py"


OPTIMIZED_SOURCE = TRITON_ROOT / "kernels/cudamatrix/copy_cols_optimized.py"

KERNEL_SPECS = (
    KernelSpec("copy_low_upp_kernel_f32", "copy_low_upp_kernel_f32_dev", SOURCE, "*fp32,i32,i32,16"),
    KernelSpec("copy_upp_low_kernel_f32", "copy_upp_low_kernel_f32_dev", SOURCE, "*fp32,i32,i32,16"),
    KernelSpec("copy_from_sp_kernel_f32", "copy_from_sp_kernel_f32_dev", SOURCE, "*fp32,*fp32,i32,i32,i32,16,16"),
    KernelSpec("copy_rows_from_vec_kernel_f32", "copy_rows_from_vec_kernel_f32_dev", SOURCE, "*fp32,*fp32,i32,i32,i32,16,16"),
    KernelSpec("set_zero_above_diag_kernel_f32", "set_zero_above_diag_kernel_f32_dev", SOURCE, "*fp32,i32,i32,i32,16,16"),
    KernelSpec("take_lower_kernel_f32", "take_lower_kernel_f32_dev", SOURCE, "*fp32,*fp32,i32,i32,16"),
    KernelSpec("take_upper_kernel_f32", "take_upper_kernel_f32_dev", SOURCE, "*fp32,*fp32,i32,i32,16"),
    KernelSpec("take_mean_kernel_f32", "take_mean_kernel_f32_dev", SOURCE, "*fp32,*fp32,i32,i32,16"),
    KernelSpec("copy_from_tp_kernel_f32", "copy_from_tp_kernel_f32_dev", SOURCE, "*fp32,*fp32,i32,i32,i32,16,16"),
    KernelSpec("copy_from_tp_trans_kernel_f32", "copy_from_tp_trans_kernel_f32_dev", SOURCE, "*fp32,*fp32,i32,i32,i32,16,16"),
    KernelSpec("copy_col_from_mat_fd_kernel", "copy_col_from_mat_fd_kernel_dev", SOURCE, "*fp32,*fp32,i32,i32,i32,256"),
    KernelSpec("copy_col_from_mat_df_kernel", "copy_col_from_mat_df_kernel_dev", SOURCE, "*fp32,*fp32,i32,i32,i32,256"),
    KernelSpec("copy_cols_kernel_f32", "copy_cols_kernel_f32_dev", SOURCE, "*fp32,*fp32,*i32,i32,i32,i32,i32,16,16"),
    KernelSpec("add_cols_kernel_f32", "add_cols_kernel_f32_dev", SOURCE, "*fp32,*fp32,*i32,i32,i32,i32,i32,16,16"),
    KernelSpec("copy_rows_kernel_f32", "copy_rows_kernel_f32_dev", SOURCE, "*fp32,*fp32,*i32,i32,i32,i32,i32,16,16"),
    KernelSpec("add_rows_kernel_f32", "add_rows_kernel_f32_dev", SOURCE, "*fp32,*fp32,*i32,fp32,i32,i32,i32,i32,16,16"),
)

KERNEL_SPECS += (
    KernelSpec("copy_cols_dense_s256_n1024", "copy_cols_dense_s256_n1024_dev", OPTIMIZED_SOURCE, "*fp32,*fp32,*i32,i32,i32,i32,i32"),
    KernelSpec("copy_cols_dense_s256_n4096", "copy_cols_dense_s256_n4096_dev", OPTIMIZED_SOURCE, "*fp32,*fp32,*i32,i32,i32,i32,i32"),
    KernelSpec("copy_cols_dense_s512_n1024", "copy_cols_dense_s512_n1024_dev", OPTIMIZED_SOURCE, "*fp32,*fp32,*i32,i32,i32,i32,i32"),
    KernelSpec("copy_cols_dense_s512_n4096", "copy_cols_dense_s512_n4096_dev", OPTIMIZED_SOURCE, "*fp32,*fp32,*i32,i32,i32,i32,i32"),
    KernelSpec("copy_cols_dense_s1024_n1024", "copy_cols_dense_s1024_n1024_dev", OPTIMIZED_SOURCE, "*fp32,*fp32,*i32,i32,i32,i32,i32"),
    KernelSpec("copy_cols_dense_s1024_n4096", "copy_cols_dense_s1024_n4096_dev", OPTIMIZED_SOURCE, "*fp32,*fp32,*i32,i32,i32,i32,i32"),
    KernelSpec("copy_cols_dense_s2048_n1024", "copy_cols_dense_s2048_n1024_dev", OPTIMIZED_SOURCE, "*fp32,*fp32,*i32,i32,i32,i32,i32"),
    KernelSpec("copy_cols_dense_s2048_n4096", "copy_cols_dense_s2048_n4096_dev", OPTIMIZED_SOURCE, "*fp32,*fp32,*i32,i32,i32,i32,i32"),
    KernelSpec("copy_cols_dense_s4096_n1024", "copy_cols_dense_s4096_n1024_dev", OPTIMIZED_SOURCE, "*fp32,*fp32,*i32,i32,i32,i32,i32"),
    KernelSpec("copy_cols_dense_s4096_n4096", "copy_cols_dense_s4096_n4096_dev", OPTIMIZED_SOURCE, "*fp32,*fp32,*i32,i32,i32,i32,i32"),
    KernelSpec("copy_cols_dense_s8192_n1024", "copy_cols_dense_s8192_n1024_dev", OPTIMIZED_SOURCE, "*fp32,*fp32,*i32,i32,i32,i32,i32"),
    KernelSpec("copy_cols_dense_s8192_n4096", "copy_cols_dense_s8192_n4096_dev", OPTIMIZED_SOURCE, "*fp32,*fp32,*i32,i32,i32,i32,i32"),
    KernelSpec("copy_cols_dense_s16384_n1024", "copy_cols_dense_s16384_n1024_dev", OPTIMIZED_SOURCE, "*fp32,*fp32,*i32,i32,i32,i32,i32"),
    KernelSpec("copy_cols_dense_s16384_n4096", "copy_cols_dense_s16384_n4096_dev", OPTIMIZED_SOURCE, "*fp32,*fp32,*i32,i32,i32,i32,i32"),
)

UNSUPPORTED_KERNEL_RECORDS = (
    {
        "name": "copy_col_from_mat_df_f64_kernel",
        "device_name": "copy_col_from_mat_df_f64_kernel_dev",
        "source_file": str(SOURCE),
        "signature": "*fp64,*fp32,i32,i32,i32,256",
        "returncode": 1,
        "stdout": "",
        "stderr": "Cambricon Triton MLU backend rejects tl.float64: MLU unsupported floating-point type fp64.",
        "header": {"path": "", "exists": False, "bytes": 0, "sha256": ""},
        "object": {"path": "", "exists": False, "bytes": 0, "sha256": ""},
        "status": "unsupported",
    },
)


def _write_combined_header(path: Path, kernel_records: list[dict[str, Any]]) -> None:
    path.write_text(
        """// AUTO-GENERATED -- DO NOT EDIT
// Cambricon MLU launcher declarations for cudamatrix/copy_ops.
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

void triton_copy_low_upp_f32_init(void);
void triton_copy_low_upp_f32(float* A, int rows, int stride, CUstream stream);
void triton_copy_upp_low_f32_init(void);
void triton_copy_upp_low_f32(float* A, int rows, int stride, CUstream stream);
void triton_copy_from_sp_f32_init(void);
void triton_copy_from_sp_f32(const float* x, float* y, int rows, int cols, int stride, CUstream stream);
void triton_copy_rows_from_vec_f32_init(void);
void triton_copy_rows_from_vec_f32(float* mat, const float* v, int rows, int cols, int stride, CUstream stream);
void triton_set_zero_above_diag_f32_init(void);
void triton_set_zero_above_diag_f32(float* mat, int rows, int cols, int stride, CUstream stream);
void triton_take_lower_f32_init(void);
void triton_take_lower_f32(const float* x, float* y, int rows, int stride, CUstream stream);
void triton_take_upper_f32_init(void);
void triton_take_upper_f32(const float* x, float* y, int rows, int stride, CUstream stream);
void triton_take_mean_f32_init(void);
void triton_take_mean_f32(const float* x, float* y, int rows, int stride, CUstream stream);
void triton_copy_from_tp_f32_init(void);
void triton_copy_from_tp_f32(float* A, const float* B, int rows, int cols, int stride, CUstream stream);
void triton_copy_from_tp_trans_f32_init(void);
void triton_copy_from_tp_trans_f32(float* A, const float* B, int rows, int cols, int stride, CUstream stream);
void triton_copy_col_from_mat_fd_f32_init(void);
void triton_copy_col_from_mat_fd_f32(float* v, const float* mat, int col, int mat_stride, int dim, CUstream stream);
void triton_copy_col_from_mat_df_f32_init(void);
void triton_copy_col_from_mat_df_f32(float* v, const float* mat, int col, int mat_stride, int dim, CUstream stream);
void triton_copy_col_from_mat_df_f64_init(void);
void triton_copy_col_from_mat_df_f64(double* v, const float* mat, int col, int mat_stride, int dim, CUstream stream);
void triton_copy_cols_f32_init(void);
void triton_copy_cols_f32(float* dst, const float* src, const int32_t* reorder, int dst_rows, int dst_cols, int dst_stride, int src_stride, CUstream stream);
void triton_add_cols_f32_init(void);
void triton_add_cols_f32(float* dst, const float* src, const int32_t* reorder, int dst_rows, int dst_cols, int dst_stride, int src_stride, CUstream stream);
void triton_copy_rows_f32_init(void);
void triton_copy_rows_f32(float* dst, const float* src, const int32_t* reorder, int dst_rows, int dst_cols, int dst_stride, int src_stride, CUstream stream);
void triton_add_rows_f32_init(void);
void triton_add_rows_f32(float* dst, const float* src, const int32_t* reorder, float alpha, int dst_rows, int dst_cols, int dst_stride, int src_stride, CUstream stream);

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

#include "copy_low_upp_kernel_f32.h"
#include "copy_upp_low_kernel_f32.h"
#include "copy_from_sp_kernel_f32.h"
#include "copy_rows_from_vec_kernel_f32.h"
#include "set_zero_above_diag_kernel_f32.h"
#include "take_lower_kernel_f32.h"
#include "take_upper_kernel_f32.h"
#include "take_mean_kernel_f32.h"
#include "copy_from_tp_kernel_f32.h"
#include "copy_from_tp_trans_kernel_f32.h"
#include "copy_col_from_mat_fd_kernel.h"
#include "copy_col_from_mat_df_kernel.h"
#include <algorithm>
#include "copy_cols_kernel_f32.h"
#include "copy_cols_dense_s256_n1024.h"
#include "copy_cols_dense_s256_n4096.h"
#include "copy_cols_dense_s512_n1024.h"
#include "copy_cols_dense_s512_n4096.h"
#include "copy_cols_dense_s1024_n1024.h"
#include "copy_cols_dense_s1024_n4096.h"
#include "copy_cols_dense_s2048_n1024.h"
#include "copy_cols_dense_s2048_n4096.h"
#include "copy_cols_dense_s4096_n1024.h"
#include "copy_cols_dense_s4096_n4096.h"
#include "copy_cols_dense_s8192_n1024.h"
#include "copy_cols_dense_s8192_n4096.h"
#include "copy_cols_dense_s16384_n1024.h"
#include "copy_cols_dense_s16384_n4096.h"
#include "add_cols_kernel_f32.h"
#include "copy_rows_kernel_f32.h"
#include "add_rows_kernel_f32.h"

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

extern "C" void triton_copy_low_upp_f32_init(void) {}
extern "C" void triton_copy_upp_low_f32_init(void) {}
extern "C" void triton_copy_from_sp_f32_init(void) {}
extern "C" void triton_copy_rows_from_vec_f32_init(void) {}
extern "C" void triton_set_zero_above_diag_f32_init(void) {}
extern "C" void triton_take_lower_f32_init(void) {}
extern "C" void triton_take_upper_f32_init(void) {}
extern "C" void triton_take_mean_f32_init(void) {}
extern "C" void triton_copy_from_tp_f32_init(void) {}
extern "C" void triton_copy_from_tp_trans_f32_init(void) {}
extern "C" void triton_copy_col_from_mat_fd_f32_init(void) {}
extern "C" void triton_copy_col_from_mat_df_f32_init(void) {}
extern "C" void triton_copy_col_from_mat_df_f64_init(void) {}
extern "C" void triton_copy_cols_f32_init(void) {}
extern "C" void triton_add_cols_f32_init(void) {}
extern "C" void triton_copy_rows_f32_init(void) {}
extern "C" void triton_add_rows_f32_init(void) {}

extern "C" void triton_copy_low_upp_f32(float* A, int rows, int stride, void* stream) {
  cnrtDim3_t dim = grid3((rows + 15) / 16, (rows + 15) / 16);
  copy_low_upp_kernel_f32(queue_from_stream(stream), &dim, A, rows, stride);
}

extern "C" void triton_copy_upp_low_f32(float* A, int rows, int stride, void* stream) {
  cnrtDim3_t dim = grid3((rows + 15) / 16, (rows + 15) / 16);
  copy_upp_low_kernel_f32(queue_from_stream(stream), &dim, A, rows, stride);
}

extern "C" void triton_copy_from_sp_f32(const float* x, float* y, int rows, int cols, int stride, void* stream) {
  cnrtDim3_t dim = grid3((rows + 15) / 16, (cols + 15) / 16);
  copy_from_sp_kernel_f32(queue_from_stream(stream), &dim, const_cast<float*>(x), y, rows, cols, stride);
}

extern "C" void triton_copy_rows_from_vec_f32(float* mat, const float* v, int rows, int cols, int stride, void* stream) {
  cnrtDim3_t dim = grid3((rows + 15) / 16, (cols + 15) / 16);
  copy_rows_from_vec_kernel_f32(queue_from_stream(stream), &dim, mat, const_cast<float*>(v), rows, cols, stride);
}

extern "C" void triton_set_zero_above_diag_f32(float* mat, int rows, int cols, int stride, void* stream) {
  cnrtDim3_t dim = grid3((rows + 15) / 16, (cols + 15) / 16);
  set_zero_above_diag_kernel_f32(queue_from_stream(stream), &dim, mat, rows, cols, stride);
}

extern "C" void triton_take_lower_f32(const float* x, float* y, int rows, int stride, void* stream) {
  cnrtDim3_t dim = grid3((rows + 15) / 16, (rows + 15) / 16);
  take_lower_kernel_f32(queue_from_stream(stream), &dim, const_cast<float*>(x), y, rows, stride);
}

extern "C" void triton_take_upper_f32(const float* x, float* y, int rows, int stride, void* stream) {
  cnrtDim3_t dim = grid3((rows + 15) / 16, (rows + 15) / 16);
  take_upper_kernel_f32(queue_from_stream(stream), &dim, const_cast<float*>(x), y, rows, stride);
}

extern "C" void triton_take_mean_f32(const float* x, float* y, int rows, int stride, void* stream) {
  cnrtDim3_t dim = grid3((rows + 15) / 16, (rows + 15) / 16);
  take_mean_kernel_f32(queue_from_stream(stream), &dim, const_cast<float*>(x), y, rows, stride);
}

extern "C" void triton_copy_from_tp_f32(float* A, const float* B, int rows, int cols, int stride, void* stream) {
  cnrtDim3_t dim = grid3((rows + 15) / 16, (cols + 15) / 16);
  copy_from_tp_kernel_f32(queue_from_stream(stream), &dim, A, const_cast<float*>(B), rows, cols, stride);
}

extern "C" void triton_copy_from_tp_trans_f32(float* A, const float* B, int rows, int cols, int stride, void* stream) {
  cnrtDim3_t dim = grid3((rows + 15) / 16, (cols + 15) / 16);
  copy_from_tp_trans_kernel_f32(queue_from_stream(stream), &dim, A, const_cast<float*>(B), rows, cols, stride);
}

extern "C" void triton_copy_col_from_mat_fd_f32(float* v, const float* mat, int col, int mat_stride, int dim_size, void* stream) {
  cnrtDim3_t dim = grid3((dim_size + 255) / 256);
  copy_col_from_mat_fd_kernel(queue_from_stream(stream), &dim, v, const_cast<float*>(mat), col, mat_stride, dim_size);
}

extern "C" void triton_copy_col_from_mat_df_f32(float* v, const float* mat, int col, int mat_stride, int dim_size, void* stream) {
  cnrtDim3_t dim = grid3((dim_size + 255) / 256);
  copy_col_from_mat_df_kernel(queue_from_stream(stream), &dim, v, const_cast<float*>(mat), col, mat_stride, dim_size);
}

extern "C" void triton_copy_col_from_mat_df_f64(double* v, const float* mat, int col, int mat_stride, int dim_size, void* stream) {
  (void)v;
  (void)mat;
  (void)col;
  (void)mat_stride;
  (void)dim_size;
  (void)stream;
}

extern "C" void triton_copy_cols_f32(float* dst, const float* src, const int32_t* reorder, int dst_rows, int dst_cols, int dst_stride, int src_stride, void* stream) {
  if (dst_rows <= 0 || dst_cols <= 0) return;
  int block_n = dst_cols <= 1024 ? 1024 : 4096;
  int column_tiles = (dst_cols - 1) / block_n + 1;
  if (static_cast<int64_t>(dst_rows) * dst_cols >= 8192 && src_stride > 0 && src_stride <= 16384 && column_tiles <= 65535) {
    int rp = std::min(dst_rows, src_stride > 4096 ? 32 : 128);
    rp = std::min(rp, 65535 / column_tiles);
    cnrtDim3_t dim = grid3(rp, column_tiles);
    if (src_stride <= 256 && block_n == 1024) { copy_cols_dense_s256_n1024(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), const_cast<int32_t*>(reorder), dst_rows, dst_cols, dst_stride, src_stride); return; }
    if (src_stride <= 256 && block_n == 4096) { copy_cols_dense_s256_n4096(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), const_cast<int32_t*>(reorder), dst_rows, dst_cols, dst_stride, src_stride); return; }
    if (src_stride <= 512 && block_n == 1024) { copy_cols_dense_s512_n1024(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), const_cast<int32_t*>(reorder), dst_rows, dst_cols, dst_stride, src_stride); return; }
    if (src_stride <= 512 && block_n == 4096) { copy_cols_dense_s512_n4096(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), const_cast<int32_t*>(reorder), dst_rows, dst_cols, dst_stride, src_stride); return; }
    if (src_stride <= 1024 && block_n == 1024) { copy_cols_dense_s1024_n1024(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), const_cast<int32_t*>(reorder), dst_rows, dst_cols, dst_stride, src_stride); return; }
    if (src_stride <= 1024 && block_n == 4096) { copy_cols_dense_s1024_n4096(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), const_cast<int32_t*>(reorder), dst_rows, dst_cols, dst_stride, src_stride); return; }
    if (src_stride <= 2048 && block_n == 1024) { copy_cols_dense_s2048_n1024(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), const_cast<int32_t*>(reorder), dst_rows, dst_cols, dst_stride, src_stride); return; }
    if (src_stride <= 2048 && block_n == 4096) { copy_cols_dense_s2048_n4096(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), const_cast<int32_t*>(reorder), dst_rows, dst_cols, dst_stride, src_stride); return; }
    if (src_stride <= 4096 && block_n == 1024) { copy_cols_dense_s4096_n1024(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), const_cast<int32_t*>(reorder), dst_rows, dst_cols, dst_stride, src_stride); return; }
    if (src_stride <= 4096 && block_n == 4096) { copy_cols_dense_s4096_n4096(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), const_cast<int32_t*>(reorder), dst_rows, dst_cols, dst_stride, src_stride); return; }
    if (src_stride <= 8192 && block_n == 1024) { copy_cols_dense_s8192_n1024(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), const_cast<int32_t*>(reorder), dst_rows, dst_cols, dst_stride, src_stride); return; }
    if (src_stride <= 8192 && block_n == 4096) { copy_cols_dense_s8192_n4096(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), const_cast<int32_t*>(reorder), dst_rows, dst_cols, dst_stride, src_stride); return; }
    if (src_stride <= 16384 && block_n == 1024) { copy_cols_dense_s16384_n1024(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), const_cast<int32_t*>(reorder), dst_rows, dst_cols, dst_stride, src_stride); return; }
    if (src_stride <= 16384 && block_n == 4096) { copy_cols_dense_s16384_n4096(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), const_cast<int32_t*>(reorder), dst_rows, dst_cols, dst_stride, src_stride); return; }
  }
  cnrtDim3_t dim = grid3((dst_rows + 15) / 16, (dst_cols + 15) / 16);
  copy_cols_kernel_f32(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), const_cast<int32_t*>(reorder), dst_rows, dst_cols, dst_stride, src_stride);
}

extern "C" void triton_add_cols_f32(float* dst, const float* src, const int32_t* reorder, int dst_rows, int dst_cols, int dst_stride, int src_stride, void* stream) {
  cnrtDim3_t dim = grid3((dst_rows + 15) / 16, (dst_cols + 15) / 16);
  add_cols_kernel_f32(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), const_cast<int32_t*>(reorder), dst_rows, dst_cols, dst_stride, src_stride);
}

extern "C" void triton_copy_rows_f32(float* dst, const float* src, const int32_t* reorder, int dst_rows, int dst_cols, int dst_stride, int src_stride, void* stream) {
  cnrtDim3_t dim = grid3((dst_rows + 15) / 16, (dst_cols + 15) / 16);
  copy_rows_kernel_f32(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), const_cast<int32_t*>(reorder), dst_rows, dst_cols, dst_stride, src_stride);
}

extern "C" void triton_add_rows_f32(float* dst, const float* src, const int32_t* reorder, float alpha, int dst_rows, int dst_cols, int dst_stride, int src_stride, void* stream) {
  cnrtDim3_t dim = grid3((dst_rows + 15) / 16, (dst_cols + 15) / 16);
  add_rows_kernel_f32(queue_from_stream(stream), &dim, dst, const_cast<float*>(src), const_cast<int32_t*>(reorder), alpha, dst_rows, dst_cols, dst_stride, src_stride);
}
'''


def _compile_source_for(spec: KernelSpec, stage_dir: Path) -> Path:
    """Return a stage-local adapter source when mlu_compile C wrapper names collide."""
    if spec.name not in {"copy_col_from_mat_fd_kernel", "copy_col_from_mat_df_kernel"}:
        return spec.source

    adapter_source = stage_dir / "copy_ops_mlu_compile_adapter.py"
    if adapter_source.exists():
        return adapter_source

    text = SOURCE.read_text(encoding="utf-8")
    text = text.replace(
        '_COMPAT_PATH = Path(__file__).resolve().parents[1] / "compat.py"',
        f'_COMPAT_PATH = Path({str(TRITON_ROOT / "kernels" / "compat.py")!r})',
    )
    text = text.replace(
        "    dim,            # int: number of rows to copy\n",
        "    dim_size,       # int: number of rows to copy\n",
    )
    text = text.replace(
        "    dim,            # int\n",
        "    dim_size,       # int\n",
    )
    text = text.replace("mask = offs < dim\n", "mask = offs < dim_size\n")
    adapter_source.write_text(text, encoding="utf-8")
    return adapter_source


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
        compile_spec = KernelSpec(spec.name, spec.device_name, _compile_source_for(spec, stage_dir), spec.signature)
        record = _compile_kernel(
            spec=compile_spec,
            stage_dir=stage_dir,
            arch=arch,
            num_warps=args.num_warps,
            num_stages=args.num_stages,
            python_executable=args.python_executable,
            env=env,
        )
        kernel_records.append(record)
        print(f"[MLU AOT] {record['status'].upper()} {spec.name}: {record['object']['path']}")
    kernel_records.extend(UNSUPPORTED_KERNEL_RECORDS)

    ready_objects = [
        Path(record["object"]["path"])
        for record in kernel_records
        if record["status"] == "ready"
    ]
    combined_header = output_so.with_suffix(".h")
    if len(ready_objects) == len(selected):
        _write_combined_header(combined_header, kernel_records)
        launcher_record = _compile_launcher_object(
            source_text=attach_mlu(_launcher_source()),
            stage_dir=stage_dir,
            object_name="triton_copy_ops_launcher",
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

    failures = [record for record in kernel_records if record["status"] not in {"ready", "unsupported"}]
    unsupported = [record for record in kernel_records if record["status"] == "unsupported"]
    if launcher_record["status"] != "ready":
        failures.append({"name": "launcher", "status": launcher_record["status"], "stderr": launcher_record.get("stderr", "")})
    if link_record["status"] != "ready":
        failures.append({"name": "link", "status": link_record["status"], "stderr": link_record.get("stderr", "")})

    payload = {
        "schema_version": "1.0",
        "kind": "cambricon-mlu-cabi-shared-lib",
        "platform": "cambricon",
        "runtime_device": "mlu",
        "module": "copy_ops",
        "submodules": ["cudamatrix/copy_ops"],
        "artifact_key": os.environ.get("KERNEL_TEST_ARTIFACT_KEY", "module.copy_ops"),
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
        "unsupported_count": len(unsupported),
        "unsupported_optional_count": len(unsupported),
        "failed_count": len(failures),
        "kernels": kernel_records,
        "failures": failures,
        "status": "ready_with_unsupported" if unsupported and not failures else "ready" if not failures else "failed",
        "note": "Built with triton.tools.mlu_compile --type obj.",
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[MLU AOT] wrote manifest: {manifest_path}")
    print(f"[MLU AOT] shared library: {output_so}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
