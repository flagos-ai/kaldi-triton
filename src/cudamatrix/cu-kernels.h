// Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.
#include <cstdlib>
// cudamatrix/cu-kernels.h

// Copyright 2009-2012  Karel Vesely
//                2013  Ehsan Variani
//                2014  Johns Hopkins University (author: Daniel Povey)
//                2013  Hainan Xu
//                2013  Xiaohui Zhang
//           2013-2015  Guoguo Chen
//           2016-2018  Shiyin Kang
//                2019  Yiwen Shao

// See ../../COPYING for clarification regarding multiple authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//  http://www.apache.org/licenses/LICENSE-2.0
//
// THIS CODE IS PROVIDED *AS IS* BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, EITHER EXPRESS OR IMPLIED, INCLUDING WITHOUT LIMITATION ANY IMPLIED
// WARRANTIES OR CONDITIONS OF TITLE, FITNESS FOR A PARTICULAR PURPOSE,
// MERCHANTABLITY OR NON-INFRINGEMENT.
// See the Apache 2 License for the specific language governing permissions and
// limitations under the License.

#ifndef KALDI_CUDAMATRIX_CU_KERNELS_H_
#define KALDI_CUDAMATRIX_CU_KERNELS_H_

#include "cudamatrix/cu-kernel-backend.h"

#if HAVE_CUDA == 1 || HAVE_ACCEL_MUSA == 1

#ifdef __IS_HIP_COMPILE__
#include <hip/hip_runtime_api.h>
#include <roctracer/roctx.h>

#include "hipify.h"
#else
#include <nvtx3/nvToolsExt.h>
#endif

#include "base/kaldi-error.h"
#include "cudamatrix/cu-kernels-ansi.h"

// If the Triton AOT output has been compiled, include its C headers.
#if defined(HAVE_TRITON_ADD_DIAG_VEC_MAT)
#  include "triton/generated/cudamatrix/triton_add_diag_vec_mat.h"
#endif
#if defined(HAVE_TRITON_ELEMENTWISE)
#  include "triton/generated/cudamatrix/triton_elementwise.h"
#endif
#if defined(HAVE_TRITON_SOFTMAX)
#  include "triton/generated/cudamatrix/triton_softmax.h"
#endif
#if defined(HAVE_TRITON_VEC_ROWCOL)
#  include "triton/generated/cudamatrix/triton_vec_rowcol.h"
#endif
#if defined(HAVE_TRITON_REDUCTION)
#  include "triton/generated/cudamatrix/triton_reduction.h"
#endif
#if defined(HAVE_TRITON_ACTIVATION_DIFF)
#  include "triton/generated/cudamatrix/triton_activation_diff.h"
#endif
#if defined(HAVE_TRITON_TRAINING_OPS)
#  include "triton/generated/cudamatrix/triton_training_ops.h"
#endif
#if defined(HAVE_TRITON_TRACE_DIAG)
#  include "triton/generated/cudamatrix/triton_trace_diag.h"
#endif
#if defined(HAVE_TRITON_COPY_OPS)
#  include "triton/generated/cudamatrix/triton_copy_ops.h"
#endif
#if defined(HAVE_TRITON_FUSED_OPS)
#  include "triton/generated/cudamatrix/triton_fused_ops.h"
#endif
#if defined(HAVE_TRITON_VEC_SEQ_OPS)
#  include "triton/generated/cudamatrix/triton_vec_seq_ops.h"
#endif
#if defined(HAVE_TRITON_MAT_COPY_EXT)
#  include "triton/generated/cudamatrix/triton_mat_copy_ext.h"
#endif
#if defined(HAVE_TRITON_REDUCTION_EXT)
#  include "triton/generated/cudamatrix/triton_reduction_ext.h"
#endif
#if defined(HAVE_TRITON_SPARSE_OPS)
#  include "triton/generated/cudamatrix/triton_sparse_ops.h"
#endif
#if defined(HAVE_TRITON_INDEXED_OPS)
#  include "triton/generated/cudamatrix/triton_indexed_ops.h"
#endif
#if defined(HAVE_TRITON_COMPRESS)
#  include "triton/generated/cudamatrix/triton_compress.h"
#endif
#if defined(HAVE_TRITON_GRAD_OPS)
#  include "triton/generated/cudamatrix/triton_grad_ops.h"
#endif
#if defined(HAVE_TRITON_LSTM)
#  include "triton/generated/cudamatrix/triton_lstm.h"
#endif

// Forward declarations for functions not in cu-kernels-ansi.h
// (referenced only by the cuda_apply_mask wrapper below)
extern "C" {
void cudaF_apply_mask(dim3 Gr, dim3 Bl, float* mat, const char* mask,
                      MatrixDim dmat, MatrixDim dmask);
void cudaD_apply_mask(dim3 Gr, dim3 Bl, double* mat, const char* mask,
                      MatrixDim dmat, MatrixDim dmask);
}  // extern "C"

/*
 * In this file are C++ templated wrappers
 * of the ANSI-C CUDA kernels
 */

namespace kaldi {

class ScopedDispatchNvtxRange {
 public:
  explicit ScopedDispatchNvtxRange(const char *name) { nvtxRangePushA(name); }
  ~ScopedDispatchNvtxRange() { nvtxRangePop(); }
};

inline void cuda_add_row_sum_mat(double* result, const double* mat,
                                 void* scratch, const MatrixDim d,
                                 const double alpha, const double beta) {
  cudaD_add_row_sum_mat(result, mat, scratch, d, alpha, beta);
}
inline void cuda_add_row_sum_mat(float* result, const float* mat,
                                 void* scratch, const MatrixDim d,
                                 const float alpha, const float beta) {
#if defined(HAVE_TRITON_REDUCTION)
  if (kaldi::UseTritonBatchnormBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_add_row_sum_mat_f32(result, mat, alpha, beta,
                               d.rows, d.cols, d.stride, CU_STREAM_PER_THREAD);
    return;
  }
#endif
  cudaF_add_row_sum_mat(result, mat, scratch, d, alpha, beta);
}
inline void cuda_add_col_sum_mat(int Gr, int Bl, double* result,
                                 const double* mat, const MatrixDim d,
                                 const double alpha, const double beta) {
  cudaD_add_col_sum_mat(Gr, Bl, result, mat, d, alpha, beta);
}
inline void cuda_add_col_sum_mat(int Gr, int Bl, float* result,
                                 const float* mat, const MatrixDim d,
                                 const float alpha, const float beta) {
#if defined(HAVE_TRITON_REDUCTION)
  if (kaldi::UseTritonBatchnormBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_add_col_sum_mat_f32(result, mat, alpha, beta,
                               d.rows, d.cols, d.stride, CU_STREAM_PER_THREAD);
    return;
  }
#endif
  cudaF_add_col_sum_mat(Gr, Bl, result, mat, d, alpha, beta);
}
inline void cuda_add_cols(dim3 Gr, dim3 Bl, double* dst, const double* src,
                          const MatrixIndexT_cuda* reorder, MatrixDim dst_dim,
                          int src_stride) {
  cudaD_add_cols(Gr, Bl, dst, src, reorder, dst_dim, src_stride);
}
inline void cuda_add_cols(dim3 Gr, dim3 Bl, float* dst, const float* src,
                          const MatrixIndexT_cuda* reorder, MatrixDim dst_dim,
                          int src_stride) {
#if defined(HAVE_TRITON_COPY_OPS)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_add_cols_f32(dst, src, reorder,
                        dst_dim.rows, dst_dim.cols, dst_dim.stride, src_stride,
                        CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_add_cols(Gr, Bl, dst, src, reorder, dst_dim, src_stride);
}
inline void cuda_add_diag_mat_mat_MN(dim3 Gr, dim3 Bl, const double alpha,
                                     const double* M, const int stride_M,
                                     const double* N, const MatrixDim dim_N,
                                     const double beta, double* v) {
  cudaD_add_diag_mat_mat_MN(Gr, Bl, alpha, M, stride_M, N, dim_N, beta, v);
}
inline void cuda_add_diag_mat_mat_MN(dim3 Gr, dim3 Bl, const float alpha,
                                     const float* M, const int stride_M,
                                     const float* N, const MatrixDim dim_N,
                                     const float beta, float* v) {
#if defined(HAVE_TRITON_TRACE_DIAG)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_add_diag_mat_mat_MN_f32(v, M, N, alpha, beta,
                                   dim_N.cols, dim_N.rows,
                                   stride_M, dim_N.stride,
                                   CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_add_diag_mat_mat_MN(Gr, Bl, alpha, M, stride_M, N, dim_N, beta, v);
}
inline void cuda_add_diag_mat_mat_MNT(int Gr, int Bl, const double alpha,
                                      const double* M, const MatrixDim dim_M,
                                      const double* N, const int stride_N,
                                      const double beta, double* v) {
  cudaD_add_diag_mat_mat_MNT(Gr, Bl, alpha, M, dim_M, N, stride_N, beta, v);
}
inline void cuda_add_diag_mat_mat_MNT(int Gr, int Bl, const float alpha,
                                      const float* M, const MatrixDim dim_M,
                                      const float* N, const int stride_N,
                                      const float beta, float* v) {
#if defined(HAVE_TRITON_TRACE_DIAG)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_add_diag_mat_mat_MNT_f32(v, M, N, alpha, beta,
                                    dim_M.rows, dim_M.cols,
                                    dim_M.stride, stride_N,
                                    CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_add_diag_mat_mat_MNT(Gr, Bl, alpha, M, dim_M, N, stride_N, beta, v);
}
inline void cuda_add_diag_mat_mat_MTN(dim3 Gr, dim3 Bl, const double alpha,
                                      const double* M, const int stride_M,
                                      const double* N, const MatrixDim dim_N,
                                      const double beta, double* v,
                                      const int stride_v) {
  cudaD_add_diag_mat_mat_MTN(Gr, Bl, alpha, M, stride_M, N, dim_N, beta, v,
                             stride_v);
}
inline void cuda_add_diag_mat_mat_MTN(dim3 Gr, dim3 Bl, const float alpha,
                                      const float* M, const int stride_M,
                                      const float* N, const MatrixDim dim_N,
                                      const float beta, float* v,
                                      const int stride_v) {
#if defined(HAVE_TRITON_TRACE_DIAG)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_add_diag_mat_mat_MTN_f32(v, M, N, alpha, beta,
                                    dim_N.cols, dim_N.rows,
                                    stride_M, dim_N.stride,
                                    CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_add_diag_mat_mat_MTN(Gr, Bl, alpha, M, stride_M, N, dim_N, beta, v,
                             stride_v);
}
inline void cuda_add_diag_packed(int Gr, int Bl, double* mat, double value,
                                 int dim) {
  cudaD_add_diag_packed(Gr, Bl, mat, value, dim);
}
inline void cuda_add_diag_packed(int Gr, int Bl, float* mat, float value,
                                 int dim) {
#if defined(HAVE_TRITON_TRACE_DIAG)
  if (kaldi::UseTritonBackend()) {
    triton_add_diag_packed_f32(mat, value, dim, nullptr);
    return;
  }
#endif
  cudaF_add_diag_packed(Gr, Bl, mat, value, dim);
}
inline void cuda_add_diag_vec_mat(dim3 Gr, dim3 Bl, double alpha, double *mat,
                                  MatrixDim mat_dim, const double *vec,
                                  const double *mat2, int mat2_row_stride,
                                  int mat2_col_stride, double beta) {
  cudaD_add_diag_vec_mat(Gr, Bl, alpha, mat, mat_dim, vec, mat2,
                         mat2_row_stride, mat2_col_stride, beta);
}
inline void cuda_add_diag_vec_mat(dim3 Gr, dim3 Bl, float alpha, float *mat,
                                  MatrixDim mat_dim, const float *vec,
                                  const float *mat2, int mat2_row_stride,
                                  int mat2_col_stride, float beta) {
#if defined(HAVE_TRITON_ADD_DIAG_VEC_MAT)
  if (kaldi::UseTritonBackend()) {
    // Triton AOT path: bypass CUDA kernel launch, use Triton-compiled PTX.
    // Grid/block dims (Gr, Bl) are ignored -- Triton manages its own launch config.
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_add_diag_vec_mat_f32(mat, mat2, vec, alpha, beta,
                                mat_dim.rows, mat_dim.cols, mat_dim.stride,
                                mat2_row_stride, mat2_col_stride,
                                CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  // Default: native CUDA kernel.
  cudaF_add_diag_vec_mat(Gr, Bl, alpha, mat, mat_dim, vec, mat2,
                         mat2_row_stride, mat2_col_stride, beta);
}
inline void cuda_add(dim3 Gr, dim3 Bl, double *mat, double value, MatrixDim d) {
  cudaD_add(Gr, Bl, mat, value, d);
}
inline void cuda_add(dim3 Gr, dim3 Bl, float *mat, float value, MatrixDim d) {
#if defined(HAVE_TRITON_ELEMENTWISE)
  if (kaldi::UseTritonBackend()) {
    triton_add_scalar_f32(mat, d.rows, d.cols, d.stride, value,
                          CU_STREAM_PER_THREAD);
    return;
  }
#endif
  cudaF_add(Gr, Bl, mat, value, d);
}
inline void cuda_add_mat_blockmat(dim3 Gr, dim3 Bl, double *data, MatrixDim d,
                                  const double *Adata, int A_num_rows,
                                  int A_num_cols, int A_row_stride,
                                  int A_col_stride,
                                  const CuBlockMatrixData *B_cu_data,
                                  int B_num_blocks, double alpha, double beta,
                                  int B_trans) {
  cudaD_add_mat_blockmat(Gr, Bl, data, d, Adata, A_num_rows, A_num_cols,
                         A_row_stride, A_col_stride, B_cu_data, B_num_blocks,
                         alpha, beta, B_trans);
}
inline void cuda_add_mat_blockmat(dim3 Gr, dim3 Bl, float *data, MatrixDim d,
                                  const float *Adata, int A_num_rows,
                                  int A_num_cols, int A_row_stride,
                                  int A_col_stride,
                                  const CuBlockMatrixData *B_cu_data,
                                  int B_num_blocks, float alpha, float beta,
                                  int B_trans) {
#if defined(HAVE_TRITON_MAT_COPY_EXT)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));
    std::vector<CuBlockMatrixData> host_block_data(B_num_blocks);
    CU_SAFE_CALL(cudaMemcpy(host_block_data.data(), B_cu_data,
                            B_num_blocks * sizeof(CuBlockMatrixData),
                            cudaMemcpyDeviceToHost));

    for (int b = 0; b < B_num_blocks; b++) {
      const CuBlockMatrixData &block = host_block_data[b];
      const float *B_data = static_cast<const float*>(block.matrix_data);
      int B_row_offset = block.row_offset;
      int B_col_offset = block.col_offset;
      int B_num_rows = block.matrix_dim.rows;
      int B_num_cols = block.matrix_dim.cols;
      int B_stride = block.matrix_dim.stride;
      float *C_ptr = data + B_col_offset;
      int C_rows = A_num_rows;
      int C_stride = d.stride;
      const float *A_ptr = Adata + B_row_offset * A_col_stride;

      if (B_trans) {
        triton_add_mat_blockmat_trans_f32(C_ptr, A_ptr, B_data,
                                          C_rows, B_num_rows, C_stride,
                                          A_row_stride, A_col_stride,
                                          B_num_cols, B_num_rows, B_stride,
                                          alpha, beta, CU_STREAM_PER_THREAD);
      } else {
        triton_add_mat_blockmat_f32(C_ptr, A_ptr, B_data,
                                    C_rows, B_num_cols, C_stride,
                                    A_row_stride, A_col_stride,
                                    B_num_rows, B_num_cols, B_stride,
                                    alpha, beta, CU_STREAM_PER_THREAD);
      }
    }
    CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));
    return;
  }
#endif
  cudaF_add_mat_blockmat(Gr, Bl, data, d, Adata, A_num_rows, A_num_cols,
                         A_row_stride, A_col_stride, B_cu_data, B_num_blocks,
                         alpha, beta, B_trans);
}
inline void cuda_add_mat_blocks(dim3 Gr, dim3 Bl, double alpha,
                                const double *src, int32_cuda num_row_blocks,
                                int32_cuda num_col_blocks, double *dst,
                                MatrixDim d, int src_stride, int A_trans) {
  cudaD_add_mat_blocks(Gr, Bl, alpha, src, num_row_blocks, num_col_blocks, dst,
                       d, src_stride, A_trans);
}
inline void cuda_add_mat_blocks(dim3 Gr, dim3 Bl, float alpha, const float *src,
                                int32_cuda num_row_blocks,
                                int32_cuda num_col_blocks, float *dst,
                                MatrixDim d, int src_stride, int A_trans) {
#if defined(HAVE_TRITON_MAT_COPY_EXT)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    if (A_trans) {
      triton_add_mat_blocks_trans_f32(dst, src, d.rows, d.cols, d.stride,
                                     src_stride, num_row_blocks, num_col_blocks,
                                     alpha, CU_STREAM_PER_THREAD);
    } else {
      triton_add_mat_blocks_f32(dst, src, d.rows, d.cols, d.stride, src_stride,
                                num_row_blocks, num_col_blocks, alpha,
                                CU_STREAM_PER_THREAD);
    }
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_add_mat_blocks(Gr, Bl, alpha, src, num_row_blocks, num_col_blocks, dst,
                       d, src_stride, A_trans);
}
inline void cuda_add_mat_repeated(dim3 Gr, dim3 Bl, double alpha,
                                  const double *src, MatrixDim src_dim,
                                  double *dst, MatrixDim dst_dim) {
  cudaD_add_mat_repeated(Gr, Bl, alpha, src, src_dim, dst, dst_dim);
}
inline void cuda_add_mat_repeated(dim3 Gr, dim3 Bl, float alpha,
                                  const float *src, MatrixDim src_dim,
                                  float *dst, MatrixDim dst_dim) {
#if defined(HAVE_TRITON_MAT_COPY_EXT)
  if (kaldi::UseTritonBackend()) {
    triton_add_mat_repeated_f32(dst, src,
                                dst_dim.rows, dst_dim.cols, dst_dim.stride,
                                src_dim.rows, src_dim.cols, src_dim.stride,
                                alpha, nullptr);
    return;
  }
#endif
  cudaF_add_mat_repeated(Gr, Bl, alpha, src, src_dim, dst, dst_dim);
}
inline void cuda_add_mat_diag_vec(dim3 Gr, dim3 Bl, double alpha, double *mat,
                                  MatrixDim mat_dim, const double *mat2,
                                  int mat2_row_stride, int mat2_col_stride,
                                  const double *vec, double beta) {
  cudaD_add_mat_diag_vec(Gr, Bl, alpha, mat, mat_dim, mat2, mat2_row_stride,
                         mat2_col_stride, vec, beta);
}
inline void cuda_add_mat_diag_vec(dim3 Gr, dim3 Bl, float alpha, float *mat,
                                  MatrixDim mat_dim, const float *mat2,
                                  int mat2_row_stride, int mat2_col_stride,
                                  const float *vec, float beta) {
#if defined(HAVE_TRITON_VEC_ROWCOL)
  if (kaldi::UseTritonBackend() && mat2_col_stride == 1) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_add_mat_diag_vec_f32(mat, mat2, vec, mat_dim.rows, mat_dim.cols,
                                mat_dim.stride, mat2_row_stride,
                                alpha, beta, CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_add_mat_diag_vec(Gr, Bl, alpha, mat, mat_dim, mat2, mat2_row_stride,
                         mat2_col_stride, vec, beta);
}
inline void cuda_add_mat(dim3 Gr, dim3 Bl, double alpha, const double *src,
                         double *dst, MatrixDim d, int src_stride,
                         int A_trans) {
  cudaD_add_mat(Gr, Bl, alpha, src, dst, d, src_stride, A_trans);
}
inline void cuda_add_mat(dim3 Gr, dim3 Bl, float alpha, const float *src,
                         float *dst, MatrixDim d, int src_stride, int A_trans) {
#if defined(HAVE_TRITON_ELEMENTWISE)
  if (kaldi::UseTritonBackend()) {
    triton_add_mat_f32(dst, src, d.rows, d.cols, d.stride, src_stride,
                       alpha, A_trans, nullptr);
    return;
  }
#endif
#if defined(HAVE_TRITON_MAT_COPY_EXT)
  if (kaldi::UseTritonBackend() && A_trans) {
    triton_add_mat_trans_f32(dst, src, d.rows, d.cols, d.stride, src_stride,
                             alpha, nullptr);
    return;
  }
#endif
  cudaF_add_mat(Gr, Bl, alpha, src, dst, d, src_stride, A_trans);
}
inline void cuda_add_mat_mat_elements(dim3 Gr, dim3 Bl, double *data,
                                      const double *srcA_data,
                                      const double *srcB_data, MatrixDim dim,
                                      int srcA_stride, int srcB_stride,
                                      double alpha, double beta) {
  cudaD_add_mat_mat_elements(Gr, Bl, data, srcA_data, srcB_data, dim,
                             srcA_stride, srcB_stride, alpha, beta);
}
inline void cuda_add_mat_mat_elements(dim3 Gr, dim3 Bl, float *data,
                                      const float *srcA_data,
                                      const float *srcB_data, MatrixDim dim,
                                      int srcA_stride, int srcB_stride,
                                      float alpha, float beta) {
  cudaF_add_mat_mat_elements(Gr, Bl, data, srcA_data, srcB_data, dim,
                             srcA_stride, srcB_stride, alpha, beta);
}
inline void cuda_add_row_ranges(dim3 Gr, dim3 Bl, double *data, MatrixDim dim,
                                const double *src_data, MatrixDim src_dim,
                                const Int32Pair *indexes) {
  cudaD_add_row_ranges(Gr, Bl, data, dim, src_data, src_dim, indexes);
}
inline void cuda_add_row_ranges(dim3 Gr, dim3 Bl, float *data, MatrixDim dim,
                                const float *src_data, MatrixDim src_dim,
                                const Int32Pair *indexes) {
#if defined(HAVE_TRITON_VEC_SEQ_OPS)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_add_row_ranges_f32(data, dim.rows, dim.cols, dim.stride,
                              src_data, src_dim.rows, src_dim.cols, src_dim.stride,
                              reinterpret_cast<const int32_t*>(indexes),
                              CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_add_row_ranges(Gr, Bl, data, dim, src_data, src_dim, indexes);
}
inline void cuda_add_rows(dim3 Gr, dim3 Bl, double alpha, double* dst,
                          const double* const * src, MatrixDim dst_dim) {
  cudaD_add_rows_direct(Gr, Bl, alpha, dst, src, dst_dim);
}
inline void cuda_add_rows(dim3 Gr, dim3 Bl, float alpha, float* dst,
                          const float* const * src, MatrixDim dst_dim) {
  cudaF_add_rows_direct(Gr, Bl, alpha, dst, src, dst_dim);
}
inline void cuda_add_rows(dim3 Gr, dim3 Bl, double alpha, double* dst,
                          const double* src, const MatrixIndexT_cuda* reorder,
                          MatrixDim dst_dim, int src_stride) {
  cudaD_add_rows(Gr, Bl, alpha, dst, src, reorder, dst_dim, src_stride);
}
inline void cuda_add_rows(dim3 Gr, dim3 Bl, float alpha, float* dst,
                          const float* src, const MatrixIndexT_cuda* reorder,
                          MatrixDim dst_dim, int src_stride) {
#if defined(HAVE_TRITON_COPY_OPS)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_add_rows_f32(dst, src, reorder, alpha,
                        dst_dim.rows, dst_dim.cols, dst_dim.stride, src_stride,
                        CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_add_rows(Gr, Bl, alpha, dst, src, reorder, dst_dim, src_stride);
}
inline void cuda_mul_rows(dim3 Gr, dim3 Bl, double* dst,
                          const double* src, const MatrixIndexT_cuda* reorder,
                          MatrixDim dst_dim, int src_stride) {
  cudaD_mul_rows(Gr, Bl, dst, src, reorder, dst_dim, src_stride);
}
inline void cuda_mul_rows(dim3 Gr, dim3 Bl, float* dst,
                          const float* src, const MatrixIndexT_cuda* reorder,
                          MatrixDim dst_dim, int src_stride) {
#if defined(HAVE_TRITON_VEC_SEQ_OPS)
  if (kaldi::UseTritonBackend()) {
    triton_mul_rows_f32(dst, src,
                        reinterpret_cast<const int32_t*>(reorder),
                        dst_dim.rows, dst_dim.cols, dst_dim.stride,
                        src_stride, nullptr);
    return;
  }
#endif
  cudaF_mul_rows(Gr, Bl, dst, src, reorder, dst_dim, src_stride);
}
inline void cuda_add_smat(dim3 Gr, dim3 Bl, double* mat, MatrixDim mat_dim,
                          double alpha, const int* smat_row_ptr,
                          const int* smat_col_idx, const double* smat_val) {
  cudaD_add_smat(Gr, Bl, mat, mat_dim, alpha, smat_row_ptr, smat_col_idx,
                 smat_val);
}
inline void cuda_add_smat(dim3 Gr, dim3 Bl, float* mat, MatrixDim mat_dim,
                          float alpha, const int* smat_row_ptr,
                          const int* smat_col_idx, const float* smat_val) {
  cudaF_add_smat(Gr, Bl, mat, mat_dim, alpha, smat_row_ptr, smat_col_idx,
                 smat_val);
}
inline void cuda_add_smat_trans(dim3 Gr, dim3 Bl, double* mat,
                                MatrixDim mat_dim, double alpha,
                                const int* smat_row_ptr,
                                const int* smat_col_idx,
                                const double* smat_val) {
  cudaD_add_smat_trans(Gr, Bl, mat, mat_dim, alpha, smat_row_ptr, smat_col_idx,
                       smat_val);
}
inline void cuda_add_smat_trans(dim3 Gr, dim3 Bl, float* mat, MatrixDim mat_dim,
                                float alpha, const int* smat_row_ptr,
                                const int* smat_col_idx,
                                const float* smat_val) {
  cudaF_add_smat_trans(Gr, Bl, mat, mat_dim, alpha, smat_row_ptr, smat_col_idx,
                       smat_val);
}
inline void cuda_add_to_rows(dim3 Gr, dim3 Bl, double alpha,
                             double* const * dst, const double* src,
                             MatrixDim src_dim) {
  cudaD_add_to_rows_direct(Gr, Bl, alpha, dst, src, src_dim);
}
inline void cuda_add_to_rows(dim3 Gr, dim3 Bl, float alpha, float* const * dst,
                             const float* src, MatrixDim src_dim) {
  cudaF_add_to_rows_direct(Gr, Bl, alpha, dst, src, src_dim);
}
inline void cuda_add_to_rows(dim3 Gr, dim3 Bl, double alpha,
                             double* dst, const double* src,
                             const MatrixIndexT_cuda* reorder,
                             MatrixDim src_dim, int dst_stride) {
  cudaD_add_to_rows(Gr, Bl, alpha, dst, src, reorder, src_dim, dst_stride);
}
inline void cuda_add_to_rows(dim3 Gr, dim3 Bl, float alpha,
                             float* dst, const float* src,
                             const MatrixIndexT_cuda* reorder,
                             MatrixDim src_dim, int dst_stride) {
#if defined(HAVE_TRITON_VEC_SEQ_OPS)
  if (kaldi::UseTritonBackend()) {
    triton_add_to_rows_f32(alpha, dst, src,
                           reinterpret_cast<const int32_t*>(reorder),
                           src_dim.rows, src_dim.cols, src_dim.stride,
                           dst_stride, nullptr);
    return;
  }
#endif
  cudaF_add_to_rows(Gr, Bl, alpha, dst, src, reorder, src_dim, dst_stride);
}
inline void cuda_add_vec2(dim3 Gr, dim3 Bl, double *mat, const double *vec,
                          const double alpha, int dim) {
  cudaD_add_vec2(Gr, Bl, mat, vec, alpha, dim);
}
inline void cuda_add_vec2(dim3 Gr, dim3 Bl, float *mat, const float *vec,
                          const float alpha, int dim) {
  cudaF_add_vec2(Gr, Bl, mat, vec, alpha, dim);
}
inline void cuda_apply_mask(dim3 Gr, dim3 Bl, double* mat, const char* mask,
                            MatrixDim dmat, MatrixDim dmask) {
  cudaD_apply_mask(Gr, Bl, mat, mask, dmat, dmask);
}
inline void cuda_apply_mask(dim3 Gr, dim3 Bl, float* mat, const char* mask,
                            MatrixDim dmat, MatrixDim dmask) {
#if defined(HAVE_TRITON_VEC_SEQ_OPS)
  if (kaldi::UseTritonBackend()) {
    triton_apply_mask_f32(mat,
                          reinterpret_cast<const int8_t*>(mask),
                          dmat.rows, dmat.cols, dmat.stride, dmask.stride,
                          nullptr);
    return;
  }
#endif
  cudaF_apply_mask(Gr, Bl, mat, mask, dmat, dmask);
}
inline void cuda_add_vec_to_cols(dim3 Gr, dim3 Bl, double alpha,
                                 const double *col, double beta, double *dst,
                                 MatrixDim d) {
  cudaD_add_vec_to_cols(Gr, Bl, alpha, col, beta, dst, d);
}
inline void cuda_add_vec_to_cols(dim3 Gr, dim3 Bl, float alpha,
                                 const float *col, float beta, float *dst,
                                 MatrixDim d) {
#if defined(HAVE_TRITON_VEC_ROWCOL)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_add_vec_to_cols_f32(dst, col, alpha, beta, d.rows, d.cols, d.stride,
                               CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_add_vec_to_cols(Gr, Bl, alpha, col, beta, dst, d);
}
inline void cuda_add_vec_to_rows(dim3 Gr, dim3 Bl, double alpha,
                                 const double *row, double beta, double *dst,
                                 MatrixDim d) {
  cudaD_add_vec_to_rows(Gr, Bl, alpha, row, beta, dst, d);
}
inline void cuda_add_vec_to_rows(dim3 Gr, dim3 Bl, float alpha,
                                 const float *row, float beta, float *dst,
                                 MatrixDim d) {
#if defined(HAVE_TRITON_VEC_ROWCOL)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_add_vec_to_rows_f32(dst, row, alpha, beta, d.rows, d.cols, d.stride,
                               CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_add_vec_to_rows(Gr, Bl, alpha, row, beta, dst, d);
}
inline void cuda_add_vec_vec(int Gr, int Bl, double alpha, double* v,
                             const double* x, const double* y, double beta,
                             int dim) {
  cudaD_add_vec_vec(Gr, Bl, alpha, v, x, y, beta, dim);
}
inline void cuda_add_vec_vec(int Gr, int Bl, float alpha, float* v,
                             const float* x, const float* y, float beta,
                             int dim) {
#if defined(HAVE_TRITON_VEC_ROWCOL)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_add_vec_vec_f32(v, x, y, dim, alpha, beta,
                           CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_add_vec_vec(Gr, Bl, alpha, v, x, y, beta, dim);
}
inline cublasStatus_t cuda_axpy(cublasHandle_t handle, int n, double alpha,
                                const double *x, int incx, double *y,
                                int incy) {
  return cublasDaxpy_v2(handle, n, &alpha, x, incx, y, incy);
}
inline cublasStatus_t cuda_axpy(cublasHandle_t handle, int n, float alpha,
                                const float *x, int incx, float *y, int incy) {
  return cublasSaxpy_v2(handle, n, &alpha, x, incx, y, incy);
}
inline void cuda_block_add_mat_mat(dim3 Gr, dim3 Bl,
                                   CuBlockMatrixData *B_cu_data, int num_blocks,
                                   const double *C_data, int C_num_cols,
                                   int C_row_stride, int C_col_stride,
                                   const double *D_data, int D_row_stride,
                                   int D_col_stride, double alpha,
                                   double beta) {
  cudaD_block_add_mat_mat(Gr, Bl, B_cu_data, num_blocks, C_data, C_num_cols,
                          C_row_stride, C_col_stride, D_data, D_row_stride,
                          D_col_stride, alpha, beta);
}
inline void cuda_block_add_mat_mat(dim3 Gr, dim3 Bl,
                                   CuBlockMatrixData *B_cu_data, int num_blocks,
                                   const float *C_data, int C_num_cols,
                                   int C_row_stride, int C_col_stride,
                                   const float *D_data, int D_row_stride,
                                   int D_col_stride, float alpha, float beta) {
#if defined(HAVE_TRITON_MAT_COPY_EXT)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));
    std::vector<CuBlockMatrixData> host_block_data(num_blocks);
    CU_SAFE_CALL(cudaMemcpy(host_block_data.data(), B_cu_data,
                            num_blocks * sizeof(CuBlockMatrixData),
                            cudaMemcpyDeviceToHost));

    for (int b = 0; b < num_blocks; b++) {
      const CuBlockMatrixData &block = host_block_data[b];
      float *B_data = static_cast<float*>(block.matrix_data);
      int B_row_offset = block.row_offset;
      int B_col_offset = block.col_offset;
      int B_num_rows = block.matrix_dim.rows;
      int B_num_cols = block.matrix_dim.cols;
      int B_stride = block.matrix_dim.stride;
      const float *C_ptr = C_data + B_row_offset * C_row_stride;
      const float *D_ptr = D_data + B_col_offset * D_col_stride;

      triton_block_add_mat_mat_f32(B_data, C_ptr, D_ptr,
                                   B_num_rows, B_num_cols, B_stride,
                                   C_row_stride, C_col_stride,
                                   D_row_stride, D_col_stride,
                                   C_num_cols, alpha, beta,
                                   CU_STREAM_PER_THREAD);
    }
    CU_SAFE_CALL(cudaStreamSynchronize(cudaStreamPerThread));
    return;
  }
#endif
  cudaF_block_add_mat_mat(Gr, Bl, B_cu_data, num_blocks, C_data, C_num_cols,
                          C_row_stride, C_col_stride, D_data, D_row_stride,
                          D_col_stride, alpha, beta);
}
inline void cuda_calc_group_max_deriv(dim3 Gr, dim3 Bl, double *y,
                                      const double *x1, const double *x2,
                                      MatrixDim y_dim, int x1_stride,
                                      int x2_stride, int group_size) {
  cudaD_calc_group_max_deriv(Gr, Bl, y, x1, x2, y_dim, x1_stride, x2_stride,
                             group_size);
}
inline void cuda_calc_group_max_deriv(dim3 Gr, dim3 Bl, float *y,
                                      const float *x1, const float *x2,
                                      MatrixDim y_dim, int x1_stride,
                                      int x2_stride, int group_size) {
#if defined(HAVE_TRITON_ACTIVATION_DIFF)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    // y=deriv, x1=vec, x2=maxv
    // deriv_stride=y_dim.stride, vec_stride=x1_stride, maxv_stride=x2_stride
    triton_calc_group_max_deriv_f32(y, x1, x2,
                                    y_dim.rows, y_dim.cols, group_size,
                                    x1_stride, x2_stride, y_dim.stride,
                                    CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_calc_group_max_deriv(Gr, Bl, y, x1, x2, y_dim, x1_stride, x2_stride,
                             group_size);
}
inline void cuda_comp_obj_deriv(dim3 Gr, dim3 Bl, MatrixElement<double>* x,
                                int32 size, const double* z, MatrixDim d,
                                double* z2, MatrixDim d2, double* t) {
  cudaD_comp_obj_deriv(Gr, Bl, x, size, z, d, z2, d2, t);
}
inline void cuda_comp_obj_deriv(dim3 Gr, dim3 Bl, MatrixElement<float>* x,
                                int32 size, const float* z, MatrixDim d,
                                float* z2, MatrixDim d2, float* t) {
#if defined(HAVE_TRITON_INDEXED_OPS)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    // Triton accumulates t[0]/t[1] with atomics, so the reduction buffer must
    // be zeroed by the caller-side dispatch. The legacy CUDA kernel overwrites
    // both outputs and does not need this initialization step.
    CU_SAFE_CALL(cudaMemsetAsync(t, 0, 2 * sizeof(float), cudaStreamPerThread));
    // MatrixElement<float> = {int32 row, int32 col, float weight} -- layout
    // matches stride-3 int32 flat array (last field bit-compatible as int32).
    triton_comp_obj_deriv_f32(
        reinterpret_cast<const int32_t*>(x), size,
        z, d.rows, d.cols, d.stride,
        z2, d2.rows, d2.cols, d2.stride,
        t, CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_comp_obj_deriv(Gr, Bl, x, size, z, d, z2, d2, t);
}
inline void cuda_copy_col_from_mat_df(int Gr, int Bl, double* v, int col,
                                      const double* mat, MatrixDim dmat,
                                      int dim) {
  cudaD_copy_col_from_mat_df(Gr, Bl, v, col, mat, dmat, dim);
}
inline void cuda_copy_col_from_mat_df(int Gr, int Bl, double* v, int col,
                                      const float* mat, MatrixDim dmat,
                                      int dim) {
#if defined(HAVE_TRITON_COPY_OPS)
  if (kaldi::UseTritonBackend()) {
    triton_copy_col_from_mat_df_f64(v, mat, col, dmat.stride, dim, nullptr);
    return;
  }
#endif
  cudaF_copy_col_from_mat_df(Gr, Bl, v, col, mat, dmat, dim);
}
inline void cuda_copy_col_from_mat_fd(int Gr, int Bl, float* v, int col,
                                      const double* mat, MatrixDim dmat,
                                      int dim) {
  cudaD_copy_col_from_mat_fd(Gr, Bl, v, col, mat, dmat, dim);
}
inline void cuda_copy_col_from_mat_fd(int Gr, int Bl, float* v, int col,
                                      const float* mat, MatrixDim dmat,
                                      int dim) {
#if defined(HAVE_TRITON_COPY_OPS)
  if (kaldi::UseTritonBackend()) {
    triton_copy_col_from_mat_fd_f32(v, mat, col, dmat.stride, dim, nullptr);
    return;
  }
#endif
  cudaF_copy_col_from_mat_fd(Gr, Bl, v, col, mat, dmat, dim);
}
inline void cuda_copy_cols(dim3 Gr, dim3 Bl, double* dst, const double* src,
                           const MatrixIndexT_cuda* reorder, MatrixDim dst_dim,
                           int src_stride) {
  cudaD_copy_cols(Gr, Bl, dst, src, reorder, dst_dim, src_stride);
}
inline void cuda_copy_cols(dim3 Gr, dim3 Bl, float* dst, const float* src,
                           const MatrixIndexT_cuda* reorder, MatrixDim dst_dim,
                           int src_stride) {
#if defined(HAVE_TRITON_COPY_OPS)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_copy_cols_f32(dst, src, reorder,
                         dst_dim.rows, dst_dim.cols, dst_dim.stride, src_stride,
                         CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_copy_cols(Gr, Bl, dst, src, reorder, dst_dim, src_stride);
}
inline void cuda_copy_cols_from_vec(dim3 Gr, dim3 Bl, double *mat_out,
                                    MatrixDim d_out, const double *v_in) {
  cudaD_copy_cols_from_vec(Gr, Bl, mat_out, d_out, v_in);
}
inline void cuda_copy_cols_from_vec(dim3 Gr, dim3 Bl, float *mat_out,
                                    MatrixDim d_out, const float *v_in) {
  cudaF_copy_cols_from_vec(Gr, Bl, mat_out, d_out, v_in);
}
inline void cuda_copy(dim3 Gr, dim3 Bl, double *y, const double *x,
                      const int32_cuda *copy_from, MatrixDim d_out,
                      MatrixDim d_in) {
  cudaD_copy(Gr, Bl, y, x, copy_from, d_out, d_in);
}
inline void cuda_copy(dim3 Gr, dim3 Bl, float *y, const float *x,
                      const int32_cuda *copy_from, MatrixDim d_out,
                      MatrixDim d_in) {
  cudaF_copy(Gr, Bl, y, x, copy_from, d_out, d_in);
}
inline void cuda_copy_from_mat(dim3 Gr, dim3 Bl, double* mat_out,
                               const double* mat_in, MatrixDim d_out,
                               MatrixDim d_in) {
  cuda_copy_from_mat_dd(Gr, Bl, mat_out, mat_in, d_out, d_in);
}
inline void cuda_copy_from_mat(dim3 Gr, dim3 Bl, double* mat_out,
                               const float* mat_in, MatrixDim d_out,
                               MatrixDim d_in) {
  cuda_copy_from_mat_df(Gr, Bl, mat_out, mat_in, d_out, d_in);
}
inline void cuda_copy_from_mat(dim3 Gr, dim3 Bl, float* mat_out,
                               const double* mat_in, MatrixDim d_out,
                               MatrixDim d_in) {
  cuda_copy_from_mat_fd(Gr, Bl, mat_out, mat_in, d_out, d_in);
}
inline void cuda_copy_from_mat(dim3 Gr, dim3 Bl, float* mat_out,
                               const float* mat_in, MatrixDim d_out,
                               MatrixDim d_in) {
#if defined(HAVE_TRITON_MAT_COPY_EXT)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_copy_from_mat_f32(mat_out, mat_in, d_out.rows, d_out.cols,
                             d_out.stride, d_in.stride, CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cuda_copy_from_mat_ff(Gr, Bl, mat_out, mat_in, d_out, d_in);
}
inline void cuda_copy_from_mat_trans(dim3 Gr, dim3 Bl, double* mat_out,
                                     const double* mat_in, MatrixDim d_out,
                                     MatrixDim d_in) {
  cuda_copy_from_mat_dd_trans(Gr, Bl, mat_out, mat_in, d_out, d_in);
}
inline void cuda_copy_from_mat_trans(dim3 Gr, dim3 Bl, double* mat_out,
                                     const float* mat_in, MatrixDim d_out,
                                     MatrixDim d_in) {
  cuda_copy_from_mat_df_trans(Gr, Bl, mat_out, mat_in, d_out, d_in);
}
inline void cuda_copy_from_mat_trans(dim3 Gr, dim3 Bl, float* mat_out,
                                     const double* mat_in, MatrixDim d_out,
                                     MatrixDim d_in) {
  cuda_copy_from_mat_fd_trans(Gr, Bl, mat_out, mat_in, d_out, d_in);
}
inline void cuda_copy_from_mat_trans(dim3 Gr, dim3 Bl, float* mat_out,
                                     const float* mat_in, MatrixDim d_out,
                                     MatrixDim d_in) {
#if defined(HAVE_TRITON_MAT_COPY_EXT)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_copy_from_mat_trans_f32(mat_out, mat_in, d_in.rows, d_in.cols,
                                   d_out.stride, d_in.stride,
                                   CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cuda_copy_from_mat_ff_trans(Gr, Bl, mat_out, mat_in, d_out, d_in);
}
inline void cuda_copy_from_smat(dim3 Gr, dim3 Bl, double* mat,
                                MatrixDim mat_dim, const int* smat_row_ptr,
                                const int* smat_col_idx,
                                const double* smat_val) {
  cuda_copy_from_smat_dd(Gr, Bl, mat, mat_dim, smat_row_ptr, smat_col_idx,
                         smat_val);
}
inline void cuda_copy_from_smat(dim3 Gr, dim3 Bl, double* mat,
                                MatrixDim mat_dim, const int* smat_row_ptr,
                                const int* smat_col_idx,
                                const float* smat_val) {
  cuda_copy_from_smat_df(Gr, Bl, mat, mat_dim, smat_row_ptr, smat_col_idx,
                         smat_val);
}
inline void cuda_copy_from_smat(dim3 Gr, dim3 Bl, float* mat, MatrixDim mat_dim,
                                const int* smat_row_ptr,
                                const int* smat_col_idx,
                                const double* smat_val) {
  cuda_copy_from_smat_fd(Gr, Bl, mat, mat_dim, smat_row_ptr, smat_col_idx,
                         smat_val);
}
inline void cuda_copy_from_smat(dim3 Gr, dim3 Bl, float* mat, MatrixDim mat_dim,
                                const int* smat_row_ptr,
                                const int* smat_col_idx,
                                const float* smat_val) {
  cuda_copy_from_smat_ff(Gr, Bl, mat, mat_dim, smat_row_ptr, smat_col_idx,
                         smat_val);
}
inline void cuda_copy_from_smat_trans(dim3 Gr, dim3 Bl, double* mat,
                                      MatrixDim mat_dim,
                                      const int* smat_row_ptr,
                                      const int* smat_col_idx,
                                      const double* smat_val) {
  cuda_copy_from_smat_dd_trans(Gr, Bl, mat, mat_dim, smat_row_ptr, smat_col_idx,
                               smat_val);
}
inline void cuda_copy_from_smat_trans(dim3 Gr, dim3 Bl, double* mat,
                                      MatrixDim mat_dim,
                                      const int* smat_row_ptr,
                                      const int* smat_col_idx,
                                      const float* smat_val) {
  cuda_copy_from_smat_df_trans(Gr, Bl, mat, mat_dim, smat_row_ptr, smat_col_idx,
                               smat_val);
}
inline void cuda_copy_from_smat_trans(dim3 Gr, dim3 Bl, float* mat,
                                      MatrixDim mat_dim,
                                      const int* smat_row_ptr,
                                      const int* smat_col_idx,
                                      const double* smat_val) {
  cuda_copy_from_smat_fd_trans(Gr, Bl, mat, mat_dim, smat_row_ptr, smat_col_idx,
                               smat_val);
}
inline void cuda_copy_from_smat_trans(dim3 Gr, dim3 Bl, float* mat,
                                      MatrixDim mat_dim,
                                      const int* smat_row_ptr,
                                      const int* smat_col_idx,
                                      const float* smat_val) {
  cuda_copy_from_smat_ff_trans(Gr, Bl, mat, mat_dim, smat_row_ptr, smat_col_idx,
                               smat_val);
}
inline void cuda_copy_from_sp(dim3 Gr, dim3 Bl, const double* x, double* y,
                              MatrixDim d_out) {
  cudaD_copy_from_sp(Gr, Bl, x, y, d_out);
}
inline void cuda_copy_from_sp(dim3 Gr, dim3 Bl, const float* x, float* y,
                              MatrixDim d_out) {
#if defined(HAVE_TRITON_COPY_OPS)
  if (kaldi::UseTritonBackend()) {
    triton_copy_from_sp_f32(x, y, d_out.rows, d_out.cols, d_out.stride, nullptr);
    return;
  }
#endif
  cudaF_copy_from_sp(Gr, Bl, x, y, d_out);
}
inline void cuda_copy_from_tp(dim3 Gr, dim3 Bl, double* A, const double* B,
                              MatrixDim dmat) {
  cudaD_copy_from_tp(Gr, Bl, A, B, dmat);
}
inline void cuda_copy_from_tp(dim3 Gr, dim3 Bl, double* A, const float* B,
                              MatrixDim dmat) {
  cudaDF_copy_from_tp(Gr, Bl, A, B, dmat);
}
inline void cuda_copy_from_tp(dim3 Gr, dim3 Bl, float* A, const double* B,
                              MatrixDim dmat) {
  cudaFD_copy_from_tp(Gr, Bl, A, B, dmat);
}
inline void cuda_copy_from_tp(dim3 Gr, dim3 Bl, float* A, const float* B,
                              MatrixDim dmat) {
#if defined(HAVE_TRITON_COPY_OPS)
  if (kaldi::UseTritonBackend()) {
    triton_copy_from_tp_f32(A, B, dmat.rows, dmat.cols, dmat.stride, nullptr);
    return;
  }
#endif
  cudaF_copy_from_tp(Gr, Bl, A, B, dmat);
}
inline void cuda_copy_from_tp_trans(dim3 Gr, dim3 Bl, double* A,
                                    const double* B, MatrixDim dmat) {
  cudaD_copy_from_tp_trans(Gr, Bl, A, B, dmat);
}
inline void cuda_copy_from_tp_trans(dim3 Gr, dim3 Bl, double* A, const float* B,
                                    MatrixDim dmat) {
  cudaDF_copy_from_tp_trans(Gr, Bl, A, B, dmat);
}
inline void cuda_copy_from_tp_trans(dim3 Gr, dim3 Bl, float* A, const double* B,
                                    MatrixDim dmat) {
  cudaFD_copy_from_tp_trans(Gr, Bl, A, B, dmat);
}
inline void cuda_copy_from_tp_trans(dim3 Gr, dim3 Bl, float* A, const float* B,
                                    MatrixDim dmat) {
#if defined(HAVE_TRITON_COPY_OPS)
  if (kaldi::UseTritonBackend()) {
    triton_copy_from_tp_trans_f32(A, B, dmat.rows, dmat.cols, dmat.stride, nullptr);
    return;
  }
#endif
  cudaF_copy_from_tp_trans(Gr, Bl, A, B, dmat);
}
inline void cuda_copy_low_upp(dim3 Gr, dim3 Bl, double* A, MatrixDim dimA) {
  cudaD_copy_low_upp(Gr, Bl, A, dimA);
}
inline void cuda_copy_low_upp(dim3 Gr, dim3 Bl, float* A, MatrixDim dimA) {
#if defined(HAVE_TRITON_COPY_OPS)
  if (kaldi::UseTritonBackend()) {
    triton_copy_low_upp_f32(A, dimA.rows, dimA.stride, nullptr);
    return;
  }
#endif
  cudaF_copy_low_upp(Gr, Bl, A, dimA);
}
inline void cuda_copy_rows(dim3 Gr, dim3 Bl, double* dst,
                           const double* const * src, MatrixDim dst_dim) {
  cudaD_copy_rows_direct(Gr, Bl, dst, src, dst_dim);
}
inline void cuda_copy_rows(dim3 Gr, dim3 Bl, double* dst, const double* src,
                           const MatrixIndexT_cuda* reorder, MatrixDim dst_dim,
                           int src_stride) {
  cudaD_copy_rows(Gr, Bl, dst, src, reorder, dst_dim, src_stride);
}
inline void cuda_copy_rows(dim3 Gr, dim3 Bl, float* dst,
                           const float* const * src, MatrixDim dst_dim) {
  cudaF_copy_rows_direct(Gr, Bl, dst, src, dst_dim);
}
inline void cuda_copy_rows(dim3 Gr, dim3 Bl, float* dst, const float* src,
                           const MatrixIndexT_cuda* reorder, MatrixDim dst_dim,
                           int src_stride) {
#if defined(HAVE_TRITON_COPY_OPS)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_copy_rows_f32(dst, src, reorder,
                         dst_dim.rows, dst_dim.cols, dst_dim.stride, src_stride,
                         CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_copy_rows(Gr, Bl, dst, src, reorder, dst_dim, src_stride);
}
inline void cuda_copy_rows_from_vec(dim3 Gr, dim3 Bl, double *mat_out,
                                    MatrixDim d_out, const double *v_in) {
  cudaD_copy_rows_from_vec(Gr, Bl, mat_out, d_out, v_in);
}
inline void cuda_copy_rows_from_vec(dim3 Gr, dim3 Bl, float *mat_out,
                                    MatrixDim d_out, const float *v_in) {
#if defined(HAVE_TRITON_COPY_OPS)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_copy_rows_from_vec_f32(mat_out, v_in,
                                  d_out.rows, d_out.cols, d_out.stride,
                                  CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_copy_rows_from_vec(Gr, Bl, mat_out, d_out, v_in);
}
inline void cuda_copy_to_rows(dim3 Gr, dim3 Bl, double* const * dst,
                              const double* src, MatrixDim src_dim) {
  cudaD_copy_to_rows_direct(Gr, Bl, dst, src, src_dim);
}
inline void cuda_copy_to_rows(dim3 Gr, dim3 Bl, float* const * dst,
                              const float* src, MatrixDim src_dim) {
  cudaF_copy_to_rows_direct(Gr, Bl, dst, src, src_dim);
}
inline void cuda_copy_upp_low(dim3 Gr, dim3 Bl, double* A, MatrixDim dimA) {
  cudaD_copy_upp_low(Gr, Bl, A, dimA);
}
inline void cuda_copy_upp_low(dim3 Gr, dim3 Bl, float* A, MatrixDim dimA) {
#if defined(HAVE_TRITON_COPY_OPS)
  if (kaldi::UseTritonBackend()) {
    triton_copy_upp_low_f32(A, dimA.rows, dimA.stride, nullptr);
    return;
  }
#endif
  cudaF_copy_upp_low(Gr, Bl, A, dimA);
}
inline void cuda_diff_group_pnorm(dim3 Gr, dim3 Bl, double *id,
                                  const double *iv, const double *ov,
                                  const double* od, MatrixDim id_dim,
                                  int iv_stride, int ov_stride, int od_stride,
                                  int group_size, double power) {
  cudaD_diff_group_pnorm(Gr, Bl, id, iv, ov, od, id_dim, iv_stride, ov_stride,
                         od_stride, group_size, power);
}
inline void cuda_diff_group_pnorm(dim3 Gr, dim3 Bl, float *id, const float *iv,
                                  const float *ov, const float* od,
                                  MatrixDim id_dim, int iv_stride,
                                  int ov_stride, int od_stride, int group_size,
                                  float power) {
#if defined(HAVE_TRITON_GRAD_OPS)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_diff_group_pnorm_f32(id, iv, ov, od,
                                id_dim.rows, id_dim.cols,
                                id_dim.stride, iv_stride, ov_stride,
                                od_stride, group_size, power,
                                CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_diff_group_pnorm(Gr, Bl, id, iv, ov, od, id_dim, iv_stride, ov_stride,
                         od_stride, group_size, power);
}
inline void cuda_diff_log_softmax(dim3 Gr, dim3 Bl,
                                  const MatrixDim in_deriv_dim,
                                  const double* out_value,
                                  const int out_value_stride,
                                  const double* out_deriv,
                                  const int out_deriv_stride,
                                  double* in_deriv) {
  cudaD_diff_log_softmax(Gr, Bl, in_deriv_dim, out_value, out_value_stride,
                         out_deriv, out_deriv_stride, in_deriv);
}
inline void cuda_diff_log_softmax(dim3 Gr, dim3 Bl,
                                  const MatrixDim in_deriv_dim,
                                  const float* out_value,
                                  const int out_value_stride,
                                  const float* out_deriv,
                                  const int out_deriv_stride, float* in_deriv) {
#if defined(HAVE_TRITON_SOFTMAX)
  if (kaldi::UseTritonBackend()) {
    // outval_stride=out_value_stride, outderiv_stride=out_deriv_stride
    // inderiv_stride=in_deriv_dim.stride
    triton_diff_log_softmax_f32(in_deriv, out_value, out_deriv,
                                in_deriv_dim.rows, in_deriv_dim.cols,
                                out_value_stride, out_deriv_stride,
                                in_deriv_dim.stride,
                                nullptr);
    return;
  }
#endif
  cudaF_diff_log_softmax(Gr, Bl, in_deriv_dim, out_value, out_value_stride,
                         out_deriv, out_deriv_stride, in_deriv);
}
inline void cuda_diff_lstm_nonlinearity(dim3 Gr, dim3 Bl, const int cell_dim,
                                        const int have_dropout_mask,
                                        const int num_rows, const double* input,
                                        const int input_stride,
                                        const double* params,
                                        const int params_stride,
                                        const double* output_deriv,
                                        const int output_deriv_stride,
                                        const double* deriv_sum_in,
                                        const int deriv_sum_in_stride,
                                        const double* self_repair_config,
                                        double count, double* input_deriv,
                                        const int input_deriv_stride,
                                        double* params_deriv,
                                        const int params_deriv_stride,
                                        double* value_sum_out,
                                        const int value_sum_out_stride,
                                        double* deriv_sum_out,
                                        const int deriv_sum_out_stride,
                                        double* self_repair_sum_out,
                                        const int self_repair_sum_out_stride) {
#if defined(HAVE_TRITON_LSTM)
  if (kaldi::UseTritonBackend()) {
    triton_diff_lstm_nonlinearity_f64(
        cell_dim, have_dropout_mask, num_rows,
        input, input_stride,
        params, params_stride,
        output_deriv, output_deriv_stride,
        deriv_sum_in, deriv_sum_in_stride,
        self_repair_config, count,
        input_deriv, input_deriv_stride,
        params_deriv, params_deriv_stride,
        value_sum_out, value_sum_out_stride,
        deriv_sum_out, deriv_sum_out_stride,
        self_repair_sum_out, self_repair_sum_out_stride,
        nullptr);
    return;
  }
#endif
  cudaD_diff_lstm_nonlinearity(Gr, Bl, cell_dim, have_dropout_mask, num_rows,
                               input, input_stride,
                               params, params_stride, output_deriv,
                               output_deriv_stride, deriv_sum_in,
                               deriv_sum_in_stride, self_repair_config, count,
                               input_deriv, input_deriv_stride, params_deriv,
                               params_deriv_stride, value_sum_out,
                               value_sum_out_stride, deriv_sum_out,
                               deriv_sum_out_stride, self_repair_sum_out,
                               self_repair_sum_out_stride);
}
inline void cuda_diff_lstm_nonlinearity(dim3 Gr, dim3 Bl, const int cell_dim,
                                        const int have_dropout_mask,
                                        const int num_rows, const float* input,
                                        const int input_stride,
                                        const float* params,
                                        const int params_stride,
                                        const float* output_deriv,
                                        const int output_deriv_stride,
                                        const double* deriv_sum_in,
                                        const int deriv_sum_in_stride,
                                        const float* self_repair_config,
                                        double count, float* input_deriv,
                                        const int input_deriv_stride,
                                        float* params_deriv,
                                        const int params_deriv_stride,
                                        double* value_sum_out,
                                        const int value_sum_out_stride,
                                        double* deriv_sum_out,
                                        const int deriv_sum_out_stride,
                                        float* self_repair_sum_out,
                                        const int self_repair_sum_out_stride) {
#if defined(HAVE_TRITON_LSTM)
  if (kaldi::UseTritonBackend()) {
    triton_diff_lstm_nonlinearity_f32(
        cell_dim, have_dropout_mask, num_rows,
        input, input_stride,
        params, params_stride,
        output_deriv, output_deriv_stride,
        deriv_sum_in, deriv_sum_in_stride,
        self_repair_config, count,
        input_deriv, input_deriv_stride,
        params_deriv, params_deriv_stride,
        value_sum_out, value_sum_out_stride,
        deriv_sum_out, deriv_sum_out_stride,
        self_repair_sum_out, self_repair_sum_out_stride,
        nullptr);
    return;
  }
#endif
  cudaF_diff_lstm_nonlinearity(Gr, Bl, cell_dim, have_dropout_mask,
                               num_rows, input, input_stride,
                               params, params_stride, output_deriv,
                               output_deriv_stride, deriv_sum_in,
                               deriv_sum_in_stride, self_repair_config, count,
                               input_deriv, input_deriv_stride, params_deriv,
                               params_deriv_stride, value_sum_out,
                               value_sum_out_stride, deriv_sum_out,
                               deriv_sum_out_stride, self_repair_sum_out,
                               self_repair_sum_out_stride);
}
inline void cuda_diff_normalize_per_row(size_t Gr, size_t Bl, double *id,
                                        int id_stride, const double *iv,
                                        MatrixDim iv_dim, const double* od,
                                        int od_stride, double target_rms,
                                        bool add_log_stddev) {
  cudaD_diff_normalize_per_row(Gr, Bl, id, id_stride, iv, iv_dim, od, od_stride,
                               target_rms, add_log_stddev);
}
inline void cuda_diff_normalize_per_row(size_t Gr, size_t Bl, float *id,
                                        int id_stride, const float *iv,
                                        MatrixDim iv_dim, const float* od,
                                        int od_stride, float target_rms,
                                        bool add_log_stddev) {
#if defined(HAVE_TRITON_GRAD_OPS)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    const int32_t in_place = (id == od) ? 1 : 0;
    triton_diff_normalize_per_row_f32(id, iv, od,
                                      iv_dim.rows, iv_dim.cols,
                                      id_stride, iv_dim.stride, od_stride,
                                      target_rms,
                                      static_cast<int32_t>(add_log_stddev),
                                      in_place,
                                      CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_diff_normalize_per_row(Gr, Bl, id, id_stride, iv, iv_dim, od, od_stride,
                               target_rms, add_log_stddev);
}
inline void cuda_diff_parametric_relu(dim3 Gr, dim3 Bl, double *eout,
                                      const double *e, const double *y,
                                      MatrixDim d, int e_stride, int y_stride,
                                      const double *a, const double *b) {
  cudaD_diff_parametric_relu(Gr, Bl, eout, e, y, d, e_stride, y_stride, a, b);
}
inline void cuda_diff_parametric_relu(dim3 Gr, dim3 Bl, float *eout,
                                      const float *e, const float *y,
                                      MatrixDim d, int e_stride, int y_stride,
                                      const float *a, const float *b) {
#if defined(HAVE_TRITON_ACTIVATION_DIFF)
  if (kaldi::UseTritonBackend()) {
    // eout_stride=d.stride, y_stride=y_stride, e_stride=e_stride
    triton_diff_parametric_relu_f32(eout, e, y, a, b,
                                    d.rows, d.cols,
                                    y_stride, e_stride, d.stride,
                                    nullptr);
    return;
  }
#endif
  cudaF_diff_parametric_relu(Gr, Bl, eout, e, y, d, e_stride, y_stride, a, b);
}
inline void cuda_diff_sigmoid(dim3 Gr, dim3 Bl, double *eout, const double *e,
                              const double *y, MatrixDim d, int e_stride,
                              int y_stride) {
  cudaD_diff_sigmoid(Gr, Bl, eout, e, y, d, e_stride, y_stride);
}
inline void cuda_diff_sigmoid(dim3 Gr, dim3 Bl, float *eout, const float *e,
                              const float *y, MatrixDim d, int e_stride,
                              int y_stride) {
#if defined(HAVE_TRITON_ACTIVATION_DIFF)
  if (kaldi::UseTritonBackend()) {
    // eout_stride=d.stride, e_stride=e_stride, y_stride=y_stride
    triton_diff_sigmoid_f32(eout, e, y,
                            d.rows, d.cols,
                            y_stride, e_stride, d.stride,
                            nullptr);
    return;
  }
#endif
  cudaF_diff_sigmoid(Gr, Bl, eout, e, y, d, e_stride, y_stride);
}
inline void cuda_diff_softmax(dim3 Gr, dim3 Bl, double* x, const MatrixDim dim,
                              const double* value, const int value_stride,
                              const double* diff, const int diff_stride) {
  cudaD_diff_softmax(Gr, Bl, x, dim, value, value_stride, diff, diff_stride);
}
inline void cuda_diff_softmax(dim3 Gr, dim3 Bl, float* x, const MatrixDim dim,
                              const float* value, const int value_stride,
                              const float* diff, const int diff_stride) {
#if defined(HAVE_TRITON_SOFTMAX)
  if (kaldi::UseTritonBackend()) {
    // out=x, value=value, diff=diff
    // val_stride=value_stride, diff_stride=diff_stride, out_stride=dim.stride
    triton_diff_softmax_f32(x, value, diff,
                            dim.rows, dim.cols,
                            value_stride, diff_stride, dim.stride,
                            nullptr);
    return;
  }
#endif
  cudaF_diff_softmax(Gr, Bl, x, dim, value, value_stride, diff, diff_stride);
}
inline void cuda_diff_tanh(dim3 Gr, dim3 Bl, double *eout, const double *e,
                           const double *y, MatrixDim d, int e_stride,
                           int y_stride) {
  cudaD_diff_tanh(Gr, Bl, eout, e, y, d, e_stride, y_stride);
}
inline void cuda_diff_tanh(dim3 Gr, dim3 Bl, float *eout, const float *e,
                           const float *y, MatrixDim d, int e_stride,
                           int y_stride) {
#if defined(HAVE_TRITON_ACTIVATION_DIFF)
  if (kaldi::UseTritonBackend()) {
    // eout_stride=d.stride, e_stride=e_stride, y_stride=y_stride
    triton_diff_tanh_f32(eout, e, y,
                         d.rows, d.cols,
                         y_stride, e_stride, d.stride,
                         nullptr);
    return;
  }
#endif
  cudaF_diff_tanh(Gr, Bl, eout, e, y, d, e_stride, y_stride);
}
inline void cuda_ensure_nonzero(dim3 Gr, dim3 Bl, const double *x, MatrixDim d,
                                double epsilon, int y_stride, double *y) {
  cudaD_ensure_nonzero(Gr, Bl, x, d, epsilon, y_stride, y);
}
inline void cuda_ensure_nonzero(dim3 Gr, dim3 Bl, const float *x, MatrixDim d,
                                float epsilon, int y_stride, float *y) {
#if defined(HAVE_TRITON_ELEMENTWISE)
  if (kaldi::UseTritonBackend()) {
    triton_ensure_nonzero_f32(y, x, d.rows, d.cols, y_stride, d.stride,
                              epsilon, CU_STREAM_PER_THREAD);
    return;
  }
#endif
  cudaF_ensure_nonzero(Gr, Bl, x, d, epsilon, y_stride, y);
}
inline void cuda_diff_xent(dim3 Gr, dim3 Bl, const int32_cuda *vec_tgt,
                           double *mat_net_out, double *vec_log_post,
                           MatrixDim d) {
  cudaD_diff_xent(Gr, Bl, vec_tgt, mat_net_out, vec_log_post, d);
}
inline void cuda_diff_xent(dim3 Gr, dim3 Bl, const int32_cuda *vec_tgt,
                           float *mat_net_out, float *vec_log_post,
                           MatrixDim d) {
#if defined(HAVE_TRITON_ACTIVATION_DIFF)
  if (kaldi::UseTritonBackend()) {
    triton_diff_xent_f32(vec_log_post, mat_net_out,
                         reinterpret_cast<const int32_t*>(vec_tgt),
                         d.rows, d.cols, d.stride,
                         nullptr);
    return;
  }
#endif
  cudaF_diff_xent(Gr, Bl, vec_tgt, mat_net_out, vec_log_post, d);
}
inline void cuda_div_elements(dim3 Gr, dim3 Bl, double *mat, const double *A,
                              MatrixDim dst_d, int src_stride) {
  cudaD_div_elements(Gr, Bl, mat, A, dst_d, src_stride);
}
inline void cuda_div_elements(dim3 Gr, dim3 Bl, float *mat, const float *A,
                              MatrixDim dst_d, int src_stride) {
#if defined(HAVE_TRITON_ELEMENTWISE)
  if (kaldi::UseTritonBackend()) {
    triton_div_elements_f32(mat, A, dst_d.rows, dst_d.cols,
                            dst_d.stride, src_stride, CU_STREAM_PER_THREAD);
    return;
  }
#endif
  cudaF_div_elements(Gr, Bl, mat, A, dst_d, src_stride);
}
inline void cuda_div_rows_vec(dim3 Gr, dim3 Bl, double *mat,
                              const double *vec_div, MatrixDim d) {
  cudaD_div_rows_vec(Gr, Bl, mat, vec_div, d);
}
inline void cuda_div_rows_vec(dim3 Gr, dim3 Bl, float *mat,
                              const float *vec_div, MatrixDim d) {
#if defined(HAVE_TRITON_VEC_ROWCOL)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_div_rows_vec_f32(mat, vec_div, d.rows, d.cols, d.stride,
                            CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_div_rows_vec(Gr, Bl, mat, vec_div, d);
}
inline void cuda_equal_element_mask(dim3 Gr, dim3 Bl, const double *mat1,
                                    const double *mat2, double *mask,
                                    MatrixDim mat1_dim, int mat2_stride,
                                    int mask_stride) {
  cudaD_equal_element_mask(Gr, Bl, mat1, mat2, mask, mat1_dim, mat2_stride,
                           mask_stride);
}
inline void cuda_equal_element_mask(dim3 Gr, dim3 Bl, const float *mat1,
                                    const float *mat2, float *mask,
                                    MatrixDim mat1_dim, int mat2_stride,
                                    int mask_stride) {
#if defined(HAVE_TRITON_VEC_SEQ_OPS)
  if (kaldi::UseTritonBackend()) {
    triton_equal_element_mask_f32(mat1, mat2, mask,
                                  mat1_dim.rows, mat1_dim.cols,
                                  mat1_dim.stride, mat2_stride, mask_stride,
                                  nullptr);
    return;
  }
#endif
  cudaF_equal_element_mask(Gr, Bl, mat1, mat2, mask, mat1_dim, mat2_stride,
                           mask_stride);
}
inline void cuda_find_row_max_id(dim3 Gr, dim3 Bl, const double *mat,
                                 double *vec_val, int32_cuda *vec_id,
                                 MatrixDim d) {
  cudaD_find_row_max_id(Gr, Bl, mat, vec_val, vec_id, d);
}
inline void cuda_find_row_max_id(dim3 Gr, dim3 Bl, const float *mat,
                                 float *vec_val, int32_cuda *vec_id,
                                 MatrixDim d) {
  cudaF_find_row_max_id(Gr, Bl, mat, vec_val, vec_id, d);
}
inline void cuda_group_max(dim3 Gr, dim3 Bl, double *y, const double *x,
                           MatrixDim d, int src_stride, int group_size) {
  cudaD_group_max(Gr, Bl, y, x, d, src_stride, group_size);
}
inline void cuda_group_max(dim3 Gr, dim3 Bl, float *y, const float *x,
                           MatrixDim d, int src_stride, int group_size) {
#if defined(HAVE_TRITON_ACTIVATION_DIFF)
  if (kaldi::UseTritonBackend() && group_size <= 32) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    // d=output dim: d.rows=rows, d.cols=num_groups, d.stride=y_stride
    // in_cols = d.cols * group_size; x_stride = src_stride
    triton_group_max_f32(y, x,
                         d.rows, d.cols * group_size, group_size,
                         src_stride, d.stride,
                         CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_group_max(Gr, Bl, y, x, d, src_stride, group_size);
}
inline void cuda_group_pnorm(dim3 Gr, dim3 Bl, double *y, const double *x,
                             MatrixDim d, int src_stride, int group_size,
                             double power) {
  cudaD_group_pnorm(Gr, Bl, y, x, d, src_stride, group_size, power);
}
inline void cuda_group_pnorm(dim3 Gr, dim3 Bl, float *y, const float *x,
                             MatrixDim d, int src_stride, int group_size,
                             float power) {
#if defined(HAVE_TRITON_ACTIVATION_DIFF)
  if (kaldi::UseTritonBackend() && group_size <= 32) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    // d=output dim: d.rows=rows, d.cols=num_groups, d.stride=y_stride
    // in_cols = d.cols * group_size; x_stride = src_stride
    triton_group_pnorm_f32(y, x,
                           d.rows, d.cols * group_size, group_size,
                           power, src_stride, d.stride,
                           CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_group_pnorm(Gr, Bl, y, x, d, src_stride, group_size, power);
}
inline void cuda_group_spec_pnorm(dim3 Gr, dim3 Bl, double *y, const double *x,
                                  MatrixDim d, int src_stride, int group_size,
                                  double power) {
  cudaD_group_spec_pnorm(Gr, Bl, y, x, d, src_stride, group_size, power);
}
inline void cuda_group_spec_pnorm(dim3 Gr, dim3 Bl, float* y, const float* x,
                                  MatrixDim d, int src_stride, int group_size,
                                  float power) {
#if defined(HAVE_TRITON_REDUCTION_EXT)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_group_transform_reduce_f32(
        y, x, d.rows, d.cols, src_stride, d.stride, group_size, power,
        CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_group_spec_pnorm(Gr, Bl, y, x, d, src_stride, group_size, power);
}
inline void cuda_heaviside(dim3 Gr, dim3 Bl, double* y, const double* x,
                           MatrixDim d, int src_stride) {
  cudaD_heaviside(Gr, Bl, y, x, d, src_stride);
}
inline void cuda_heaviside(dim3 Gr, dim3 Bl, float* y, const float* x,
                           MatrixDim d, int src_stride) {
#if defined(HAVE_TRITON_ELEMENTWISE)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    ScopedDispatchNvtxRange range("Dispatch::triton_heaviside_f32");
    triton_heaviside_f32(y, x, d.rows, d.cols, d.stride, src_stride,
                         CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_heaviside(Gr, Bl, y, x, d, src_stride);
}
inline void cuda_exp(dim3 Gr, dim3 Bl, double* y, const double* x,
		     MatrixDim d, int src_stride) {
  cudaD_exp(Gr, Bl, y, x, d, src_stride);
}
inline void cuda_exp(dim3 Gr, dim3 Bl, float* y, const float* x,
		     MatrixDim d, int src_stride) {
#if defined(HAVE_TRITON_ELEMENTWISE)
  if (kaldi::UseTritonBackend()) {
    ScopedDispatchNvtxRange range("Dispatch::triton_exp_f32");
    triton_exp_f32(y, x, d.rows, d.cols, d.stride, src_stride,
                   CU_STREAM_PER_THREAD);
    return;
  }
#endif
  cudaF_exp(Gr, Bl, y, x, d, src_stride);
}
inline void cuda_pow(dim3 Gr, dim3 Bl, double* y, const double* x, double power,
		     MatrixDim d, int src_stride) {
  cudaD_pow(Gr, Bl, y, x, power, d, src_stride);
}
inline void cuda_pow(dim3 Gr, dim3 Bl, float* y, const float* x, float power,
		     MatrixDim d, int src_stride) {
#if defined(HAVE_TRITON_ELEMENTWISE)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    ScopedDispatchNvtxRange range("Dispatch::triton_pow_f32");
    triton_pow_f32(y, x, d.rows, d.cols, d.stride, src_stride, power,
                   CU_STREAM_PER_THREAD);
    return;
  }
#endif
  cudaF_pow(Gr, Bl, y, x, power, d, src_stride);
}
inline void cuda_ceiling(dim3 Gr, dim3 Bl, double* y, const double* x, double ceiling_val,
			 MatrixDim dim, int src_stride) {
  cudaD_ceiling(Gr, Bl, y, x, ceiling_val, dim, src_stride);
}
inline void cuda_ceiling(dim3 Gr, dim3 Bl, float* y, const float* x, float ceiling_val,
			 MatrixDim dim, int src_stride) {
#if defined(HAVE_TRITON_ELEMENTWISE)
  if (kaldi::UseTritonBackend()) {
    // y_stride=dim.stride, x_stride=src_stride
    ScopedDispatchNvtxRange range("Dispatch::triton_ceiling_f32");
    triton_ceiling_f32(y, x, dim.rows, dim.cols, dim.stride, src_stride,
                       ceiling_val, CU_STREAM_PER_THREAD);
    return;
  }
#endif
  cudaF_ceiling(Gr, Bl, y, x, ceiling_val, dim, src_stride);
}
inline void cuda_floor(dim3 Gr, dim3 Bl, double* y, const double* x, double floor_val,
		       MatrixDim dim, int src_stride) {
  cudaD_floor(Gr, Bl, y, x, floor_val, dim, src_stride);
}
inline void cuda_floor(dim3 Gr, dim3 Bl, float* y, const float* x, float floor_val,
		       MatrixDim dim, int src_stride) {
#if defined(HAVE_TRITON_ELEMENTWISE)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    ScopedDispatchNvtxRange range("Dispatch::triton_floor_f32");
    triton_floor_f32(y, x, dim.rows, dim.cols, dim.stride, src_stride,
                     floor_val, CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_floor(Gr, Bl, y, x, floor_val, dim, src_stride);
}
inline void cuda_exp_limited(dim3 Gr, dim3 Bl, double* y, const double* x,
			     double lower_limit, double upper_limit, MatrixDim d, int src_stride) {
  cudaD_exp_limited(Gr, Bl, y, x, lower_limit, upper_limit, d, src_stride);
}
inline void cuda_exp_limited(dim3 Gr, dim3 Bl, float* y, const float* x,
			     float lower_limit, float upper_limit, MatrixDim d, int src_stride) {
#if defined(HAVE_TRITON_ELEMENTWISE)
  if (kaldi::UseTritonBackend()) {
    ScopedDispatchNvtxRange range("Dispatch::triton_exp_limited_f32");
    triton_exp_limited_f32(y, x, d.rows, d.cols, d.stride, src_stride,
                           lower_limit, upper_limit, CU_STREAM_PER_THREAD);
    return;
  }
#endif
  cudaF_exp_limited(Gr, Bl, y, x, lower_limit, upper_limit, d, src_stride);
}
inline void cuda_exp_special(dim3 Gr, dim3 Bl, double* y, const double* x,
			     MatrixDim d, int src_stride) {
  cudaD_exp_special(Gr, Bl, y, x, d, src_stride);
}
inline void cuda_exp_special(dim3 Gr, dim3 Bl, float* y, const float* x,
			     MatrixDim d, int src_stride) {
#if defined(HAVE_TRITON_ELEMENTWISE)
  if (kaldi::UseTritonBackend()) {
    ScopedDispatchNvtxRange range("Dispatch::triton_exp_special_f32");
    triton_exp_special_f32(y, x, d.rows, d.cols, d.stride, src_stride,
                           CU_STREAM_PER_THREAD);
    return;
  }
#endif
  cudaF_exp_special(Gr, Bl, y, x, d, src_stride);
}
inline void cuda_log(dim3 Gr, dim3 Bl, double* y, const double* x, MatrixDim d, int src_stride) {
  cudaD_log(Gr, Bl, y, x, d, src_stride);
}
inline void cuda_log(dim3 Gr, dim3 Bl, float* y, const float* x, MatrixDim d, int src_stride) {
#if defined(HAVE_TRITON_ELEMENTWISE)
  if (kaldi::UseTritonBackend()) {
    ScopedDispatchNvtxRange range("Dispatch::triton_log_f32");
    triton_log_f32(y, x, d.rows, d.cols, d.stride, src_stride,
                   CU_STREAM_PER_THREAD);
    return;
  }
#endif
  cudaF_log(Gr, Bl, y, x, d, src_stride);
}
inline void cuda_pow_abs(dim3 Gr, dim3 Bl, double* y, const double* x, double power,
			 bool include_sign, MatrixDim dim, int src_stride) {
  cudaD_pow_abs(Gr, Bl, y, x, power, include_sign, dim, src_stride);
}
inline void cuda_pow_abs(dim3 Gr, dim3 Bl, float* y, const float* x, float power,
			 bool include_sign, MatrixDim dim, int src_stride) {
#if defined(HAVE_TRITON_ELEMENTWISE)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    ScopedDispatchNvtxRange range("Dispatch::triton_pow_abs_f32");
    triton_pow_abs_f32(y, x, dim.rows, dim.cols, dim.stride, src_stride,
                       power, (int)include_sign, CU_STREAM_PER_THREAD);
    return;
  }
#endif
  cudaF_pow_abs(Gr, Bl, y, x, power, include_sign, dim, src_stride);
}
inline void cuda_invert_elements(dim3 Gr, dim3 Bl, double *data, MatrixDim d) {
  cudaD_invert_elements(Gr, Bl, data, d);
}
inline void cuda_invert_elements(dim3 Gr, dim3 Bl, float *data, MatrixDim d) {
#if defined(HAVE_TRITON_ELEMENTWISE)
  if (kaldi::UseTritonBackend()) {
    ScopedDispatchNvtxRange range("Dispatch::triton_invert_elements_f32");
    triton_invert_elements_f32(data, d.rows, d.cols, d.stride,
                               CU_STREAM_PER_THREAD);
    return;
  }
#endif
  cudaF_invert_elements(Gr, Bl, data, d);
}
inline void cuda_log_softmax_reduce(size_t Gr, size_t Bl, double *y,
                                    const double *x, MatrixDim y_dim,
                                    int x_stride) {
  cudaD_log_softmax_reduce(Gr, Bl, y, x, y_dim, x_stride);
}
inline void cuda_log_softmax_reduce(size_t Gr, size_t Bl, float *y,
                                    const float *x, MatrixDim y_dim,
                                    int x_stride) {
#if defined(HAVE_TRITON_SOFTMAX)
  if (kaldi::UseTritonBackend()) {
    // in_stride=x_stride (x input), out_stride=y_dim.stride (y output)
    triton_log_softmax_f32(y, x, y_dim.rows, y_dim.cols, x_stride,
                           y_dim.stride, nullptr);
    return;
  }
#endif
  cudaF_log_softmax_reduce(Gr, Bl, y, x, y_dim, x_stride);
}
inline void cuda_lstm_nonlinearity(dim3 Gr, dim3 Bl, const double* in,
                                   const int in_stride, const double* params,
                                   const int params_stride,
                                   const int out_stride, const int cell_dim,
                                   const int have_dropout_mask,
                                   const int num_rows, double* out) {
#if defined(HAVE_TRITON_LSTM)
  if (kaldi::UseTritonBackend()) {
    triton_lstm_nonlinearity_f64(in, in_stride, params, params_stride,
                                 out_stride, cell_dim, have_dropout_mask,
                                 num_rows, out, nullptr);
    return;
  }
#endif
  cudaD_lstm_nonlinearity(Gr, Bl, in, in_stride, params, params_stride,
                          out_stride, cell_dim, have_dropout_mask,
                          num_rows, out);
}
inline void cuda_lstm_nonlinearity(dim3 Gr, dim3 Bl, const float* in,
                                   const int in_stride, const float* params,
                                   const int params_stride,
                                   const int out_stride, const int cell_dim,
                                   const int have_dropout_mask,
                                   const int num_rows, float* out) {
#if defined(HAVE_TRITON_LSTM)
  if (kaldi::UseTritonBackend()) {
    triton_lstm_nonlinearity_f32(in, in_stride, params, params_stride,
                                 out_stride, cell_dim, have_dropout_mask,
                                 num_rows, out, nullptr);
    return;
  }
#endif
  cudaF_lstm_nonlinearity(Gr, Bl, in, in_stride, params, params_stride,
                          out_stride, cell_dim, have_dropout_mask,
                          num_rows, out);
}
inline void cuda_matrix_add_elements(dim3 Gr, dim3 Bl, double *data,
                                     MatrixDim dim, double alpha,
                                     MatrixElement<double>* x,
                                     int num_elements) {
  cudaD_matrix_add_elements(Gr, Bl, data, dim, alpha, x, num_elements);
}
inline void cuda_matrix_add_elements(dim3 Gr, dim3 Bl, float *data,
                                     MatrixDim dim, float alpha,
                                     MatrixElement<float>* x,
                                     int num_elements) {
#if defined(HAVE_TRITON_INDEXED_OPS)
  if (kaldi::UseTritonBackend()) {
    triton_matrix_add_elements_f32(
        data, dim.rows, dim.cols, dim.stride, alpha,
        reinterpret_cast<const int32_t*>(x), num_elements, nullptr);
    return;
  }
#endif
  cudaF_matrix_add_elements(Gr, Bl, data, dim, alpha, x, num_elements);
}
inline void cuda_matrix_add_indexed_values(dim3 Gr, dim3 Bl, MatrixDim dim,
                                           double alpha,
                                           const Int32Pair* indices,
                                           const double* x, int s,
                                           double* data) {
  cudaD_matrix_add_indexed_values(Gr, Bl, dim, alpha, indices, x, s, data);
}
inline void cuda_matrix_add_indexed_values(dim3 Gr, dim3 Bl, MatrixDim dim,
                                           float alpha,
                                           const Int32Pair* indices,
                                           const float* x, int s, float* data) {
#if defined(HAVE_TRITON_INDEXED_OPS)
  if (kaldi::UseTritonBackend()) {
    // Int32Pair = {int32 first, int32 second} -- layout matches stride-2 int32.
    triton_matrix_add_indexed_values_f32(
        dim.rows, dim.cols, dim.stride, alpha,
        reinterpret_cast<const int32_t*>(indices), x, s, data, nullptr);
    return;
  }
#endif
  cudaF_matrix_add_indexed_values(Gr, Bl, dim, alpha, indices, x, s, data);
}
inline void cuda_matrix_add_to_elements(dim3 Gr, dim3 Bl, double alpha,
                                        double* mat, MatrixDim dim,
                                        const MatrixIndexT_cuda* elements) {
  cudaD_matrix_add_to_elements(Gr, Bl, alpha, mat, dim, elements);
}
inline void cuda_matrix_add_to_elements(dim3 Gr, dim3 Bl, float alpha,
                                        float* mat, MatrixDim dim,
                                        const MatrixIndexT_cuda* elements) {
#if defined(HAVE_TRITON_INDEXED_OPS)
  if (kaldi::UseTritonBackend()) {
    // MatrixIndexT_cuda = int32_t
    triton_matrix_add_to_elements_f32(
        alpha, mat, dim.rows, dim.cols, dim.stride,
        reinterpret_cast<const int32_t*>(elements), nullptr);
    return;
  }
#endif
  cudaF_matrix_add_to_elements(Gr, Bl, alpha, mat, dim, elements);
}
inline void cuda_matrix_lookup(dim3 Gr, dim3 Bl, const double *data,
                               MatrixDim dim, const Int32Pair *indices,
                               int indices_size, double *output) {
  cudaD_matrix_lookup(Gr, Bl, data, dim, indices, indices_size, output);
}
inline void cuda_matrix_lookup(dim3 Gr, dim3 Bl, const float *data,
                               MatrixDim dim, const Int32Pair *indices,
                               int indices_size, float *output) {
#if defined(HAVE_TRITON_INDEXED_OPS)
  if (kaldi::UseTritonBackend()) {
    // Int32Pair = {int32 first, int32 second} -- layout matches stride-2 int32.
    triton_matrix_lookup_f32(
        data, dim.rows, dim.cols, dim.stride,
        reinterpret_cast<const int32_t*>(indices), indices_size,
        output, nullptr);
    return;
  }
#endif
  cudaF_matrix_lookup(Gr, Bl, data, dim, indices, indices_size, output);
}
inline void cuda_vector_copy_elements(dim3 Gr, dim3 Bl, double *data, int dim,
                                      const double *src_mat, int mat_stride,
                                      bool transpose,
                                      const MatrixIndexT_cuda* elements) {
  cudaD_vector_copy_elements(Gr, Bl, data, dim, src_mat, mat_stride,
                             transpose, elements);
}
inline void cuda_vector_copy_elements(dim3 Gr, dim3 Bl, float *data, int dim,
                                      const float *src_mat, int mat_stride,
                                      bool transpose,
                                      const MatrixIndexT_cuda* elements) {
#if defined(HAVE_TRITON_INDEXED_OPS)
  if (kaldi::UseTritonBackend()) {
    // MatrixIndexT_cuda = int32_t; transpose bool -> int32 (0 or 1)
    triton_vector_copy_elements_f32(
        data, dim, src_mat, mat_stride,
        static_cast<int32_t>(transpose),
        reinterpret_cast<const int32_t*>(elements), nullptr);
    return;
  }
#endif
  cudaF_vector_copy_elements(Gr, Bl, data, dim, src_mat, mat_stride,
                             transpose, elements);
}
inline void cuda_max(dim3 Gr, dim3 Bl, double *mat, const double *A,
                     MatrixDim dst_d, int src_stride) {
  cudaD_max(Gr, Bl, mat, A, dst_d, src_stride);
}
inline void cuda_max(dim3 Gr, dim3 Bl, float *mat, const float *A,
                     MatrixDim dst_d, int src_stride) {
#if defined(HAVE_TRITON_ELEMENTWISE)
  if (kaldi::UseTritonBackend()) {
    triton_max_elements_f32(mat, A, dst_d.rows, dst_d.cols,
                            dst_d.stride, src_stride, CU_STREAM_PER_THREAD);
    return;
  }
#endif
  cudaF_max(Gr, Bl, mat, A, dst_d, src_stride);
}
inline void cuda_max_mat_cols(int Gr, int Bl, double* result, const double* mat,
                              const MatrixDim d) {
  cudaD_max_mat_cols(Gr, Bl, result, mat, d);
}
inline void cuda_max_mat_cols(int Gr, int Bl, float* result, const float* mat,
                              const MatrixDim d) {
#if defined(HAVE_TRITON_REDUCTION)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_max_mat_cols_f32(result, mat, d.rows, d.cols, d.stride,
                            CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_max_mat_cols(Gr, Bl, result, mat, d);
}
inline void cuda_min(dim3 Gr, dim3 Bl, double *mat, const double *other,
                     MatrixDim mat_d, int other_stride) {
  cudaD_min(Gr, Bl, mat, other, mat_d, other_stride);
}
inline void cuda_min(dim3 Gr, dim3 Bl, float *mat, const float *other,
                     MatrixDim mat_d, int other_stride) {
#if defined(HAVE_TRITON_ELEMENTWISE)
  if (kaldi::UseTritonBackend()) {
    triton_min_elements_f32(mat, other, mat_d.rows, mat_d.cols,
                            mat_d.stride, other_stride, CU_STREAM_PER_THREAD);
    return;
  }
#endif
  cudaF_min(Gr, Bl, mat, other, mat_d, other_stride);
}
inline void cuda_min_mat_cols(int Gr, int Bl, double* result, const double* mat,
                              const MatrixDim d) {
  cudaD_min_mat_cols(Gr, Bl, result, mat, d);
}
inline void cuda_min_mat_cols(int Gr, int Bl, float* result, const float* mat,
                              const MatrixDim d) {
#if defined(HAVE_TRITON_REDUCTION)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_min_mat_cols_f32(result, mat, d.rows, d.cols, d.stride,
                            CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_min_mat_cols(Gr, Bl, result, mat, d);
}
inline void cuda_mul_cols_vec(dim3 Gr, dim3 Bl, double *mat,
                              const double *scale, MatrixDim d) {
  cudaD_mul_cols_vec(Gr, Bl, mat, scale, d);
}
inline void cuda_mul_cols_vec(dim3 Gr, dim3 Bl, float *mat, const float *scale,
                              MatrixDim d) {
#if defined(HAVE_TRITON_VEC_ROWCOL)
  if (kaldi::UseTritonBatchnormBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_mul_cols_vec_f32(mat, scale, d.rows, d.cols, d.stride,
                            CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_mul_cols_vec(Gr, Bl, mat, scale, d);
}
inline void cuda_mul_elements(dim3 Gr, dim3 Bl, double *mat, const double *A,
                              MatrixDim dst_d, int src_stride) {
  cudaD_mul_elements(Gr, Bl, mat, A, dst_d, src_stride);
}
inline void cuda_mul_elements(dim3 Gr, dim3 Bl, float *mat, const float *A,
                              MatrixDim dst_d, int src_stride) {
#if defined(HAVE_TRITON_ELEMENTWISE)
  if (kaldi::UseTritonBackend()) {
    triton_mul_elements_f32(mat, A, dst_d.rows, dst_d.cols,
                            dst_d.stride, src_stride, CU_STREAM_PER_THREAD);
    return;
  }
#endif
  cudaF_mul_elements(Gr, Bl, mat, A, dst_d, src_stride);
}
inline void cuda_mul_rows_group_mat(dim3 Gr, dim3 Bl, double *y,
                                    const double *x, MatrixDim d,
                                    int src_stride, int group_size) {
  cudaD_mul_rows_group_mat(Gr, Bl, y, x, d, src_stride, group_size);
}
inline void cuda_mul_rows_group_mat(dim3 Gr, dim3 Bl, float *y, const float *x,
                                    MatrixDim d, int src_stride,
                                    int group_size) {
#if defined(HAVE_TRITON_VEC_ROWCOL)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_mul_rows_group_mat_f32(y, x, d.rows, d.cols, d.stride, src_stride,
                                  group_size, CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_mul_rows_group_mat(Gr, Bl, y, x, d, src_stride, group_size);
}
inline void cuda_mul_rows_vec(dim3 Gr, dim3 Bl, double *mat,
                              const double *scale, MatrixDim d) {
  cudaD_mul_rows_vec(Gr, Bl, mat, scale, d);
}
inline void cuda_mul_rows_vec(dim3 Gr, dim3 Bl, float *mat, const float *scale,
                              MatrixDim d) {
#if defined(HAVE_TRITON_VEC_ROWCOL)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_mul_rows_vec_f32(mat, scale, d.rows, d.cols, d.stride,
                            CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_mul_rows_vec(Gr, Bl, mat, scale, d);
}
inline void cuda_normalize_per_row(size_t Gr, size_t Bl, double *y,
                                   int y_stride, const double *x, MatrixDim x_d,
                                   double target_rms, bool add_log_stddev) {
  cudaD_normalize_per_row(Gr, Bl, y, y_stride, x, x_d, target_rms,
                          add_log_stddev);
}
inline void cuda_normalize_per_row(size_t Gr, size_t Bl, float *y, int y_stride,
                                   const float *x, MatrixDim x_d,
                                   float target_rms, bool add_log_stddev) {
#if defined(HAVE_TRITON_SOFTMAX)
  if (kaldi::UseTritonBatchnormBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_normalize_per_row_f32(y, x,
                                 x_d.rows, x_d.cols,
                                 x_d.stride, y_stride,
                                 target_rms,
                                 static_cast<int>(add_log_stddev),
                                 CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_normalize_per_row(Gr, Bl, y, y_stride, x, x_d, target_rms,
                          add_log_stddev);
}
inline void cuda_one(int Gr, int Bl, double* x, int dim) {
  cudaD_one(Gr, Bl, x, dim);
}
inline void cuda_one(int Gr, int Bl, float* x, int dim) {
#if defined(HAVE_TRITON_VEC_SEQ_OPS)
  if (kaldi::UseTritonBackend()) {
    triton_vec_set_one_f32(x, dim, nullptr);
    return;
  }
#endif
  cudaF_one(Gr, Bl, x, dim);
}
inline void cuda_parametric_relu(dim3 Gr, dim3 Bl, double *y, const double *x,
                                 MatrixDim d, int src_stride, const double *a,
                                 const double *b) {
  cudaD_parametric_relu(Gr, Bl, y, x, d, src_stride, a, b);
}
inline void cuda_parametric_relu(dim3 Gr, dim3 Bl, float *y, const float *x,
                                 MatrixDim d, int src_stride, const float *a,
                                 const float *b) {
#if defined(HAVE_TRITON_ACTIVATION_DIFF)
  if (kaldi::UseTritonBackend()) {
    // x_stride=src_stride, y_stride=d.stride
    triton_parametric_relu_f32(y, x, a, b,
                               d.rows, d.cols,
                               src_stride, d.stride,
                               nullptr);
    return;
  }
#endif
  cudaF_parametric_relu(Gr, Bl, y, x, d, src_stride, a, b);
}
inline void cuda_randomize(dim3 Gr, dim3 Bl, double *y, const double *x,
                           const int32_cuda *copy_from, MatrixDim d_out,
                           MatrixDim d_in) {
  cudaD_randomize(Gr, Bl, y, x, copy_from, d_out, d_in);
}
inline void cuda_randomize(dim3 Gr, dim3 Bl, float *y, const float *x,
                           const int32_cuda *copy_from, MatrixDim d_out,
                           MatrixDim d_in) {
#if defined(HAVE_TRITON_VEC_SEQ_OPS)
  if (kaldi::UseTritonBackend()) {
    triton_randomize_f32(y, x,
                         reinterpret_cast<const int32_t*>(copy_from),
                         d_out.rows, d_out.cols, d_out.stride,
                         d_in.rows, d_in.cols, d_in.stride, nullptr);
    return;
  }
#endif
  cudaF_randomize(Gr, Bl, y, x, copy_from, d_out, d_in);
}
inline void cuda_regularize_l1(dim3 Gr, dim3 Bl, double *wei, double *grad,
                               double l1, double lr, MatrixDim d,
                               int stride_grad) {
  cudaD_regularize_l1(Gr, Bl, wei, grad, l1, lr, d, stride_grad);
}
inline void cuda_regularize_l1(dim3 Gr, dim3 Bl, float *wei, float *grad,
                               float l1, float lr, MatrixDim d,
                               int stride_grad) {
  cudaF_regularize_l1(Gr, Bl, wei, grad, l1, lr, d, stride_grad);
}
inline void cuda_replace_value(int Gr, int Bl, double *v, int dim, double orig,
                               double changed) {
  cudaD_replace_value(Gr, Bl, v, dim, orig, changed);
}
inline void cuda_replace_value(int Gr, int Bl, float *v, int dim, float orig,
                               float changed) {
#if defined(HAVE_TRITON_VEC_ROWCOL)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_replace_value_f32(v, dim, orig, changed, CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_replace_value(Gr, Bl, v, dim, orig, changed);
}
inline cublasStatus_t cuda_scal(cublasHandle_t handle, int n, double alpha,
                                double *x, int incx) {
  return cublasDscal_v2(handle, n, &alpha, x, incx);
}
inline cublasStatus_t cuda_scal(cublasHandle_t handle, int n, float alpha,
                                float *x, int incx) {
  return cublasSscal_v2(handle, n, &alpha, x, incx);
}
inline void cuda_scale_diag_packed(int Gr, int Bl, double* mat, double value,
                                   int dim) {
  cudaD_scale_diag_packed(Gr, Bl, mat, value, dim);
}
inline void cuda_scale_diag_packed(int Gr, int Bl, float* mat, float value,
                                   int dim) {
#if defined(HAVE_TRITON_TRACE_DIAG)
  if (kaldi::UseTritonBackend()) {
    triton_scale_diag_packed_f32(mat, value, dim, nullptr);
    return;
  }
#endif
  cudaF_scale_diag_packed(Gr, Bl, mat, value, dim);
}
inline void cuda_scale(dim3 Gr, dim3 Bl, double *mat, double value,
                       MatrixDim d) {
  cudaD_scale(Gr, Bl, mat, value, d);
}
inline void cuda_scale(dim3 Gr, dim3 Bl, float *mat, float value, MatrixDim d) {
#if defined(HAVE_TRITON_ELEMENTWISE)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_scale_f32(mat, d.rows, d.cols, d.stride, value,
                     CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_scale(Gr, Bl, mat, value, d);
}
inline void cuda_select_rows(dim3 Gr, dim3 Bl, const int* out_row_ptr,
                             int* out_col_idx, double* out_val,
                             const int* row_indexes,
                             const int num_selected_rows, const int* in_row_ptr,
                             const int* in_col_idx, const double* in_val) {
  cudaD_select_rows(Gr, Bl, out_row_ptr, out_col_idx, out_val, row_indexes,
                    num_selected_rows, in_row_ptr, in_col_idx, in_val);
}
inline void cuda_select_rows(dim3 Gr, dim3 Bl, const int* out_row_ptr,
                             int* out_col_idx, float* out_val,
                             const int* row_indexes,
                             const int num_selected_rows, const int* in_row_ptr,
                             const int* in_col_idx, const float* in_val) {
  cudaF_select_rows(Gr, Bl, out_row_ptr, out_col_idx, out_val, row_indexes,
                    num_selected_rows, in_row_ptr, in_col_idx, in_val);
}
inline void cuda_set_bias_params(int Gr, int Bl, double* v, const double* a,
                                 double param_1, double param_2, double param_3,
                                 int* flag, int dim) {
  cudaD_set_bias_params(Gr, Bl, v, a, param_1, param_2, param_3, flag, dim);
}
inline void cuda_set_bias_params(int Gr, int Bl, float* v, const float* a,
                                 float param_1, float param_2, float param_3,
                                 int* flag, int dim) {
  cudaF_set_bias_params(Gr, Bl, v, a, param_1, param_2, param_3, flag, dim);
}
inline void cuda_set_const(dim3 Gr, dim3 Bl, double *mat, double value,
                           MatrixDim d) {
  cudaD_set_const(Gr, Bl, mat, value, d);
}
inline void cuda_set_const(dim3 Gr, dim3 Bl, float *mat, float value,
                           MatrixDim d) {
#if defined(HAVE_TRITON_ELEMENTWISE)
  if (kaldi::UseTritonBackend()) {
    triton_set_const_f32(mat, d.rows, d.cols, d.stride, value,
                         CU_STREAM_PER_THREAD);
    return;
  }
#endif
  cudaF_set_const(Gr, Bl, mat, value, d);
}
inline void cuda_set_diag(int Gr, int Bl, double* mat, double value,
                          MatrixDim d) {
  cudaD_set_diag(Gr, Bl, mat, value, d);
}
inline void cuda_set_diag(int Gr, int Bl, float* mat, float value,
                          MatrixDim d) {
#if defined(HAVE_TRITON_TRACE_DIAG)
  if (kaldi::UseTritonBackend()) {
    triton_set_diag_f32(mat, value, d.rows, d.cols, d.stride, nullptr);
    return;
  }
#endif
  cudaF_set_diag(Gr, Bl, mat, value, d);
}
inline void cuda_set_diag_packed(int Gr, int Bl, double* mat, double value,
                                 int dim) {
  cudaD_set_diag_packed(Gr, Bl, mat, value, dim);
}
inline void cuda_set_diag_packed(int Gr, int Bl, float* mat, float value,
                                 int dim) {
#if defined(HAVE_TRITON_TRACE_DIAG)
  if (kaldi::UseTritonBackend()) {
    triton_set_diag_packed_f32(mat, value, dim, nullptr);
    return;
  }
#endif
  cudaF_set_diag_packed(Gr, Bl, mat, value, dim);
}
inline void cuda_set_mat_mat_div_mat(dim3 Gr, dim3 Bl, const double *A,
                                     const double *B, const double *C,
                                     double *dst, MatrixDim d, int stride_a,
                                     int stride_b, int stride_c) {
  cudaD_set_mat_mat_div_mat(Gr, Bl, A, B, C, dst, d, stride_a, stride_b,
                            stride_c);
}
inline void cuda_set_mat_mat_div_mat(dim3 Gr, dim3 Bl, const float *A,
                                     const float *B, const float *C, float *dst,
                                     MatrixDim d, int stride_a, int stride_b,
                                     int stride_c) {

#if defined(HAVE_TRITON_VEC_SEQ_OPS)
  if (kaldi::UseTritonBackend()) {
    triton_set_mat_mat_div_mat_f32(A, B, C, dst,
                                   d.rows, d.cols, d.stride,
                                   stride_a, stride_b, stride_c, nullptr);
    return;
  }
#endif
  cudaF_set_mat_mat_div_mat(Gr, Bl, A, B, C, dst, d, stride_a, stride_b,
                            stride_c);
}
inline void cuda_set_zero_above_diag(dim3 Gr, dim3 Bl, double* mat,
                                     MatrixDim d) {
  cudaD_set_zero_above_diag(Gr, Bl, mat, d);
}
inline void cuda_set_zero_above_diag(dim3 Gr, dim3 Bl, float* mat,
                                     MatrixDim d) {
#if defined(HAVE_TRITON_COPY_OPS)
  if (kaldi::UseTritonBackend()) {
    triton_set_zero_above_diag_f32(mat, d.rows, d.cols, d.stride, nullptr);
    return;
  }
#endif
  cudaF_set_zero_above_diag(Gr, Bl, mat, d);
}
inline void cuda_sequence(dim3 Gr, dim3 Bl, int32_cuda* data, int length,
                          int32_cuda base) {
  cuda_int32_sequence(Gr, Bl, data, length, base);
}
inline void cuda_sequence(dim3 Gr, dim3 Bl, float* data, int length, float base) {
#if defined(HAVE_TRITON_VEC_SEQ_OPS)
  if (kaldi::UseTritonBackend()) {
    triton_sequence_f32(data, length, base, nullptr);
    return;
  }
#endif
  cuda_float_sequence(Gr, Bl, data, length, base);
}
inline void cuda_sigmoid(dim3 Gr, dim3 Bl, double *y, const double *x,
                         MatrixDim d, int src_stride) {
  cudaD_sigmoid(Gr, Bl, y, x, d, src_stride);
}
inline void cuda_sigmoid(dim3 Gr, dim3 Bl, float *y, const float *x,
                         MatrixDim d, int src_stride) {
#if defined(HAVE_TRITON_ELEMENTWISE)
  if (kaldi::UseTritonBackend()) {
    ScopedDispatchNvtxRange range("Dispatch::triton_sigmoid_f32");
    triton_sigmoid_f32(y, x, d.rows, d.cols, d.stride, src_stride,
                       CU_STREAM_PER_THREAD);
    return;
  }
#endif
  cudaF_sigmoid(Gr, Bl, y, x, d, src_stride);
}
inline void cuda_soft_hinge(dim3 Gr, dim3 Bl, double *y, const double *x,
                            MatrixDim d, int src_stride) {
  cudaD_soft_hinge(Gr, Bl, y, x, d, src_stride);
}
inline void cuda_soft_hinge(dim3 Gr, dim3 Bl, float *y, const float *x,
                            MatrixDim d, int src_stride) {
#if defined(HAVE_TRITON_ELEMENTWISE)
  if (kaldi::UseTritonBackend()) {
    ScopedDispatchNvtxRange range("Dispatch::triton_soft_hinge_f32");
    triton_soft_hinge_f32(y, x, d.rows, d.cols, d.stride, src_stride,
                          CU_STREAM_PER_THREAD);
    return;
  }
#endif
  cudaF_soft_hinge(Gr, Bl, y, x, d, src_stride);
}
inline void cuda_softmax_reduce(size_t Gr, size_t Bl, double *y,
                                const double *x, MatrixDim d, int src_stride) {
  cudaD_softmax_reduce(Gr, Bl, y, x, d, src_stride);
}
inline void cuda_softmax_reduce(size_t Gr, size_t Bl, float *y, const float *x,
                                MatrixDim d, int src_stride) {
#if defined(HAVE_TRITON_SOFTMAX)
  if (kaldi::UseTritonBackend()) {
    // in_stride=src_stride (x), out_stride=d.stride (y)
    triton_softmax_f32(y, x, d.rows, d.cols, src_stride, d.stride, nullptr);
    return;
  }
#endif
  cudaF_softmax_reduce(Gr, Bl, y, x, d, src_stride);
}
inline void cuda_splice(dim3 Gr, dim3 Bl, double *y, const double *x,
                        const int32_cuda *off, MatrixDim d_out,
                        MatrixDim d_in) {
  cudaD_splice(Gr, Bl, y, x, off, d_out, d_in);
}
inline void cuda_splice(dim3 Gr, dim3 Bl, float *y, const float *x,
                        const int32_cuda *off, MatrixDim d_out,
                        MatrixDim d_in) {
#if defined(HAVE_TRITON_VEC_SEQ_OPS)
  if (kaldi::UseTritonBackend()) {
    triton_splice_f32(y, x, reinterpret_cast<const int32_t*>(off),
                      d_out.rows, d_out.cols, d_out.stride,
                      d_in.rows, d_in.cols, d_in.stride, nullptr);
    return;
  }
#endif
  cudaF_splice(Gr, Bl, y, x, off, d_out, d_in);
}
inline void cuda_sum_column_ranges(dim3 Gr, dim3 Bl, double *data,
                                   MatrixDim dim, const double *src_data,
                                   MatrixDim src_dim,
                                   const Int32Pair *indices) {
  cudaD_sum_column_ranges(Gr, Bl, data, dim, src_data, src_dim, indices);
}
inline void cuda_sum_column_ranges(dim3 Gr, dim3 Bl, float *data, MatrixDim dim,
                                   const float *src_data, MatrixDim src_dim,
                                   const Int32Pair *indices) {
#if defined(HAVE_TRITON_VEC_SEQ_OPS)
  if (kaldi::UseTritonBackend()) {
    triton_sum_column_ranges_f32(data, dim.rows, dim.cols, dim.stride,
                                  src_data, src_dim.rows, src_dim.cols,
                                  src_dim.stride,
                                  reinterpret_cast<const int32_t*>(indices),
                                  nullptr);
    return;
  }
#endif
  cudaF_sum_column_ranges(Gr, Bl, data, dim, src_data, src_dim, indices);
}
inline void cuda_sum_mat_cols(int Gr, int Bl, double* result, const double* mat,
                              const MatrixDim d) {
  cudaD_sum_mat_cols(Gr, Bl, result, mat, d);
}
inline void cuda_sum_mat_cols(int Gr, int Bl, float* result, const float* mat,
                              const MatrixDim d) {
#if defined(HAVE_TRITON_REDUCTION)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_sum_mat_cols_f32(result, mat, d.rows, d.cols, d.stride,
                            CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_sum_mat_cols(Gr, Bl, result, mat, d);
}
inline void cuda_sy_add_tr2(dim3 Gr, dim3 Bl, double alpha, double beta,
                            const double* T, MatrixDim tdim, double *S,
                            MatrixDim sdim) {
  cudaD_sy_add_tr2(Gr, Bl, alpha, beta, T, tdim, S, sdim);
}
inline void cuda_sy_add_tr2(dim3 Gr, dim3 Bl, float alpha, float beta,
                            const float* T, MatrixDim tdim, float *S,
                            MatrixDim sdim) {
#if defined(HAVE_TRITON_INDEXED_OPS)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_sy_add_tr2_f32(
        alpha, beta,
        T, tdim.rows, tdim.cols, tdim.stride,
        S, sdim.rows, sdim.cols, sdim.stride, CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_sy_add_tr2(Gr, Bl, alpha, beta, T, tdim, S, sdim);
}
inline void cuda_take_lower(dim3 Gr, dim3 Bl, const double* x, double* y,
                            MatrixDim d_in) {
  cudaD_take_lower(Gr, Bl, x, y, d_in);
}
inline void cuda_take_lower(dim3 Gr, dim3 Bl, const float* x, float* y,
                            MatrixDim d_in) {
#if defined(HAVE_TRITON_COPY_OPS)
  if (kaldi::UseTritonBackend()) {
    triton_take_lower_f32(x, y, d_in.rows, d_in.stride, nullptr);
    return;
  }
#endif
  cudaF_take_lower(Gr, Bl, x, y, d_in);
}
inline void cuda_take_mean(dim3 Gr, dim3 Bl, const double* x, double* y,
                           MatrixDim d_in) {
  cudaD_take_mean(Gr, Bl, x, y, d_in);
}
inline void cuda_take_mean(dim3 Gr, dim3 Bl, const float* x, float* y,
                           MatrixDim d_in) {
#if defined(HAVE_TRITON_COPY_OPS)
  if (kaldi::UseTritonBackend()) {
    triton_take_mean_f32(x, y, d_in.rows, d_in.stride, nullptr);
    return;
  }
#endif
  cudaF_take_mean(Gr, Bl, x, y, d_in);
}
inline void cuda_take_upper(dim3 Gr, dim3 Bl, const double* x, double* y,
                            MatrixDim d_in) {
  cudaD_take_upper(Gr, Bl, x, y, d_in);
}
inline void cuda_take_upper(dim3 Gr, dim3 Bl, const float* x, float* y,
                            MatrixDim d_in) {
#if defined(HAVE_TRITON_COPY_OPS)
  if (kaldi::UseTritonBackend()) {
    triton_take_upper_f32(x, y, d_in.rows, d_in.stride, nullptr);
    return;
  }
#endif
  cudaF_take_upper(Gr, Bl, x, y, d_in);
}
inline void cuda_tanh(dim3 Gr, dim3 Bl, double *y, const double *x, MatrixDim d,
                      int src_stride) {
  cudaD_tanh(Gr, Bl, y, x, d, src_stride);
}
inline void cuda_tanh(dim3 Gr, dim3 Bl, float *y, const float *x, MatrixDim d,
                      int src_stride) {
#if defined(HAVE_TRITON_ELEMENTWISE)
  if (kaldi::UseTritonBackend()) {
    ScopedDispatchNvtxRange range("Dispatch::triton_tanh_f32");
    triton_tanh_f32(y, x, d.rows, d.cols, d.stride, src_stride,
                    CU_STREAM_PER_THREAD);
    return;
  }
#endif
  cudaF_tanh(Gr, Bl, y, x, d, src_stride);
}
inline void cuda_trace(int Gr, int Bl, double* mat, double* value, int dim) {
  cudaD_trace(Gr, Bl, mat, value, dim);
}
inline void cuda_trace(int Gr, int Bl, float* mat, float* value, int dim) {
  cudaF_trace(Gr, Bl, mat, value, dim);
}
inline void cuda_trace_mat_mat(dim3 Gr, dim3 Bl, const double* A,
                               const double* B, MatrixDim dA, int B_stride,
                               double* value) {
  cudaD_trace_mat_mat(Gr, Bl, A, B, dA, B_stride, value);
}
inline void cuda_trace_mat_mat(dim3 Gr, dim3 Bl, const float* A, const float* B,
                               MatrixDim dA, int B_stride, float* value) {
#if defined(HAVE_TRITON_TRACE_DIAG)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_trace_mat_mat_f32(value, A, B, dA.rows, dA.cols, dA.stride,
                             B_stride, CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_trace_mat_mat(Gr, Bl, A, B, dA, B_stride, value);
}
inline void cuda_trace_mat_mat_trans(const double* A,
                                     const double* B, MatrixDim dA,
                                     int B_stride, double* value) {
  cudaD_trace_mat_mat_trans(A, B, dA, B_stride, value);
}
inline void cuda_trace_mat_mat_trans(const float* A,
                                     const float* B, MatrixDim dA, int B_stride,
                                     float* value) {
#if defined(HAVE_TRITON_TRACE_DIAG)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    // result (value[0]) must be pre-zeroed by caller; Triton uses atomic_add.
    triton_trace_mat_mat_trans_f32(value, A, B, dA.rows, dA.cols,
                                   dA.stride, B_stride, CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_trace_mat_mat_trans(A, B, dA, B_stride, value);
}
inline void cuda_trace_mat_smat(dim3 Gr, dim3 Bl, const double* mat,
                                MatrixDim mat_dim, const int* smat_row_ptr,
                                const int* smat_col_idx, const double* smat_val,
                                double* trace_vec) {
  cudaD_trace_mat_smat(Gr, Bl, mat, mat_dim, smat_row_ptr, smat_col_idx,
                       smat_val, trace_vec);
}
inline void cuda_trace_mat_smat(dim3 Gr, dim3 Bl, const float* mat,
                                MatrixDim mat_dim, const int* smat_row_ptr,
                                const int* smat_col_idx, const float* smat_val,
                                float* trace_vec) {
  cudaF_trace_mat_smat(Gr, Bl, mat, mat_dim, smat_row_ptr, smat_col_idx,
                       smat_val, trace_vec);
}
inline void cuda_trace_mat_smat_trans(dim3 Gr, dim3 Bl, const double* mat,
                                      MatrixDim mat_dim,
                                      const int* smat_row_ptr,
                                      const int* smat_col_idx,
                                      const double* smat_val,
                                      double* trace_vec) {
  cudaD_trace_mat_smat_trans(Gr, Bl, mat, mat_dim, smat_row_ptr, smat_col_idx,
                             smat_val, trace_vec);
}
inline void cuda_trace_mat_smat_trans(dim3 Gr, dim3 Bl, const float* mat,
                                      MatrixDim mat_dim,
                                      const int* smat_row_ptr,
                                      const int* smat_col_idx,
                                      const float* smat_val, float* trace_vec) {
  cudaF_trace_mat_smat_trans(Gr, Bl, mat, mat_dim, smat_row_ptr, smat_col_idx,
                             smat_val, trace_vec);
}
inline void cuda_vec_apply_ceiling(int Gr, int Bl, double* v, double floor_val,
                                   float* num, int dim) {
  cudaD_vec_apply_ceiling(Gr, Bl, v, floor_val, num, dim);
}
inline void cuda_vec_apply_ceiling(int Gr, int Bl, float* v, float floor_val,
                                   float* num, int dim) {
#if defined(HAVE_TRITON_VEC_SEQ_OPS)
  if (kaldi::UseTritonBackend()) {
    triton_vec_apply_ceiling_f32(v, floor_val, num, dim, nullptr);
    return;
  }
#endif
  cudaF_vec_apply_ceiling(Gr, Bl, v, floor_val, num, dim);
}
inline void cuda_vec_apply_exp(int Gr, int Bl, double* v, int dim) {
  cudaD_vec_apply_exp(Gr, Bl, v, dim);
}
inline void cuda_vec_apply_exp(int Gr, int Bl, float* v, int dim) {
#if defined(HAVE_TRITON_ELEMENTWISE)
  if (kaldi::UseTritonBackend()) {
    ScopedDispatchNvtxRange range("Dispatch::triton_vec_apply_exp_f32");
    triton_vec_apply_exp_f32(v, dim, CU_STREAM_PER_THREAD);
    return;
  }
#endif
  cudaF_vec_apply_exp(Gr, Bl, v, dim);
}
inline void cuda_vec_apply_floor(int Gr, int Bl, double* v, double floor_val,
                                 float* num, int dim) {
  cudaD_vec_apply_floor(Gr, Bl, v, floor_val, num, dim);
}
inline void cuda_vec_apply_floor(int Gr, int Bl, float* v, float floor_val,
                                 float* num, int dim) {
#if defined(HAVE_TRITON_VEC_SEQ_OPS)
  if (kaldi::UseTritonBackend()) {
    triton_vec_apply_floor_f32(v, floor_val, num, dim, nullptr);
    return;
  }
#endif
  cudaF_vec_apply_floor(Gr, Bl, v, floor_val, num, dim);
}
inline void cuda_vec_apply_log(int Gr, int Bl, double* v, double* flag,
                               int dim) {
  cudaD_vec_apply_log(Gr, Bl, v, flag, dim);
}
inline void cuda_vec_apply_log(int Gr, int Bl, float* v, float* flag, int dim) {
#if defined(HAVE_TRITON_ELEMENTWISE)
  if (kaldi::UseTritonBackend()) {
    ScopedDispatchNvtxRange range("Dispatch::triton_vec_apply_log_f32");
    triton_vec_apply_log_f32(v, flag, dim, CU_STREAM_PER_THREAD);
    return;
  }
#endif
  cudaF_vec_apply_log(Gr, Bl, v, flag, dim);
}
inline void cuda_vec_copy_diag_from_packed(int Gr, int Bl, double *dst,
                                           const double *src, int dim) {
  cudaD_vec_copy_diag_from_packed(Gr, Bl, dst, src, dim);
}
inline void cuda_vec_copy_diag_from_packed(int Gr, int Bl, float *dst,
                                           const float *src, int dim) {
#if defined(HAVE_TRITON_TRACE_DIAG)
  if (kaldi::UseTritonBackend()) {
    triton_vec_copy_diag_from_packed_f32(dst, src, dim, nullptr);
    return;
  }
#endif
  cudaF_vec_copy_diag_from_packed(Gr, Bl, dst, src, dim);
}
inline void cuda_vec_max(int Gr, int Bl, const double* v, double* value,
                         int dim, int inc) {
  cudaD_vec_max(Gr, Bl, v, value, dim, inc);
}
inline void cuda_vec_max(int Gr, int Bl, const float* v, float* value, int dim,
                         int inc) {
  cudaF_vec_max(Gr, Bl, v, value, dim, inc);
}
inline void cuda_vec_min(int Gr, int Bl, const double* v, double* value,
                         int dim, int inc) {
  cudaD_vec_min(Gr, Bl, v, value, dim, inc);
}
inline void cuda_vec_min(int Gr, int Bl, const float* v, float* value, int dim,
                         int inc) {
  cudaF_vec_min(Gr, Bl, v, value, dim, inc);
}
inline void cuda_vec_mul_elements(int Gr, int Bl, double* v, const double* a,
                                  int dim) {
  cudaD_vec_mul_elements(Gr, Bl, v, a, dim);
}
inline void cuda_vec_mul_elements(int Gr, int Bl, float* v, const float* a,
                                  int dim) {
#if defined(HAVE_TRITON_VEC_ROWCOL)
  if (kaldi::UseTritonBackend()) {
    std::lock_guard<std::mutex> lock(kaldi::TritonDispatchMutex());
    triton_vec_mul_elements_f32(v, a, dim, CU_STREAM_PER_THREAD);
    kaldi::TritonSynchronizeDeviceOperation();
    return;
  }
#endif
  cudaF_vec_mul_elements(Gr, Bl, v, a, dim);
}
inline void cuda_vec_soft_max(int Gr, int Bl, double* v, int dim) {
  cudaD_vec_soft_max(Gr, Bl, v, dim);
}
inline void cuda_vec_soft_max(int Gr, int Bl, float* v, int dim) {
  cudaF_vec_soft_max(Gr, Bl, v, dim);
}
inline void cuda_vec_sum(int Gr, int Bl, double* v, double* value, int dim,
                         int inc) {
  cudaD_vec_sum(Gr, Bl, v, value, dim, inc);
}
inline void cuda_vec_sum(int Gr, int Bl, float* v, float* value, int dim,
                         int inc) {
  cudaF_vec_sum(Gr, Bl, v, value, dim, inc);
}

// Compresses the matrix in 'src' to 'dest', retaining only zero-one
// information (1 if the value is >0, 0 otherwise)
inline void cuda_mat_compress_sign(dim3 Gr, dim3 Bl, const BaseFloat *src,
                                   MatrixDim dim, uint8 *dest,
                                   int dest_stride) {
#if defined(HAVE_TRITON_COMPRESS)
  if (kaldi::UseTritonBackend()) {
    triton_compress_uint8_sign(src, dim.rows, dim.cols, dim.stride,
                               dest, dest_stride, nullptr);
    return;
  }
#endif
  cuda_compress_uint8_sign(Gr, Bl, src, dim, dest, dest_stride);
}
// this template handles the other types that are not instantiated yet,
// to avoid compilation errors.
template <typename I>
inline void cuda_mat_compress_sign(dim3 Gr, dim3 Bl, const BaseFloat *src,
                                   MatrixDim dim, I *dest,
                                   int dest_stride) {
  KALDI_ERR << "Not implemented for this type.";
}

inline void cuda_mat_compress(dim3 Gr, dim3 Bl, const BaseFloat *src,
                              MatrixDim dim, int16_t *dest,
                              int dest_stride, float inv_scale,
                              bool bounds_check) {
#if defined(HAVE_TRITON_COMPRESS)
  if (kaldi::UseTritonBackend()) {
    if (bounds_check)
      triton_compress_bounds_check_int16(src, dim.rows, dim.cols, dim.stride,
                                         dest, dest_stride, inv_scale, nullptr);
    else
      triton_compress_no_bounds_check_int16(src, dim.rows, dim.cols, dim.stride,
                                            dest, dest_stride, inv_scale, nullptr);
    return;
  }
#endif
  cuda_compress_int16(Gr, Bl, src, dim, dest, dest_stride,
                      inv_scale, bounds_check);
}
inline void cuda_mat_compress(dim3 Gr, dim3 Bl, const BaseFloat *src,
                              MatrixDim dim, uint16_t *dest,
                              int dest_stride, float inv_scale,
                              bool bounds_check) {
#if defined(HAVE_TRITON_COMPRESS)
  if (kaldi::UseTritonBackend()) {
    if (bounds_check)
      triton_compress_bounds_check_uint16(src, dim.rows, dim.cols, dim.stride,
                                          dest, dest_stride, inv_scale, nullptr);
    else
      triton_compress_no_bounds_check_uint16(src, dim.rows, dim.cols, dim.stride,
                                             dest, dest_stride, inv_scale, nullptr);
    return;
  }
#endif
  cuda_compress_uint16(Gr, Bl, src, dim, dest, dest_stride,
                       inv_scale, bounds_check);
}
inline void cuda_mat_compress(dim3 Gr, dim3 Bl, const BaseFloat *src,
                              MatrixDim dim, uint8_t *dest,
                              int dest_stride, float inv_scale,
                              bool bounds_check) {
#if defined(HAVE_TRITON_COMPRESS)
  if (kaldi::UseTritonBackend()) {
    if (bounds_check)
      triton_compress_bounds_check_uint8(src, dim.rows, dim.cols, dim.stride,
                                         dest, dest_stride, inv_scale, nullptr);
    else
      triton_compress_no_bounds_check_uint8(src, dim.rows, dim.cols, dim.stride,
                                            dest, dest_stride, inv_scale, nullptr);
    return;
  }
#endif
  cuda_compress_uint8(Gr, Bl, src, dim, dest, dest_stride,
                      inv_scale, bounds_check);
}
inline void cuda_mat_compress(dim3 Gr, dim3 Bl, const BaseFloat *src,
                              MatrixDim dim, int8_t *dest,
                              int dest_stride, float inv_scale,
                              bool bounds_check) {
#if defined(HAVE_TRITON_COMPRESS)
  if (kaldi::UseTritonBackend()) {
    if (bounds_check)
      triton_compress_bounds_check_int8(src, dim.rows, dim.cols, dim.stride,
                                        dest, dest_stride, inv_scale, nullptr);
    else
      triton_compress_no_bounds_check_int8(src, dim.rows, dim.cols, dim.stride,
                                           dest, dest_stride, inv_scale, nullptr);
    return;
  }
#endif
  cuda_compress_int8(Gr, Bl, src, dim, dest, dest_stride,
                     inv_scale, bounds_check);
}

inline void cuda_mat_uncompress(dim3 Gr, dim3 Bl, BaseFloat *dest,
                                MatrixDim dim, const int8_t *src,
                                int src_stride, float scale) {
#if defined(HAVE_TRITON_COMPRESS)
  if (kaldi::UseTritonBackend()) {
    triton_uncompress_int8(dest, dim.rows, dim.cols, dim.stride,
                           src, src_stride, scale, nullptr);
    return;
  }
#endif
  cuda_uncompress_int8(Gr, Bl, dest, dim, src, src_stride, scale);
}
inline void cuda_mat_uncompress(dim3 Gr, dim3 Bl, BaseFloat *dest,
                                MatrixDim dim, const uint8_t *src,
                                int src_stride, float scale) {
#if defined(HAVE_TRITON_COMPRESS)
  if (kaldi::UseTritonBackend()) {
    triton_uncompress_uint8(dest, dim.rows, dim.cols, dim.stride,
                            src, src_stride, scale, nullptr);
    return;
  }
#endif
  cuda_uncompress_uint8(Gr, Bl, dest, dim, src, src_stride, scale);
}
inline void cuda_mat_uncompress(dim3 Gr, dim3 Bl, BaseFloat *dest,
                                MatrixDim dim, const int16_t *src,
                                int src_stride, float scale) {
#if defined(HAVE_TRITON_COMPRESS)
  if (kaldi::UseTritonBackend()) {
    triton_uncompress_int16(dest, dim.rows, dim.cols, dim.stride,
                            src, src_stride, scale, nullptr);
    return;
  }
#endif
  cuda_uncompress_int16(Gr, Bl, dest, dim, src, src_stride, scale);
}
inline void cuda_mat_uncompress(dim3 Gr, dim3 Bl, BaseFloat *dest,
                                MatrixDim dim, const uint16_t *src,
                                int src_stride, float scale) {
#if defined(HAVE_TRITON_COMPRESS)
  if (kaldi::UseTritonBackend()) {
    triton_uncompress_uint16(dest, dim.rows, dim.cols, dim.stride,
                             src, src_stride, scale, nullptr);
    return;
  }
#endif
  cuda_uncompress_uint16(Gr, Bl, dest, dim, src, src_stride, scale);
}

inline void cuda_mat_copy_range_clamped(
   int32_t row_start, int32_t row_end, int32_t num_cols,
   const double *src, int32_t lds, 
   int32_t clamp_low, int32_t clamp_high,
   double *dst, int32_t ldd) {
  cudaD_mat_copy_range_clamped(row_start, row_end, num_cols,
      src, lds, clamp_low, clamp_high, dst, ldd);
}

inline void cuda_mat_copy_range_clamped(
   int32_t row_start, int32_t row_end, int32_t num_cols,
   const float *src, int32_t lds,
   int32_t clamp_low, int32_t clamp_high,
   float *dst, int32_t ldd) {
#if defined(HAVE_TRITON_MAT_COPY_EXT)
  if (kaldi::UseTritonBackend()) {
    triton_mat_copy_range_clamped_f32(dst, src, row_start, row_end, num_cols,
                                     ldd, lds, clamp_low, clamp_high, nullptr);
    return;
  }
#endif
  cudaF_mat_copy_range_clamped(row_start, row_end, num_cols,
      src, lds, clamp_low, clamp_high, dst, ldd);
}

inline void cuda_batched_copy_mats(int32_t num_mats, int32_t *num_rows,
    int32_t *num_cols, const float **inputs, int32_t *ldi, float **outputs,
    int32_t *ldo) {
#if defined(HAVE_TRITON_MAT_COPY_EXT)
  if (kaldi::UseTritonBackend()) {
    for (int32_t i = 0; i < num_mats; ++i) {
      triton_copy_from_mat_f32(outputs[i], inputs[i],
                               num_rows[i], num_cols[i],
                               ldo[i], ldi[i], nullptr);
    }
    return;
  }
#endif
  cudaF_batched_copy_mats(num_mats, num_rows, num_cols, inputs, ldi,
      outputs, ldo);
}

inline void cuda_batched_copy_mats(int32_t num_mats, int32_t *num_rows,
    int32_t *num_cols, const double **inputs, int32_t *ldi, double **outputs,
    int32_t *ldo) {
  cudaD_batched_copy_mats(num_mats, num_rows, num_cols, inputs, ldi,
      outputs, ldo);
}

// reduction_ext Dispatch wrappers
inline void cuda_frobenius_norm_sq_f32(float* result, const float* mat,
                                       int rows, int cols, int mat_stride) {
#if defined(HAVE_TRITON_REDUCTION_EXT)
  if (kaldi::UseTritonBackend()) {
    triton_frobenius_norm_f32(result, mat, rows, cols, mat_stride, nullptr);
    return;
  }
#endif
  KALDI_ERR << "cuda_frobenius_norm_sq_f32: no CUDA fallback, requires HAVE_TRITON_REDUCTION_EXT";
}

inline void cuda_transform_reduce_mat_cols_f32(float* result, const float* mat,
                                               int rows, int cols, int mat_stride,
                                               float power, int mode) {
#if defined(HAVE_TRITON_REDUCTION_EXT)
  if (kaldi::UseTritonBackend()) {
    triton_transform_reduce_mat_cols_f32(result, mat, rows, cols, mat_stride,
                                         power, nullptr);
    return;
  }
#endif
  KALDI_ERR << "cuda_transform_reduce_mat_cols_f32: no CUDA fallback, requires HAVE_TRITON_REDUCTION_EXT";
}

inline void cuda_transform_reduce_mat_rows_f32(float* result, const float* mat,
                                               int rows, int cols, int mat_stride,
                                               float power, int mode) {
#if defined(HAVE_TRITON_REDUCTION_EXT)
  if (kaldi::UseTritonBackend()) {
    triton_transform_reduce_mat_rows_f32(result, mat, rows, cols, mat_stride,
                                         power, nullptr);
    return;
  }
#endif
  KALDI_ERR << "cuda_transform_reduce_mat_rows_f32: no CUDA fallback, requires HAVE_TRITON_REDUCTION_EXT";
}

inline void cuda_vec_transform_reduce_f32(float* result, const float* vec,
                                          int dim, float power, int mode) {
#if defined(HAVE_TRITON_REDUCTION_EXT)
  if (kaldi::UseTritonBackend()) {
    triton_vec_transform_reduce_f32(result, vec, dim, power, nullptr);
    return;
  }
#endif
  KALDI_ERR << "cuda_vec_transform_reduce_f32: no CUDA fallback, requires HAVE_TRITON_REDUCTION_EXT";
}


} // namespace kaldi

#endif // HAVE_CUDA

#endif
