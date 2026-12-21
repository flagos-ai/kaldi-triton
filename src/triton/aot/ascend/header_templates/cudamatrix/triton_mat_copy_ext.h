// AUTO-GENERATED -- DO NOT EDIT
// Combined C/C++ header for Triton mat_copy_ext kernels.
#pragma once

#if defined(HAVE_CUDA) && HAVE_CUDA == 1 && !defined(__IS_HIP_COMPILE__)
#  include <cuda.h>
#else
#  ifndef CUstream
typedef void* CUstream;
#  endif
#endif
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void triton_copy_from_mat_f32_init(void);
void triton_copy_from_mat_f32(float* dst, const float* src,
                              int rows, int cols,
                              int dst_stride, int src_stride,
                              CUstream stream);

void triton_copy_from_mat_trans_f32_init(void);
void triton_copy_from_mat_trans_f32(float* dst, const float* src,
                                   int src_rows, int src_cols,
                                   int dst_stride, int src_stride,
                                   CUstream stream);

void triton_add_mat_trans_f32_init(void);
void triton_add_mat_trans_f32(float* dst, const float* src,
                             int rows, int cols,
                             int dst_stride, int src_stride,
                             float alpha, CUstream stream);

void triton_add_mat_blocks_f32_init(void);
void triton_add_mat_blocks_f32(float* dst, const float* src,
                              int rows, int cols,
                              int dst_stride, int src_stride,
                              int num_row_blocks, int num_col_blocks,
                              float alpha, CUstream stream);

void triton_add_mat_blocks_trans_f32_init(void);
void triton_add_mat_blocks_trans_f32(float* dst, const float* src,
                                    int rows, int cols,
                                    int dst_stride, int src_stride,
                                    int num_row_blocks, int num_col_blocks,
                                    float alpha, CUstream stream);

void triton_add_mat_repeated_f32_init(void);
void triton_add_mat_repeated_f32(float* dst, const float* src,
                                int dst_rows, int dst_cols, int dst_stride,
                                int src_rows, int src_cols, int src_stride,
                                float alpha, CUstream stream);

void triton_mat_copy_range_clamped_f32_init(void);
void triton_mat_copy_range_clamped_f32(float* dst, const float* src,
                                      int row_start, int row_end, int num_cols,
                                      int dst_stride, int src_stride,
                                      int clamp_low, int clamp_high,
                                      CUstream stream);

void triton_add_mat_blockmat_f32_init(void);
void triton_add_mat_blockmat_f32(float* C, const float* A, const float* B,
                                int C_rows, int C_cols, int C_stride,
                                int A_row_stride, int A_col_stride,
                                int B_rows, int B_cols, int B_stride,
                                float alpha, float beta, CUstream stream);

void triton_add_mat_blockmat_trans_f32_init(void);
void triton_add_mat_blockmat_trans_f32(float* C, const float* A, const float* B,
                                      int C_rows, int C_cols, int C_stride,
                                      int A_row_stride, int A_col_stride,
                                      int B_rows, int B_cols, int B_stride,
                                      float alpha, float beta, CUstream stream);

void triton_block_add_mat_mat_f32_init(void);
void triton_block_add_mat_mat_f32(float* B, const float* C, const float* D,
                                 int B_rows, int B_cols, int B_stride,
                                 int C_row_stride, int C_col_stride,
                                 int D_row_stride, int D_col_stride,
                                 int K, float alpha, float beta, CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif

