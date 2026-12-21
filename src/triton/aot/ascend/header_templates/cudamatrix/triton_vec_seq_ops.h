// AUTO-GENERATED -- DO NOT EDIT
// Combined C/C++ header for Triton vec_seq_ops kernels.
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

void triton_vec_set_one_f32_init(void);
void triton_vec_set_one_f32(float* data, int n, CUstream stream);

void triton_sequence_f32_init(void);
void triton_sequence_f32(float* data, int n, float base, CUstream stream);

void triton_splice_f32_init(void);
void triton_splice_f32(float* y, const float* x, const int32_t* off,
                       int out_rows, int out_cols, int out_stride,
                       int in_rows, int in_cols, int in_stride, CUstream stream);

void triton_randomize_f32_init(void);
void triton_randomize_f32(float* y, const float* x, const int32_t* copy_from,
                          int out_rows, int out_cols, int out_stride,
                          int in_rows, int in_cols, int in_stride, CUstream stream);

void triton_vec_apply_ceiling_f32_init(void);
void triton_vec_apply_ceiling_f32(float* v, float ceiling_val, float* count, int dim, CUstream stream);

void triton_vec_apply_floor_f32_init(void);
void triton_vec_apply_floor_f32(float* v, float floor_val, float* count, int dim, CUstream stream);

void triton_add_row_ranges_f32_init(void);
void triton_add_row_ranges_f32(float* data, int rows, int cols, int stride,
                               const float* src, int src_rows, int src_cols, int src_stride,
                               const int32_t* indices, CUstream stream);

void triton_add_to_rows_f32_init(void);
void triton_add_to_rows_f32(float alpha, float* dst, const float* src,
                            const int32_t* reorder,
                            int src_rows, int src_cols, int src_stride, int dst_stride,
                            CUstream stream);

void triton_copy_to_rows_f32_init(void);
/** Simplified: dst treated as contiguous matrix; no NULL row-ptr support */
void triton_copy_to_rows_f32(float* dst, const float* src,
                             int src_rows, int src_cols, int src_stride, int dst_stride,
                             CUstream stream);

void triton_sum_column_ranges_f32_init(void);
void triton_sum_column_ranges_f32(float* data, int rows, int cols, int stride,
                                   const float* src, int src_rows, int src_cols, int src_stride,
                                   const int32_t* indices, CUstream stream);

void triton_apply_mask_f32_init(void);
void triton_apply_mask_f32(float* mat, const int8_t* mask,
                           int mat_rows, int mat_cols, int mat_stride, int mask_stride,
                           CUstream stream);

void triton_equal_element_mask_f32_init(void);
void triton_equal_element_mask_f32(const float* mat1, const float* mat2, float* mask,
                                    int rows, int cols,
                                    int mat1_stride, int mat2_stride, int mask_stride,
                                    CUstream stream);

void triton_mul_rows_f32_init(void);
void triton_mul_rows_f32(float* dst, const float* src, const int32_t* reorder,
                         int dst_rows, int dst_cols, int dst_stride, int src_stride,
                         CUstream stream);

void triton_set_mat_mat_div_mat_f32_init(void);
void triton_set_mat_mat_div_mat_f32(const float* A, const float* B, const float* C, float* dst,
                                     int rows, int cols,
                                     int dst_stride, int a_stride, int b_stride, int c_stride,
                                     CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif

