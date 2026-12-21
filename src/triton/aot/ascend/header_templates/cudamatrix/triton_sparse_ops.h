// AUTO-GENERATED -- DO NOT EDIT
// Combined C/C++ header for Triton sparse_ops kernels.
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

void triton_copy_from_smat_f32_init(void);
// mat[i,j] = smat_val for each nz (i,j); smat.rows==rows
void triton_copy_from_smat_f32(
    float* mat, int rows, int cols, int stride,
    const int* smat_row_ptr, const int* smat_col_idx,
    const float* smat_val, CUstream stream);

void triton_copy_from_smat_trans_f32_init(void);
// mat[j,i] = smat_val for each nz (i,j); smat_rows==mat.cols, mat_rows==mat.rows
void triton_copy_from_smat_trans_f32(
    float* mat, int smat_rows, int mat_rows, int stride,
    const int* smat_row_ptr, const int* smat_col_idx,
    const float* smat_val, CUstream stream);

void triton_add_smat_f32_init(void);
// mat[i,j] += alpha * smat_val for each nz (i,j); smat.rows==rows
void triton_add_smat_f32(
    float* mat, int rows, int cols, int stride, float alpha,
    const int* smat_row_ptr, const int* smat_col_idx,
    const float* smat_val, CUstream stream);

void triton_add_smat_trans_f32_init(void);
// mat[j,i] += alpha * smat_val for each nz (i,j); smat_rows==mat.cols
void triton_add_smat_trans_f32(
    float* mat, int smat_rows, int mat_rows, int stride, float alpha,
    const int* smat_row_ptr, const int* smat_col_idx,
    const float* smat_val, CUstream stream);

void triton_trace_mat_smat_f32_init(void);
// trace_vec[nz]=mat[j,i]*smat_val[nz]; smat_rows==mat.cols; caller sums trace_vec
void triton_trace_mat_smat_f32(
    const float* mat, int smat_rows, int mat_rows, int stride,
    const int* smat_row_ptr, const int* smat_col_idx,
    const float* smat_val, float* trace_vec, CUstream stream);

void triton_trace_mat_smat_trans_f32_init(void);
// trace_vec[nz]=mat[i,j]*smat_val[nz]; smat_rows==mat.rows; caller sums trace_vec
void triton_trace_mat_smat_trans_f32(
    const float* mat, int smat_rows, int mat_cols, int stride,
    const int* smat_row_ptr, const int* smat_col_idx,
    const float* smat_val, float* trace_vec, CUstream stream);

void triton_select_rows_f32_init(void);
// Copy selected rows from input CSR to output CSR; out_row_ptr pre-computed
void triton_select_rows_f32(
    const int* out_row_ptr, int* out_col_idx, float* out_val,
    const int* row_indexes, int num_selected_rows,
    const int* in_row_ptr, const int* in_col_idx, const float* in_val,
    CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif

