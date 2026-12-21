// AUTO-GENERATED -- DO NOT EDIT
// Combined C/C++ header for Triton indexed_ops kernels.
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

void triton_matrix_lookup_f32_init(void);
// output[ind] = data[indices[ind].first*stride + indices[ind].second]
// indices_data: stride-2 int32 [first0, second0, first1, second1, ...]
void triton_matrix_lookup_f32(
    const float* data, int rows, int cols, int stride,
    const int32_t* indices_data, int indices_size,
    float* output, CUstream stream);

void triton_comp_obj_deriv_f32_init(void);
// For each element i: row=x[i*3+0], label=x[i*3+1], weight=bitcast(x[i*3+2])
//   z2[row*z2_stride+label] += weight/z[row*z_stride+label]  (atomic)
//   t[0] += weight*log(z[...])  (atomic);  t[1] += weight  (atomic)
// x_data: stride-3 int32 [row, col, wbits, ...]
// Caller must zero t[0] and t[1] before this call.
void triton_comp_obj_deriv_f32(
    const int32_t* x_data, int s,
    const float* z, int z_rows, int z_cols, int z_stride,
    float* z2, int z2_rows, int z2_cols, int z2_stride,
    float* t, CUstream stream);

void triton_matrix_add_elements_f32_init(void);
// data[x[i].row*stride + x[i].col] += alpha * x[i].weight  (atomic)
// x_data: stride-3 int32 [row, col, wbits, ...]
void triton_matrix_add_elements_f32(
    float* data, int rows, int cols, int stride, float alpha,
    const int32_t* x_data, int num_elements, CUstream stream);

void triton_matrix_add_indexed_values_f32_init(void);
// data[indices[i].first*stride + indices[i].second] += alpha * x[i]  (atomic)
// indices_data: stride-2 int32 [first0, second0, first1, second1, ...]
void triton_matrix_add_indexed_values_f32(
    int rows, int cols, int stride, float alpha,
    const int32_t* indices_data, const float* x, int s,
    float* data, CUstream stream);

void triton_matrix_add_to_elements_f32_init(void);
// For each row: col=elements[row]; if col>=0: mat[row*stride+col] += alpha
void triton_matrix_add_to_elements_f32(
    float alpha, float* mat, int rows, int cols, int stride,
    const int32_t* elements, CUstream stream);

void triton_vector_copy_elements_f32_init(void);
// j=elements[i]; if transpose==0: data[i]=src_mat[j+i*mat_stride]
//                else:            data[i]=src_mat[i+j*mat_stride]
void triton_vector_copy_elements_f32(
    float* data, int dim, const float* src_mat, int mat_stride,
    int32_t transpose, const int32_t* elements, CUstream stream);

void triton_sy_add_tr2_f32_init(void);
// S = beta*S + alpha*T^T*T  where T is lower-triangular
// For (i,j) with j<=i<T_rows: sum=sum_{k=i}^{T_rows-1} T[k,i]*T[k,j]
//   S[i,j] = alpha*sum + beta*S[i,j];  S[j,i] = alpha*sum + beta*S[j,i]
void triton_sy_add_tr2_f32(
    float alpha, float beta,
    const float* T, int T_rows, int T_cols, int T_stride,
    float* S, int S_rows, int S_cols, int S_stride,
    CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif

