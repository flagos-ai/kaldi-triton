// AUTO-GENERATED -- DO NOT EDIT
// C/C++ callable interface for Triton activation-diff kernels.
// Note: triton_mul_rows_group_mat_f32 is in triton_vec_rowcol.h.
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

void triton_diff_sigmoid_f32_init(void);
void triton_diff_sigmoid_f32(float* eout, const float* e, const float* y,
                             int rows, int cols,
                             int y_stride, int e_stride, int eout_stride,
                             CUstream stream);

void triton_diff_tanh_f32_init(void);
void triton_diff_tanh_f32(float* eout, const float* e, const float* y,
                          int rows, int cols,
                          int y_stride, int e_stride, int eout_stride,
                          CUstream stream);

void triton_parametric_relu_f32_init(void);
void triton_parametric_relu_f32(float* y, const float* x,
                                const float* a, const float* b,
                                int rows, int cols,
                                int x_stride, int y_stride,
                                CUstream stream);

void triton_diff_parametric_relu_f32_init(void);
void triton_diff_parametric_relu_f32(float* eout, const float* e, const float* y,
                                     const float* a, const float* b,
                                     int rows, int cols,
                                     int y_stride, int e_stride, int eout_stride,
                                     CUstream stream);

void triton_group_pnorm_f32_init(void);
void triton_group_pnorm_f32(float* y, const float* x,
                            int rows, int in_cols, int group_size,
                            float p, int x_stride, int y_stride,
                            CUstream stream);

void triton_group_max_f32_init(void);
void triton_group_max_f32(float* y, const float* x,
                          int rows, int in_cols, int group_size,
                          int x_stride, int y_stride,
                          CUstream stream);

void triton_calc_group_max_deriv_f32_init(void);
void triton_calc_group_max_deriv_f32(float* deriv, const float* vec,
                                     const float* maxv,
                                     int rows, int in_cols, int group_size,
                                     int vec_stride, int maxv_stride,
                                     int deriv_stride,
                                     CUstream stream);

void triton_diff_xent_f32_init(void);
void triton_diff_xent_f32(float* vec_log_post, float* mat_net_out,
                          const int32_t* vec_tgt,
                          int rows, int cols, int mat_stride,
                          CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif

