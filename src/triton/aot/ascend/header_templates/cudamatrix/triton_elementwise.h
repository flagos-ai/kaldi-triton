// AUTO-GENERATED -- DO NOT EDIT
// Combined C/C++ header for Triton elementwise kernels.
#pragma once

#if defined(HAVE_CUDA) && HAVE_CUDA == 1 && !defined(__IS_HIP_COMPILE__)
#  include <cuda.h>
#else
#  ifndef CUstream
typedef void* CUstream;
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

void triton_sigmoid_f32_init(void);
void triton_sigmoid_f32(float* y, const float* x, int rows, int cols,
               int y_stride, int x_stride, CUstream stream);

void triton_tanh_f32_init(void);
void triton_tanh_f32(float* y, const float* x, int rows, int cols,
               int y_stride, int x_stride, CUstream stream);

void triton_exp_f32_init(void);
void triton_exp_f32(float* y, const float* x, int rows, int cols,
               int y_stride, int x_stride, CUstream stream);

void triton_log_f32_init(void);
void triton_log_f32(float* y, const float* x, int rows, int cols,
               int y_stride, int x_stride, CUstream stream);

void triton_exp_special_f32_init(void);
void triton_exp_special_f32(float* y, const float* x, int rows, int cols,
               int y_stride, int x_stride, CUstream stream);

void triton_heaviside_f32_init(void);
void triton_heaviside_f32(float* y, const float* x, int rows, int cols,
               int y_stride, int x_stride, CUstream stream);

void triton_soft_hinge_f32_init(void);
void triton_soft_hinge_f32(float* y, const float* x, int rows, int cols,
               int y_stride, int x_stride, CUstream stream);

void triton_invert_elements_f32_init(void);
void triton_invert_elements_f32(float* mat, int rows, int cols,
                               int stride, CUstream stream);

void triton_add_scalar_f32_init(void);
void triton_add_scalar_f32(float* mat, int rows, int cols,
                          int stride, float value, CUstream stream);

void triton_scale_f32_init(void);
void triton_scale_f32(float* mat, int rows, int cols,
                     int stride, float value, CUstream stream);

void triton_set_const_f32_init(void);
void triton_set_const_f32(float* mat, int rows, int cols,
                         int stride, float value, CUstream stream);

void triton_ceiling_f32_init(void);
void triton_ceiling_f32(float* y, const float* x, int rows, int cols,
                       int y_stride, int x_stride, float ceiling_val,
                       CUstream stream);

void triton_floor_f32_init(void);
void triton_floor_f32(float* y, const float* x, int rows, int cols,
                     int y_stride, int x_stride, float floor_val,
                     CUstream stream);

void triton_exp_limited_f32_init(void);
void triton_exp_limited_f32(float* y, const float* x, int rows, int cols,
                           int y_stride, int x_stride,
                           float lower_limit, float upper_limit,
                           CUstream stream);

void triton_pow_f32_init(void);
void triton_pow_f32(float* y, const float* x, int rows, int cols,
                   int y_stride, int x_stride, float power,
                   CUstream stream);

void triton_pow_abs_f32_init(void);
void triton_pow_abs_f32(float* y, const float* x, int rows, int cols,
                       int y_stride, int x_stride, float power,
                       int include_sign, CUstream stream);

void triton_vec_apply_exp_f32_init(void);
void triton_vec_apply_exp_f32(float* v, int n, CUstream stream);

void triton_vec_apply_log_f32_init(void);
/** v[i]=log(v[i]) if v[i]>0 else v[i]; *flag+=count_of_negatives */
void triton_vec_apply_log_f32(float* v, float* flag, int n, CUstream stream);

void triton_mul_elements_f32_init(void);
void triton_mul_elements_f32(float* mat, const float* src,
                             int rows, int cols,
                             int mat_stride, int src_stride,
                             CUstream stream);

void triton_div_elements_f32_init(void);
void triton_div_elements_f32(float* mat, const float* src,
                             int rows, int cols,
                             int mat_stride, int src_stride,
                             CUstream stream);

void triton_max_elements_f32_init(void);
void triton_max_elements_f32(float* mat, const float* src,
                             int rows, int cols,
                             int mat_stride, int src_stride,
                             CUstream stream);

void triton_min_elements_f32_init(void);
void triton_min_elements_f32(float* mat, const float* src,
                             int rows, int cols,
                             int mat_stride, int src_stride,
                             CUstream stream);

void triton_add_mat_f32_init(void);
void triton_add_mat_f32(float* dst, const float* src,
                        int rows, int cols,
                        int dst_stride, int src_stride,
                        float alpha, int trans,
                        CUstream stream);

void triton_ensure_nonzero_f32_init(void);
void triton_ensure_nonzero_f32(float* y, const float* x,
                               int rows, int cols,
                               int y_stride, int x_stride,
                               float epsilon, CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif

