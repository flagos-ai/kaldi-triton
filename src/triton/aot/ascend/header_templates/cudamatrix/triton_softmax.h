// AUTO-GENERATED -- DO NOT EDIT
// C/C++ callable interface for Triton softmax kernels.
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

void triton_softmax_f32_init(void);
void triton_softmax_f32(float* out, const float* inp,
                        int rows, int cols,
                        int in_stride, int out_stride,
                        CUstream stream);

void triton_log_softmax_f32_init(void);
void triton_log_softmax_f32(float* out, const float* inp,
                            int rows, int cols,
                            int in_stride, int out_stride,
                            CUstream stream);

void triton_diff_softmax_f32_init(void);
void triton_diff_softmax_f32(float* out, const float* value,
                             const float* diff,
                             int rows, int cols,
                             int val_stride, int diff_stride, int out_stride,
                             CUstream stream);

void triton_diff_log_softmax_f32_init(void);
void triton_diff_log_softmax_f32(float* in_deriv,
                                  const float* out_value,
                                  const float* out_deriv,
                                  int rows, int cols,
                                  int outval_stride, int outderiv_stride,
                                  int inderiv_stride,
                                  CUstream stream);

void triton_normalize_per_row_f32_init(void);
void triton_normalize_per_row_f32(float* out, const float* inp,
                                   int rows, int cols,
                                   int in_stride, int out_stride,
                                   float target_rms, int add_log_stddev,
                                   CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif

