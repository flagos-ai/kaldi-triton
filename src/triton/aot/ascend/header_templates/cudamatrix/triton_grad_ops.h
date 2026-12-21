// AUTO-GENERATED -- DO NOT EDIT
// C/C++ callable interface for Triton grad_ops kernels (A4).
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

void triton_diff_group_pnorm_f32_init(void);
void triton_diff_group_pnorm_f32(
    float* id, const float* iv, const float* ov, const float* od,
    int rows, int cols,
    int id_stride, int iv_stride, int ov_stride, int od_stride,
    int group_size, float power,
    CUstream stream);

void triton_diff_normalize_per_row_f32_init(void);
void triton_diff_normalize_per_row_f32(
    float* id, const float* iv, const float* od,
    int rows, int cols,
    int id_stride, int iv_stride, int od_stride,
    float target_rms, int add_log_stddev, int in_place,
    CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif

