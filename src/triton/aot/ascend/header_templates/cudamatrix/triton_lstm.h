// AUTO-GENERATED -- DO NOT EDIT
// C/C++ callable interface for Triton LSTM kernels (A5).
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

void triton_lstm_nonlinearity_f32_init(void);
void triton_lstm_nonlinearity_f32(
    const float* in, int in_stride,
    const float* params, int params_stride,
    int out_stride, int cell_dim,
    int have_dropout_mask, int num_rows,
    float* out, CUstream stream);

void triton_lstm_nonlinearity_f64_init(void);
void triton_lstm_nonlinearity_f64(
    const double* in, int in_stride,
    const double* params, int params_stride,
    int out_stride, int cell_dim,
    int have_dropout_mask, int num_rows,
    double* out, CUstream stream);

void triton_diff_lstm_nonlinearity_f32_init(void);
void triton_diff_lstm_nonlinearity_f32(
    int cell_dim, int have_dropout_mask, int num_rows,
    const float* input, int input_stride,
    const float* params, int params_stride,
    const float* output_deriv, int output_deriv_stride,
    const double* deriv_sum_in, int deriv_sum_in_stride,
    const float* self_repair_config, double count,
    float* input_deriv, int input_deriv_stride,
    float* params_deriv, int params_deriv_stride,
    double* value_sum_out, int value_sum_out_stride,
    double* deriv_sum_out, int deriv_sum_out_stride,
    float* self_repair_sum_out, int self_repair_sum_out_stride,
    CUstream stream);

void triton_diff_lstm_nonlinearity_f64_init(void);
void triton_diff_lstm_nonlinearity_f64(
    int cell_dim, int have_dropout_mask, int num_rows,
    const double* input, int input_stride,
    const double* params, int params_stride,
    const double* output_deriv, int output_deriv_stride,
    const double* deriv_sum_in, int deriv_sum_in_stride,
    const double* self_repair_config, double count,
    double* input_deriv, int input_deriv_stride,
    double* params_deriv, int params_deriv_stride,
    double* value_sum_out, int value_sum_out_stride,
    double* deriv_sum_out, int deriv_sum_out_stride,
    double* self_repair_sum_out, int self_repair_sum_out_stride,
    CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif
