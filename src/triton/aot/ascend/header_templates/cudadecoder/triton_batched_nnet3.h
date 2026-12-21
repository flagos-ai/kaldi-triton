// AUTO-GENERATED -- DO NOT EDIT
#pragma once

#if defined(HAVE_CUDA) && HAVE_CUDA == 1 && !defined(__IS_HIP_COMPILE__)
#  include <cuda.h>
#else
#  ifndef CUstream
typedef void* CUstream;
#  endif
#endif
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

void triton_build_batch_with_context_f32_init(void);
void triton_build_batch_with_context_f32(
    const int64_t* d_batch_slot_assignement,
    const float* d_all_context_frames,
    float* d_batch_with_context,
    float* d_batch_ivectors,
    int batch_size,
    int input_dim,
    int ivector_dim,
    int total_nnet_left_context,
    int d_all_context_frames_channel_stride,
    int d_all_context_frames_frame_stride,
    int d_batch_with_context_batch_stride,
    int d_batch_with_context_frame_stride,
    int d_features_frame_stride,
    int d_batch_ivectors_stride,
    CUstream stream);

void triton_build_batch_with_context_context_flush_f32_init(void);
void triton_build_batch_with_context_context_flush_f32(
    const int64_t* d_batch_slot_assignement,
    const float* d_all_context_frames,
    float* d_batch_with_context,
    float* d_batch_ivectors,
    int batch_size,
    int input_dim,
    int ivector_dim,
    int total_nnet_right_context,
    int d_all_context_frames_channel_stride,
    int d_all_context_frames_frame_stride,
    int d_batch_with_context_batch_stride,
    int d_batch_with_context_frame_stride,
    int d_batch_ivectors_stride,
    CUstream stream);

void triton_save_context_from_batch_f32_init(void);
void triton_save_context_from_batch_f32(
    const int64_t* d_batch_slot_assignement,
    float* d_all_context_frames,
    const float* d_batch_with_context,
    int batch_size,
    int input_dim,
    int total_nnet_left_context,
    int total_nnet_right_context,
    int total_nnet_context,
    int d_all_context_frames_channel_stride,
    int d_all_context_frames_frame_stride,
    int d_batch_with_context_batch_stride,
    int d_batch_with_context_frame_stride,
    CUstream stream);

#ifdef __cplusplus
}
#endif

