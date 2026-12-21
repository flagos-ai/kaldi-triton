// AUTO-GENERATED -- DO NOT EDIT
// C/C++ callable interface for Triton batched i-vector extraction kernels.
//
// Original CUDA: src/cudafeat/feature-online-batched-ivector-cuda-kernels.cu
//
// Dispatch guard: #if defined(HAVE_TRITON_BATCHED_IVECTOR)
//
// LaneDesc is passed as const int32_t* (flat int32 array, 7 ints per lane):
//   [lane*7+0] = channel
//   [lane*7+1] = num_chunk_samples
//   [lane*7+2] = current_sample
//   [lane*7+3] = num_chunk_frames
//   [lane*7+4] = current_frame
//   [lane*7+5] = last
//   [lane*7+6] = first
//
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

void triton_batched_square_matrix_f32_init(void);
void triton_batched_square_matrix_f32(
    const float* feats, int ldf, int stridef,
    float* feats_sq, int lds, int strides,
    int chunk_frames, int num_cols, int num_lanes,
    CUstream stream);

void triton_batched_zero_invalid_posteriors_f32_init(void);
void triton_batched_zero_invalid_posteriors_f32(
    const int32_t* lanes_data,
    float* posteriors, int ldp, int stridep,
    int chunk_size, int num_gauss, int right, int num_lanes,
    CUstream stream);

void triton_batched_splice_features_f32_init(void);
void triton_batched_splice_features_f32(
    const int32_t* lanes_data,
    const float* feats_in, int ldi, int stridei,
    const float* feats_stash, int ldst, int stridest,
    float* feats_out, int ldo, int strideo,
    int chunk_size, int feat_dim, int left, int right, int num_lanes,
    CUstream stream);

void triton_batched_shift_feats_f32_init(void);
void triton_batched_shift_feats_f32(
    const int32_t* lanes_data,
    const float* feats, int ldf, int stridef,
    float* stash, int ssize, int lds, int strides,
    int chunk_size, int feat_dim, int num_lanes,
    CUstream stream);

void triton_batched_stash_feats_f32_init(void);
void triton_batched_stash_feats_f32(
    const int32_t* lanes_data,
    const float* feats, int ldf, int stridef,
    float* stash, int ssize, int lds, int strides,
    int chunk_size, int feat_dim, int num_lanes,
    CUstream stream);

void triton_batched_update_linear_quadratic_f32_init(void);
void triton_batched_update_linear_quadratic_f32(
    const int32_t* lanes_data,
    float* quadratic, int ldq, int strideq,
    float* linear, int stridel,
    int ivector_dim, float prior_offset, float posterior_scale, int max_count,
    int num_lanes,
    CUstream stream);

void triton_batched_compute_linear_term_f32_init(void);
void triton_batched_compute_linear_term_f32(
    const float* sigma, int lds,
    const float* X, int ldx, int stridex,
    float* linear, int stridel,
    int num_gauss, int feat_dim, int ivector_dim, int num_lanes,
    CUstream stream);

void triton_batched_convert_sp_to_dense_f32_init(void);
void triton_batched_convert_sp_to_dense_f32(
    const int32_t* lanes_data,
    const float* A_sp, int strides,
    float* A, int lda, int stridea,
    int n, int num_lanes,
    CUstream stream);

void triton_batched_sum_posteriors_f32_init(void);
void triton_batched_sum_posteriors_f32(
    const int32_t* lanes_data,
    const float* posteriors, int ldp, int stridep,
    float* gamma, int strideg,
    int chunk_size, int num_gauss, float post_scale, int num_lanes,
    CUstream stream);

void triton_batched_initialize_channels_f32_init(void);
void triton_batched_initialize_channels_f32(
    const int32_t* lanes_data,
    float* gamma, int strideg,
    float* X, int ldx, int stridex,
    int num_gauss, int feat_dim, int num_lanes,
    CUstream stream);

void triton_batched_apply_and_update_stash_f32_init(void);
void triton_batched_apply_and_update_stash_f32(
    const int32_t* lanes_data,
    float* gamma, float* gamma_stash, int strideg,
    float* X, int ldx, int stridex,
    float* X_stash, int lds, int strides,
    int num_gauss, int feat_dim, int num_lanes,
    CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif

