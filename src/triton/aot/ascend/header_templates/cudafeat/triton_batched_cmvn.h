// AUTO-GENERATED -- DO NOT EDIT
// C/C++ callable interface for Triton batched CMVN kernels.
//
// Constexpr choices baked in:
//   batched_compute_cmvn_stats: (no constexpr params)
//   batched_apply_cmvn        : var_norm=true, mean_norm=true, BLOCK_FEAT=64
//
// LaneDesc is passed as const int32_t* (flat int32 array, 7 ints per lane):
//   [lane*7+0] = channel
//   [lane*7+1] = num_chunk_samples  (unused by these kernels)
//   [lane*7+2] = current_sample     (unused by these kernels)
//   [lane*7+3] = num_chunk_frames
//   [lane*7+4] = current_frame
//   [lane*7+5] = last               (unused by these kernels)
//   [lane*7+6] = first              (unused by these kernels)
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

void triton_batched_compute_cmvn_stats_f32_init(void);
void triton_batched_compute_cmvn_stats_f32(
    const int32_t* lanes_data,
    const float* in_data, int ldi, int stridei,
    float* stats_data, int lds,
    int feat_dim, int chunk_size, int stats_coarsening_factor,
    int cmn_window, int num_fragments, int num_lanes,
    CUstream stream);

void triton_batched_apply_cmvn_f32_init(void);
void triton_batched_apply_cmvn_f32(
    const int32_t* lanes_data,
    const float* in_data, int ldi, int stridei,
    const float* stats_data, int lds,
    float* out_data, int ldo, int strideo,
    int cmvn_window, int feat_dim, int chunk_size,
    int stats_coarsening_factor, int num_fragments, int num_lanes,
    CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif

