// AUTO-GENERATED -- DO NOT EDIT
// C/C++ callable interface for Triton CMVN kernels.
// apply_cmvn kernels compiled with var_norm=1, mean_norm=1.
// Dispatch must ensure normalize_variance=true AND normalize_mean=true.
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

void triton_compute_cmvn_stats_f32_init(void);
void triton_compute_cmvn_stats_f32(const float* data, float* stats,
                                    int num_frames, int feat_dim,
                                    int ldd, int lds,
                                    CUstream stream);

void triton_apply_cmvn_f32_init(void);
void triton_apply_cmvn_f32(const float* feat_in, const float* stats,
                             const float* global_stats,
                             const float* speaker_stats,
                             float* feat_out,
                             int cmvn_window,
                             int num_rows, int num_cols,
                             int global_frames, int speaker_frames,
                             int ldi, int lds, int ldg, int ldss, int ldo,
                             CUstream stream);

void triton_apply_cmvn_batched_f32_init(void);
void triton_apply_cmvn_batched_f32(const float* in_data, const float* stats,
                                    float* out_data,
                                    int cmvn_window,
                                    int num_lanes, int num_frames, int feat_dim,
                                    int ldi, int lds, int ldo,
                                    int batch_stride_i, int batch_stride_s,
                                    int batch_stride_o,
                                    CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif

