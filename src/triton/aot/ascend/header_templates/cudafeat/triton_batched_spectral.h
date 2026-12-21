// AUTO-GENERATED -- DO NOT EDIT
// C/C++ callable interface for Triton batched spectral feature kernels.
//
// Constexpr choices baked in:
//   batched_power_spectrum               : use_power={true,false}, BLOCK=128
//   batched_update_stash                 : BLOCK=256
//   batched_dot_log                      : BLOCK=256
//   batched_apply_lifter_and_floor_energy: use_energy={true,false}, BLOCK=256
//   batched_mel_banks_compute            : use_log={true,false}, BLOCK_F=64
//   batched_process_window               : all 16 combinations of
//                                          remove_dc_offset,
//                                          need_raw_log_energy,
//                                          compute_log_energy,
//                                          has_dither,
//                                          has_preemph,
//                                          BLOCK=256
//   batched_extract_window               : snip_edges={true,false}, BLOCK=256
//
#pragma once

#if defined(HAVE_CUDA) && HAVE_CUDA == 1 && !defined(__IS_HIP_COMPILE__)
#  include <cuda.h>
#else
#  ifndef CUstream
typedef void* CUstream;
#  endif
#endif
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void triton_batched_power_spectrum_f32_init(void);
void triton_batched_power_spectrum_f32(
    float* A_in, float* A_out,
    int total_rows, int row_length, int ldi, int ldo,
    bool use_power,
    CUstream stream);

void triton_batched_update_stash_f32_init(void);
void triton_batched_update_stash_f32(
    const int32_t* lanes_data, int num_lanes,
    const float* wave, int ldw,
    float* stash, int num_stash, int lds,
    CUstream stream);

void triton_batched_dot_log_f32_init(void);
void triton_batched_dot_log_f32(
    float* signal_frame, float* signal_log_energy,
    int max_chunk_frames, int num_lanes,
    int frame_length, int lds, int lde,
    CUstream stream);

void triton_batched_apply_lifter_and_floor_energy_f32_init(void);
void triton_batched_apply_lifter_and_floor_energy_f32(
    const int32_t* lanes_data, int num_lanes, int max_chunk_frames,
    int num_cols, float cepstral_lifter, float energy_floor,
    float* log_energy, int ldl,
    const float* lifter_coeffs, float* features, int ldf,
    bool use_energy,
    CUstream stream);

void triton_batched_mel_banks_compute_f32_init(void);
void triton_batched_mel_banks_compute_f32(
    const int32_t* lanes_data, int num_lanes, int max_chunk_frames,
    const float* feats, float* mels,
    const int* offsets, const int* sizes,
    const float* vecs_flat, const int* vec_offsets,
    int num_bins, float energy_floor, int ldf, int ldm,
    bool use_log,
    CUstream stream);

void triton_batched_process_window_f32_init(void);
void triton_batched_process_window_f32(
    const int32_t* lanes_data, int num_lanes, int max_chunk_frames,
    int frame_length, float dither, float energy_floor, float preemph_coeff,
    float* log_energy, int lde,
    const float* windowing, float* tmp_windows, int ldt,
    float* windows, int ldw,
    bool remove_dc_offset, bool need_raw_log_energy,
    bool compute_log_energy, bool has_dither, bool has_preemph,
    CUstream stream);

void triton_batched_extract_window_f32_init(void);
void triton_batched_extract_window_f32(
    const int32_t* lanes_data, int num_lanes, int max_chunk_frames,
    int frame_shift, int frame_length, int frame_length_padded, int window_size,
    const float* wave, int ldw,
    float* windows, int wlda,
    float* stash, int ssize, int lds,
    bool snip_edges,
    CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif

