// AUTO-GENERATED -- DO NOT EDIT
// C/C++ callable interface for Triton spectral feature kernels.
//
// Constexpr choices baked in:
//   apply_lifter_and_floor_energy : use_energy=true,  BLOCK=256
//   power_spectrum                : use_power=true,   BLOCK=128
//   mel_banks_compute             : use_log=true,     BLOCK_F=64
//   process_window                : remove_dc_offset=true, need_raw_log_energy=true,
//                                   compute_log_energy=true, BLOCK=256
//   extract_window                : snip_edges=true,  BLOCK=256
//   dot_log                       : BLOCK=256
//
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

void triton_apply_lifter_and_floor_energy_f32_init(void);
void triton_apply_lifter_and_floor_energy_f32(
    float* features, const float* lifter_coeffs, const float* log_energy,
    int num_frames, int num_cols,
    float cepstral_lifter, float energy_floor, int ldf,
    CUstream stream);

void triton_power_spectrum_f32_init(void);
void triton_power_spectrum_f32(
    float* A_in, float* A_out,
    int num_rows, int row_length, int ldi, int ldo,
    CUstream stream);

void triton_mel_banks_compute_f32_init(void);
void triton_mel_banks_compute_f32(
    const float* feats, float* mels,
    const int* offsets, const int* sizes, const float* vecs_flat,
    const int* vec_offsets,
    int num_frames, int num_bins, float energy_floor,
    int ldf, int ldm,
    CUstream stream);

void triton_process_window_f32_init(void);
void triton_process_window_f32(
    float* windows, float* tmp_windows,
    const float* windowing, float* log_energy,
    int num_frames, int frame_length,
    float dither, float energy_floor, float preemph_coeff,
    int ldt, int ldw,
    CUstream stream);

void triton_extract_window_f32_init(void);
void triton_extract_window_f32(
    const float* wave, float* windows,
    int num_frames, int frame_shift, int frame_length,
    int frame_length_padded, int window_size,
    int sample_offset, int wave_dim, int wlda,
    CUstream stream);

void triton_dot_log_f32_init(void);
void triton_dot_log_f32(
    float* signal_frame, float* signal_log_energy,
    int num_frames, int frame_length, int lds,
    CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif

