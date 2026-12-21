// AUTO-GENERATED -- DO NOT EDIT
// Combined C/C++ header for Triton compress kernels (A6).
// Type naming exception: no _f32 suffix; integer type names used directly.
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

void triton_compress_uint8_sign_init(void);
// dest[i,j] = (src[i,j] > 0) ? 1 : 0  (uint8 binary sign compression)
void triton_compress_uint8_sign(
    const float* src, int rows, int cols, int src_stride,
    uint8_t* dest, int dest_stride, CUstream stream);

void triton_compress_bounds_check_int8_init(void);
// dest[i,j] = clamp(round(src[i,j]*inv_scale), [-128, 127]) as int8_t
void triton_compress_bounds_check_int8(
    const float* src, int rows, int cols, int src_stride,
    int8_t* dest, int dest_stride, float inv_scale, CUstream stream);

void triton_compress_bounds_check_uint8_init(void);
// dest[i,j] = clamp(round(src[i,j]*inv_scale), [0, 255]) as uint8_t
void triton_compress_bounds_check_uint8(
    const float* src, int rows, int cols, int src_stride,
    uint8_t* dest, int dest_stride, float inv_scale, CUstream stream);

void triton_compress_bounds_check_int16_init(void);
// dest[i,j] = clamp(round(src[i,j]*inv_scale), [-32768, 32767]) as int16_t
void triton_compress_bounds_check_int16(
    const float* src, int rows, int cols, int src_stride,
    int16_t* dest, int dest_stride, float inv_scale, CUstream stream);

void triton_compress_bounds_check_uint16_init(void);
// dest[i,j] = clamp(round(src[i,j]*inv_scale), [0, 65535]) as uint16_t
void triton_compress_bounds_check_uint16(
    const float* src, int rows, int cols, int src_stride,
    uint16_t* dest, int dest_stride, float inv_scale, CUstream stream);

void triton_compress_no_bounds_check_int8_init(void);
// dest[i,j] = (int8_t) round(src[i,j]*inv_scale)  (no bounds check)
void triton_compress_no_bounds_check_int8(
    const float* src, int rows, int cols, int src_stride,
    int8_t* dest, int dest_stride, float inv_scale, CUstream stream);

void triton_compress_no_bounds_check_uint8_init(void);
// dest[i,j] = (uint8_t) round(src[i,j]*inv_scale)  (no bounds check)
void triton_compress_no_bounds_check_uint8(
    const float* src, int rows, int cols, int src_stride,
    uint8_t* dest, int dest_stride, float inv_scale, CUstream stream);

void triton_compress_no_bounds_check_int16_init(void);
// dest[i,j] = (int16_t) round(src[i,j]*inv_scale)  (no bounds check)
void triton_compress_no_bounds_check_int16(
    const float* src, int rows, int cols, int src_stride,
    int16_t* dest, int dest_stride, float inv_scale, CUstream stream);

void triton_compress_no_bounds_check_uint16_init(void);
// dest[i,j] = (uint16_t) round(src[i,j]*inv_scale)  (no bounds check)
void triton_compress_no_bounds_check_uint16(
    const float* src, int rows, int cols, int src_stride,
    uint16_t* dest, int dest_stride, float inv_scale, CUstream stream);

void triton_uncompress_int8_init(void);
// dest[i,j] = float(src[i,j]) * scale  (int8_t -> float)
void triton_uncompress_int8(
    float* dest, int rows, int cols, int dest_stride,
    const int8_t* src, int src_stride, float scale, CUstream stream);

void triton_uncompress_uint8_init(void);
// dest[i,j] = float(src[i,j]) * scale  (uint8_t -> float)
void triton_uncompress_uint8(
    float* dest, int rows, int cols, int dest_stride,
    const uint8_t* src, int src_stride, float scale, CUstream stream);

void triton_uncompress_int16_init(void);
// dest[i,j] = float(src[i,j]) * scale  (int16_t -> float)
void triton_uncompress_int16(
    float* dest, int rows, int cols, int dest_stride,
    const int16_t* src, int src_stride, float scale, CUstream stream);

void triton_uncompress_uint16_init(void);
// dest[i,j] = float(src[i,j]) * scale  (uint16_t -> float)
void triton_uncompress_uint16(
    float* dest, int rows, int cols, int dest_stride,
    const uint16_t* src, int src_stride, float scale, CUstream stream);

#ifdef __cplusplus
}  // extern "C"
#endif

