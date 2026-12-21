#ifndef KALDI_MUSA_COMPAT_CUDA_H_
#define KALDI_MUSA_COMPAT_CUDA_H_

#include <math.h>
#include <musa_runtime.h>
#include <musa_runtime_api.h>

#ifndef CUDA_VERSION
#define CUDA_VERSION 11000
#endif

#ifndef GPU_WARP_SIZE
#define GPU_WARP_SIZE 32
#endif
#ifndef GPU_MAX_THREADS_PER_BLOCK
#define GPU_MAX_THREADS_PER_BLOCK 1024
#endif
#ifndef GPU_MAX_WARPS_PER_BLOCK
#define GPU_MAX_WARPS_PER_BLOCK (GPU_MAX_THREADS_PER_BLOCK / GPU_WARP_SIZE)
#endif

#ifndef KALDI_MUSA_COMPAT_BASEFLOAT_DEFINED
#define KALDI_MUSA_COMPAT_BASEFLOAT_DEFINED
#if (KALDI_DOUBLEPRECISION != 0)
typedef double BaseFloat;
#else
typedef float BaseFloat;
#endif
#endif

typedef musaError_t cudaError_t;
typedef musaError_t cudaError;
typedef musaStream_t cudaStream_t;
typedef musaEvent_t cudaEvent_t;
typedef musaFuncAttributes cudaFuncAttributes;
typedef musaSharedMemConfig cudaSharedMemConfig;

#define cudaSuccess musaSuccess
#define cudaErrorInvalidValue musaErrorInvalidValue
#define cudaErrorInvalidConfiguration musaErrorInvalidConfiguration
#define cudaErrorMemoryAllocation musaErrorMemoryAllocation
#define cudaErrorNotReady musaErrorNotReady
#define cudaErrorNotSupported musaErrorNotSupported

#define cudaMemcpyHostToDevice musaMemcpyHostToDevice
#define cudaMemcpyDeviceToHost musaMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice musaMemcpyDeviceToDevice
#define cudaEventDisableTiming musaEventDisableTiming
#define cudaStreamLegacy musaStreamLegacy
#define cudaStreamPerThread musaStreamPerThread
#define cudaStreamNonBlocking musaStreamNonBlocking

// Driver-API stream handles used by cu-kernels.h dispatch wrappers.
#include <musa.h>
#define CU_STREAM_PER_THREAD MU_STREAM_PER_THREAD
#define CU_STREAM_LEGACY MU_STREAM_LEGACY
// Generated Triton launchers (triton/generated/.../triton_*.h) define
// CUstream themselves when HAVE_CUDA is not 1; match that convention here so
// the two definitions agree.
#ifndef CUstream
typedef void* CUstream;
#endif

#define cudaDevAttrWarpSize musaDevAttrWarpSize
#define cudaDevAttrComputeCapabilityMajor musaDevAttrComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMinor musaDevAttrComputeCapabilityMinor
#define cudaDevAttrMultiProcessorCount musaDevAttrMultiProcessorCount
#define cudaDevAttrMaxGridDimX musaDevAttrMaxGridDimX

#define cudaSharedMemBankSizeFourByte musaSharedMemBankSizeFourByte
#define cudaSharedMemBankSizeEightByte musaSharedMemBankSizeEightByte

#define cudaGetErrorString musaGetErrorString
#define cudaGetErrorName musaGetErrorName
#define cudaGetDevice musaGetDevice
#define cudaSetDevice musaSetDevice
#define cudaDeviceGetAttribute musaDeviceGetAttribute
#define cudaFuncGetAttributes musaFuncGetAttributes
#define cudaStreamSynchronize musaStreamSynchronize
#define cudaStreamCreate musaStreamCreate
#define cudaStreamDestroy musaStreamDestroy
#define cudaStreamWaitEvent musaStreamWaitEvent
#define cudaStreamCreateWithFlags musaStreamCreateWithFlags
#define cudaMemGetInfo musaMemGetInfo
#define cudaLaunchHostFunc musaLaunchHostFunc
#define cudaHostRegister musaHostRegister
#define cudaHostUnregister musaHostUnregister
#define cudaHostRegisterDefault musaHostRegisterDefault
#define cudaDeviceSynchronize musaDeviceSynchronize
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor musaOccupancyMaxActiveBlocksPerMultiprocessor
#define cudaFree musaFree
#define cudaMalloc musaMalloc
#define cudaMallocPitch musaMallocPitch
#define cudaMemset musaMemset
#define cudaMemcpyAsync musaMemcpyAsync
#define cudaMemsetAsync musaMemsetAsync
#define cudaMemcpy musaMemcpy
#define cudaMemcpyAsync musaMemcpyAsync
#define cudaMemcpyToSymbolAsync musaMemcpyToSymbolAsync
#define cudaEventQuery musaEventQuery
#define cudaEventCreateWithFlags musaEventCreateWithFlags
#define cudaEventCreate musaEventCreate
#define cudaEventSynchronize musaEventSynchronize
#define cudaMallocHost musaMallocHost
#define cudaFreeHost musaFreeHost
#define cudaEventRecord musaEventRecord
#define cudaEventDestroy musaEventDestroy
#define cudaGetLastError musaGetLastError
#define cudaPeekAtLastError musaPeekAtLastError

#ifndef CUDART_INF_F
#define CUDART_INF_F INFINITY
#endif
#ifndef CUDART_INF
#define CUDART_INF INFINITY
#endif
#ifndef CUDART_CB
#define CUDART_CB
#endif

#endif  // KALDI_MUSA_COMPAT_CUDA_H_

#ifndef KALDI_MUSA_COMPAT_CUBLAS_TYPES_DEFINED
#define KALDI_MUSA_COMPAT_CUBLAS_TYPES_DEFINED
// cuBLAS compute-type knob used by cu-device.h under CUDA_VERSION >= 11000.
// The MUSA BLAS path resolves handles dynamically, so an int placeholder is
// sufficient for compilation.
typedef int cublasComputeType_t;
// Types used by the cuda_axpy/cuda_copy_vec_vec wrappers in cu-kernels.h.
// Handles stay void* (matching cu-device.h) so the same call sites compile
// for both backends; the wrappers below cast to mublas.
typedef void* cublasHandle_t;
typedef int cublasStatus_t;
#endif

#ifndef KALDI_MUSA_COMPAT_CUBLAS_FN_DEFINED
#define KALDI_MUSA_COMPAT_CUBLAS_FN_DEFINED
#include <mublas.h>
inline cublasStatus_t cublasDaxpy_v2(cublasHandle_t handle, int n,
                                     const double* alpha, const double* x,
                                     int incx, double* y, int incy) {
  return static_cast<cublasStatus_t>(mublasDaxpy(
      static_cast<mublasHandle_t>(handle), n, alpha, x, incx, y, incy));
}
inline cublasStatus_t cublasSaxpy_v2(cublasHandle_t handle, int n,
                                      const float* alpha, const float* x,
                                      int incx, float* y, int incy) {
  return static_cast<cublasStatus_t>(mublasSaxpy(
      static_cast<mublasHandle_t>(handle), n, alpha, x, incx, y, incy));
}
inline cublasStatus_t cublasDscal_v2(cublasHandle_t handle, int n,
                                      const double* alpha, double* x,
                                      int incx) {
  return static_cast<cublasStatus_t>(mublasDscal(
      static_cast<mublasHandle_t>(handle), n, alpha, x, incx));
}
inline cublasStatus_t cublasSscal_v2(cublasHandle_t handle, int n,
                                      const float* alpha, float* x, int incx) {
  return static_cast<cublasStatus_t>(mublasSscal(
      static_cast<mublasHandle_t>(handle), n, alpha, x, incx));
}
#endif

#ifndef KALDI_MUSA_COMPAT_TEX_TYPES_DEFINED
#define KALDI_MUSA_COMPAT_TEX_TYPES_DEFINED
// Texture-object types used by CUB 1.8 iterator headers on MUSA.
typedef struct musaChannelFormatDesc cudaChannelFormatDesc;
typedef struct musaResourceDesc cudaResourceDesc;
typedef struct musaTextureDesc cudaTextureDesc;
typedef musaTextureObject_t cudaTextureObject_t;
#define cudaResourceTypeLinear musaResourceTypeLinear
#define cudaReadModeElementType musaReadModeElementType
#define cudaCreateTextureObject musaCreateTextureObject
#define cudaDestroyTextureObject musaDestroyTextureObject
#endif

#ifndef KALDI_MUSA_COMPAT_CURAND_DEFINED
#define KALDI_MUSA_COMPAT_CURAND_DEFINED
// cuRAND → muRAND mapping. murand's signatures match cuRAND except for the
// generator handle type: kaldi typedefs curandGenerator_t as void* on MUSA
// (cu-device.h / accel-types.h), while murand uses an opaque struct pointer,
// which C++ will not convert implicitly. Wrap each call with a cast instead
// of #define-ing the names.

#include <murand.h>

// curandGenerator_t / curandRngType_t / curandOrdering_t are typedef'd by
// cudamatrix/cu-device.h and accel/accel-types.h on MUSA.

#define CURAND_STATUS_SUCCESS MURAND_STATUS_SUCCESS
#define CURAND_RNG_PSEUDO_DEFAULT MURAND_RNG_PSEUDO_DEFAULT
#define CURAND_ORDERING_PSEUDO_DEFAULT MURAND_ORDERING_PSEUDO_DEFAULT

#ifndef KALDI_MUSA_COMPAT_CURAND_FN_DEFINED
#define KALDI_MUSA_COMPAT_CURAND_FN_DEFINED
#include <stddef.h>

inline int curandCreateGenerator(void **generator, int rng_type) {
  return murandCreateGenerator(reinterpret_cast<murandGenerator_t *>(generator),
                               static_cast<murandRngType_t>(rng_type));
}
inline int curandDestroyGenerator(void *generator) {
  return murandDestroyGenerator(static_cast<murandGenerator_t>(generator));
}
inline int curandSetGeneratorOrdering(void *generator, int ordering) {
  return murandSetGeneratorOrdering(
      static_cast<murandGenerator_t>(generator),
      static_cast<murandOrdering_t>(ordering));
}
inline int curandSetStream(void *generator, void *stream) {
  return murandSetStream(static_cast<murandGenerator_t>(generator),
                         static_cast<MUstream>(stream));
}
inline int curandSetPseudoRandomGeneratorSeed(void *generator,
                                              unsigned long long seed) {
  return murandSetPseudoRandomGeneratorSeed(
      static_cast<murandGenerator_t>(generator), seed);
}
inline int curandSetGeneratorOffset(void *generator,
                                    unsigned long long offset) {
  return murandSetGeneratorOffset(static_cast<murandGenerator_t>(generator),
                                  offset);
}
inline int curandGenerateUniform(void *generator, float *output_data,
                                 size_t n) {
  return murandGenerateUniform(static_cast<murandGenerator_t>(generator),
                               output_data, n);
}
inline int curandGenerateUniformDouble(void *generator, double *output_data,
                                       size_t n) {
  return murandGenerateUniformDouble(static_cast<murandGenerator_t>(generator),
                                     output_data, n);
}
inline int curandGenerateNormal(void *generator, float *output_data, size_t n,
                                float mean, float stddev) {
  return murandGenerateNormal(static_cast<murandGenerator_t>(generator),
                              output_data, n, mean, stddev);
}
inline int curandGenerateNormalDouble(void *generator, double *output_data,
                                      size_t n, double mean, double stddev) {
  return murandGenerateNormalDouble(static_cast<murandGenerator_t>(generator),
                                    output_data, n, mean, stddev);
}
#endif  // KALDI_MUSA_COMPAT_CURAND_FN_DEFINED
#endif  // KALDI_MUSA_COMPAT_CURAND_DEFINED
