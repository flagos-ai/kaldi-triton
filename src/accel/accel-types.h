// accel/accel-types.h

#ifndef KALDI_ACCEL_ACCEL_TYPES_H_
#define KALDI_ACCEL_ACCEL_TYPES_H_

#include <cstddef>

#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
#include <acl/acl.h>

typedef int curandRngType_t;
typedef int curandOrdering_t;

#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
#include <cnrt.h>

typedef int curandRngType_t;
typedef int curandOrdering_t;

#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
#include <musa_runtime.h>
#include <musa_runtime_api.h>

typedef int curandRngType_t;
typedef int curandOrdering_t;

#elif HAVE_ACCEL_RUNTIME_HIP == 1 || HAVE_ACCEL_HIP == 1
#include <hip/hip_runtime.h>
#include <hip/hip_runtime_api.h>
#include <hipblas/hipblas.h>
#include <hiprand/hiprand.h>
#include <hipsolver/hipsolver.h>
#include <hipsparse/hipsparse.h>

#include "hip/hipify.h"

typedef hiprandRngType_t curandRngType_t;
typedef int curandOrdering_t;
#ifndef cudaErrorInvalidValue
#define cudaErrorInvalidValue hipErrorInvalidValue
#endif
#ifndef cudaMemcpyKind
#define cudaMemcpyKind hipMemcpyKind
#endif
#ifndef cudaMemset
#define cudaMemset hipMemset
#endif
#ifndef CURAND_ORDERING_PSEUDO_DEFAULT
#define CURAND_ORDERING_PSEUDO_DEFAULT 0
#endif

#elif HAVE_CUDA == 1
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <curand.h>
#include <cusparse.h>

#if CUDA_VERSION >= 9010
#include <cusolverDn.h>
#else
typedef void* cusolverDnHandle_t;
typedef int cusolverStatus_t;
#endif
#else
#error "The accel module requires a CUDA, HIP, ACL, CNRT, or MUSA accelerator runtime build."
#endif

namespace kaldi {
namespace accel {

typedef int AccelStatus;
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
typedef aclrtMemcpyKind AccelMemcpyKind;
struct AccelDeviceProperties {
  char name[256];
};
typedef aclrtStream AccelStream;
typedef aclrtEvent AccelEvent;
typedef void* AccelBlasHandle;
typedef void* AccelSparseHandle;
typedef void* AccelRandGenerator;
typedef void* AccelSolverDnHandle;
static const AccelStatus kAccelInvalidValue = ACL_ERROR_INVALID_PARAM;
static const AccelMemcpyKind kAccelMemcpyHostToDevice = ACL_MEMCPY_HOST_TO_DEVICE;
static const AccelMemcpyKind kAccelMemcpyDeviceToHost = ACL_MEMCPY_DEVICE_TO_HOST;
static const AccelMemcpyKind kAccelMemcpyDeviceToDevice = ACL_MEMCPY_DEVICE_TO_DEVICE;
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
typedef cnrtMemTransDir_t AccelMemcpyKind;
typedef cnrtDeviceProp_t AccelDeviceProperties;
typedef cnrtQueue_t AccelStream;
typedef cnrtNotifier_t AccelEvent;
typedef void* AccelBlasHandle;
typedef void* AccelSparseHandle;
typedef void* AccelRandGenerator;
typedef void* AccelSolverDnHandle;
static const AccelStatus kAccelInvalidValue = cnrtErrorArgsInvalid;
static const AccelMemcpyKind kAccelMemcpyHostToDevice = cnrtMemcpyHostToDev;
static const AccelMemcpyKind kAccelMemcpyDeviceToHost = cnrtMemcpyDevToHost;
static const AccelMemcpyKind kAccelMemcpyDeviceToDevice = cnrtMemcpyDevToDev;
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
typedef musaMemcpyKind AccelMemcpyKind;
typedef musaDeviceProp AccelDeviceProperties;
typedef musaStream_t AccelStream;
typedef musaEvent_t AccelEvent;
typedef void* AccelBlasHandle;
typedef void* AccelSparseHandle;
typedef void* AccelRandGenerator;
typedef void* AccelSolverDnHandle;
static const AccelStatus kAccelInvalidValue = musaErrorInvalidValue;
static const AccelMemcpyKind kAccelMemcpyHostToDevice = musaMemcpyHostToDevice;
static const AccelMemcpyKind kAccelMemcpyDeviceToHost = musaMemcpyDeviceToHost;
static const AccelMemcpyKind kAccelMemcpyDeviceToDevice = musaMemcpyDeviceToDevice;
#else
typedef cudaMemcpyKind AccelMemcpyKind;
typedef cudaDeviceProp AccelDeviceProperties;
typedef cudaStream_t AccelStream;
typedef cudaEvent_t AccelEvent;
typedef cublasHandle_t AccelBlasHandle;
typedef cusparseHandle_t AccelSparseHandle;
typedef curandGenerator_t AccelRandGenerator;
typedef cusolverDnHandle_t AccelSolverDnHandle;
static const AccelStatus kAccelInvalidValue = cudaErrorInvalidValue;
static const AccelMemcpyKind kAccelMemcpyHostToDevice = cudaMemcpyHostToDevice;
static const AccelMemcpyKind kAccelMemcpyDeviceToHost = cudaMemcpyDeviceToHost;
static const AccelMemcpyKind kAccelMemcpyDeviceToDevice = cudaMemcpyDeviceToDevice;
#endif

static const AccelStatus kAccelSuccess = 0;

}  // namespace accel
}  // namespace kaldi

#endif  // KALDI_ACCEL_ACCEL_TYPES_H_
