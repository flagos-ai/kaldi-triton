// accel/accel-host-memory.h
//
// Page-locked ("pinned") host memory for accelerator transfers.
//
// Every runtime in this port exposes a different entry point, so substituting a
// function name is not valid:
//   CUDA  cudaHostAlloc    / cudaFreeHost
//   HIP   hipHostMalloc    / hipHostFree
//   MUSA  musaHostAlloc    / musaFreeHost
//   ACL   aclrtMallocHost  / aclrtFreeHost
//   CNRT  cnrtHostMalloc   / cnrtFreeHost
// HGGC (PPU) uses the validated CUDA-compatible host allocation entry points.

#ifndef KALDI_ACCEL_ACCEL_HOST_MEMORY_H_
#define KALDI_ACCEL_ACCEL_HOST_MEMORY_H_

#include <stddef.h>

#include "accel/accel-common.h"
#include "accel/accel-memory.h"
#include "accel/accel-types.h"

namespace kaldi {
namespace accel {

inline bool AccelHostPinnedSupported() {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1 ||  \
    HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1 || \
    HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1 || \
    HAVE_ACCEL_RUNTIME_HIP == 1 || HAVE_ACCEL_HIP == 1 ||   \
    HAVE_CUDA == 1
  return true;
#else
  return false;
#endif
}

inline const char *AccelHostPinningRuntime() {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  return "acl";
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return "cnrt";
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return "musa";
#elif HAVE_ACCEL_RUNTIME_HIP == 1 || HAVE_ACCEL_HIP == 1
  return "hip";
#elif HAVE_ACCEL_RUNTIME_HGGC == 1 || HAVE_ACCEL_HGGC == 1
  return "hggc";
#else
  return "cuda";
#endif
}

inline AccelStatus AccelHostAllocPinned(void **ptr, size_t bytes) {
  if (ptr == NULL || bytes == 0) return kAccelInvalidValue;
  *ptr = NULL;
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  return static_cast<AccelStatus>(aclrtMallocHost(ptr, bytes));
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return static_cast<AccelStatus>(cnrtHostMalloc(ptr, bytes));
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaHostAlloc(ptr, bytes, 0));
#elif HAVE_ACCEL_RUNTIME_HIP == 1 || HAVE_ACCEL_HIP == 1
  return static_cast<AccelStatus>(hipHostMalloc(ptr, bytes, 0));
#else
  return static_cast<AccelStatus>(cudaHostAlloc(ptr, bytes,
                                                cudaHostAllocPortable));
#endif
}

inline AccelStatus AccelHostFreePinned(void *ptr) {
  if (ptr == NULL) return kAccelSuccess;
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  return static_cast<AccelStatus>(aclrtFreeHost(ptr));
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return static_cast<AccelStatus>(cnrtFreeHost(ptr));
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaFreeHost(ptr));
#elif HAVE_ACCEL_RUNTIME_HIP == 1 || HAVE_ACCEL_HIP == 1
  return static_cast<AccelStatus>(hipHostFree(ptr));
#else
  return static_cast<AccelStatus>(cudaFreeHost(ptr));
#endif
}

// 1 = the runtime classifies the pointer as page-locked host memory,
// 0 = pageable/unregistered (or the runtime rejected the query),
// -1 = the runtime can allocate pinned memory but cannot classify the pointer.
inline int AccelHostMemoryKind(const void *ptr) {
  if (ptr == NULL) return 0;
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  aclrtPtrAttributes attrs;
  if (aclrtPointerGetAttributes(const_cast<void *>(ptr), &attrs) !=
      ACL_SUCCESS)
    return 0;
  const int type = static_cast<int>(attrs.location.type);
  if (type == ACL_MEM_LOCATION_TYPE_HOST ||
      type == ACL_MEM_LOCATION_TYPE_HOST_NUMA)
    return 1;
  return -1;
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  cnrtPointerAttributes_t attrs;
  if (cnrtPointerGetAttributes(&attrs, ptr) != 0) return 0;
  return attrs.type == cnrtMemTypeHost ? 1 : -1;
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  struct musaPointerAttributes attrs;
  if (musaPointerGetAttributes(&attrs, ptr) != musaSuccess) return 0;
  return attrs.type == musaMemoryTypeHost ? 1 : -1;
#elif HAVE_ACCEL_RUNTIME_HIP == 1 || HAVE_ACCEL_HIP == 1
  hipPointerAttribute_t attrs;
  if (hipPointerGetAttributes(&attrs, ptr) != hipSuccess) return 0;
  return attrs.memoryType == hipMemoryTypeHost ? 1 : -1;
#elif HAVE_CUDA == 1
  cudaPointerAttributes attrs;
  if (cudaPointerGetAttributes(&attrs, ptr) != cudaSuccess) return 0;
#if CUDART_VERSION >= 10000
  return attrs.type == cudaMemoryTypeHost ? 1 : -1;
#else
  return attrs.memoryType == cudaMemoryTypeHost ? 1 : -1;
#endif
#else
  (void)ptr;
  return -1;
#endif
}

}  // namespace accel
}  // namespace kaldi

#endif  // KALDI_ACCEL_ACCEL_HOST_MEMORY_H_
