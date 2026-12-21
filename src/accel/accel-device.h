// accel/accel-device.h

#ifndef KALDI_ACCEL_ACCEL_DEVICE_H_
#define KALDI_ACCEL_ACCEL_DEVICE_H_

#include <cstdio>
#include <cstring>

#include "accel/accel-types.h"

namespace kaldi {
namespace accel {

inline AccelStatus AccelDeviceInitialize() {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  AccelStatus status = static_cast<AccelStatus>(aclInit(NULL));
  return status == ACL_ERROR_REPEAT_INITIALIZE ? kAccelSuccess : status;
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  unsigned int count = 0;
  return static_cast<AccelStatus>(cnrtGetDeviceCount(&count));
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaFree(0));
#else
  return static_cast<AccelStatus>(cudaFree(0));
#endif
}

inline AccelStatus AccelGetDeviceCount(int *count) {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  if (count == NULL) return kAccelInvalidValue;
  uint32_t acl_count = 0;
  AccelStatus status = static_cast<AccelStatus>(aclrtGetDeviceCount(&acl_count));
  *count = static_cast<int>(acl_count);
  return status;
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  if (count == NULL) return kAccelInvalidValue;
  unsigned int cnrt_count = 0;
  AccelStatus status = static_cast<AccelStatus>(cnrtGetDeviceCount(&cnrt_count));
  *count = static_cast<int>(cnrt_count);
  return status;
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaGetDeviceCount(count));
#else
  return static_cast<AccelStatus>(cudaGetDeviceCount(count));
#endif
}

inline AccelStatus AccelSetDevice(int device) {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  return static_cast<AccelStatus>(aclrtSetDevice(static_cast<int32_t>(device)));
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return static_cast<AccelStatus>(cnrtSetDevice(device));
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaSetDevice(device));
#else
  return static_cast<AccelStatus>(cudaSetDevice(device));
#endif
}

inline AccelStatus AccelGetDevice(int *device) {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  if (device == NULL) return kAccelInvalidValue;
  int32_t acl_device = 0;
  AccelStatus status = static_cast<AccelStatus>(aclrtGetDevice(&acl_device));
  *device = static_cast<int>(acl_device);
  return status;
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  if (device == NULL) return kAccelInvalidValue;
  return static_cast<AccelStatus>(cnrtGetDevice(device));
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaGetDevice(device));
#else
  return static_cast<AccelStatus>(cudaGetDevice(device));
#endif
}

inline AccelStatus AccelGetDeviceProperties(AccelDeviceProperties *properties,
                                            int device) {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  if (properties == NULL) return kAccelInvalidValue;
  std::snprintf(properties->name, sizeof(properties->name),
                "Ascend ACL device %d", device);
  return kAccelSuccess;
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  if (properties == NULL) return kAccelInvalidValue;
  return static_cast<AccelStatus>(cnrtGetDeviceProperties(properties, device));
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaGetDeviceProperties(properties, device));
#else
  return static_cast<AccelStatus>(cudaGetDeviceProperties(properties, device));
#endif
}

inline AccelStatus AccelDeviceSynchronize() {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  return static_cast<AccelStatus>(aclrtSynchronizeDevice());
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return static_cast<AccelStatus>(cnrtSyncDevice());
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaDeviceSynchronize());
#else
  return static_cast<AccelStatus>(cudaDeviceSynchronize());
#endif
}

inline AccelStatus AccelDeviceReset() {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  int device = 0;
  AccelStatus status = AccelGetDevice(&device);
  if (status != kAccelSuccess) return status;
  return static_cast<AccelStatus>(aclrtResetDevice(static_cast<int32_t>(device)));
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return static_cast<AccelStatus>(cnrtDeviceReset());
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaDeviceReset());
#else
  return static_cast<AccelStatus>(cudaDeviceReset());
#endif
}

inline AccelStatus AccelDeviceGetName(char *name, int len, int device) {
  if (name == NULL || len <= 0) return kAccelInvalidValue;
  AccelDeviceProperties properties;
  AccelStatus status = AccelGetDeviceProperties(&properties, device);
  if (status != kAccelSuccess) return status;
  std::strncpy(name, properties.name, static_cast<size_t>(len));
  name[len - 1] = '\0';
  return kAccelSuccess;
}

inline AccelStatus AccelMemGetInfo(size_t *free_bytes, size_t *total_bytes) {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  AccelStatus status = static_cast<AccelStatus>(
      aclrtGetMemInfo(ACL_HBM_MEM, free_bytes, total_bytes));
  // Some Ascend devices/runtimes expose device memory as DDR rather than HBM.
  // Preserve the HBM fast path and fall back to DDR when it is unsupported.
  if (status != kAccelSuccess)
    status = static_cast<AccelStatus>(
        aclrtGetMemInfo(ACL_DDR_MEM, free_bytes, total_bytes));
  return status;
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return static_cast<AccelStatus>(cnrtMemGetInfo(free_bytes, total_bytes));
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaMemGetInfo(free_bytes, total_bytes));
#else
  return static_cast<AccelStatus>(cudaMemGetInfo(free_bytes, total_bytes));
#endif
}

inline AccelStatus AccelGetLastError() {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  return kAccelSuccess;
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return static_cast<AccelStatus>(cnrtGetLastError());
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaGetLastError());
#else
  return static_cast<AccelStatus>(cudaGetLastError());
#endif
}

}  // namespace accel
}  // namespace kaldi

#endif  // KALDI_ACCEL_ACCEL_DEVICE_H_
