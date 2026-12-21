// accel/accel-memory.h

#ifndef KALDI_ACCEL_ACCEL_MEMORY_H_
#define KALDI_ACCEL_ACCEL_MEMORY_H_

#include <stdint.h>

#include "accel/accel-types.h"

namespace kaldi {
namespace accel {

struct AccelPointerAttributes {
  AccelStatus status;
  bool is_device;
  bool is_host;
  int device;
  int memory_type;

  AccelPointerAttributes()
      : status(kAccelInvalidValue),
        is_device(false),
        is_host(false),
        device(-1),
        memory_type(-1) {}
};

struct AccelStagingBuffer {
  void *ptr;
  size_t bytes;
  bool owned;

  AccelStagingBuffer() : ptr(NULL), bytes(0), owned(false) {}
};

inline AccelStatus AccelMalloc(void **ptr, size_t size) {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  return static_cast<AccelStatus>(aclrtMalloc(ptr, size, ACL_MEM_MALLOC_NORMAL_ONLY));
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return static_cast<AccelStatus>(cnrtMalloc(ptr, size));
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaMalloc(ptr, size));
#else
  return static_cast<AccelStatus>(cudaMalloc(ptr, size));
#endif
}

inline AccelStatus AccelMallocPitch(void **ptr, size_t *pitch,
                                    size_t row_bytes, size_t num_rows) {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  if (pitch == NULL) return kAccelInvalidValue;
  *pitch = row_bytes;
  return AccelMalloc(ptr, row_bytes * num_rows);
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  if (pitch == NULL) return kAccelInvalidValue;
  *pitch = row_bytes;
  return AccelMalloc(ptr, row_bytes * num_rows);
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaMallocPitch(ptr, pitch, row_bytes, num_rows));
#else
  return static_cast<AccelStatus>(cudaMallocPitch(ptr, pitch, row_bytes, num_rows));
#endif
}

inline AccelStatus AccelFree(void *ptr) {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  return static_cast<AccelStatus>(aclrtFree(ptr));
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return static_cast<AccelStatus>(cnrtFree(ptr));
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaFree(ptr));
#else
  return static_cast<AccelStatus>(cudaFree(ptr));
#endif
}

inline AccelStatus AccelPointerGetAttributes(AccelPointerAttributes *attrs,
                                             const void *ptr) {
  if (attrs == NULL || ptr == NULL) return kAccelInvalidValue;
  attrs->status = kAccelInvalidValue;
  attrs->is_device = false;
  attrs->is_host = false;
  attrs->device = -1;
  attrs->memory_type = -1;
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  aclrtPtrAttributes acl_attrs;
  AccelStatus status = static_cast<AccelStatus>(
      aclrtPointerGetAttributes(const_cast<void *>(ptr), &acl_attrs));
  attrs->status = status;
  if (status == kAccelSuccess) {
    attrs->device = static_cast<int>(acl_attrs.location.id);
    attrs->memory_type = static_cast<int>(acl_attrs.location.type);
    attrs->is_device = attrs->memory_type == 1;
    attrs->is_host = attrs->memory_type == 0;
  } else {
    attrs->is_host = true;
  }
  return status;
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  attrs->is_host = true;
  return kAccelInvalidValue;
#elif HAVE_ACCEL_RUNTIME_HIP == 1 || HAVE_ACCEL_HIP == 1
  hipPointerAttribute_t hip_attrs;
  AccelStatus status = static_cast<AccelStatus>(
      hipPointerGetAttributes(&hip_attrs, ptr));
  attrs->status = status;
  if (status == kAccelSuccess) {
    attrs->device = hip_attrs.device;
    attrs->memory_type = static_cast<int>(hip_attrs.memoryType);
    attrs->is_device = hip_attrs.memoryType == hipMemoryTypeDevice;
    attrs->is_host = hip_attrs.memoryType == hipMemoryTypeHost;
  } else {
    attrs->is_host = true;
  }
  return status;
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  attrs->is_host = true;
  return kAccelInvalidValue;
#else
  cudaPointerAttributes cuda_attrs;
  AccelStatus status = static_cast<AccelStatus>(
      cudaPointerGetAttributes(&cuda_attrs, ptr));
  attrs->status = status;
  if (status == kAccelSuccess) {
    attrs->device = cuda_attrs.device;
#if CUDART_VERSION >= 10000
    attrs->memory_type = static_cast<int>(cuda_attrs.type);
    attrs->is_device = cuda_attrs.type == cudaMemoryTypeDevice;
    attrs->is_host = cuda_attrs.type == cudaMemoryTypeHost;
#else
    attrs->memory_type = static_cast<int>(cuda_attrs.memoryType);
    attrs->is_device = cuda_attrs.memoryType == cudaMemoryTypeDevice;
    attrs->is_host = cuda_attrs.memoryType == cudaMemoryTypeHost;
#endif
  } else {
    attrs->is_host = true;
  }
  return status;
#endif
}

inline bool AccelPointerIsDevice(const void *ptr, int expected_device = -1) {
  AccelPointerAttributes attrs;
  AccelPointerGetAttributes(&attrs, ptr);
  return attrs.is_device &&
         (expected_device < 0 || attrs.device == expected_device);
}

inline int AccelPointerDeviceId(const void *ptr) {
  AccelPointerAttributes attrs;
  AccelPointerGetAttributes(&attrs, ptr);
  return attrs.is_device ? attrs.device : -1;
}

inline bool AccelPointerIsHost(const void *ptr) {
  AccelPointerAttributes attrs;
  AccelPointerGetAttributes(&attrs, ptr);
  return attrs.is_host || !attrs.is_device;
}

inline AccelStatus AccelMemcpy(void *dst, const void *src, size_t count,
                               AccelMemcpyKind kind) {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  return static_cast<AccelStatus>(aclrtMemcpy(dst, count, src, count, kind));
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return static_cast<AccelStatus>(cnrtMemcpy(dst, const_cast<void *>(src), count, kind));
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaMemcpy(dst, src, count, kind));
#else
  return static_cast<AccelStatus>(cudaMemcpy(dst, src, count, kind));
#endif
}

// Queue-ordered copy used when a producer kernel has been enqueued on the
// accelerator's per-thread stream.  The synchronous cnrtMemcpy API does not
// establish a dependency on work already queued on that stream; using the
// async variant here prevents a resident D2D copy from observing stale data.
inline AccelStatus AccelMemcpyAsync(void *dst, const void *src, size_t count,
                                    AccelMemcpyKind kind, AccelStream stream) {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  return static_cast<AccelStatus>(aclrtMemcpyAsync(
      dst, count, src, count, kind, stream));
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return static_cast<AccelStatus>(cnrtMemcpyAsync(
      dst, const_cast<void *>(src), count, stream, kind));
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaMemcpyAsync(
      dst, src, count, kind, stream));
#else
  return static_cast<AccelStatus>(cudaMemcpyAsync(
      dst, src, count, kind, stream));
#endif
}

inline AccelStagingBuffer AccelStageHostToDevice(const void *host_ptr,
                                                 size_t bytes,
                                                 int expected_device = -1) {
  AccelStagingBuffer stage;
  stage.ptr = const_cast<void *>(host_ptr);
  stage.bytes = bytes;
  if (host_ptr == NULL || bytes == 0 ||
      AccelPointerIsDevice(host_ptr, expected_device)) {
    return stage;
  }
  AccelStatus status = AccelMalloc(&stage.ptr, bytes);
  if (status != kAccelSuccess) {
    stage.ptr = const_cast<void *>(host_ptr);
    return stage;
  }
  status = AccelMemcpy(stage.ptr, host_ptr, bytes, kAccelMemcpyHostToDevice);
  if (status != kAccelSuccess) {
    AccelFree(stage.ptr);
    stage.ptr = const_cast<void *>(host_ptr);
    return stage;
  }
  stage.owned = true;
  return stage;
}

inline AccelStatus AccelStageDeviceToHost(void *host_ptr,
                                          const AccelStagingBuffer &stage) {
  if (!stage.owned) return kAccelSuccess;
  if (host_ptr == NULL || stage.ptr == NULL) return kAccelInvalidValue;
  return AccelMemcpy(host_ptr, stage.ptr, stage.bytes,
                     kAccelMemcpyDeviceToHost);
}

inline AccelStatus AccelFreeStagingBuffer(AccelStagingBuffer *stage) {
  if (stage == NULL || !stage->owned || stage->ptr == NULL) return kAccelSuccess;
  AccelStatus status = AccelFree(stage->ptr);
  if (status == kAccelSuccess) {
    stage->ptr = NULL;
    stage->owned = false;
    stage->bytes = 0;
  }
  return status;
}

inline AccelStatus AccelMemset(void *ptr, int value, size_t count) {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  return static_cast<AccelStatus>(aclrtMemset(ptr, count, value, count));
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return static_cast<AccelStatus>(cnrtMemset(ptr, value, count));
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaMemset(ptr, value, count));
#else
  return static_cast<AccelStatus>(cudaMemset(ptr, value, count));
#endif
}

// Stream-ordered 1D memset.  Unlike plain AccelMemset, this establishes a
// dependency on kernels already enqueued on the same stream and completes
// before anything enqueued later, so callers issuing it on the per-thread
// default stream need no separate boundary synchronization.  ACL has no
// stream-ordered memset entry point; see AccelMemset2DAsync for the
// boolean fallback convention used by that runtime.
inline AccelStatus AccelMemsetAsync(void *ptr, int value, size_t count,
                                     AccelStream stream) {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  return static_cast<AccelStatus>(aclrtMemsetAsync(ptr, count, value, count, stream));
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaMemsetAsync(ptr, value, count, stream));
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  // cnrtMemsetAsync is queue-ordered, unlike the plain synchronous
  // cnrtMemset: it waits for work already enqueued on the same queue.
  return static_cast<AccelStatus>(cnrtMemsetAsync(ptr, value, count, stream));
#else
  return static_cast<AccelStatus>(cudaMemsetAsync(ptr, value, count, stream));
#endif
}

// Single-call strided clear over a device matrix region (pitch in bytes,
// width in bytes, height in rows), stream-ordered like AccelMemsetAsync.
// Returns false on runtimes without a 2D memset entry point (ACL, CNRT) so
// callers keep their per-row fallback loop. A single 2D operation avoids
// one runtime call per row when clearing a padded CuMatrix.
inline bool AccelMemset2DAsync(void *ptr, size_t pitch, int value,
                               size_t width_bytes, size_t height,
                               AccelStream stream) {
#if HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  AccelCheck(static_cast<AccelStatus>(musaMemset2DAsync(
                 ptr, pitch, value, width_bytes, height, stream)),
             "AccelMemset2DAsync");
  return true;
#elif HAVE_ACCEL_RUNTIME_HIP == 1 || HAVE_ACCEL_HIP == 1
  AccelCheck(static_cast<AccelStatus>(hipMemset2DAsync(
                 ptr, pitch, value, width_bytes, height, stream)),
             "AccelMemset2DAsync");
  return true;
#elif HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1 || \
    HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return false;
#else
  AccelCheck(static_cast<AccelStatus>(cudaMemset2DAsync(
                 ptr, pitch, value, width_bytes, height, stream)),
             "AccelMemset2DAsync");
  return true;
#endif
}

// Single-call strided copy between host/device matrices (pitches in bytes,
// width in bytes, height in rows), stream-ordered like AccelMemcpyAsync.
// Returns false on runtimes without a 2D copy entry point (ACL, CNRT) so
// callers keep their per-row fallback loop. Like AccelMemset2DAsync, this
// avoids one runtime call per row for padded matrices.
inline bool AccelMemcpy2DAsync(void *dst, size_t dpitch, const void *src,
                               size_t spitch, size_t width_bytes,
                               size_t height, AccelMemcpyKind kind,
                               AccelStream stream) {
#if HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  AccelCheck(static_cast<AccelStatus>(musaMemcpy2DAsync(
                 dst, dpitch, src, spitch, width_bytes, height, kind, stream)),
             "AccelMemcpy2DAsync");
  return true;
#elif HAVE_ACCEL_RUNTIME_HIP == 1 || HAVE_ACCEL_HIP == 1
  AccelCheck(static_cast<AccelStatus>(hipMemcpy2DAsync(
                 dst, dpitch, src, spitch, width_bytes, height, kind, stream)),
             "AccelMemcpy2DAsync");
  return true;
#elif HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1 || \
    HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return false;
#else
  AccelCheck(static_cast<AccelStatus>(cudaMemcpy2DAsync(
                 dst, dpitch, src, spitch, width_bytes, height, kind, stream)),
             "AccelMemcpy2DAsync");
  return true;
#endif
}

}  // namespace accel
}  // namespace kaldi

#endif  // KALDI_ACCEL_ACCEL_MEMORY_H_
