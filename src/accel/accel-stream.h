// accel/accel-stream.h

#ifndef KALDI_ACCEL_ACCEL_STREAM_H_
#define KALDI_ACCEL_ACCEL_STREAM_H_

#include "accel/accel-types.h"

namespace kaldi {
namespace accel {

inline AccelStream AccelPerThreadDefaultStream() {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  return NULL;
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return cnrtQueuePerThread;
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return musaStreamPerThread;
#else
  return cudaStreamPerThread;
#endif
}

inline AccelStatus AccelStreamCreate(AccelStream *stream) {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  return static_cast<AccelStatus>(aclrtCreateStream(stream));
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return static_cast<AccelStatus>(cnrtQueueCreate(stream));
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaStreamCreate(stream));
#else
  return static_cast<AccelStatus>(cudaStreamCreate(stream));
#endif
}

inline AccelStatus AccelStreamDestroy(AccelStream stream) {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  return static_cast<AccelStatus>(aclrtDestroyStream(stream));
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return static_cast<AccelStatus>(cnrtQueueDestroy(stream));
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaStreamDestroy(stream));
#else
  return static_cast<AccelStatus>(cudaStreamDestroy(stream));
#endif
}

inline AccelStatus AccelStreamSynchronize(AccelStream stream) {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  return static_cast<AccelStatus>(aclrtSynchronizeStream(stream));
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return static_cast<AccelStatus>(cnrtQueueSync(stream));
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaStreamSynchronize(stream));
#else
  return static_cast<AccelStatus>(cudaStreamSynchronize(stream));
#endif
}

// Synchronize the per-thread accelerator stream for boundary fast paths that
// issue plain (non-stream) AccelMemcpy/AccelMemset calls on resident device
// buffers.  Those synchronous APIs do not establish a dependency on kernels
// already enqueued on the per-thread stream (see the comment above
// AccelMemcpyAsync in accel-memory.h): a plain device-to-host copy can return
// data from before an enqueued kernel ran, and a plain host-to-device copy or
// memset can be overwritten by an enqueued kernel that runs after it.  Calling
// this first makes such boundary paths observe completed kernel output, and
// the plain calls themselves complete before anything enqueued later on the
// stream.
inline AccelStatus AccelSyncResidentBoundary() {
  return AccelStreamSynchronize(AccelPerThreadDefaultStream());
}

}  // namespace accel
}  // namespace kaldi

#endif  // KALDI_ACCEL_ACCEL_STREAM_H_
