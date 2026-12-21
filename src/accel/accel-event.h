// accel/accel-event.h

#ifndef KALDI_ACCEL_ACCEL_EVENT_H_
#define KALDI_ACCEL_ACCEL_EVENT_H_

#include "accel/accel-types.h"

namespace kaldi {
namespace accel {

inline AccelStatus AccelEventCreate(AccelEvent *event) {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  return static_cast<AccelStatus>(aclrtCreateEvent(event));
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return static_cast<AccelStatus>(cnrtNotifierCreate(event));
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaEventCreate(event));
#else
  return static_cast<AccelStatus>(cudaEventCreate(event));
#endif
}

inline AccelStatus AccelEventRecord(AccelEvent event, AccelStream stream) {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  return static_cast<AccelStatus>(aclrtRecordEvent(event, stream));
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return static_cast<AccelStatus>(cnrtPlaceNotifier(event, stream));
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaEventRecord(event, stream));
#else
  return static_cast<AccelStatus>(cudaEventRecord(event, stream));
#endif
}

inline AccelStatus AccelEventSynchronize(AccelEvent event) {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  return static_cast<AccelStatus>(aclrtSynchronizeEvent(event));
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return static_cast<AccelStatus>(cnrtWaitNotifier(event));
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaEventSynchronize(event));
#else
  return static_cast<AccelStatus>(cudaEventSynchronize(event));
#endif
}

inline AccelStatus AccelEventDestroy(AccelEvent event) {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  return static_cast<AccelStatus>(aclrtDestroyEvent(event));
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return static_cast<AccelStatus>(cnrtNotifierDestroy(event));
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return static_cast<AccelStatus>(musaEventDestroy(event));
#else
  return static_cast<AccelStatus>(cudaEventDestroy(event));
#endif
}

}  // namespace accel
}  // namespace kaldi

#endif  // KALDI_ACCEL_ACCEL_EVENT_H_
