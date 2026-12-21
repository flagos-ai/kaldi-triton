// accel/accel-sparse.h

#ifndef KALDI_ACCEL_ACCEL_SPARSE_H_
#define KALDI_ACCEL_ACCEL_SPARSE_H_

#include "accel/accel-types.h"

namespace kaldi {
namespace accel {

inline AccelStatus AccelSparseCreate(AccelSparseHandle *handle) {
  return static_cast<AccelStatus>(cusparseCreate(handle));
}

inline AccelStatus AccelSparseDestroy(AccelSparseHandle handle) {
  return static_cast<AccelStatus>(cusparseDestroy(handle));
}

inline AccelStatus AccelSparseSetStream(AccelSparseHandle handle,
                                        AccelStream stream) {
  return static_cast<AccelStatus>(cusparseSetStream(handle, stream));
}

}  // namespace accel
}  // namespace kaldi

#endif  // KALDI_ACCEL_ACCEL_SPARSE_H_
