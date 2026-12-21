// accel/accel-solver.h

#ifndef KALDI_ACCEL_ACCEL_SOLVER_H_
#define KALDI_ACCEL_ACCEL_SOLVER_H_

#include "accel/accel-types.h"

namespace kaldi {
namespace accel {

#if CUDA_VERSION >= 9010
inline AccelStatus AccelSolverDnCreate(AccelSolverDnHandle *handle) {
  return static_cast<AccelStatus>(cusolverDnCreate(handle));
}

inline AccelStatus AccelSolverDnDestroy(AccelSolverDnHandle handle) {
  return static_cast<AccelStatus>(cusolverDnDestroy(handle));
}

inline AccelStatus AccelSolverDnSetStream(AccelSolverDnHandle handle,
                                          AccelStream stream) {
  return static_cast<AccelStatus>(cusolverDnSetStream(handle, stream));
}
#endif

}  // namespace accel
}  // namespace kaldi

#endif  // KALDI_ACCEL_ACCEL_SOLVER_H_
