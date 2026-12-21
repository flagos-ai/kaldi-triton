// accel/accel-blas.h

#ifndef KALDI_ACCEL_ACCEL_BLAS_H_
#define KALDI_ACCEL_ACCEL_BLAS_H_

#include "accel/accel-types.h"

namespace kaldi {
namespace accel {

inline AccelStatus AccelBlasCreate(AccelBlasHandle *handle) {
  return static_cast<AccelStatus>(cublasCreate(handle));
}

inline AccelStatus AccelBlasDestroy(AccelBlasHandle handle) {
  return static_cast<AccelStatus>(cublasDestroy(handle));
}

inline AccelStatus AccelBlasSetStream(AccelBlasHandle handle,
                                      AccelStream stream) {
  return static_cast<AccelStatus>(cublasSetStream(handle, stream));
}

#if CUDA_VERSION >= 9000 && !(HAVE_ACCEL_RUNTIME_HIP == 1 || HAVE_ACCEL_HIP == 1)
inline AccelStatus AccelBlasSetMathMode(AccelBlasHandle handle,
                                        cublasMath_t mode) {
  return static_cast<AccelStatus>(cublasSetMathMode(handle, mode));
}
#endif

}  // namespace accel
}  // namespace kaldi

#endif  // KALDI_ACCEL_ACCEL_BLAS_H_
