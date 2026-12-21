#ifndef KALDI_MUSA_COMPAT_CUDA_PROFILER_API_H_
#define KALDI_MUSA_COMPAT_CUDA_PROFILER_API_H_

// No-op cuProfiler shim for MUSA builds. MUSA has no public profiler start/
// stop API equivalent, so these calls do nothing (kaldi only uses them to
// bracket profiling regions).
#include <musa_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

#define cudaProfilerInitialize() ((musaError_t)0)
#define cudaProfilerStart() ((musaError_t)0)
#define cudaProfilerStop() ((musaError_t)0)

#ifdef __cplusplus
}
#endif

#endif  // KALDI_MUSA_COMPAT_CUDA_PROFILER_API_H_
