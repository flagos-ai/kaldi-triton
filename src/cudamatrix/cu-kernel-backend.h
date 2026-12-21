// cudamatrix/cu-kernel-backend.h
//
// Backend selector for native-CUDA vs migrated-kernel dispatch.
// Reads KALDI_KERNEL_BACKEND environment variable at first use.
//
// Usage:
//   export KALDI_KERNEL_BACKEND=cuda     # native CUDA kernels (NVIDIA only)
//   export KALDI_KERNEL_BACKEND=triton   # migrated unified kernel scheme
//
// Platform-specific migrated implementations must be hidden behind the
// migrated scheme and must not introduce additional backend semantics here.
//
// This header is included by cu-kernels.h to enable dispatch.
// Do NOT include CUDA, Triton, or NPU headers here — keep it dependency-free.

#ifndef KALDI_CUDAMATRIX_CU_KERNEL_BACKEND_H_
#define KALDI_CUDAMATRIX_CU_KERNEL_BACKEND_H_

#include <cstdlib>   // getenv
#include <cstring>   // strcmp
#include <cstdio>    // fprintf
#include <mutex>
#include <string>
#include <vector>
#include <cstdint>

namespace kaldi {

// Supported backend semantics.
enum class KernelBackend {
  kCUDA,    // Native CUDA kernels (default, original Kaldi implementation)
  kTriton,  // Migrated unified kernel scheme on all non-native paths
};

// Returns the active backend, determined once at first call.
//
// Priority order:
//   1. KALDI_KERNEL_BACKEND env var: "cuda" | "triton"
//   2. Default: kCUDA
//
// Thread-safe: uses std::once_flag for initialization.
inline KernelBackend GetKernelBackend() {
#if defined(HAVE_ACCEL) && HAVE_ACCEL == 1 && (!defined(HAVE_CUDA) || HAVE_CUDA == 0)
  static KernelBackend backend = KernelBackend::kTriton;
#else
  static KernelBackend backend = KernelBackend::kCUDA;
#endif
  static std::once_flag init_flag;

  std::call_once(init_flag, []() {
    const char* env = std::getenv("KALDI_KERNEL_BACKEND");
    if (env != nullptr) {
      if (std::strcmp(env, "triton") == 0) {
        backend = KernelBackend::kTriton;
      }
      // "cuda" or any other value -> kCUDA (default)
    }
  });

  return backend;
}

inline bool UseTritonBackend() {
  bool enabled = GetKernelBackend() == KernelBackend::kTriton;
  if (enabled) {
    static std::once_flag evidence_flag;
    std::call_once(evidence_flag, []() {
      std::fprintf(stderr,
                   "KALDI_TRITON_OP_EVIDENCE backend=triton selector=kaldi\n");
    });
  }
  return enabled;
}

// Diagnostic-only switch: keep the global Triton selector enabled but route
// the two row-normalization primitives used by BatchNorm through native CUDA.
// This is not used by formal performance runs and must never be treated as a
// Triton performance result.
inline bool UseTritonBatchnormBackend() {
  return UseTritonBackend() &&
         std::getenv("KALDI_TRITON_NNET_BATCHNORM_CUDA_FALLBACK") == nullptr;
}


inline void LogTritonOpEvidence(const char* module, const char* kernel) {
  static std::mutex evidence_mutex;
  static std::vector<std::string> seen;
  std::string key = std::string(module != nullptr ? module : "unknown") + ":" +
                    (kernel != nullptr ? kernel : "unknown");
  {
    std::lock_guard<std::mutex> lock(evidence_mutex);
    for (size_t i = 0; i < seen.size(); ++i) {
      if (seen[i] == key) return;
    }
    seen.push_back(key);
  }
  std::fprintf(stderr,
               "KALDI_TRITON_OP_EVIDENCE backend=triton module=%s kernel=%s\n",
               module != nullptr ? module : "unknown",
               kernel != nullptr ? kernel : "unknown");
}

// The nnet3 executor sets this short-lived context around each Propagate
// command.  It lets the low-level GEMM dispatch logger identify the exact
// computation command/component without changing the public CuMatrix API.
inline int32_t& TritonNnetCommandContext() {
  static thread_local int32_t command = -1;
  return command;
}
inline const char*& TritonNnetComponentContext() {
  static thread_local const char* component = nullptr;
  return component;
}
inline int64_t& TritonNnetInstanceContext() {
  static thread_local int64_t instance = -1;
  return instance;
}

inline void SetTritonNnetCommandContext(int32_t command,
                                        const char* component,
                                        int64_t instance = -1) {
  TritonNnetCommandContext() = command;
  TritonNnetComponentContext() = component;
  TritonNnetInstanceContext() = instance;
}

inline void ClearTritonNnetCommandContext() {
  TritonNnetCommandContext() = -1;
  TritonNnetComponentContext() = nullptr;
  TritonNnetInstanceContext() = -1;
}

inline void LogTritonGemmDispatch(const char* module, const char* kernel,
                                  const char* trans_a, const char* trans_b,
                                  int32_t m, int32_t n, int32_t k,
                                  int32_t lda, int32_t ldb, int32_t ldc,
                                  float alpha, float beta) {
  // Command 13 is the known lda.tdnn1.affine boundary.  Emit an exact,
  // machine-readable record for every such dispatch; an explicit env switch
  // can additionally enable records for all other nnet3 GEMMs.
  const bool trace_all = std::getenv("KALDI_TRITON_GEMM_TRACE") != nullptr;
  if (TritonNnetCommandContext() != 13 && !trace_all) return;
  std::fprintf(stderr,
               "KALDI_TRITON_GEMM_DISPATCH backend=triton module=%s "
               "kernel=%s command=%d component=%s transA=%s transB=%s "
               "M=%d N=%d K=%d lda=%d ldb=%d ldc=%d alpha=%.9g beta=%.9g "
               "reduction=tl_dot_ieee_block32 instance=%lld\n",
               module != nullptr ? module : "unknown",
               kernel != nullptr ? kernel : "unknown", TritonNnetCommandContext(),
               TritonNnetComponentContext() != nullptr ? TritonNnetComponentContext()
                                                        : "unknown",
               trans_a != nullptr ? trans_a : "?",
               trans_b != nullptr ? trans_b : "?", m, n, k, lda, ldb, ldc,
               alpha, beta, static_cast<long long>(TritonNnetInstanceContext()));
}

inline std::mutex& TritonDispatchMutex() {
  static std::mutex mutex;
  return mutex;
}

}  // namespace kaldi

#endif  // KALDI_CUDAMATRIX_CU_KERNEL_BACKEND_H_
