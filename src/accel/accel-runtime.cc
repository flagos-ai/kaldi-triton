// accel/accel-runtime.cc

#include "accel/accel-common.h"

#include <cstdlib>
#include <string>

#include "base/kaldi-error.h"

namespace kaldi {
namespace accel {

namespace {

std::string NormalizePlatformName(const char *name) {
  if (name == NULL) return "";
  std::string value(name);
  for (size_t i = 0; i < value.size(); ++i) {
    if (value[i] >= 'A' && value[i] <= 'Z') value[i] = value[i] - 'A' + 'a';
    if (value[i] == '_') value[i] = '-';
  }
  if (value == "rocm" || value == "hip" || value == "bw1000-amd-gfx936") {
    return "hygon";
  }
  if (value == "npu") return "ascend";
  if (value == "mlu" || value == "cnrt" || value == "cnnl") return "cambricon";
  if (value == "moore-threads" || value == "musa-s5000" || value == "musa") return "mtt";
  if (value == "thead" || value == "hggc") return "t-head";
  return value;
}

}  // namespace

const char* AccelBuildPlatform() {
#if HAVE_ACCEL_ASCEND == 1 || HAVE_ACCEL_ACL == 1 || HAVE_ACCEL_RUNTIME_ACL == 1
  return "ascend";
#elif HAVE_ACCEL_CAMBRICON == 1 || HAVE_ACCEL_CNRT == 1 || HAVE_ACCEL_RUNTIME_CNRT == 1
  return "cambricon";
#elif HAVE_ACCEL_HYGON == 1 || HAVE_ACCEL_HIP == 1 || HAVE_ACCEL_RUNTIME_HIP == 1
  return "hygon";
#elif HAVE_ACCEL_MTT == 1 || HAVE_ACCEL_MUSA == 1 || HAVE_ACCEL_RUNTIME_MUSA == 1
  return "mtt";
#elif HAVE_ACCEL_THEAD == 1 || HAVE_ACCEL_HGGC == 1 || HAVE_ACCEL_RUNTIME_HGGC == 1
  return "t-head";
#elif HAVE_ACCEL_NVIDIA == 1 || HAVE_ACCEL_CUDA == 1
  return "nvidia";
#else
  return "unknown";
#endif
}

const char* AccelRuntimeName() {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  return "acl";
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return "cnrt";
#elif HAVE_ACCEL_RUNTIME_HIP == 1 || HAVE_ACCEL_HIP == 1
  return "hip";
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return "musa";
#elif HAVE_ACCEL_RUNTIME_HGGC == 1 || HAVE_ACCEL_HGGC == 1
  return "hggc";
#elif HAVE_ACCEL_RUNTIME_CUDA == 1 || HAVE_ACCEL_CUDA == 1
  return "cuda";
#else
  return "unknown";
#endif
}

const char* AccelKernelBackendFromEnv() {
  const char *backend = std::getenv("KALDI_KERNEL_BACKEND");
  return backend == NULL ? "" : backend;
}

const char* AccelRequestedPlatformFromEnv() {
  const char *platform = std::getenv("KALDI_ACCELERATOR_PLATFORM");
  if (platform != NULL && platform[0] != '\0') return platform;
  platform = std::getenv("KALDI_TEST_PLATFORM");
  return platform == NULL ? "" : platform;
}

const char* AccelGetErrorString(AccelStatus status) {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
  if (status == kAccelSuccess) return "success";
  const char *message = aclGetRecentErrMsg();
  return message != NULL && message[0] != '\0' ? message : "ACL runtime error";
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
  return cnrtGetErrorStr(static_cast<cnrtRet_t>(status));
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
  return musaGetErrorString(static_cast<musaError_t>(status));
#else
  return cudaGetErrorString(static_cast<cudaError_t>(status));
#endif
}

void AccelCheck(AccelStatus status, const char *call) {
  if (status != kAccelSuccess) {
    KALDI_ERR << "accelerator status " << status << " : \""
              << AccelGetErrorString(status) << "\" returned from '"
              << call << "'";
  }
}

void ValidateRequestedAcceleratorPlatformOrDie() {
  std::string requested = NormalizePlatformName(AccelRequestedPlatformFromEnv());
  if (requested.empty() || requested == "unknown") return;
  std::string configured = NormalizePlatformName(AccelBuildPlatform());
  if (requested != configured) {
    KALDI_ERR << "Requested accelerator platform '" << requested
              << "' does not match compiled accelerator platform '"
              << configured << "'";
  }
}

}  // namespace accel
}  // namespace kaldi
