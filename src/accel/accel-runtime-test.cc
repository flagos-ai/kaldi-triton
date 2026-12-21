// accel/accel-runtime-test.cc

#include <cstring>
#include <vector>

#if !(HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1 || HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1 || HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1 || HAVE_ACCEL_RUNTIME_HGGC == 1 || HAVE_ACCEL_HGGC == 1)
#include "accel/accel-blas.h"
#endif
#include "accel/accel-common.h"
#include "accel/accel-device.h"
#include "accel/accel-event.h"
#include "accel/accel-memory.h"
#if !(HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1 || HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1 || HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1 || HAVE_ACCEL_RUNTIME_HGGC == 1 || HAVE_ACCEL_HGGC == 1)
#include "accel/accel-rand.h"
#include "accel/accel-solver.h"
#include "accel/accel-sparse.h"
#endif
#include "accel/accel-stream.h"
#include "base/kaldi-error.h"

namespace kaldi {
namespace accel {

namespace {

const char* VendorApiForEvidence(const char *api) {
#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1
#define ACCEL_VENDOR_API(accel_api, cuda_api, hip_api, musa_api, acl_api, cnrt_api) \
  if (std::strcmp(api, #accel_api) == 0) return acl_api
#elif HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1
#define ACCEL_VENDOR_API(accel_api, cuda_api, hip_api, musa_api, acl_api, cnrt_api) \
  if (std::strcmp(api, #accel_api) == 0) return cnrt_api
#elif HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1
#define ACCEL_VENDOR_API(accel_api, cuda_api, hip_api, musa_api, acl_api, cnrt_api) \
  if (std::strcmp(api, #accel_api) == 0) return musa_api
#elif HAVE_ACCEL_RUNTIME_HIP == 1 || HAVE_ACCEL_HIP == 1
#define ACCEL_VENDOR_API(accel_api, cuda_api, hip_api, musa_api, acl_api, cnrt_api) \
  if (std::strcmp(api, #accel_api) == 0) return hip_api
#else
#define ACCEL_VENDOR_API(accel_api, cuda_api, hip_api, musa_api, acl_api, cnrt_api) \
  if (std::strcmp(api, #accel_api) == 0) return cuda_api
#endif

  ACCEL_VENDOR_API(AccelDeviceInitialize, "cudaFree(0)", "hipFree(0)",
                   "musaFree(0)", "aclInit", "cnrtGetDeviceCount");
  ACCEL_VENDOR_API(AccelGetDeviceCount, "cudaGetDeviceCount",
                   "hipGetDeviceCount", "musaGetDeviceCount",
                   "aclrtGetDeviceCount", "cnrtGetDeviceCount");
  ACCEL_VENDOR_API(AccelSetDevice, "cudaSetDevice", "hipSetDevice",
                   "musaSetDevice", "aclrtSetDevice", "cnrtSetDevice");
  ACCEL_VENDOR_API(AccelGetDevice, "cudaGetDevice", "hipGetDevice",
                   "musaGetDevice", "aclrtGetDevice", "cnrtGetDevice");
  ACCEL_VENDOR_API(AccelDeviceGetName, "cudaGetDeviceProperties",
                   "hipGetDeviceProperties", "musaGetDeviceProperties",
                   "partial-aclrtGetDeviceInfo", "cnrtGetDeviceProperties");
  ACCEL_VENDOR_API(AccelMemGetInfo, "cudaMemGetInfo", "hipMemGetInfo",
                   "musaMemGetInfo", "aclrtGetMemInfo", "cnrtMemGetInfo");
  ACCEL_VENDOR_API(AccelMalloc, "cudaMalloc", "hipMalloc", "musaMalloc",
                   "aclrtMalloc", "cnrtMalloc");
  ACCEL_VENDOR_API(AccelMemcpy, "cudaMemcpy", "hipMemcpy", "musaMemcpy",
                   "aclrtMemcpy", "cnrtMemcpy");
  ACCEL_VENDOR_API(AccelPointerGetAttributes, "cudaPointerGetAttributes",
                   "hipPointerGetAttributes", "unknown_needs_sdk_check",
                   "aclrtPointerGetAttributes", "unknown_needs_sdk_check");
  ACCEL_VENDOR_API(AccelStageHostToDevice, "cudaMalloc+cudaMemcpy",
                   "hipMalloc+hipMemcpy", "musaMalloc+musaMemcpy",
                   "aclrtMalloc+aclrtMemcpy", "cnrtMalloc+cnrtMemcpy");
  ACCEL_VENDOR_API(AccelStageDeviceToHost, "cudaMemcpy", "hipMemcpy",
                   "musaMemcpy", "aclrtMemcpy", "cnrtMemcpy");
  ACCEL_VENDOR_API(AccelFreeStagingBuffer, "cudaFree", "hipFree",
                   "musaFree", "aclrtFree", "cnrtFree");
  ACCEL_VENDOR_API(AccelFree, "cudaFree", "hipFree", "musaFree",
                   "aclrtFree", "cnrtFree");
  ACCEL_VENDOR_API(AccelStreamCreate, "cudaStreamCreate", "hipStreamCreate",
                   "musaStreamCreate", "aclrtCreateStream",
                   "cnrtQueueCreate");
  ACCEL_VENDOR_API(AccelStreamSynchronize, "cudaStreamSynchronize",
                   "hipStreamSynchronize", "musaStreamSynchronize",
                   "aclrtSynchronizeStream", "cnrtQueueSync");
  ACCEL_VENDOR_API(AccelStreamDestroy, "cudaStreamDestroy",
                   "hipStreamDestroy", "musaStreamDestroy",
                   "aclrtDestroyStream", "cnrtQueueDestroy");
  ACCEL_VENDOR_API(AccelEventCreate, "cudaEventCreate", "hipEventCreate",
                   "musaEventCreate", "aclrtCreateEvent",
                   "cnrtNotifierCreate");
  ACCEL_VENDOR_API(AccelEventRecord, "cudaEventRecord", "hipEventRecord",
                   "musaEventRecord", "aclrtRecordEvent",
                   "cnrtPlaceNotifier");
  ACCEL_VENDOR_API(AccelEventSynchronize, "cudaEventSynchronize",
                   "hipEventSynchronize", "musaEventSynchronize",
                   "aclrtSynchronizeEvent", "cnrtWaitNotifier");
  ACCEL_VENDOR_API(AccelEventDestroy, "cudaEventDestroy", "hipEventDestroy",
                   "musaEventDestroy", "aclrtDestroyEvent",
                   "cnrtNotifierDestroy");
  ACCEL_VENDOR_API(AccelGetErrorString, "cudaGetErrorString",
                   "hipGetErrorString", "musaGetErrorString",
                   "aclGetRecentErrMsg", "cnrtGetErrorStr");
  ACCEL_VENDOR_API(AccelDeviceSynchronize, "cudaDeviceSynchronize",
                   "hipDeviceSynchronize", "musaDeviceSynchronize",
                   "aclrtSynchronizeDevice", "cnrtSyncDevice");

#undef ACCEL_VENDOR_API
  return "unknown";
}

void LogApiEvidence(const char *api, AccelStatus status) {
  KALDI_LOG << "ACCEL_API_EVIDENCE"
            << " api=" << api
            << " platform=" << AccelBuildPlatform()
            << " runtime=" << AccelRuntimeName()
            << " vendor=" << VendorApiForEvidence(api)
            << " status="
            << (status == kAccelSuccess ? "success" : AccelGetErrorString(status));
}

void AccelCheckEvidence(AccelStatus status, const char *api) {
  LogApiEvidence(api, status);
  AccelCheck(status, api);
}

}  // namespace

void UnitTestAccelRuntime() {
  ValidateRequestedAcceleratorPlatformOrDie();

#if HAVE_ACCEL_RUNTIME_ACL == 1 || HAVE_ACCEL_ACL == 1 || HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1 || HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1 || HAVE_ACCEL_RUNTIME_HGGC == 1 || HAVE_ACCEL_HGGC == 1
  AccelCheckEvidence(AccelDeviceInitialize(), "AccelDeviceInitialize");

  int device_count = 0;
  AccelCheckEvidence(AccelGetDeviceCount(&device_count), "AccelGetDeviceCount");
  if (device_count <= 0) {
    KALDI_ERR << "No accelerator devices visible to accel runtime";
  }

  AccelCheckEvidence(AccelSetDevice(0), "AccelSetDevice");
  int current_device = -1;
  AccelCheckEvidence(AccelGetDevice(&current_device), "AccelGetDevice");
  if (current_device != 0) {
    KALDI_ERR << "accelerator current device mismatch: expected 0, got "
              << current_device;
  }

  char device_name[256];
  AccelCheckEvidence(AccelDeviceGetName(device_name, sizeof(device_name), 0),
                     "AccelDeviceGetName");

  size_t free_bytes = 0;
  size_t total_bytes = 0;
  AccelCheckEvidence(AccelMemGetInfo(&free_bytes, &total_bytes),
                     "AccelMemGetInfo");

  AccelStream stream = NULL;
  AccelCheckEvidence(AccelStreamCreate(&stream), "AccelStreamCreate");
  AccelEvent event = NULL;
  AccelCheckEvidence(AccelEventCreate(&event), "AccelEventCreate");
  AccelCheckEvidence(AccelEventRecord(event, stream), "AccelEventRecord");
  AccelCheckEvidence(AccelEventSynchronize(event), "AccelEventSynchronize");

  void *device_ptr = NULL;
  std::vector<char> host_src(4096, 7);
  std::vector<char> host_dst(4096, 0);
  AccelCheckEvidence(AccelMalloc(&device_ptr, host_src.size()), "AccelMalloc");
  AccelCheckEvidence(AccelMemcpy(device_ptr, host_src.data(), host_src.size(),
                                 kAccelMemcpyHostToDevice),
                     "AccelMemcpy");
  AccelCheckEvidence(AccelDeviceSynchronize(), "AccelDeviceSynchronize");
  AccelCheckEvidence(AccelMemcpy(host_dst.data(), device_ptr, host_dst.size(),
                                 kAccelMemcpyDeviceToHost),
                     "AccelMemcpy");
  for (size_t i = 0; i < host_dst.size(); ++i) {
    if (host_dst[i] != host_src[i]) {
      KALDI_ERR << "AccelMemcpy verification failed at byte " << i;
    }
  }

  AccelPointerAttributes host_attrs;
  AccelStatus host_attr_status =
      AccelPointerGetAttributes(&host_attrs, host_src.data());
  LogApiEvidence("AccelPointerGetAttributes", host_attr_status);
  AccelPointerAttributes device_attrs;
#if HAVE_ACCEL_RUNTIME_CNRT == 1 || HAVE_ACCEL_CNRT == 1 || HAVE_ACCEL_RUNTIME_MUSA == 1 || HAVE_ACCEL_MUSA == 1 || HAVE_ACCEL_RUNTIME_HGGC == 1 || HAVE_ACCEL_HGGC == 1
  AccelStatus device_attr_status =
      AccelPointerGetAttributes(&device_attrs, device_ptr);
  LogApiEvidence("AccelPointerGetAttributes", device_attr_status);
#else
  AccelCheckEvidence(AccelPointerGetAttributes(&device_attrs, device_ptr),
                     "AccelPointerGetAttributes");
  if (!device_attrs.is_device || device_attrs.device != current_device) {
    KALDI_ERR << "device pointer residency mismatch: is_device="
              << device_attrs.is_device << ", device=" << device_attrs.device
              << ", expected=" << current_device;
  }
  if (!AccelPointerIsDevice(device_ptr, current_device)) {
    KALDI_ERR << "AccelPointerIsDevice failed for AccelMalloc pointer";
  }
  if (AccelPointerDeviceId(device_ptr) != current_device) {
    KALDI_ERR << "AccelPointerDeviceId mismatch";
  }
#endif
  if (!AccelPointerIsHost(host_src.data())) {
    KALDI_ERR << "AccelPointerIsHost failed for std::vector storage";
  }

  AccelStagingBuffer staged =
      AccelStageHostToDevice(host_src.data(), host_src.size(), current_device);
  LogApiEvidence("AccelStageHostToDevice",
                 staged.owned ? kAccelSuccess : kAccelInvalidValue);
  if (!staged.owned) {
    KALDI_ERR << "AccelStageHostToDevice did not create a staging buffer";
  }
  std::vector<char> staged_dst(host_src.size(), 0);
  AccelCheckEvidence(AccelStageDeviceToHost(staged_dst.data(), staged),
                     "AccelStageDeviceToHost");
  for (size_t i = 0; i < staged_dst.size(); ++i) {
    if (staged_dst[i] != host_src[i]) {
      KALDI_ERR << "Accel staging verification failed at byte " << i;
    }
  }
  AccelCheckEvidence(AccelFreeStagingBuffer(&staged),
                     "AccelFreeStagingBuffer");

  AccelCheckEvidence(AccelFree(device_ptr), "AccelFree");
  AccelCheckEvidence(AccelEventDestroy(event), "AccelEventDestroy");
  AccelCheckEvidence(AccelStreamSynchronize(stream), "AccelStreamSynchronize");
  AccelCheckEvidence(AccelStreamDestroy(stream), "AccelStreamDestroy");
  AccelCheckEvidence(AccelDeviceSynchronize(), "AccelDeviceSynchronize");
  LogApiEvidence("AccelGetErrorString", kAccelSuccess);

  KALDI_LOG << "ACCEL_RUNTIME_EVIDENCE"
            << " requested_platform=" << AccelRequestedPlatformFromEnv()
            << " configured_platform=" << AccelBuildPlatform()
            << " accelerator_runtime=" << AccelRuntimeName()
            << " kernel_backend=" << AccelKernelBackendFromEnv()
            << " device_count=" << device_count
            << " current_device=" << current_device
            << " device0=\"" << device_name << "\""
            << " free_bytes=" << free_bytes
            << " total_bytes=" << total_bytes
            << " error_string=\"" << AccelGetErrorString(kAccelSuccess)
            << "\"";
#else
  int device_count = 0;
  AccelCheckEvidence(AccelGetDeviceCount(&device_count), "AccelGetDeviceCount");
  if (device_count <= 0) {
    KALDI_ERR << "No accelerator devices visible to accel runtime";
  }

  int previous_device = -1;
  AccelCheckEvidence(AccelGetDevice(&previous_device), "AccelGetDevice");
  AccelCheckEvidence(AccelSetDevice(0), "AccelSetDevice");
  AccelCheckEvidence(AccelDeviceInitialize(), "AccelDeviceInitialize");

  char device_name[256];
  AccelCheckEvidence(AccelDeviceGetName(device_name, sizeof(device_name), 0),
                     "AccelDeviceGetName");

  size_t free_bytes = 0;
  size_t total_bytes = 0;
  AccelCheckEvidence(AccelMemGetInfo(&free_bytes, &total_bytes),
                     "AccelMemGetInfo");

  AccelStream stream = NULL;
  AccelCheckEvidence(AccelStreamCreate(&stream), "AccelStreamCreate");

  AccelEvent event = NULL;
  AccelCheckEvidence(AccelEventCreate(&event), "AccelEventCreate");
  AccelCheckEvidence(AccelEventRecord(event, stream), "AccelEventRecord");
  AccelCheckEvidence(AccelEventSynchronize(event), "AccelEventSynchronize");

  void *device_ptr = NULL;
  std::vector<char> host_src(4096, 7);
  std::vector<char> host_dst(4096, 0);
  AccelCheckEvidence(AccelMalloc(&device_ptr, host_src.size()), "AccelMalloc");
  AccelCheckEvidence(AccelMemcpy(device_ptr, host_src.data(), host_src.size(),
                                 kAccelMemcpyHostToDevice),
                     "AccelMemcpy");
  AccelCheckEvidence(AccelMemcpy(host_dst.data(), device_ptr, host_dst.size(),
                                 kAccelMemcpyDeviceToHost),
                     "AccelMemcpy");
  for (size_t i = 0; i < host_dst.size(); ++i) {
    if (host_dst[i] != host_src[i]) {
      KALDI_ERR << "AccelMemcpy verification failed at byte " << i;
    }
  }
  AccelCheckEvidence(AccelFree(device_ptr), "AccelFree");

  AccelBlasHandle blas = NULL;
  AccelCheck(AccelBlasCreate(&blas), "AccelBlasCreate");
  AccelCheck(AccelBlasSetStream(blas, stream), "AccelBlasSetStream");
  AccelCheck(AccelBlasDestroy(blas), "AccelBlasDestroy");

  AccelSparseHandle sparse = NULL;
  AccelCheck(AccelSparseCreate(&sparse), "AccelSparseCreate");
  AccelCheck(AccelSparseSetStream(sparse, stream), "AccelSparseSetStream");
  AccelCheck(AccelSparseDestroy(sparse), "AccelSparseDestroy");

  AccelRandGenerator rand = NULL;
  AccelCheck(AccelRandCreateGenerator(&rand, CURAND_RNG_PSEUDO_DEFAULT),
             "AccelRandCreateGenerator");
  AccelCheck(AccelRandSetGeneratorOrdering(rand, CURAND_ORDERING_PSEUDO_DEFAULT),
             "AccelRandSetGeneratorOrdering");
  AccelCheck(AccelRandSetStream(rand, stream), "AccelRandSetStream");
  AccelCheck(AccelRandSetSeed(rand, 1234ULL), "AccelRandSetSeed");
  AccelCheck(AccelRandDestroyGenerator(rand), "AccelRandDestroyGenerator");

#if CUDA_VERSION >= 9010
  AccelSolverDnHandle solver = NULL;
  AccelCheck(AccelSolverDnCreate(&solver), "AccelSolverDnCreate");
  AccelCheck(AccelSolverDnSetStream(solver, stream), "AccelSolverDnSetStream");
  AccelCheck(AccelSolverDnDestroy(solver), "AccelSolverDnDestroy");
#endif

  AccelCheckEvidence(AccelEventDestroy(event), "AccelEventDestroy");
  AccelCheckEvidence(AccelStreamSynchronize(stream), "AccelStreamSynchronize");
  AccelCheckEvidence(AccelStreamDestroy(stream), "AccelStreamDestroy");
  AccelCheckEvidence(AccelDeviceSynchronize(), "AccelDeviceSynchronize");
  LogApiEvidence("AccelGetErrorString", kAccelSuccess);

  if (previous_device >= 0) {
    AccelCheckEvidence(AccelSetDevice(previous_device), "AccelSetDevice");
  }

  KALDI_LOG << "ACCEL_RUNTIME_EVIDENCE"
            << " requested_platform=" << AccelRequestedPlatformFromEnv()
            << " configured_platform=" << AccelBuildPlatform()
            << " accelerator_runtime=" << AccelRuntimeName()
            << " kernel_backend=" << AccelKernelBackendFromEnv()
            << " device_count=" << device_count
            << " device0=\"" << device_name << "\""
            << " free_bytes=" << free_bytes
            << " total_bytes=" << total_bytes;
#endif
}

}  // namespace accel
}  // namespace kaldi

int main() {
  kaldi::accel::UnitTestAccelRuntime();
  return 0;
}
