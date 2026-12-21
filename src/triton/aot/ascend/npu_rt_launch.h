#ifndef KALDI_TRITON_ASCEND_NPU_RT_LAUNCH_H_
#define KALDI_TRITON_ASCEND_NPU_RT_LAUNCH_H_

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <initializer_list>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace kaldi_npu_rt {

// Exported ABI functions return void, so a failed launch cannot be represented
// by a return value. Terminate explicitly instead of returning stale output.
[[noreturn]] inline void launch_failure(const char* operation,
                                       const char* detail,
                                       uint64_t value = 0) {
  std::fprintf(stderr, "[npu_rt] FATAL operation=%s detail=%s value=%llu\n",
               operation, detail, static_cast<unsigned long long>(value));
  std::fflush(stderr);
  std::abort();
}

struct LaunchPlan {
  uint64_t logical_blocks;
  uint32_t physical_blocks;
};

inline LaunchPlan make_launch_plan(int32_t gx, int32_t gy, int32_t gz,
                                  bool compiled_with_block_mapping,
                                  uint32_t device_blocks,
                                  const char* operation) {
  if (gx < 0 || gy < 0 || gz < 0)
    launch_failure(operation, "negative logical grid");
  if (gx == 0 || gy == 0 || gz == 0) return {0, 0};
  uint64_t total = static_cast<uint32_t>(gx);
  for (int32_t dim : {gy, gz}) {
    if (total > std::numeric_limits<uint32_t>::max() /
                    static_cast<uint32_t>(dim))
      launch_failure(operation, "logical grid exceeds backend uint32 ABI");
    total *= static_cast<uint32_t>(dim);
  }
  if (compiled_with_block_mapping) {
    if (device_blocks == 0 || device_blocks > 65535)
      launch_failure(operation, "invalid compiled physical core count", device_blocks);
    // The npubin contains our explicit logical-task loop. Its loop walks the
    // ORIGINAL logical grid; only launch parallelism is reduced here.
    return {total, static_cast<uint32_t>(std::min<uint64_t>(total, device_blocks))};
  }
  if (total > 65535)
    launch_failure(operation, "unmapped npubin exceeds blockDim limit; rebuild a mapping-safe variant", total);
  return {total, static_cast<uint32_t>(total)};
}

inline size_t checked_workspace_bytes(size_t per_logical_block,
                                      uint64_t logical_blocks,
                                      const char* operation) {
  if (logical_blocks && per_logical_block >
      std::numeric_limits<size_t>::max() / logical_blocks)
    launch_failure(operation, "workspace size overflow");
  // Match Python's launcher: workspace indexing remains in logical-grid space.
  return per_logical_block * logical_blocks;
}

}  // namespace kaldi_npu_rt
#endif
