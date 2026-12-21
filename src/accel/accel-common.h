// accel/accel-common.h

#ifndef KALDI_ACCEL_ACCEL_COMMON_H_
#define KALDI_ACCEL_ACCEL_COMMON_H_

#include "accel/accel-types.h"

namespace kaldi {
namespace accel {

const char* AccelBuildPlatform();
const char* AccelRuntimeName();
const char* AccelKernelBackendFromEnv();
const char* AccelRequestedPlatformFromEnv();
const char* AccelGetErrorString(AccelStatus status);

void AccelCheck(AccelStatus status, const char *call);
void ValidateRequestedAcceleratorPlatformOrDie();

}  // namespace accel
}  // namespace kaldi

#endif  // KALDI_ACCEL_ACCEL_COMMON_H_
