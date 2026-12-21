// accel/accel-rand.h

#ifndef KALDI_ACCEL_ACCEL_RAND_H_
#define KALDI_ACCEL_ACCEL_RAND_H_

#include "accel/accel-types.h"

namespace kaldi {
namespace accel {

inline AccelStatus AccelRandCreateGenerator(AccelRandGenerator *generator,
                                            curandRngType_t type) {
  return static_cast<AccelStatus>(curandCreateGenerator(generator, type));
}

inline AccelStatus AccelRandDestroyGenerator(AccelRandGenerator generator) {
  return static_cast<AccelStatus>(curandDestroyGenerator(generator));
}

inline AccelStatus AccelRandSetGeneratorOrdering(AccelRandGenerator generator,
                                                 curandOrdering_t ordering) {
  return static_cast<AccelStatus>(curandSetGeneratorOrdering(generator, ordering));
}

inline AccelStatus AccelRandSetStream(AccelRandGenerator generator,
                                      AccelStream stream) {
  return static_cast<AccelStatus>(curandSetStream(generator, stream));
}

inline AccelStatus AccelRandSetSeed(AccelRandGenerator generator,
                                    unsigned long long seed) {
  return static_cast<AccelStatus>(curandSetPseudoRandomGeneratorSeed(generator, seed));
}

}  // namespace accel
}  // namespace kaldi

#endif  // KALDI_ACCEL_ACCEL_RAND_H_
