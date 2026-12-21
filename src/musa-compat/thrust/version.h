#ifndef KALDI_MUSA_COMPAT_THRUST_VERSION_H_
#define KALDI_MUSA_COMPAT_THRUST_VERSION_H_

// MUSA toolkit ships no thrust; report an old version so that CUB 1.8
// skips its thrust-iterator specializations (unused by Kaldi kernels).
#define THRUST_VERSION 100000
#define THRUST_MAJOR 1
#define THRUST_MINOR 0
#define THRUST_PATCH 0

#endif  // KALDI_MUSA_COMPAT_THRUST_VERSION_H_
