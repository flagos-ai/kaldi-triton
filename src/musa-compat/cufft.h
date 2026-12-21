#ifndef KALDI_MUSA_COMPAT_CUFFT_H_
#define KALDI_MUSA_COMPAT_CUFFT_H_

// CUDA FFT → muFFT shim so that cudafeat spectral sources compile on MTT
// without code changes. The muFFT API is signature-compatible with cuFFT.

#include <mufft.h>

typedef mufftHandle cufftHandle;
typedef mufftResult cufftResult;
typedef mufftComplex cufftComplex;
typedef mufftReal cufftReal;

#define CUFFT_SUCCESS MUFFT_SUCCESS
#define CUFFT_R2C MUFFT_R2C
#define CUFFT_C2R MUFFT_C2R
#define CUFFT_C2C MUFFT_C2C

#define cufftPlanMany mufftPlanMany
#define cufftPlan1d mufftPlan1d
#define cufftSetStream mufftSetStream
#define cufftExecR2C mufftExecR2C
#define cufftExecC2R mufftExecC2R
#define cufftExecC2C mufftExecC2C
#define cufftDestroy mufftDestroy

#endif  // KALDI_MUSA_COMPAT_CUFFT_H_
