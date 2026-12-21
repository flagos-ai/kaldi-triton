// Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.
// cudamatrix/cu-allocator.h
//
// Compatibility facade for the cached device-memory region allocator, which
// now lives in the accel layer (accel/accel-allocator.{h,cc}) so that the
// non-CUDA resident storage path shares it with the CUDA-compat path.  This
// header keeps the historical cudamatrix names (CuAllocatorOptions,
// g_allocator_options, g_cuda_allocator, RegisterCuAllocatorOptions,
// GetFreeGpuMemory) available for existing call sites; the option names the
// binaries register are unchanged.

// Copyright 2015   Johns Hopkins University (author: Daniel Povey)

// See ../../COPYING for clarification regarding multiple authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//  http://www.apache.org/licenses/LICENSE-2.0
//
// THIS CODE IS PROVIDED *AS IS* BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, EITHER EXPRESS OR IMPLIED, INCLUDING WITHOUT LIMITATION ANY IMPLIED
// WARRANTIES OR CONDITIONS OF TITLE, FITNESS FOR A PARTICULAR PURPOSE,
// MERCHANTABLITY OR NON-INFRINGEMENT.
// See the Apache 2 License for the specific language governing permissions and
// limitations under the License.



#ifndef KALDI_CUDAMATRIX_CU_ALLOCATOR_H_
#define KALDI_CUDAMATRIX_CU_ALLOCATOR_H_

#include <map>
#include <set>
#include <mutex>
#include <list>
#include <queue>
#include <thread>
#include <iostream>
#include <string>
#include "base/kaldi-common.h"
#include "cudamatrix/cu-common.h"
#include "util/stl-utils.h"
#include "itf/options-itf.h"
#include "accel/accel-allocator.h"

namespace kaldi {


// The accelerator-layer options struct, under its historical cudamatrix
// name.  The region size is no longer a fixed half of the device (nor a
// fixed MiB value): the allocation proportion is derived dynamically per
// platform from the target reservation and the device's total memory; see
// accel-allocator.h.
using CuAllocatorOptions = accel::AccelAllocatorOptions;

// The single options global, now owned by the accel layer; binaries
// register it exactly as before.
inline CuAllocatorOptions& g_allocator_options =
    accel::g_accel_allocator_options;

inline void RegisterCuAllocatorOptions(OptionsItf *po) {
  accel::RegisterAccelAllocatorOptions(po);
}

// This function returns some printable information about the memory used
// as a string: an example showing the format is:
//  "free: 10M, used: 490M, total: 500M: free/total: 0.02"
// In addition, if the pointers 'free' and 'total' are non-NULL, it will
// output to them the free memory and the total memory of the device.
inline std::string GetFreeGpuMemory(int64* free, int64* total) {
  return accel::AccelGetFreeDeviceMemory(free, total);
}


#if KALDI_HAS_ACCELERATOR == 1

// The accelerator-layer region allocator, under its historical cudamatrix
// name (same class: proportionally sized cached regions, sub-region block
// reuse, locking variants for multi-threaded callers).
using CuMemoryAllocator = accel::AccelMemoryAllocator;

// The single allocator instance, now owned by the accel layer.  CuDevice
// and the non-CUDA resident storage both route their device allocations
// through it.
inline CuMemoryAllocator& g_cuda_allocator = accel::g_accel_allocator;

#endif // KALDI_HAS_ACCELERATOR


} // namespace kaldi


#endif
