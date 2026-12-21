// Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.
// cudafeat/feature-online-cmvn-cuda.cu
//
// Copyright (c) 2019, NVIDIA CORPORATION.  All rights reserved.
// Justin Luitjens
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifdef __IS_HIP_COMPILE__
#define __CUDA_ARCH__ 800
#include <hipcub/hipcub.hpp>

#include "hipify.h"
#else
#include <cub/cub.cuh>
#endif

#include "cudafeat/feature-online-cmvn-cuda.h"
#include "cudamatrix/cu-matrix.h"
#include "cudamatrix/cu-vector.h"

#if defined(HAVE_TRITON_CMVN)
#  include "triton/generated/cudafeat/triton_cmvn.h"
#endif

// HIP builds do not required packed floating point operators definition.
#ifndef __IS_HIP_COMPILE__
__host__ __device__ inline float2 operator-(const float2 &a, const float2 &b) {
  float2 retval;
  retval.x = a.x - b.x;
  retval.y = a.y - b.y;
  return retval;
}
__host__ __device__ inline float2 operator+(const float2 &a, const float2 &b) {
  float2 retval;
  retval.x = a.x + b.x;
  retval.y = a.y + b.y;
  return retval;
}
#endif

#if __CUDA_ARCH__ == 750
__launch_bounds__ (1024, 1)
#else
__launch_bounds__ (1024, 2)
#endif
__global__ void compute_cmvn_stats_kernel(const float *data, int32_t ldd,
                                          int32_t num_frames, int32_t feat_dim,
                                          float *stats, int32_t lds) {
  typedef cub::BlockScan<float2, 1024> BlockScan;
  __shared__ typename BlockScan::TempStorage temp_storage;

  int32_t feat = blockIdx.x;

  float2 running_sum = {0.0f, 0.0f};
  // for each frame, keep threads alive for cub
  for (int32_t r = 0; r < num_frames; r += blockDim.x) {
    int32_t rid = r + threadIdx.x;

    float val = 0.0f;

    if (rid < num_frames) {
      // uncoalesced, could transpose data or do some shared memory swizzling...
      val = data[rid * ldd + feat];
    }

    float2 sum = {val, val * val};  // this elements value and value squared

    float2 psum;   // row prefix sum
    float2 total;  // total count
    BlockScan(temp_storage).InclusiveSum(sum, psum, total);

    // offset by running sum
    psum = psum + running_sum;
    // increase running sum by new total
    running_sum = running_sum + total;

    // un-coalesced
    if (rid < num_frames) {
      reinterpret_cast<float2 *>(&stats[rid * lds])[feat] = psum;
    }
  }
}

__global__ void apply_cmvn_kernel(
    int32_t cmvn_window, bool var_norm, bool mean_norm, const float *feat_in,
    int32_t ldi, int32_t num_rows, int32_t num_cols,
    const float *__restrict__ stats, int32_t lds,
    const float *__restrict__ global_stats, int32_t ldg, int32_t global_frames,
    const float *__restrict__ speaker_stats, int32_t ldss,
    int32_t speaker_frames, float *feat_out, int32_t ldo) {
  int32_t r = blockIdx.x;

  for (int c = threadIdx.x; c < num_cols; c += blockDim.x) {
    float2 frame_stats =
        reinterpret_cast<const float2 *__restrict__>(&stats[r * lds])[c];

    float val = feat_in[r * ldi + c];

    float window_length = min(r + 1, cmvn_window);

    // we have to subtract row r-cmvn_window stats
    if (r >= cmvn_window) {
      // window starting row
      int32_t o = r - cmvn_window;

      // stats at the start row of the window that must be removed
      float2 ostats =
          reinterpret_cast<const float2 *__restrict__>(&stats[o * lds])[c];

      // remove start of the window stats
      frame_stats = frame_stats - ostats;
    }

    // Smooth stats by speaker frames if necessary
    float smooth_frames = cmvn_window - window_length;
    if (smooth_frames > 0 && speaker_frames > 0) {
      float count_from_speaker = min(smooth_frames, (float)speaker_frames);
      float speaker_count = speaker_stats[num_cols];

      if (count_from_speaker > 0.0) {
        float alpha = count_from_speaker / speaker_count;

        frame_stats.x += alpha * speaker_stats[c];         // update mean
        frame_stats.y += alpha * speaker_stats[ldss + c];  // update variance
        window_length += alpha * speaker_count;  // update window length

        // recompute smooth frames now that we have speaker stats
        smooth_frames = cmvn_window - window_length;
      }
    }

    // Smooth stats by global frames if necessary
    if (smooth_frames > 0 && global_frames > 0) {
      float count_from_global = min(smooth_frames, (float)global_frames);
      float global_count = global_stats[num_cols];

      if (count_from_global > 0.0) {
        float alpha = count_from_global / global_count;

        frame_stats.x += alpha * global_stats[c];        // update mean
        frame_stats.y += alpha * global_stats[ldg + c];  // update variance
        window_length += alpha * global_count;           // update window length
      }
    }

    float mean = frame_stats.x / window_length;
    float var = frame_stats.y / window_length - mean * mean;

    float floor = 1e-20;
    if (var < floor)  // avoid dividing by zero
      var = floor;

    if (!var_norm) {
      // skip variance normalization
      var = 1.0f;
    }
    if (!mean_norm) {
      assert(false);
      // skip mean normalization
      mean = 0.0f;
    }

    // shift by mean and scale by variance
    feat_out[r * ldo + c] = (val - mean) / sqrtf(var);
  }
}

namespace kaldi {

void CudaOnlineCmvn::ComputeFeatures(const CuMatrixBase<BaseFloat> &feats_in,
                               CuMatrix<BaseFloat> *feats_out) {
  int32_t num_frames = feats_in.NumRows();
  int32_t feat_dim = feats_in.NumCols();
  feats_out->Resize(num_frames, feat_dim, kUndefined);

  CuMatrix<float> stats(num_frames, feat_dim * 2, kUndefined);

  const CuMatrix<float> &gstats = cmvn_state_.global_cmvn_stats;
  const CuMatrix<float> &sstats = cmvn_state_.speaker_cmvn_stats;

  int global_frames = opts_.global_frames;
  int speaker_frames = opts_.speaker_frames;

  if (gstats.NumRows() == 0) global_frames = 0;
  if (sstats.NumRows() == 0) speaker_frames = 0;

#if defined(HAVE_TRITON_CMVN)
  // Triton path: compiled with var_norm=1, mean_norm=1.
  // Pass feat_in as safe dummy for missing global/speaker stats pointers;
  // the kernel never dereferences them when the corresponding frame count is 0.
  if (opts_.normalize_variance && opts_.normalize_mean) {
    const float* _gs  = gstats.NumRows() > 0 ? gstats.Data()  : feats_in.Data();
    const float* _ss  = sstats.NumRows() > 0 ? sstats.Data()  : feats_in.Data();
    int          _ldg = gstats.NumRows() > 0 ? gstats.Stride() : 0;
    int          _ldss = sstats.NumRows() > 0 ? sstats.Stride() : 0;
    triton_compute_cmvn_stats_f32(
        feats_in.Data(), stats.Data(),
        num_frames, feat_dim,
        feats_in.Stride(), stats.Stride(),
        nullptr);
    triton_apply_cmvn_f32(
        feats_in.Data(), stats.Data(), _gs, _ss,
        feats_out->Data(),
        opts_.cmn_window,
        num_frames, feat_dim,
        global_frames, speaker_frames,
        feats_in.Stride(), stats.Stride(),
        _ldg, _ldss, feats_out->Stride(),
        nullptr);
    return;
  }
#endif


  int threads = 1024;
  int blocks = feat_dim;

  // compute windowed sum/sum2 prefix sum along column of feats
  compute_cmvn_stats_kernel<<<blocks, threads>>>(
      feats_in.Data(), feats_in.Stride(), num_frames, feat_dim, stats.Data(),
      stats.Stride());
  CU_SAFE_CALL(cudaGetLastError());

  threads = (feat_dim + GPU_WARP_SIZE - 1) / GPU_WARP_SIZE *
            GPU_MAX_WARPS_PER_BLOCK;  // round up to GPU_WARP_SIZE threads
  if (threads > GPU_MAX_THREADS_PER_BLOCK) threads = GPU_MAX_THREADS_PER_BLOCK;

  // apply cmvn
  apply_cmvn_kernel<<<num_frames, threads>>>(
      opts_.cmn_window, opts_.normalize_variance, opts_.normalize_mean,
      feats_in.Data(), feats_in.Stride(), num_frames, feat_dim, stats.Data(),
      stats.Stride(), gstats.Data(), gstats.Stride(), global_frames,
      sstats.Data(), sstats.Stride(), speaker_frames, feats_out->Data(),
      feats_out->Stride());
  CU_SAFE_CALL(cudaGetLastError());
}
}

// Direct L1 plumbing for the native CUDA reference.  These entrypoints
// launch the existing native device kernels with the same prefix-stat layout
// used by the public Triton CMVN adapter; they are not Triton implementations
// and are not part of the normal Kaldi dispatch path.
extern "C" void kaldi_l1_cuda_compute_cmvn_stats_f32(
    const float *data, int32_t ldd, int32_t num_frames, int32_t feat_dim,
    float *stats, int32_t lds) {
  compute_cmvn_stats_kernel<<<feat_dim, 1024>>>(
      data, ldd, num_frames, feat_dim, stats, lds);
  CU_SAFE_CALL(cudaGetLastError());
}

extern "C" void kaldi_l1_cuda_apply_cmvn_f32(
    int32_t cmvn_window, bool var_norm, bool mean_norm, const float *feat_in,
    int32_t ldi, int32_t num_rows, int32_t num_cols, const float *stats,
    int32_t lds, float *feat_out, int32_t ldo) {
  int threads = (num_cols + GPU_WARP_SIZE - 1) / GPU_WARP_SIZE *
                GPU_MAX_WARPS_PER_BLOCK;
  if (threads > GPU_MAX_THREADS_PER_BLOCK) threads = GPU_MAX_THREADS_PER_BLOCK;
  apply_cmvn_kernel<<<num_rows, threads>>>(
      cmvn_window, var_norm, mean_norm, feat_in, ldi, num_rows, num_cols,
      stats, lds, feat_in, 0, 0, feat_in, 0, 0, feat_out, ldo);
  CU_SAFE_CALL(cudaGetLastError());
}

extern "C" void kaldi_l1_cuda_apply_cmvn_batched_f32(
    const float *in_data, const float *stats_data, float *out_data,
    int32_t cmvn_window, int32_t num_lanes, int32_t num_frames,
    int32_t feat_dim, int32_t ldi, int32_t lds, int32_t ldo,
    int32_t stridei, int32_t strides, int32_t strideo) {
  int threads = (feat_dim + GPU_WARP_SIZE - 1) / GPU_WARP_SIZE *
                GPU_MAX_WARPS_PER_BLOCK;
  if (threads > GPU_MAX_THREADS_PER_BLOCK) threads = GPU_MAX_THREADS_PER_BLOCK;
  for (int lane = 0; lane < num_lanes; ++lane) {
    apply_cmvn_kernel<<<num_frames, threads>>>(
        cmvn_window, true, true, in_data + lane * stridei, ldi, num_frames,
        feat_dim, stats_data + lane * strides, lds,
        in_data + lane * stridei, 0, 0, in_data + lane * stridei, 0, 0,
        out_data + lane * strideo, ldo);
  }
  CU_SAFE_CALL(cudaGetLastError());
}
