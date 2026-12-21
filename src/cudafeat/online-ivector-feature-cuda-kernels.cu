// Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.
// cudafeat/online-ivector-feature-cuda-kernels.cu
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
#include <hipcub/hipcub.hpp>

#include "hipify.h"
#else
#include <cub/cub.cuh>
#endif

#include "cudafeat/online-ivector-feature-cuda-kernels.h"
#include "cudamatrix/cu-common.h"
namespace kaldi {

// Meant to be called with blockDim = GPU_WARP_SIZE x GPU_MAX_WARPS_PER_BLOCK
__global__ void batched_gemv_reduce_kernel(int batch_size, int rows, int cols,
                                           const float* __restrict__ A, int lda,
                                           const float* __restrict__ X, int ldx,
                                           float* C) {
  // One program owns each output column and walks the batch dimension.  The
  // former CUDA implementation relied on a 32-lane warp transpose; on HIP
  // devices with 64-lane waves that indexed shared memory out of bounds and
  // mixed columns.  This scalar reduction is portable and still coalesces the
  // matrix reads across neighbouring threads.
  for (int c = blockIdx.x * blockDim.x + threadIdx.x;
       c < cols; c += blockDim.x * gridDim.x) {
    float sum = C[c];
    for (int bid = 0; bid < batch_size; ++bid) {
      const float* A_in = A + bid * rows * lda;
      const float* X_in = X + bid * ldx;
      for (int r = 0; r < rows; ++r)
        sum += A_in[r * lda + c] * X_in[r];
    }
    C[c] = sum;
  }
}
// computes feats^2.  This works in place and out of place.
__global__ void square_matrix_kernel(int32_t num_rows, int32_t num_cols,
                                     const float* feats, int32_t ldf,
                                     float* feats_sq, int32_t lds) {
  for (int i = blockIdx.y * blockDim.y + threadIdx.y; i < num_rows;
       i += blockDim.y * gridDim.y) {
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < num_cols;
         j += blockDim.x * gridDim.x) {
      float f = feats[i * ldf + j];
      feats_sq[i * lds + j] = f * f;
    }
  }
}

// takes features in feat and writes them into sfeats while applying
// the splicing algorithm for the left and right context.
// input features that are out of range are clamped.
__global__ void splice_features_kernel(int32_t num_frames, int32_t feat_dim,
                                       int32_t left, int32_t size,
                                       const float* __restrict__ feats,
                                       int32_t ldf, float* __restrict__ sfeats,
                                       int32_t lds) {
  int32_t frame = blockIdx.x;
  int32_t tid = threadIdx.x;

  // offset feature output to process frame
  float* feat_out = sfeats + lds * frame;

  // for each splice of input
  for (int i = 0; i < size; i++) {
    int r = frame + i + left;
    // clamp input row
    if (r < 0) r = 0;
    if (r > num_frames - 1) r = num_frames - 1;

    // for each column of input in parallel
    for (int c = tid; c < feat_dim; c += blockDim.x) {
      // read feature from input row offset by column
      float val = feats[r * ldf + c];

      // write feature to output offset by splice index and column
      feat_out[i * feat_dim + c] = val;
    }
  }
}

// Computes the sum of all terms in a matrix.
// The kernel double buffers the output such that the
// output is written to retval[b] where b is 0 or 1.
// The output element of retval is written as zero.
// Double buffering eliminates a call to cudaMemset
__global__ void get_matrix_sum_double_buffer_kernel(int32_t b, int32_t num_rows,
                                                    int32_t num_cols, float* A,
                                                    int32_t lda, float scale,
                                                    float* retval) {
  // Specialize WarpReduce for type float
  typedef cub::BlockReduce<float, GPU_WARP_SIZE,
                           cub::BLOCK_REDUCE_WARP_REDUCTIONS,
                           GPU_MAX_WARPS_PER_BLOCK>
      BlockReduce;
  // Allocate WarpReduce shared memory for GPU_MAX_WARPS_PER_BLOCK warps
  __shared__ typename BlockReduce::TempStorage temp_storage;

  float sum = 0.0f;

  // compute local sums in parallel
  for (int i = blockIdx.y * blockDim.y + threadIdx.y; i < num_rows;
       i += blockDim.y * gridDim.y) {
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < num_cols;
         j += blockDim.x * gridDim.x) {
      sum += A[i * lda + j];
    }
  }

  sum = BlockReduce(temp_storage).Sum(sum);

  if (threadIdx.x == 0 && threadIdx.y == 0) {
    atomicAdd(&retval[b], sum * scale);
    int next_b = (b + 1) % 2;
    retval[next_b] = 0.0f;
  }
}

// This kernel updates the diagonal of the quadratic terms and
// element zero of the linear term. Code is meant to match
// ivector_extractor.cc:
//   double old_num_frames = num_frames_,
//          new_num_frames = num_frames_ + tot_weight;
//   double old_prior_scale = std::max(old_num_frames, max_count_) / max_count_,
//          new_prior_scale = std::max(new_num_frames, max_count_) / max_count_;
//   double prior_scale_change = new_prior_scale - old_prior_scale;
//   if (prior_scale_change != 0.0) {
//     linear_term_(0) += prior_offset_ * prior_scale_change;
//     quadratic_term_.AddToDiag(prior_scale_change);
//   }
//Extra 1.0f on prior_scale_change is to match ivector_extractor.cc:
//  linear_term_(0) += prior_offset;
//  quadratic_term_.AddToDiag(1.0);
__global__ void update_linear_and_quadratic_terms_kernel(
    int32_t n, float old_num_frames, float prior_offset, float* cur_tot_weight, 
    int32_t max_count, float* quadratic, float* linear) {
  float cur_weight = *cur_tot_weight;

  float new_num_frames = old_num_frames + cur_weight;
  float prior_scale_change = 1.0f;

  if(max_count!=0.0f) {
    float old_prior_scale = max(old_num_frames, (float)max_count) / max_count;
    float new_prior_scale = max(new_num_frames, (float)max_count) / max_count;
    prior_scale_change += new_prior_scale - old_prior_scale;
  }

  for (int32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
     i += blockDim.x * gridDim.x) {
    int32_t diag_idx = ((i + 1) * (i + 2) / 2) - 1;
    quadratic[diag_idx] += prior_scale_change;
  }

  if (threadIdx.x == 0 && blockIdx.x==0) {
    linear[0] += prior_offset * prior_scale_change;  
  }
}

void batched_gemv_reduce(int batch_size, int rows, int cols, int A_stride,
                         const float* AT, int B_stride, const float* B,
                         float* C) {
  const int threads = 256;
  const int blocks = (cols + threads - 1) / threads;
  batched_gemv_reduce_kernel<<<blocks, threads>>>(
      batch_size, rows, cols, AT, A_stride, B, B_stride, C);
  CU_SAFE_CALL(cudaGetLastError());
}

void splice_features(int32_t num_frames, int32_t feat_dim, int32_t left,
                     int32_t size, const float* feats, int32_t ldf,
                     float* sfeats, int32_t lds) {
  int threads = (feat_dim + GPU_WARP_SIZE - 1) / GPU_WARP_SIZE *
                GPU_MAX_WARPS_PER_BLOCK;  // round up to the nearest warp size
  if (threads > GPU_MAX_THREADS_PER_BLOCK)
    threads = GPU_MAX_THREADS_PER_BLOCK;  // Max block size is
                                          // GPU_MAX_THREADS_PER_BLOCK threads

  splice_features_kernel<<<num_frames, threads>>>(
      num_frames, feat_dim, left, size, feats, ldf, sfeats, lds);
  CU_SAFE_CALL(cudaGetLastError());
}

void update_linear_and_quadratic_terms(int32_t n, float old_num_frames,
                                       float prior_offset,
                                       float* cur_tot_weight, int32_t max_count,
                                       float* quadratic, float* linear) {
  // Only using 1 CTA here  for now as the updates are tiny and this lets us
  // use syncthreads as a global barrier.
  update_linear_and_quadratic_terms_kernel<<<1, 1024>>>(
      n, old_num_frames, prior_offset, cur_tot_weight, max_count, quadratic, 
      linear);
  CU_SAFE_CALL(cudaGetLastError());
}

void get_matrix_sum_double_buffer(int32_t b, int32_t num_rows, int32_t num_cols,
                                  float* A, int32_t lda, float scale,
                                  float* sum) {
  dim3 threads(GPU_WARP_SIZE, GPU_MAX_WARPS_PER_BLOCK);
  dim3 blocks((num_cols + threads.x - 1) / threads.x,
              (num_rows + threads.y - 1) / threads.y);

  get_matrix_sum_double_buffer_kernel<<<blocks, threads>>>(
      b, num_rows, num_cols, A, lda, scale, sum);
  CU_SAFE_CALL(cudaGetLastError());
}

__global__ void solve_spd_packed_kernel(int32_t n,
                                        const float* __restrict__ quadratic,
                                        float* linear) {
  extern __shared__ float smem[];
  float* chol = smem;
  float* rhs = chol + (n * (n + 1) / 2);
  int tid = threadIdx.x;

  for (int row = tid; row < n; row += blockDim.x) {
    int base = row * (row + 1) / 2;
    for (int col = 0; col <= row; ++col) {
      chol[base + col] = quadratic[base + col];
    }
    rhs[row] = linear[row];
  }
  __syncthreads();

  if (tid == 0) {
    for (int k = 0; k < n; ++k) {
      int diag_idx = k * (k + 1) / 2 + k;
      float diag = chol[diag_idx];
      for (int p = 0; p < k; ++p) {
        float lkp = chol[k * (k + 1) / 2 + p];
        diag -= lkp * lkp;
      }
      diag = sqrtf(fmaxf(diag, 1.0e-20f));
      chol[diag_idx] = diag;

      for (int row = k + 1; row < n; ++row) {
        int row_base = row * (row + 1) / 2;
        float val = chol[row_base + k];
        for (int p = 0; p < k; ++p) {
          val -= chol[row_base + p] * chol[k * (k + 1) / 2 + p];
        }
        chol[row_base + k] = val / diag;
      }
    }

    for (int row = 0; row < n; ++row) {
      int row_base = row * (row + 1) / 2;
      float val = rhs[row];
      for (int col = 0; col < row; ++col) {
        val -= chol[row_base + col] * rhs[col];
      }
      rhs[row] = val / chol[row_base + row];
    }

    for (int row = n - 1; row >= 0; --row) {
      float val = rhs[row];
      for (int col = row + 1; col < n; ++col) {
        val -= chol[col * (col + 1) / 2 + row] * rhs[col];
      }
      rhs[row] = val / chol[row * (row + 1) / 2 + row];
    }
  }
  __syncthreads();

  for (int row = tid; row < n; row += blockDim.x) {
    linear[row] = rhs[row];
  }
}

void solve_spd_packed(int32_t n, const float* quadratic_packed, float* linear) {
  KALDI_ASSERT(n > 0);
  size_t shared_bytes =
      static_cast<size_t>((n * (n + 1) / 2 + n) * sizeof(float));
  solve_spd_packed_kernel<<<1, GPU_WARP_SIZE, shared_bytes>>>(
      n, quadratic_packed, linear);
  CU_SAFE_CALL(cudaGetLastError());
}

void square_matrix(int32_t num_rows, int32_t num_cols, const float* feats,
                   int32_t ldf, float* feats_sq, int32_t lds) {
  dim3 threads(GPU_WARP_SIZE, GPU_MAX_WARPS_PER_BLOCK);
  dim3 blocks((num_cols + threads.x - 1) / threads.x,
              (num_rows + threads.y - 1) / threads.y);

  square_matrix_kernel<<<blocks, threads>>>(num_rows, num_cols, feats, ldf,
                                            feats_sq, lds);
  CU_SAFE_CALL(cudaGetLastError());
}
}
