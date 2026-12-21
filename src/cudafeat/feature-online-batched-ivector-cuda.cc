// Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.
// cudafeat/feature-online-batched-ivector-cuda.cc
//
// Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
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
#include "hipify.h"
#else
#include <nvtx3/nvToolsExt.h>
#endif

#include "cudafeat/feature-online-batched-ivector-cuda.h"
#include "cudafeat/feature-online-batched-ivector-cuda-kernels.h"

#if defined(HAVE_TRITON_IVECTOR)
#  include "triton/generated/cudafeat/triton_ivector.h"
#endif
#if defined(HAVE_TRITON_BATCHED_IVECTOR)
#  include "triton/generated/cudafeat/triton_batched_ivector.h"
#endif


namespace kaldi {
BatchedIvectorExtractorCuda::BatchedIvectorExtractorCuda(
    const OnlineIvectorExtractionConfig &config,
    int32_t feat_dim, int32_t chunk_size,
    int32_t num_lanes, int32_t num_channels)
    : cmvn_(NULL),
      feat_dim_(feat_dim),
      chunk_size_(chunk_size),
      max_lanes_(num_lanes),
      num_channels_(num_channels) {
#if CUDA_VERSION < 9010
  // some components require newer cuda versions.  If you see this error
  // upgrade to a more recent CUDA version.
  KALDI_ERR << "BatchedIvectorExtractorCuda requires CUDA 9.1 or newer.";
#endif
  info_.Init(config);
  Read(config);

  naive_cmvn_state_ = OnlineCmvnState(info_.global_cmvn_stats);
  // TODO parameterize coarsening factor?
  cmvn_ = new CudaOnlineBatchedCmvn(info_.cmvn_opts, naive_cmvn_state_,
                                    feat_dim_, chunk_size_, num_channels_, 1);
  cu_lda_.Resize(info_.lda_mat.NumRows(), info_.lda_mat.NumCols());
  cu_lda_.CopyFromMat(info_.lda_mat);

  // The last col in the LDA matrix may be an affine offset
  // copy that column to offset_ now.  This may or may not be used
  // when getting the features later
  offset_.Resize(cu_lda_.NumRows());
  offset_.CopyColFromMat(cu_lda_, cu_lda_.NumCols() - 1);

  int left = info_.splice_opts.left_context;
  int right = info_.splice_opts.right_context;
  int size = right + left + 1;

  // resize temporary memory
  feats_stash_.Resize(num_channels_ * (left + right), feat_dim_, kUndefined);
  norm_feats_stash_.Resize(num_channels_ * (left + right), feat_dim_,
                           kUndefined);
  spliced_feats_.Resize(num_lanes * chunk_size, feat_dim_ * size, kUndefined);
  tmp_feats_.Resize(num_lanes * chunk_size, feat_dim_, kUndefined);
  lda_feats_.Resize(num_lanes * chunk_size, lda_dim_, kUndefined);
  posteriors_.Resize(num_lanes * chunk_size, num_gauss_, kUndefined);

  gamma_.Resize(num_lanes * num_gauss_, kUndefined);
  gamma_stash_.Resize(num_channels * num_gauss_, kUndefined);

  X_.Resize(num_lanes * num_gauss_, lda_dim_, kUndefined);
  X_stash_.Resize(num_channels * num_gauss_, lda_dim_, kUndefined);

  linear_.Resize(num_lanes * ivector_dim_);
  sp_quadratic_.Resize(num_lanes, ivector_dim_ * (ivector_dim_ + 1) / 2);
  quadratic_.Resize(num_lanes, ivector_dim_ * ivector_dim_);

#if defined(HAVE_TRITON_IVECTOR)
  triton_matmul_nt_t_f32_init();
  triton_matmul_t_nt_f32_init();
#endif
#if defined(HAVE_TRITON_BATCHED_IVECTOR)
  triton_batched_square_matrix_f32_init();
  triton_batched_zero_invalid_posteriors_f32_init();
  triton_batched_splice_features_f32_init();
  triton_batched_shift_feats_f32_init();
  triton_batched_stash_feats_f32_init();
  triton_batched_update_linear_quadratic_f32_init();
  triton_batched_compute_linear_term_f32_init();
  triton_batched_convert_sp_to_dense_f32_init();
  triton_batched_sum_posteriors_f32_init();
  triton_batched_initialize_channels_f32_init();
  triton_batched_apply_and_update_stash_f32_init();
#endif
}
BatchedIvectorExtractorCuda::~BatchedIvectorExtractorCuda() {
  delete cmvn_;
}

void BatchedIvectorExtractorCuda::MatMulNoTransTrans(
    float alpha, const CuMatrixBase<float> &A, const CuMatrixBase<float> &B,
    float beta, CuMatrixBase<float> *C) {
  KALDI_ASSERT(C != NULL);
  KALDI_ASSERT(A.NumCols() == B.NumCols());
  KALDI_ASSERT(C->NumRows() == A.NumRows());
  KALDI_ASSERT(C->NumCols() == B.NumRows());
#if defined(HAVE_TRITON_IVECTOR)
  triton_matmul_nt_t_f32(
      A.Data(), B.Data(), C->Data(),
      A.NumRows(), B.NumRows(), A.NumCols(),
      A.Stride(), B.Stride(), C->Stride(),
      alpha, beta, nullptr);
#else
  C->AddMatMat(alpha, A, kNoTrans, B, kTrans, beta);
#endif
}

void BatchedIvectorExtractorCuda::MatMulTransNoTrans(
    float alpha, const CuMatrixBase<float> &A, const CuMatrixBase<float> &B,
    float beta, CuMatrixBase<float> *C) {
  KALDI_ASSERT(C != NULL);
  KALDI_ASSERT(A.NumRows() == B.NumRows());
  KALDI_ASSERT(C->NumRows() == A.NumCols());
  KALDI_ASSERT(C->NumCols() == B.NumCols());
#if defined(HAVE_TRITON_IVECTOR)
  triton_matmul_t_nt_f32(
      A.Data(), B.Data(), C->Data(),
      A.NumCols(), B.NumCols(), A.NumRows(),
      A.Stride(), B.Stride(), C->Stride(),
      alpha, beta, nullptr);
#else
  C->AddMatMat(alpha, A, kTrans, B, kNoTrans, beta);
#endif
}

void BatchedIvectorExtractorCuda::Read(
    const kaldi::OnlineIvectorExtractionConfig &config) {
  // read ubm
  DiagGmm gmm;
  ReadKaldiObject(config.diag_ubm_rxfilename, &gmm);
  ubm_gconsts_.Resize(gmm.NumGauss());
  ubm_gconsts_.CopyFromVec(gmm.gconsts());
  ubm_means_inv_vars_.Resize(gmm.NumGauss(), gmm.Dim());
  ubm_means_inv_vars_.CopyFromMat(gmm.means_invvars());
  ubm_inv_vars_.Resize(gmm.NumGauss(), gmm.Dim());
  ubm_inv_vars_.CopyFromMat(gmm.inv_vars());
  num_gauss_ = gmm.NumGauss();

  // read extractor (copied from ivector/ivector-extractor.cc)
  bool binary;
  Input input(config.ivector_extractor_rxfilename, &binary);
  Matrix<float> w;
  Vector<float> w_vec;
  std::vector<Matrix<float> > ie_M;
  std::vector<SpMatrix<float> > ie_Sigma_inv;

  ExpectToken(input.Stream(), binary, "<IvectorExtractor>");
  ExpectToken(input.Stream(), binary, "<w>");
  w.Read(input.Stream(), binary);
  ExpectToken(input.Stream(), binary, "<w_vec>");
  w_vec.Read(input.Stream(), binary);
  ExpectToken(input.Stream(), binary, "<M>");
  int32 size;
  ReadBasicType(input.Stream(), binary, &size);
  KALDI_ASSERT(size > 0);
  ie_M.resize(size);
  for (int32 i = 0; i < size; i++) {
    ie_M[i].Read(input.Stream(), binary);
  }
  ExpectToken(input.Stream(), binary, "<SigmaInv>");
  ie_Sigma_inv.resize(size);
  for (int32 i = 0; i < size; i++) {
    ie_Sigma_inv[i].Read(input.Stream(), binary);
  }
  ExpectToken(input.Stream(), binary, "<IvectorOffset>");
  ReadBasicType(input.Stream(), binary, &prior_offset_);
  ExpectToken(input.Stream(), binary, "</IvectorExtractor>");

  // compute derived variables
  ivector_dim_ = ie_M[0].NumCols();
  lda_dim_ = ie_M[0].NumRows();

  ie_Sigma_inv_M_f_.Resize(num_gauss_ * lda_dim_, ivector_dim_, kUndefined);

  ie_U_.Resize(num_gauss_, ivector_dim_ * (ivector_dim_ + 1) / 2);

  SpMatrix<float> tmp_sub_U(ivector_dim_);
  Matrix<float> tmp_Sigma_inv_M(lda_dim_, ivector_dim_);
  for (int32 i = 0; i < num_gauss_; i++) {
    // compute matrix ie_Sigma_inv_M[i]
    tmp_sub_U.AddMat2Sp(1, ie_M[i], kTrans, ie_Sigma_inv[i], 0);
    SubVector<float> tmp_U_vec(tmp_sub_U.Data(),
                               ivector_dim_ * (ivector_dim_ + 1) / 2);
    ie_U_.Row(i).CopyFromVec(tmp_U_vec);

    tmp_Sigma_inv_M.AddSpMat(1, ie_Sigma_inv[i], ie_M[i], kNoTrans, 0);

    // copy into global matrix
    CuSubMatrix<float> window(ie_Sigma_inv_M_f_, i * lda_dim_, lda_dim_, 0,
                              ivector_dim_);
    window.CopyFromMat(tmp_Sigma_inv_M);
  }
}

void BatchedIvectorExtractorCuda::GetIvectors(
    const CuMatrixBase<BaseFloat> &feats, CuVectorBase<BaseFloat> *ivectors,
    const LaneDesc *lanes, int32_t num_lanes) {
  InitializeChannels(lanes, num_lanes);

  // normalized pipeline
  {
    // cmvn feats and store in tmp_feats_
    cmvn_->ComputeFeaturesBatched(num_lanes, lanes, feats, &tmp_feats_);

    // splice normalized feats
    SpliceFeats(tmp_feats_, norm_feats_stash_, &spliced_feats_, lanes,
                num_lanes);

    // Stash feats
    StashFeats(tmp_feats_, &norm_feats_stash_, lanes, num_lanes);

    // LDA transform spliced feats
    LDATransform(spliced_feats_, &lda_feats_, lanes, num_lanes);

    // compute posteriors based normalized lda feats
    ComputePosteriors(lda_feats_, lanes, num_lanes);
  }

  // non-normalized pipeline
  {
    // splice non-normalized feats into spliced feats_
    SpliceFeats(feats, feats_stash_, &spliced_feats_, lanes, num_lanes);

    // Stash feats
    StashFeats(feats, &feats_stash_, lanes, num_lanes);

    // LDA transform spliced feats
    LDATransform(spliced_feats_, &lda_feats_, lanes, num_lanes);
  }

  // compute ivector stats
  ComputeIvectorStats(lda_feats_, lanes, num_lanes);

  // compute ivectors for the stats
  ComputeIvectorsFromStats(ivectors, lanes, num_lanes);
}

void BatchedIvectorExtractorCuda::InitializeChannels(const LaneDesc *lanes,
                                                     int32_t num_lanes) {
#if defined(HAVE_TRITON_BATCHED_IVECTOR)
  triton_batched_initialize_channels_f32(
      reinterpret_cast<const int32_t*>(lanes),
      gamma_stash_.Data(), num_gauss_,
      X_stash_.Data(), X_stash_.Stride(), X_stash_.Stride() * num_gauss_,
      num_gauss_, lda_dim_, num_lanes,
      nullptr);
#else
  initialize_channels(num_gauss_, lda_dim_, gamma_stash_.Data(), num_gauss_,
                      X_stash_.Data(), X_stash_.Stride(),
                      X_stash_.Stride() * num_gauss_, lanes, num_lanes);
#endif
}

void BatchedIvectorExtractorCuda::SpliceFeats(
    const CuMatrixBase<BaseFloat> &feats,
    const CuMatrix<BaseFloat> &feats_stash, CuMatrix<BaseFloat> *spliced_feats,
    const LaneDesc *lanes, int32_t num_lanes) {
  int left = info_.splice_opts.left_context;
  int right = info_.splice_opts.right_context;

#if defined(HAVE_TRITON_BATCHED_IVECTOR)
  triton_batched_splice_features_f32(
      reinterpret_cast<const int32_t*>(lanes),
      feats.Data(), feats.Stride(), feats.Stride() * chunk_size_,
      feats_stash.Data(), feats_stash.Stride(),
      feats_stash.Stride() * (left + right),
      spliced_feats->Data(), spliced_feats->Stride(),
      spliced_feats->Stride() * chunk_size_,
      chunk_size_, feat_dim_, left, right, num_lanes,
      nullptr);
#else
  splice_features_batched(
      chunk_size_, feat_dim_, left, right, feats.Data(), feats.Stride(),
      feats.Stride() * chunk_size_, feats_stash.Data(), feats_stash.Stride(),
      feats_stash.Stride() * (left + right), spliced_feats->Data(),
      spliced_feats->Stride(), spliced_feats->Stride() * chunk_size_, lanes,
      num_lanes);
#endif
}

void BatchedIvectorExtractorCuda::StashFeats(
    const CuMatrixBase<BaseFloat> &feats, CuMatrix<BaseFloat> *feats_stash,
    const LaneDesc *lanes, int32_t num_lanes) {
  int left = info_.splice_opts.left_context;
  int right = info_.splice_opts.right_context;

#if defined(HAVE_TRITON_BATCHED_IVECTOR)
  int ssize = left + right;
  // Phase 1: shift.  The Triton shift kernel reads from an immutable device
  // snapshot of the stash (independent programs cannot order the in-place
  // left shift), so clone the stash before shifting.  ldf/stridef are kept
  // for ABI compatibility only.
  CuMatrix<BaseFloat> stash_snapshot(*feats_stash);
  triton_batched_shift_feats_f32(
      reinterpret_cast<const int32_t*>(lanes),
      stash_snapshot.Data(), feats_stash->Stride(),
      feats_stash->Stride() * ssize,
      feats_stash->Data(), ssize, feats_stash->Stride(),
      feats_stash->Stride() * ssize,
      chunk_size_, feat_dim_, num_lanes,
      nullptr);
  // Phase 2: stash
  triton_batched_stash_feats_f32(
      reinterpret_cast<const int32_t*>(lanes),
      feats.Data(), feats.Stride(), feats.Stride() * chunk_size_,
      feats_stash->Data(), ssize, feats_stash->Stride(),
      feats_stash->Stride() * ssize,
      chunk_size_, feat_dim_, num_lanes,
      nullptr);
#else
  stash_feats(chunk_size_, feats.Data(), feat_dim_, feats.Stride(),
              feats.Stride() * chunk_size_, feats_stash->Data(), left + right,
              feats_stash->Stride(), feats_stash->Stride() * (left + right),
              lanes, num_lanes);
#endif
}

void BatchedIvectorExtractorCuda::LDATransform(const CuMatrix<BaseFloat> &feats,
                                               CuMatrix<BaseFloat> *lda_feats,
                                               const LaneDesc *lanes,
                                               int32_t num_lanes) {
  if (feats.NumCols() == cu_lda_.NumCols()) {
    // linear transformation
    lda_feats->AddMatMat(1.0, feats, kNoTrans, cu_lda_, kTrans, 0.0);
  } else {
    // affine transformation
    int lda_rows = cu_lda_.NumRows();
    int lda_cols = cu_lda_.NumCols();
    // create submatrix which removes last column
    CuSubMatrix<BaseFloat> cu_lda(cu_lda_, 0, lda_rows, 0, lda_cols - 1);
    lda_feats->CopyRowsFromVec(offset_);
    lda_feats->AddMatMat(1.0, feats, kNoTrans, cu_lda, kTrans, 1.0);
  }
}

void BatchedIvectorExtractorCuda::ComputePosteriors(CuMatrix<BaseFloat> &feats,
                                                    const LaneDesc *lanes,
                                                    int32_t num_lanes) {
  int right = info_.splice_opts.right_context;

  // inititalize posteriors
  posteriors_.CopyRowsFromVec(ubm_gconsts_);

  // add in normamalized feats * umb_means_inv
  posteriors_.AddMatMat(1.0, feats, kNoTrans, ubm_means_inv_vars_, kTrans, 1.0);

  // square feats
#if defined(HAVE_TRITON_BATCHED_IVECTOR)
  {
    triton_batched_square_matrix_f32(
        feats.Data(), feats.Stride(), feats.Stride() * chunk_size_,
        feats.Data(), feats.Stride(), feats.Stride() * chunk_size_,
        chunk_size_, lda_dim_, num_lanes,
        nullptr);
  }
#else
  {
    square_batched_matrix(chunk_size_, lda_dim_, feats.Data(), feats.Stride(),
                          feats.Stride() * chunk_size_, feats.Data(),
                          feats.Stride(), feats.Stride() * chunk_size_, lanes,
                          num_lanes);
  }
#endif

  // add in feats .^2 * umb_inv_vars
  posteriors_.AddMatMat(-0.5, feats, kNoTrans, ubm_inv_vars_, kTrans, 1.0);

  posteriors_.ApplySoftMaxPerRow();

  // At this point some rows of posteriors are invalid because they
  // didn't have valid input rows.  Zero those out now so that
  // they don't impact stats
#if defined(HAVE_TRITON_BATCHED_IVECTOR)
  {
    triton_batched_zero_invalid_posteriors_f32(
        reinterpret_cast<const int32_t*>(lanes),
        posteriors_.Data(), posteriors_.Stride(),
        posteriors_.Stride() * chunk_size_,
        chunk_size_, num_gauss_, right, num_lanes,
        nullptr);
  }
#else
  {
    zero_invalid_posteriors(
        chunk_size_, num_gauss_, posteriors_.Data(), posteriors_.Stride(),
        posteriors_.Stride() * chunk_size_, right, lanes, num_lanes);
  }
#endif
}

void BatchedIvectorExtractorCuda::ComputeIvectorStats(
    const CuMatrix<BaseFloat> &feats, const LaneDesc *lanes,
    int32_t num_lanes) {
#if defined(HAVE_TRITON_BATCHED_IVECTOR)
  {
    triton_batched_sum_posteriors_f32(
        reinterpret_cast<const int32_t*>(lanes),
        posteriors_.Data(), posteriors_.Stride(),
        posteriors_.Stride() * chunk_size_,
        gamma_.Data(), num_gauss_,
        chunk_size_, num_gauss_, info_.posterior_scale, num_lanes,
        nullptr);
  }
#else
  {
    batched_sum_posteriors(chunk_size_, num_gauss_, posteriors_.Data(),
                           posteriors_.Stride(),
                           posteriors_.Stride() * chunk_size_, gamma_.Data(),
                           num_gauss_, info_.posterior_scale, lanes, num_lanes);
  }
#endif

  for (int32_t lane = 0; lane < num_lanes; ++lane) {
    CuSubMatrix<BaseFloat> lane_feats(
        feats, lane * chunk_size_, chunk_size_, 0, lda_dim_);
    CuSubMatrix<BaseFloat> lane_post(
        posteriors_, lane * chunk_size_, chunk_size_, 0, num_gauss_);
    CuSubMatrix<BaseFloat> lane_x(
        X_, lane * num_gauss_, num_gauss_, 0, lda_dim_);
    MatMulTransNoTrans(info_.posterior_scale, lane_post, lane_feats, 0.0f,
                       &lane_x);
  }

#if defined(HAVE_TRITON_BATCHED_IVECTOR)
  {
    triton_batched_apply_and_update_stash_f32(
        reinterpret_cast<const int32_t*>(lanes),
        gamma_.Data(), gamma_stash_.Data(), num_gauss_,
        X_.Data(), X_.Stride(), X_.Stride() * num_gauss_,
        X_stash_.Data(), X_stash_.Stride(), X_stash_.Stride() * num_gauss_,
        num_gauss_, lda_dim_, num_lanes,
        nullptr);
  }
#else
  {
    apply_and_update_stash(
        num_gauss_, lda_dim_, gamma_.Data(), gamma_stash_.Data(), num_gauss_,
        X_.Data(), X_.Stride(), X_.Stride() * num_gauss_, X_stash_.Data(),
        X_stash_.Stride(), X_stash_.Stride() * num_gauss_, lanes, num_lanes);
  }
#endif
}

void BatchedIvectorExtractorCuda::ComputeIvectorsFromStats(
    CuVectorBase<BaseFloat> *ivectors, const LaneDesc *lanes,
    int32_t num_lanes) {
  // Computing Linear Term
  {
    // need to set this term to zero because batched_compute_linear_term
    // uses atomics with a +=
    linear_.SetZero();
#if defined(HAVE_TRITON_BATCHED_IVECTOR)
    {
      triton_batched_compute_linear_term_f32(
          ie_Sigma_inv_M_f_.Data(), ie_Sigma_inv_M_f_.Stride(),
          X_.Data(), X_.Stride(), X_.Stride() * num_gauss_,
          linear_.Data(), ivector_dim_,
          num_gauss_, lda_dim_, ivector_dim_, num_lanes,
          nullptr);
    }
#else
    {
      batched_compute_linear_term(num_gauss_, lda_dim_, ivector_dim_,
                                  ie_Sigma_inv_M_f_.Data(),
                                  ie_Sigma_inv_M_f_.Stride(), X_.Data(),
                                  X_.Stride(), X_.Stride() * num_gauss_,
                                  linear_.Data(), ivector_dim_, lanes, num_lanes);
    }
#endif
  }  // end linear term

  // Computing Quadratic Term
  {
    // Convert  gamma from Vector to Matrix
    CuSubMatrix<BaseFloat> gamma(gamma_.Data(), num_lanes, num_gauss_,
                                 num_gauss_);
    CuSubMatrix<BaseFloat> sp_quadratic(sp_quadratic_.RowRange(0, num_lanes));
    //  compute quadratic (batch_size x (ivector_dim * (ivector_dim + 1) / 2))
    sp_quadratic.AddMatMat(1.0f, gamma, kNoTrans, ie_U_, kNoTrans, 0.0f);

    // copy a result sp_quadratic into quadratic_
#if defined(HAVE_TRITON_BATCHED_IVECTOR)
    {
      triton_batched_convert_sp_to_dense_f32(
          reinterpret_cast<const int32_t*>(lanes),
          sp_quadratic_.Data(), sp_quadratic_.Stride(),
          quadratic_.Data(), ivector_dim_, quadratic_.Stride(),
          ivector_dim_, num_lanes,
          nullptr);
    }
#else
    {
      batched_convert_sp_to_dense(
          ivector_dim_, sp_quadratic_.Data(), sp_quadratic_.Stride(),
          quadratic_.Data(), ivector_dim_, quadratic_.Stride(), lanes, num_lanes);
    }
#endif
  }

  // compute and apply prior offset to linear and quadraditic terms
#if defined(HAVE_TRITON_BATCHED_IVECTOR)
  {
    triton_batched_update_linear_quadratic_f32(
        reinterpret_cast<const int32_t*>(lanes),
        quadratic_.Data(), ivector_dim_, quadratic_.Stride(),
        linear_.Data(), ivector_dim_,
        ivector_dim_, prior_offset_, info_.posterior_scale, info_.max_count,
        num_lanes,
        nullptr);
  }
#else
  {
    batched_update_linear_and_quadratic_terms(
        ivector_dim_, prior_offset_, info_.posterior_scale, info_.max_count,
        quadratic_.Data(), ivector_dim_, quadratic_.Stride(), linear_.Data(),
        ivector_dim_, lanes, num_lanes);
  }
#endif

  nvtxRangePushA("Dispatch::cuda_batched_small_spd_solve_f32");
  batched_solve_spd_dense(ivector_dim_, quadratic_.Data(), ivector_dim_,
                          quadratic_.Stride(), linear_.Data(), ivector_dim_,
                          num_lanes);
  nvtxRangePop();

  // Create a submatrix which points to the first element of each ivector
  CuSubMatrix<BaseFloat> ivector0(linear_.Data(), num_lanes, 1, ivector_dim_);
  // remove prior
  ivector0.Add(-prior_offset_);

  // output was written to ivectors_ now copy that into output array
  cudaMemcpyAsync(ivectors->Data(), linear_.Data(),
                  ivector_dim_ * num_lanes * sizeof(BaseFloat),
                  cudaMemcpyDeviceToDevice, cudaStreamPerThread);
}

}  // namespace kaldi
