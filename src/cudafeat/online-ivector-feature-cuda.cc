// Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.
// cudafeat/online-ivector-feature-cuda.cc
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

#if HAVE_CUDA == 1
#ifdef __IS_HIP_COMPILE__
#include <roctracer/roctx.h>

#include "hipify.h"
#else
#include <nvtx3/nvToolsExt.h>
#endif
#else
#if HAVE_ACCEL_MUSA == 1
// MUSA builds: no-op NVTX stub from the compat layer.
#include <nvtx3/nvToolsExt.h>
#endif
#endif

#include <iostream>

#include "base/io-funcs.h"
#include "base/kaldi-common.h"
#include "base/timer.h"
#include "cudafeat/feature-online-cmvn-cuda.h"
#include "cudafeat/online-ivector-feature-cuda-kernels.h"
#include "cudafeat/online-ivector-feature-cuda.h"

#if defined(HAVE_TRITON_IVECTOR)
#  include "triton/generated/cudafeat/triton_ivector.h"
#endif
#include "cudamatrix/cu-device.h"
#include "cudamatrix/cu-sp-matrix.h"
#include "gmm/diag-gmm.h"
#include "matrix/matrix-lib.h"
#include "util/kaldi-io.h"
#include "util/table-types.h"
namespace kaldi {

void IvectorExtractorFastCuda::MatMulNoTransTrans(
    float alpha, const CuMatrixBase<float> &A, const CuMatrixBase<float> &B,
    float beta, CuMatrix<float> *C) {
  KALDI_ASSERT(C != NULL);
  KALDI_ASSERT(A.NumCols() == B.NumCols());
  KALDI_ASSERT(C->NumRows() == A.NumRows());
  KALDI_ASSERT(C->NumCols() == B.NumRows());
#if defined(HAVE_TRITON_IVECTOR)
  nvtxRangePushA("Dispatch::triton_matmul_nt_t_f32");
  triton_matmul_nt_t_f32(
      A.Data(), B.Data(), C->Data(),
      A.NumRows(), B.NumRows(), A.NumCols(),
      A.Stride(), B.Stride(), C->Stride(),
      alpha, beta,
      nullptr);
  nvtxRangePop();
#else
  C->AddMatMat(alpha, A, kNoTrans, B, kTrans, beta);
#endif
}

void IvectorExtractorFastCuda::MatMulTransNoTrans(
    float alpha, const CuMatrixBase<float> &A, const CuMatrixBase<float> &B,
    float beta, CuMatrix<float> *C) {
  KALDI_ASSERT(C != NULL);
  KALDI_ASSERT(A.NumRows() == B.NumRows());
  KALDI_ASSERT(C->NumRows() == A.NumCols());
  KALDI_ASSERT(C->NumCols() == B.NumCols());
#if defined(HAVE_TRITON_IVECTOR)
  nvtxRangePushA("Dispatch::triton_matmul_t_nt_f32");
  triton_matmul_t_nt_f32(
      A.Data(), B.Data(), C->Data(),
      A.NumCols(), B.NumCols(), A.NumRows(),
      A.Stride(), B.Stride(), C->Stride(),
      alpha, beta,
      nullptr);
  nvtxRangePop();
#else
  C->AddMatMat(alpha, A, kTrans, B, kNoTrans, beta);
#endif
}

void IvectorExtractorFastCuda::MatVecTrans(float alpha,
                                           const CuMatrixBase<float> &A,
                                           const CuVectorBase<float> &x,
                                           float beta,
                                           CuVectorBase<float> *y) {
  KALDI_ASSERT(y != NULL);
  KALDI_ASSERT(A.NumRows() == x.Dim());
  KALDI_ASSERT(A.NumCols() == y->Dim());
#if defined(HAVE_TRITON_IVECTOR)
  nvtxRangePushA("Dispatch::triton_matvec_t_f32");
  triton_matvec_t_f32(
      A.Data(), x.Data(), y->Data(),
      A.NumRows(), A.NumCols(), A.Stride(),
      alpha, beta,
      nullptr);
  nvtxRangePop();
#else
  y->AddMatVec(alpha, A, kTrans, x, beta);
#endif
}

void IvectorExtractorFastCuda::SolveIvectorSystem(
    const CuSpMatrix<float> &quadratic, CuVector<float> *ivector) {
  nvtxRangePushA("Dispatch::platform_free_cpu_spd_solve_f32");
  SpMatrix<float> quadratic_cpu(quadratic);
  TpMatrix<float> chol(quadratic_cpu.NumRows());
  chol.Cholesky(quadratic_cpu);
  Vector<float> ivector_cpu(*ivector);
  ivector_cpu.Solve(chol, kNoTrans);
  ivector->CopyFromVec(ivector_cpu);
  nvtxRangePop();
}

void IvectorExtractorFastCuda::GetIvector(const CuMatrixBase<BaseFloat> &feats,
                                          CuVector<BaseFloat> *ivector) {
  nvtxRangePushA("GetIvector");
  CuMatrix<BaseFloat> posteriors, X;
  CuVector<BaseFloat> gamma;
  int rows = feats.NumRows();
  int cols = feats.NumCols();

  int lda_rows = cu_lda_.NumRows();
  int lda_cols = cu_lda_.NumCols();

  // normalized pipeline
  CuMatrix<BaseFloat> lda_feats_normalized(rows, lda_rows, kUndefined);
  {
    CudaOnlineCmvn cmvn(info_.cmvn_opts, naive_cmvn_state_);
    CuMatrix<BaseFloat> cmvn_feats(rows, cols, kUndefined);
    CuMatrix<BaseFloat> spliced_feats_normalized;

    // Normalize
    cmvn.ComputeFeatures(feats, &cmvn_feats);

    // Splice
    SpliceFeats(cmvn_feats, &spliced_feats_normalized);

    // Transform by LDA matrix
    if (spliced_feats_normalized.NumCols() == lda_cols) {
      // Linear transformation
      MatMulNoTransTrans(1.0, spliced_feats_normalized, cu_lda_, 0.0,
                         &lda_feats_normalized);
    } else if (spliced_feats_normalized.NumCols() + 1 == lda_cols) {
      // Affine transformation

      // create submatrix which removes last column
      CuSubMatrix<BaseFloat> cu_lda(cu_lda_, 0, lda_rows, 0, lda_cols - 1);

      // Add offset
      lda_feats_normalized.CopyRowsFromVec(offset_);
      MatMulNoTransTrans(1.0, spliced_feats_normalized, cu_lda, 1.0,
                         &lda_feats_normalized);

    } else {
      KALDI_ERR << "Dimension mismatch: source features have dimension "
                << spliced_feats_normalized.NumCols() << " and LDA #cols is "
                << lda_cols;
    }
  }

  // non-normalized pipeline
  CuMatrix<BaseFloat> lda_feats(rows, lda_rows, kUndefined);
  {
    CuMatrix<BaseFloat> spliced_feats;

    // Splice feats
    SpliceFeats(feats, &spliced_feats);

    // Transform by LDA matrix
    if (spliced_feats.NumCols() == lda_cols) {
      // Linear transformation
      MatMulNoTransTrans(1.0, spliced_feats, cu_lda_, 0.0, &lda_feats);
    } else if (spliced_feats.NumCols() + 1 == lda_cols) {
      // Affine transformation

      // create submatrix which removes last column
      CuSubMatrix<BaseFloat> cu_lda(cu_lda_, 0, lda_rows, 0, lda_cols - 1);

      // Add offset
      lda_feats.CopyRowsFromVec(offset_);
      MatMulNoTransTrans(1.0, spliced_feats, cu_lda, 1.0, &lda_feats);

    } else {
      KALDI_ERR << "Dimension mismatch: source features have dimension "
                << spliced_feats.NumCols() << " and LDA #cols is "
                << lda_cols;
    }
  }

  // based on normalized feats
  ComputePosteriors(lda_feats_normalized, &posteriors);

  // based on non-normalized feats
  ComputeIvectorStats(lda_feats, posteriors, &gamma, &X);

  ComputeIvectorFromStats(gamma, X, ivector);

  nvtxRangePop();
}

void IvectorExtractorFastCuda::Read(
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
  feat_dim_ = ie_M[0].NumRows();

  ie_Sigma_inv_M_f_.Resize(num_gauss_ * feat_dim_, ivector_dim_);

  ie_U_.Resize(num_gauss_, ivector_dim_ * (ivector_dim_ + 1) / 2);

  SpMatrix<float> tmp_sub_U(ivector_dim_);
  Matrix<float> tmp_Sigma_inv_M(feat_dim_, ivector_dim_);
  for (int32 i = 0; i < num_gauss_; i++) {
    // compute matrix ie_Sigma_inv_M[i[
    tmp_sub_U.AddMat2Sp(1, ie_M[i], kTrans, ie_Sigma_inv[i], 0);
    SubVector<float> tmp_U_vec(tmp_sub_U.Data(),
                               ivector_dim_ * (ivector_dim_ + 1) / 2);
    ie_U_.Row(i).CopyFromVec(tmp_U_vec);

    tmp_Sigma_inv_M.AddSpMat(1, ie_Sigma_inv[i], ie_M[i], kNoTrans, 0);

    // copy into global matrix
    CuSubMatrix<float> window(ie_Sigma_inv_M_f_, i * feat_dim_, feat_dim_, 0,
                              ivector_dim_);
    window.CopyFromMat(tmp_Sigma_inv_M);
  }
}

void IvectorExtractorFastCuda::SpliceFeats(const CuMatrixBase<BaseFloat> &feats,
                                           CuMatrix<BaseFloat> *spliced_feats) {
  int left = -info_.splice_opts.left_context;
  int right = info_.splice_opts.right_context;
  int size = right - left + 1;
  spliced_feats->Resize(feats.NumRows(), feats.NumCols() * size, kUndefined);

#if defined(HAVE_TRITON_IVECTOR)
  nvtxRangePushA("Dispatch::triton_splice_features_f32");
  triton_splice_features_f32(
      feats.Data(), spliced_feats->Data(),
      feats.NumRows(), feats.NumCols(), left, size,
      feats.Stride(), spliced_feats->Stride(),
      nullptr);
  nvtxRangePop();
#else
  splice_features(feats.NumRows(), feats.NumCols(), left, size, feats.Data(),
                  feats.Stride(), spliced_feats->Data(),
                  spliced_feats->Stride());
#endif
}

void IvectorExtractorFastCuda::ComputePosteriors(
    const CuMatrixBase<float> &feats, CuMatrix<float> *posteriors) {
  int num_frames = feats.NumRows();

  posteriors->Resize(num_frames, num_gauss_, kUndefined);

  posteriors->CopyRowsFromVec(ubm_gconsts_);

  CuMatrix<float> feats_sq(feats.NumRows(), feats.NumCols(), kUndefined);

  // using our own kernel here to avoid an extra memcpy.
  // ApplyPow unfortunately only works in place.
#if defined(HAVE_TRITON_IVECTOR)
  nvtxRangePushA("Dispatch::triton_square_matrix_f32");
  triton_square_matrix_f32(
      feats.Data(), feats_sq.Data(),
      feats.NumRows(), feats.NumCols(),
      feats.Stride(), feats_sq.Stride(),
      nullptr);
  nvtxRangePop();
#else
  square_matrix(feats.NumRows(), feats.NumCols(), feats.Data(), feats.Stride(),
                feats_sq.Data(), feats_sq.Stride());
#endif

  MatMulNoTransTrans(1.0, feats, ubm_means_inv_vars_, 1.0, posteriors);
  MatMulNoTransTrans(-0.5, feats_sq, ubm_inv_vars_, 1.0, posteriors);

  // apply scaling factor
  posteriors->ApplySoftMaxPerRow();

  if (info_.max_count > 0) {
    // when max count > 0 we need to know the total posterior sum to adjust
    // the prior offset.  So calculate that here.
#if defined(HAVE_TRITON_IVECTOR)
    nvtxRangePushA("Dispatch::triton_get_matrix_sum_double_buffer_f32");
    triton_get_matrix_sum_double_buffer_f32(
        posteriors->Data(), tot_post_.Data(),
        b_,
        posteriors->NumRows(), posteriors->NumCols(),
        posteriors->Stride(), info_.posterior_scale,
        nullptr);
    nvtxRangePop();
#else
    get_matrix_sum_double_buffer(
        b_, posteriors->NumRows(), posteriors->NumCols(), posteriors->Data(),
        posteriors->Stride(), info_.posterior_scale, tot_post_.Data());
#endif
  }
}

void IvectorExtractorFastCuda::ComputeIvectorStats(
    const CuMatrixBase<float> &feats, const CuMatrixBase<float> &posteriors,
    CuVector<float> *gamma, CuMatrix<float> *X) {
  gamma->Resize(num_gauss_, kUndefined);
  X->Resize(num_gauss_, feat_dim_, kUndefined);

  gamma->AddRowSumMat(info_.posterior_scale, posteriors, 0.0f);
  MatMulTransNoTrans(info_.posterior_scale, posteriors, feats, 0.0f, X);
}

void IvectorExtractorFastCuda::ComputeIvectorFromStats(
    const CuVector<float> &gamma, const CuMatrix<float> &X,
    CuVector<float> *ivector) {
  CuVector<float> &linear = *ivector;
  linear.Resize(ivector_dim_, kUndefined);
  // Initialize to zero as batched kernel is +=
  linear.SetZero();

  CuSpMatrix<float> quadratic(ivector_dim_, kUndefined);

#if defined(HAVE_TRITON_IVECTOR)
  /* linear is pre-zeroed above via linear.SetZero(); the kernel accumulates
     into C with a single writer per column tile */
  nvtxRangePushA("Dispatch::triton_batched_gemv_reduce_f32");
  triton_batched_gemv_reduce_f32(
      ie_Sigma_inv_M_f_.Data(), X.Data(), linear.Data(),
      feat_dim_, ivector_dim_,
      ie_Sigma_inv_M_f_.Stride(), X.Stride(),
      num_gauss_,
      nullptr);
  nvtxRangePop();
#else
  batched_gemv_reduce(num_gauss_, feat_dim_, ivector_dim_,
                      ie_Sigma_inv_M_f_.Stride(), ie_Sigma_inv_M_f_.Data(),
                      X.Stride(), X.Data(), linear.Data());
#endif

  CuSubVector<float> q_vec(quadratic.Data(),
                           ivector_dim_ * (ivector_dim_ + 1) / 2);
  MatVecTrans(1.0f, ie_U_, gamma, 0.0f, &q_vec);

  // TODO for online this needs to be stored and passed forward
  // For offline this is always zero.
  float old_num_frames = 0.0f;

  // compute and apply prior offset to linear and quadraditic terms
  // offset tot_post_ by correct buffer
#if defined(HAVE_TRITON_IVECTOR)
  nvtxRangePushA("Dispatch::triton_update_linear_and_quadratic_terms_f32");
  triton_update_linear_and_quadratic_terms_f32(
      quadratic.NumRows(), old_num_frames, prior_offset_,
      tot_post_.Data() + b_,
      info_.max_count,
      quadratic.Data(), linear.Data(),
      nullptr);
  nvtxRangePop();
#else
  update_linear_and_quadratic_terms(
      quadratic.NumRows(), old_num_frames, prior_offset_, tot_post_.Data() + b_,
      info_.max_count, quadratic.Data(), linear.Data());
#endif
  // advance double buffer
  b_ = (b_ + 1) % 2;

  // We are computing a solution to this linear system:
  // x = quadratic^-1 * linear
  // ivector+=x

  // Inverting the matrix is unneccessary.  We are only solving a single
  // linear system.  So just use choleskey's to solve for a single ivector
  // Equation being solved: quadratic * ivector = linear

  SolveIvectorSystem(quadratic, ivector);

  // remove prior from ivector
  CuSubVector<float> ivector0(*ivector, 0, 1);
  ivector0.Add(-prior_offset_);
}

};  // namespace kaldi
