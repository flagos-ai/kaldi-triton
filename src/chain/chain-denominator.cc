// Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.
// chain/chain-denominator.cc

// Copyright      2015   Johns Hopkins University (author: Daniel Povey)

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


#include "chain/chain-denominator.h"
#include "chain/chain-kernels-ansi.h"
#include "cudamatrix/cu-kernel-backend.h"
#if defined(HAVE_TRITON_CHAIN_HMM)
#  include "triton/generated/chain/triton_chain_hmm.h"
#  include <cstring>
#endif
#if defined(HAVE_ACCEL) && HAVE_ACCEL == 1 && defined(HAVE_TRITON_CHAIN_HMM)
#  include "accel/accel-device.h"
#  include "accel/accel-memory.h"
#  include "accel/accel-stream.h"
#endif

namespace kaldi {
namespace chain {

namespace {

#if defined(HAVE_ACCEL) && HAVE_ACCEL == 1 && defined(HAVE_TRITON_CHAIN_HMM)
inline CUstream TritonChainHmmStream(accel::AccelStream stream) {
#if defined(HAVE_ACCEL_MUSA) || defined(HAVE_ACCEL_RUNTIME_MUSA)
  return nullptr;
#else
  return reinterpret_cast<CUstream>(stream);
#endif
}

inline void SynchronizeTritonChainHmm(accel::AccelStream stream,
                                      const char *call) {
#if defined(HAVE_ACCEL_MUSA) || defined(HAVE_ACCEL_RUNTIME_MUSA)
  accel::AccelStatus status = accel::AccelDeviceSynchronize();
#else
  accel::AccelStatus status = accel::AccelStreamSynchronize(stream);
#endif
  if (status != accel::kAccelSuccess) {
    KALDI_ERR << call << " failed with accelerator status "
              << static_cast<int>(status);
  }
}

inline void CheckTritonChainHmmAccelStatus(accel::AccelStatus status,
                                           const char *call) {
  if (status != accel::kAccelSuccess) {
    KALDI_ERR << call << " failed with accelerator status "
              << static_cast<int>(status);
  }
}

inline void EnsureTritonChainHmmDevice() {
  CheckTritonChainHmmAccelStatus(accel::AccelDeviceInitialize(),
                                 "AccelDeviceInitialize");
  int32 current_device = -1;
  CheckTritonChainHmmAccelStatus(accel::AccelGetDevice(&current_device),
                                 "AccelGetDevice");
}

inline const char* TritonChainHmmPlatform() {
#if defined(HAVE_ACCEL_ASCEND) || defined(HAVE_ACCEL_ACL) || \
    defined(HAVE_ACCEL_RUNTIME_ACL)
  return "ascend";
#elif defined(HAVE_ACCEL_CAMBRICON) || defined(HAVE_ACCEL_CNRT) || \
      defined(HAVE_ACCEL_RUNTIME_CNRT)
  return "cambricon";
#elif defined(HAVE_ACCEL_NVIDIA) || defined(HAVE_ACCEL_CUDA) || \
      defined(HAVE_ACCEL_RUNTIME_CUDA)
  return "nvidia";
#elif defined(HAVE_ACCEL_MUSA) || defined(HAVE_ACCEL_RUNTIME_MUSA)
  return "mtt";
#elif defined(HAVE_ACCEL_HIP) || defined(HAVE_ACCEL_RUNTIME_HIP)
  return "hygon";
#else
  return "unknown";
#endif
}

inline const char* TritonChainHmmRuntime() {
#if defined(HAVE_ACCEL_ACL) || defined(HAVE_ACCEL_RUNTIME_ACL)
  return "acl";
#elif defined(HAVE_ACCEL_CNRT) || defined(HAVE_ACCEL_RUNTIME_CNRT)
  return "cnrt";
#elif defined(HAVE_ACCEL_MUSA) || defined(HAVE_ACCEL_RUNTIME_MUSA)
  return "musa";
#elif defined(HAVE_ACCEL_HIP) || defined(HAVE_ACCEL_RUNTIME_HIP)
  return "hip";
#elif defined(HAVE_ACCEL_CUDA) || defined(HAVE_ACCEL_RUNTIME_CUDA) || \
      defined(HAVE_CUDA)
  return "cuda";
#else
  return "unknown";
#endif
}

inline bool TritonChainHmmDevicePointer(const void *ptr) {
  if (ptr == NULL) return false;
#if defined(HAVE_ACCEL_CNRT) || defined(HAVE_ACCEL_RUNTIME_CNRT)
  cnrtPointerAttributes_t attr;
  return cnrtPointerGetAttributes(&attr, const_cast<void*>(ptr)) == cnrtSuccess &&
         attr.type == cnrtMemTypeDevice;
#elif defined(HAVE_ACCEL_ACL) || defined(HAVE_ACCEL_RUNTIME_ACL)
  aclrtPtrAttributes attr;
  return aclrtPointerGetAttributes(ptr, &attr) == ACL_SUCCESS &&
         attr.location.type == ACL_MEM_LOCATION_TYPE_DEVICE;
#elif defined(HAVE_ACCEL_HIP) || defined(HAVE_ACCEL_RUNTIME_HIP)
  hipPointerAttribute_t attr;
  hipError_t status = hipPointerGetAttributes(&attr, ptr);
  if (status != hipSuccess) {
    hipGetLastError();
    return false;
  }
  return attr.memoryType == hipMemoryTypeDevice;
#elif defined(HAVE_CUDA) && HAVE_CUDA == 1
  cudaPointerAttributes attr;
  cudaError_t status = cudaPointerGetAttributes(&attr, ptr);
  if (status != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
#  if defined(CUDART_VERSION) && CUDART_VERSION >= 10000
  return attr.type == cudaMemoryTypeDevice;
#  else
  return attr.memoryType == cudaMemoryTypeDevice;
#  endif
#else
  return true;
#endif
}

inline bool TritonChainHmmPointersReady(const void *input_a,
                                        const void *input_b,
                                        const void *output) {
  return TritonChainHmmDevicePointer(input_a) &&
         TritonChainHmmDevicePointer(input_b) &&
         TritonChainHmmDevicePointer(output);
}

inline int32 TritonChainHmmNumTransitions(const int *first,
                                          const int *second,
                                          int32 num_hmm_states) {
  int32 ans = 0;
  for (int32 h = 0; h < num_hmm_states; h++) {
    if (first[h] > ans) ans = first[h];
    if (second[h] > ans) ans = second[h];
  }
  return ans;
}

inline void LogTritonChainHmmEvidence(const char *abi,
                                      const char *kernel,
                                      int32 num_sequences,
                                      int32 num_hmm_states) {
  static bool forward_logged = false;
  static bool backward_logged = false;
  bool *logged = NULL;
  if (std::strstr(abi, "_forward_") != NULL) {
    logged = &forward_logged;
  } else if (std::strstr(abi, "_backward_") != NULL) {
    logged = &backward_logged;
  }
  if (logged != NULL && *logged) return;
  if (logged != NULL) *logged = true;
  KALDI_LOG << "KALDI_TRITON_OP_EVIDENCE module=chain_hmm"
            << " backend=" << TritonChainHmmPlatform()
            << " runtime=" << TritonChainHmmRuntime()
            << " kernel_backend=triton"
            << " abi=" << abi
            << " kernel=" << kernel
            << " dims=sequences:" << num_sequences
            << ",hmm_states:" << num_hmm_states;
}

#if !defined(HAVE_CUDA) || HAVE_CUDA != 1
template<typename T>
class TritonChainHmmStage {
 public:
  TritonChainHmmStage(const T *host_ptr, size_t count)
      : stage_() {
    size_t bytes = count * sizeof(T);
    EnsureTritonChainHmmDevice();
    stage_ = accel::AccelStageHostToDevice(host_ptr, bytes);
    if (bytes != 0 && stage_.ptr == const_cast<T*>(host_ptr) &&
        !accel::AccelPointerIsDevice(host_ptr)) {
      KALDI_ERR << "AccelStageHostToDevice failed for chain HMM input";
    }
  }
  ~TritonChainHmmStage() {
    CheckTritonChainHmmAccelStatus(
        accel::AccelFreeStagingBuffer(&stage_), "AccelFreeStagingBuffer");
  }
  T *data() { return reinterpret_cast<T*>(stage_.ptr); }
  const T *data() const { return reinterpret_cast<const T*>(stage_.ptr); }

 private:
  accel::AccelStagingBuffer stage_;
};

template<typename T>
class TritonChainHmmMutableStage {
 public:
  TritonChainHmmMutableStage(T *host_ptr, size_t count)
      : host_ptr_(host_ptr),
        stage_() {
    size_t bytes = count * sizeof(T);
    EnsureTritonChainHmmDevice();
    stage_ = accel::AccelStageHostToDevice(host_ptr_, bytes);
    if (bytes != 0 && stage_.ptr == host_ptr_ &&
        !accel::AccelPointerIsDevice(host_ptr_)) {
      KALDI_ERR << "AccelStageHostToDevice failed for chain HMM output";
    }
  }
  ~TritonChainHmmMutableStage() {
    CheckTritonChainHmmAccelStatus(
        accel::AccelStageDeviceToHost(host_ptr_, stage_),
        "AccelStageDeviceToHost");
    CheckTritonChainHmmAccelStatus(
        accel::AccelFreeStagingBuffer(&stage_), "AccelFreeStagingBuffer");
  }
  T *data() { return reinterpret_cast<T*>(stage_.ptr); }

 private:
  T *host_ptr_;
  accel::AccelStagingBuffer stage_;
};
#endif
#endif

}  // namespace


DenominatorComputation::DenominatorComputation(
    const ChainTrainingOptions &opts,
    const DenominatorGraph &den_graph,
    int32 num_sequences,
    const CuMatrixBase<BaseFloat> &nnet_output):
    opts_(opts),
    den_graph_(den_graph),
    num_sequences_(num_sequences),
    frames_per_sequence_(nnet_output.NumRows() / num_sequences_),
    nnet_output_deriv_transposed_(
        nnet_output.NumCols(),
        std::min<int32>(nnet_output.NumRows(),
                        static_cast<int32>(kMaxDerivTimeSteps) *
                        num_sequences_)),
    alpha_(frames_per_sequence_ + 1,
           den_graph_.NumStates() * num_sequences_ + num_sequences_,
           kUndefined),
    beta_(2, den_graph_.NumStates() * num_sequences_ + num_sequences_,
          kUndefined),
    tot_prob_(num_sequences_, kUndefined),
    tot_log_prob_(num_sequences_, kUndefined),
    log_correction_term_(num_sequences_, kUndefined),
    ok_(true) {
  // We don't let leaky_hmm_coefficient be exactly zero (although that would
  // make sense mathematically, corresponding to "turning off" the leaky HMM),
  // because that would lead to underflow and eventually NaN's or inf's
  // appearing in the computation, since we do this computation not in
  // log-space.
  KALDI_ASSERT(opts_.leaky_hmm_coefficient > 0.0 &&
               opts_.leaky_hmm_coefficient < 1.0);

  if (RandInt(0, 99) == 0) {
    // A check, that all values in nnet_output are in the range [-30, 30]..
    // otherwise derivatives will be wrong (search below for 30).
    BaseFloat max_val = nnet_output.Max(), min_val = nnet_output.Min();
    if (max_val > 30.0 || min_val < -30.0) {
      KALDI_WARN << "Nnet outputs " << min_val << ", "
                 << max_val <<
          " outside the range [-30,30], derivs may be inaccurate.";
    }
  }

  // make sure the alpha sums and beta sums are zeroed.
  alpha_.ColRange(den_graph_.NumStates() * num_sequences_,
                  num_sequences_).SetZero();
  beta_.ColRange(den_graph_.NumStates() * num_sequences_,
                 num_sequences_).SetZero();

  KALDI_ASSERT(nnet_output.NumRows() % num_sequences == 0);
  // the kStrideEqualNumCols argument is so that we can share the same
  // memory block with xent_output_deriv (see chain-training.cc, search for
  // kStrideEqualNumCols).  This depends on how the allocator works, and
  // actually might not happen, but anyway, the impact on speed would
  // likely be un-measurably small.
  exp_nnet_output_transposed_.Resize(nnet_output.NumCols(),
                                     nnet_output.NumRows(),
                                     kUndefined, kStrideEqualNumCols);
  exp_nnet_output_transposed_.CopyFromMat(nnet_output, kTrans);
  // We limit the nnet output to the range [-30,30] before doing the exp;
  // this avoids NaNs appearing in the forward-backward computation, which
  // is not done in log space.
  exp_nnet_output_transposed_.ApplyExpLimited(-30.0, 30.0);
}


void DenominatorComputation::AlphaFirstFrame() {
  // dim == num_hmm_states_ * num_sequences_.
  BaseFloat *first_frame_alpha = alpha_.RowData(0);
  // create a 'fake matrix' - view this row as a matrix.
  // initializer takes [pointer, num-rows, num-cols, stride].
  CuSubMatrix<BaseFloat> alpha_mat(first_frame_alpha,
                                   den_graph_.NumStates(),
                                   num_sequences_,
                                   num_sequences_);
  alpha_mat.CopyColsFromVec(den_graph_.InitialProbs());
}


// the alpha computation for some 0 < t <= num_time_steps_.
void DenominatorComputation::AlphaGeneralFrame(int32 t) {
  NVTX_RANGE(__func__);
  KALDI_ASSERT(t > 0 && t <= frames_per_sequence_);
  BaseFloat *this_alpha = alpha_.RowData(t);
  const BaseFloat *prev_alpha_dash = alpha_.RowData(t - 1);
  const Int32Pair *backward_transitions = den_graph_.BackwardTransitions();
  const DenominatorGraphTransition *transitions = den_graph_.Transitions();
  int32 num_pdfs = exp_nnet_output_transposed_.NumRows(),
      num_hmm_states = den_graph_.NumStates(),
      num_sequences = num_sequences_;

  // 'probs' is the matrix of pseudo-likelihoods for frame t - 1.
  CuSubMatrix<BaseFloat> probs(exp_nnet_output_transposed_, 0, num_pdfs,
                               (t-1) * num_sequences_, num_sequences_);
  const BaseFloat *prob_data = probs.Data();

#if defined(HAVE_ACCEL_MUSA) || defined(HAVE_ACCEL_RUNTIME_MUSA)
  if (kaldi::UseTritonBackend() && CuDevice::Instantiate().Enabled()) {
    Matrix<BaseFloat> probs_cpu(probs);
    Matrix<BaseFloat> alpha_cpu(alpha_);
    const BaseFloat *prev_alpha_cpu = alpha_cpu.RowData(t - 1);
    BaseFloat *this_alpha_cpu = alpha_cpu.RowData(t);
    const BaseFloat *prob_cpu_data = probs_cpu.Data();
    int32 prob_stride = probs_cpu.Stride();
    for (int32 h = 0; h < num_hmm_states; h++) {
      for (int32 s = 0; s < num_sequences; s++) {
        double this_tot_alpha = 0.0;
        const DenominatorGraphTransition
            *trans_iter = transitions + backward_transitions[h].first,
            *trans_end = transitions + backward_transitions[h].second;
        for (; trans_iter != trans_end; ++trans_iter) {
          BaseFloat transition_prob = trans_iter->transition_prob;
          int32 pdf_id = trans_iter->pdf_id,
              prev_hmm_state = trans_iter->hmm_state;
          BaseFloat prob = prob_cpu_data[pdf_id * prob_stride + s],
              this_prev_alpha =
                  prev_alpha_cpu[prev_hmm_state * num_sequences + s];
          this_tot_alpha += this_prev_alpha * transition_prob * prob;
        }
        BaseFloat arbitrary_scale =
            1.0 / prev_alpha_cpu[num_hmm_states * num_sequences + s];
        KALDI_ASSERT(this_tot_alpha - this_tot_alpha == 0);
        this_alpha_cpu[h * num_sequences + s] =
            this_tot_alpha * arbitrary_scale;
      }
    }
    alpha_.CopyFromMat(alpha_cpu);
    return;
  }
#endif

#if defined(HAVE_ACCEL) && HAVE_ACCEL == 1 && defined(HAVE_TRITON_CHAIN_HMM)
  if (kaldi::UseTritonBackend() && CuDevice::Instantiate().Enabled()) {
    if (num_hmm_states > 65535) {
      KALDI_ERR << "Triton chain HMM forward does not support num_hmm_states="
                << num_hmm_states << " > 65535";
    }
    accel::AccelStream stream = accel::AccelPerThreadDefaultStream();
#if !defined(HAVE_ACCEL_MUSA) && !defined(HAVE_ACCEL_RUNTIME_MUSA) && \
    !defined(HAVE_ACCEL_ACL) && !defined(HAVE_ACCEL_RUNTIME_ACL)
    if (TritonChainHmmPointersReady(prob_data, prev_alpha_dash, this_alpha)) {
      triton_chain_hmm_forward_f32(
          den_graph_.BtFirst(), den_graph_.BtSecond(),
          den_graph_.TransHmmState(), den_graph_.TransPdfId(),
          den_graph_.TransProb(),
          num_sequences, num_hmm_states,
          prob_data, probs.Stride(),
          prev_alpha_dash, this_alpha,
          TritonChainHmmStream(stream));
      SynchronizeTritonChainHmm(stream, "triton_chain_hmm_forward_f32");
      LogTritonChainHmmEvidence("triton_chain_hmm_forward_f32",
                                "chain_hmm_forward_f32",
                                num_sequences, num_hmm_states);
      return;
    }
#endif
#if !defined(HAVE_CUDA) || HAVE_CUDA != 1
#if defined(HAVE_ACCEL_ACL) || defined(HAVE_ACCEL_RUNTIME_ACL)
    triton_chain_hmm_forward_f32(
        den_graph_.BtFirst(), den_graph_.BtSecond(),
        den_graph_.TransHmmState(), den_graph_.TransPdfId(),
        den_graph_.TransProb(),
        num_sequences, num_hmm_states,
        prob_data, probs.Stride(),
        prev_alpha_dash, this_alpha,
        TritonChainHmmStream(stream));
#else
    int32 num_transitions = TritonChainHmmNumTransitions(
        den_graph_.BtFirst(), den_graph_.BtSecond(), num_hmm_states);
    TritonChainHmmStage<int> bt_first(den_graph_.BtFirst(), num_hmm_states),
        bt_second(den_graph_.BtSecond(), num_hmm_states),
        trans_hmm_state(den_graph_.TransHmmState(), num_transitions),
        trans_pdf_id(den_graph_.TransPdfId(), num_transitions);
    TritonChainHmmStage<float> trans_prob(den_graph_.TransProb(),
                                          num_transitions);
#if defined(HAVE_ACCEL_MUSA) || defined(HAVE_ACCEL_RUNTIME_MUSA)
    triton_chain_hmm_forward_f32(
        bt_first.data(), bt_second.data(),
        trans_hmm_state.data(), trans_pdf_id.data(),
        trans_prob.data(),
        num_sequences, num_hmm_states,
        prob_data, probs.Stride(),
        prev_alpha_dash, this_alpha,
        TritonChainHmmStream(stream));
#else
    TritonChainHmmStage<float>
        probs_stage(prob_data,
                    static_cast<size_t>(num_pdfs - 1) * probs.Stride() +
                        num_sequences),
        prev_alpha_stage(prev_alpha_dash,
                         static_cast<size_t>(num_hmm_states + 1) *
                             num_sequences);
    TritonChainHmmMutableStage<float> this_alpha_stage(
        this_alpha, static_cast<size_t>(num_hmm_states) * num_sequences);
    triton_chain_hmm_forward_f32(
        bt_first.data(), bt_second.data(),
        trans_hmm_state.data(), trans_pdf_id.data(),
        trans_prob.data(),
        num_sequences, num_hmm_states,
        probs_stage.data(), probs.Stride(),
        prev_alpha_stage.data(), this_alpha_stage.data(),
        TritonChainHmmStream(stream));
#endif
#endif
    SynchronizeTritonChainHmm(stream, "triton_chain_hmm_forward_f32");
    LogTritonChainHmmEvidence("triton_chain_hmm_forward_f32",
                              "chain_hmm_forward_f32",
                              num_sequences, num_hmm_states);
    return;
#endif
  }
#endif

#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimBlock(std::min<int32>(CU1DBLOCK, num_sequences), 1, 1);
    dim3 dimGrid(n_blocks(num_sequences, dimBlock.x), num_hmm_states, 1);

    while (1) {
      if (dimGrid.y > 65535)  // the hardware doesn't allow more than this.
        dimGrid.y = 65535;
      cuda_chain_hmm_forward(dimGrid, dimBlock,
                             backward_transitions, transitions,
                             num_sequences, den_graph_.NumStates(),
                             prob_data, probs.Stride(), prev_alpha_dash,
                             this_alpha);
      CU_SAFE_CALL(cudaGetLastError());
      if (dimGrid.y == num_hmm_states) {
        break;  // this is the normal case.
      } else {
        // We reach this code only in the unusual case where num_hmm_states >
        // 65535.  We can compute the alphas for the remaining HMM states by
        // moving some of the array pointers and making the call again.
        backward_transitions += dimGrid.y;
        this_alpha += dimGrid.y * num_sequences;
        num_hmm_states -= dimGrid.y;
        dimGrid.y = num_hmm_states;
      }
    }
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    int32 prob_stride = probs.Stride();
    for (int32 h = 0; h < num_hmm_states; h++) {
      for (int32 s = 0; s < num_sequences; s++) {
        double this_tot_alpha = 0.0;
        const DenominatorGraphTransition
            *trans_iter = transitions + backward_transitions[h].first,
            *trans_end = transitions + backward_transitions[h].second;
        for (; trans_iter != trans_end; ++trans_iter) {
          BaseFloat transition_prob = trans_iter->transition_prob;
          int32 pdf_id = trans_iter->pdf_id,
              prev_hmm_state = trans_iter->hmm_state;
          BaseFloat prob = prob_data[pdf_id * prob_stride + s],
              this_prev_alpha = prev_alpha_dash[prev_hmm_state * num_sequences + s];
          this_tot_alpha += this_prev_alpha * transition_prob * prob;
        }
        // Let arbitrary_scale be the inverse of the alpha-sum value that we
        // store in the same place we'd store the alpha for the state numbered
        // 'num_hmm_states'. We multiply this into all the
        // transition-probabilities from the previous frame to this frame, in
        // both the forward and backward passes, in order to keep the alphas in
        // a good numeric range.  This won't affect the posteriors, but when
        // computing the total likelihood we'll need to compensate for it later
        // on.
        BaseFloat arbitrary_scale =
            1.0 / prev_alpha_dash[num_hmm_states * num_sequences + s];
        KALDI_ASSERT(this_tot_alpha - this_tot_alpha == 0);
        this_alpha[h * num_sequences + s] = this_tot_alpha * arbitrary_scale;
      }
    }
  }
}

void DenominatorComputation::AlphaDash(int32 t) {
  NVTX_RANGE(__func__);
  BaseFloat *this_alpha = alpha_.RowData(t);

  // create a 'fake matrix' for the regular alphas- view this row as a matrix.
  // initializer takes [pointer, num-rows, num-cols, stride].
  CuSubMatrix<BaseFloat> alpha_mat(this_alpha,
                                   den_graph_.NumStates(),
                                   num_sequences_,
                                   num_sequences_);

  // the alpha-dash is the sum of alpha over all states.
  CuSubVector<BaseFloat> alpha_sum_vec(this_alpha +
                                       den_graph_.NumStates() * num_sequences_,
                                       num_sequences_);
#if defined(HAVE_ACCEL_MUSA) || defined(HAVE_ACCEL_RUNTIME_MUSA)
  if (kaldi::UseTritonBackend() && CuDevice::Instantiate().Enabled()) {
    Matrix<BaseFloat> alpha_cpu(alpha_mat);
    Vector<BaseFloat> alpha_sum_cpu(num_sequences_);
    alpha_sum_cpu.AddRowSumMat(1.0, alpha_cpu, 0.0);
    Vector<BaseFloat> initial_probs_cpu(den_graph_.InitialProbs());
    Matrix<BaseFloat> leaky_mass_cpu(alpha_cpu.NumRows(), alpha_cpu.NumCols());
    leaky_mass_cpu.CopyColsFromVec(initial_probs_cpu);
    leaky_mass_cpu.MulColsVec(alpha_sum_cpu);
    alpha_cpu.AddMat(opts_.leaky_hmm_coefficient, leaky_mass_cpu);
    alpha_mat.CopyFromMat(alpha_cpu);
    alpha_sum_vec.CopyFromVec(alpha_sum_cpu);
    return;
  }
#endif
  alpha_sum_vec.AddRowSumMat(1.0, alpha_mat, 0.0);

  CuMatrix<BaseFloat> leaky_mass(alpha_mat.NumRows(), alpha_mat.NumCols(),
                                 kUndefined);
  leaky_mass.CopyColsFromVec(den_graph_.InitialProbs());
  leaky_mass.MulColsVec(alpha_sum_vec);
  alpha_mat.AddMat(opts_.leaky_hmm_coefficient, leaky_mass);
  // it's now alpha-dash.
}

// compute beta from beta-dash.
void DenominatorComputation::Beta(int32 t) {
  NVTX_RANGE(__func__);
  BaseFloat *this_beta_dash = beta_.RowData(t % 2);
  // create a 'fake matrix' for the regular beta-dash (which is
  // the counterpart of alpha-dash)- view this row as a matrix.
  // initializer takes [pointer, num-rows, num-cols, stride].
  CuSubMatrix<BaseFloat> beta_dash_mat(this_beta_dash,
                                       den_graph_.NumStates(),
                                       num_sequences_,
                                       num_sequences_);
  // making the t index implicit, the beta-dash-sum for each sequence is the sum
  // over all states i of beta_i * opts_.leaky_hmm_coefficient * initial_prob_i.
  CuSubVector<BaseFloat> beta_dash_sum_vec(
      this_beta_dash + den_graph_.NumStates() * num_sequences_,
      num_sequences_);
  CuMatrix<BaseFloat> weighted_beta_dash(beta_dash_mat);
  weighted_beta_dash.MulRowsVec(den_graph_.InitialProbs());
#if defined(HAVE_ACCEL_MUSA) || defined(HAVE_ACCEL_RUNTIME_MUSA)
  if (kaldi::UseTritonBackend() && CuDevice::Instantiate().Enabled()) {
    Matrix<BaseFloat> beta_dash_cpu(beta_dash_mat);
    Vector<BaseFloat> initial_probs_cpu(den_graph_.InitialProbs());
    Matrix<BaseFloat> weighted_beta_dash_cpu(beta_dash_cpu);
    weighted_beta_dash_cpu.MulRowsVec(initial_probs_cpu);
    Vector<BaseFloat> beta_dash_sum_cpu(num_sequences_);
    beta_dash_sum_cpu.AddRowSumMat(opts_.leaky_hmm_coefficient,
                                   weighted_beta_dash_cpu, 0.0);
    beta_dash_cpu.AddVecToRows(1.0, beta_dash_sum_cpu);
    beta_dash_mat.CopyFromMat(beta_dash_cpu);
    beta_dash_sum_vec.CopyFromVec(beta_dash_sum_cpu);
    return;
  }
#endif
  beta_dash_sum_vec.AddRowSumMat(opts_.leaky_hmm_coefficient,
                                 weighted_beta_dash, 0.0);
  // we are computing beta in place.  After the following, beta-dash-mat
  // will contain the actual beta (i.e. the counterpart of alpha),
  // not the beta-dash.
  beta_dash_mat.AddVecToRows(1.0, beta_dash_sum_vec);
}

BaseFloat DenominatorComputation::Forward() {
  NVTX_RANGE(__func__);
  AlphaFirstFrame();
  AlphaDash(0);
  for (int32 t = 1; t <= frames_per_sequence_; t++) {
    AlphaGeneralFrame(t);
    AlphaDash(t);
  }
  return ComputeTotLogLike();
}

BaseFloat DenominatorComputation::ComputeTotLogLike() {
  NVTX_RANGE(__func__);
  tot_prob_.Resize(num_sequences_);
  // View the last alpha-dash as a matrix of size num-hmm-states by num-sequences.
  CuSubMatrix<BaseFloat> last_alpha_dash(
      alpha_.RowData(frames_per_sequence_),
      den_graph_.NumStates(),
      num_sequences_,
      num_sequences_);

#if defined(HAVE_ACCEL_MUSA) || defined(HAVE_ACCEL_RUNTIME_MUSA)
  if (kaldi::UseTritonBackend() && CuDevice::Instantiate().Enabled()) {
    Matrix<BaseFloat> last_alpha_dash_cpu(last_alpha_dash);
    Vector<BaseFloat> tot_prob_cpu(num_sequences_);
    tot_prob_cpu.AddRowSumMat(1.0, last_alpha_dash_cpu, 0.0);
    tot_prob_.CopyFromVec(tot_prob_cpu);
  } else
#endif
  {
  tot_prob_.AddRowSumMat(1.0, last_alpha_dash, 0.0);
  }
  // we should probably add an ApplyLog() function that takes a vector argument.
  tot_log_prob_ = tot_prob_;
  tot_log_prob_.ApplyLog();
  BaseFloat tot_log_prob = tot_log_prob_.Sum();

  // We now have to add something for the arbitrary scaling factor.  [note: the
  // purpose of the arbitrary scaling factors was to keep things in a good
  // floating-point range]
  // The inverses of all the tot-alpha quantities, for t = 0
  // ... frames_per_sequence_ - 1, were included as the 'arbitrary factors' in
  // the transition-probs, so we need to multiply them all together (not
  // inversed) and add them as a correction term to the total log-likes.
  // These tot-alpha quantities were stored in the same place that we would
  // have stored the HMM-state numbered 'num_hmm_states'.
  int32 num_hmm_states = den_graph_.NumStates();
  CuSubMatrix<BaseFloat> inv_arbitrary_scales(
      alpha_, 0, frames_per_sequence_,
      num_sequences_ * num_hmm_states, num_sequences_);
  CuMatrix<BaseFloat> log_inv_arbitrary_scales(
      inv_arbitrary_scales);
  log_inv_arbitrary_scales.ApplyLog();
  BaseFloat log_inv_arbitrary_scales_product =
      log_inv_arbitrary_scales.Sum();
  return tot_log_prob + log_inv_arbitrary_scales_product;
}



bool DenominatorComputation::Backward(
    BaseFloat deriv_weight,
    CuMatrixBase<BaseFloat> *nnet_output_deriv) {
  NVTX_RANGE(__func__);
  BetaDashLastFrame();
  Beta(frames_per_sequence_);
  for (int32 t = frames_per_sequence_ - 1; t >= 0; t--) {
    BetaDashGeneralFrame(t);
    if (GetVerboseLevel() >= 1 || t == 0)
      BetaGeneralFrameDebug(t);
    Beta(t);
    if (t % kMaxDerivTimeSteps == 0) {
      // commit the derivative stored in nnet_output_deriv_transposed_ by adding
      // its transpose to the appropriate sub-matrix of 'nnet_output_deriv'.
      int32 chunk_frames = std::min<int32>(static_cast<int32>(kMaxDerivTimeSteps),
                                           frames_per_sequence_ - t),
                num_pdfs = exp_nnet_output_transposed_.NumRows();
      CuSubMatrix<BaseFloat> transposed_deriv_part(
          nnet_output_deriv_transposed_,
          0, num_pdfs,
          0, chunk_frames * num_sequences_);
      CuSubMatrix<BaseFloat> output_deriv_part(
          *nnet_output_deriv,
          t * num_sequences_, chunk_frames * num_sequences_,
          0, num_pdfs);
      output_deriv_part.AddMat(deriv_weight, transposed_deriv_part, kTrans);
      if (t != 0)
        transposed_deriv_part.SetZero();
    }
  }

  return ok_;
}

void DenominatorComputation::BetaDashLastFrame() {
  // sets up the beta-dash quantity on the last frame (frame ==
  // frames_per_sequence_).  Note that the betas we use here contain a
  // 1/(tot-prob) factor in order to simplify the backprop.

  int32 t = frames_per_sequence_;
  BaseFloat *last_frame_beta_dash = beta_.RowData(t % 2);

  // create a 'fake matrix' - view this row as a matrix.
  CuSubMatrix<BaseFloat> beta_dash_mat(last_frame_beta_dash,
                                       den_graph_.NumStates(),
                                       num_sequences_,
                                       num_sequences_);
  CuVector<BaseFloat> inv_tot_prob(tot_prob_);
  inv_tot_prob.InvertElements();
  // the beta values at the end of the file only vary with the sequence-index,
  // not with the HMM-index.  We treat all states as having a final-prob of one.
  beta_dash_mat.CopyRowsFromVec(inv_tot_prob);
}

void DenominatorComputation::BetaDashGeneralFrame(int32 t) {
  NVTX_RANGE(__func__);
  KALDI_ASSERT(t >= 0 && t < frames_per_sequence_);
  int32 num_pdfs = exp_nnet_output_transposed_.NumRows();
  // t_wrapped gives us the time-index we use when indexing
  // nnet_output_deriv_transposed_; to save memory we limit the size of the
  // matrix, storing only chunks of frames at a time, and we add it to the
  // non-transposed output whenever we finish a chunk.
  int32 t_wrapped = t % static_cast<int32>(kMaxDerivTimeSteps);
  const BaseFloat *this_alpha_dash = alpha_.RowData(t),
      *next_beta = beta_.RowData((t + 1) % 2);
  BaseFloat *this_beta_dash = beta_.RowData(t % 2);
  const Int32Pair *forward_transitions = den_graph_.ForwardTransitions();
  const DenominatorGraphTransition *transitions = den_graph_.Transitions();
  // 'probs' is the matrix of pseudo-likelihoods for frame t.
  CuSubMatrix<BaseFloat> probs(exp_nnet_output_transposed_, 0, num_pdfs,
                               t * num_sequences_, num_sequences_),
      log_prob_deriv(nnet_output_deriv_transposed_, 0, num_pdfs,
                     t_wrapped * num_sequences_, num_sequences_);

  int32 num_hmm_states = den_graph_.NumStates(),
      num_sequences = num_sequences_;

#if defined(HAVE_ACCEL_MUSA) || defined(HAVE_ACCEL_RUNTIME_MUSA)
  if (kaldi::UseTritonBackend() && CuDevice::Instantiate().Enabled()) {
    Matrix<BaseFloat> probs_cpu(probs);
    Matrix<BaseFloat> alpha_cpu(alpha_);
    Matrix<BaseFloat> beta_cpu(beta_);
    Matrix<BaseFloat> deriv_cpu(nnet_output_deriv_transposed_);
    const BaseFloat *this_alpha_cpu = alpha_cpu.RowData(t),
        *next_beta_cpu = beta_cpu.RowData((t + 1) % 2);
    BaseFloat *this_beta_cpu = beta_cpu.RowData(t % 2);
    BaseFloat *log_prob_deriv_cpu = deriv_cpu.RowData(0) +
        t_wrapped * num_sequences;
    const BaseFloat *prob_cpu_data = probs_cpu.Data();
    int32 prob_stride = probs_cpu.Stride(),
        log_prob_deriv_stride = deriv_cpu.Stride();
    for (int32 h = 0; h < num_hmm_states; h++) {
      for (int32 s = 0; s < num_sequences; s++) {
        BaseFloat this_alpha_prob =
                this_alpha_cpu[h * num_sequences + s],
            inv_arbitrary_scale =
                this_alpha_cpu[num_hmm_states * num_sequences + s];
        double tot_variable_factor = 0.0;
        BaseFloat occupation_factor =
            this_alpha_prob / inv_arbitrary_scale;
        const DenominatorGraphTransition
            *trans_iter = transitions + forward_transitions[h].first,
            *trans_end = transitions + forward_transitions[h].second;
        for (; trans_iter != trans_end; ++trans_iter) {
          BaseFloat transition_prob = trans_iter->transition_prob;
          int32 pdf_id = trans_iter->pdf_id,
              next_hmm_state = trans_iter->hmm_state;
          BaseFloat variable_factor = transition_prob *
              next_beta_cpu[next_hmm_state * num_sequences + s] *
              prob_cpu_data[pdf_id * prob_stride + s];
          tot_variable_factor += variable_factor;
          log_prob_deriv_cpu[pdf_id * log_prob_deriv_stride + s] +=
              variable_factor * occupation_factor;
        }
        this_beta_cpu[h * num_sequences + s] =
            tot_variable_factor / inv_arbitrary_scale;
      }
    }
    beta_.CopyFromMat(beta_cpu);
    nnet_output_deriv_transposed_.CopyFromMat(deriv_cpu);
    return;
  }
#endif

#if defined(HAVE_ACCEL) && HAVE_ACCEL == 1 && defined(HAVE_TRITON_CHAIN_HMM)
  if (kaldi::UseTritonBackend() && CuDevice::Instantiate().Enabled()) {
    if (num_hmm_states > 65535) {
      KALDI_ERR << "Triton chain HMM backward does not support num_hmm_states="
                << num_hmm_states << " > 65535";
    }
    accel::AccelStream stream = accel::AccelPerThreadDefaultStream();
#if !defined(HAVE_ACCEL_MUSA) && !defined(HAVE_ACCEL_RUNTIME_MUSA) && \
    !defined(HAVE_ACCEL_ACL) && !defined(HAVE_ACCEL_RUNTIME_ACL)
    if (TritonChainHmmPointersReady(probs.Data(), this_alpha_dash,
                                    this_beta_dash)) {
      triton_chain_hmm_backward_f32(
          den_graph_.FtFirst(), den_graph_.FtSecond(),
          den_graph_.TransHmmState(), den_graph_.TransPdfId(),
          den_graph_.TransProb(),
          num_sequences, num_hmm_states,
          probs.Data(), probs.Stride(),
          this_alpha_dash, next_beta, this_beta_dash,
          log_prob_deriv.Data(), log_prob_deriv.Stride(),
          TritonChainHmmStream(stream));
      SynchronizeTritonChainHmm(stream, "triton_chain_hmm_backward_f32");
      LogTritonChainHmmEvidence("triton_chain_hmm_backward_f32",
                                "chain_hmm_backward_f32",
                                num_sequences, num_hmm_states);
      return;
    }
#endif
#if !defined(HAVE_CUDA) || HAVE_CUDA != 1
#if defined(HAVE_ACCEL_ACL) || defined(HAVE_ACCEL_RUNTIME_ACL)
    triton_chain_hmm_backward_f32(
        den_graph_.FtFirst(), den_graph_.FtSecond(),
        den_graph_.TransHmmState(), den_graph_.TransPdfId(),
        den_graph_.TransProb(),
        num_sequences, num_hmm_states,
        probs.Data(), probs.Stride(),
        this_alpha_dash, next_beta, this_beta_dash,
        log_prob_deriv.Data(), log_prob_deriv.Stride(),
        TritonChainHmmStream(stream));
#else
    int32 num_transitions = TritonChainHmmNumTransitions(
        den_graph_.FtFirst(), den_graph_.FtSecond(), num_hmm_states);
    TritonChainHmmStage<int> ft_first(den_graph_.FtFirst(), num_hmm_states),
        ft_second(den_graph_.FtSecond(), num_hmm_states),
        trans_hmm_state(den_graph_.TransHmmState(), num_transitions),
        trans_pdf_id(den_graph_.TransPdfId(), num_transitions);
    TritonChainHmmStage<float> trans_prob(den_graph_.TransProb(),
                                          num_transitions);
#if defined(HAVE_ACCEL_MUSA) || defined(HAVE_ACCEL_RUNTIME_MUSA)
    triton_chain_hmm_backward_f32(
        ft_first.data(), ft_second.data(),
        trans_hmm_state.data(), trans_pdf_id.data(),
        trans_prob.data(),
        num_sequences, num_hmm_states,
        probs.Data(), probs.Stride(),
        this_alpha_dash, next_beta, this_beta_dash,
        log_prob_deriv.Data(), log_prob_deriv.Stride(),
        TritonChainHmmStream(stream));
#else
    TritonChainHmmStage<float>
        probs_stage(probs.Data(),
                    static_cast<size_t>(num_pdfs - 1) * probs.Stride() +
                        num_sequences),
        this_alpha_stage(this_alpha_dash,
                         static_cast<size_t>(num_hmm_states + 1) *
                             num_sequences),
        next_beta_stage(next_beta,
                        static_cast<size_t>(num_hmm_states) * num_sequences);
    TritonChainHmmMutableStage<float> this_beta_stage(
        this_beta_dash, static_cast<size_t>(num_hmm_states) * num_sequences),
        log_prob_deriv_stage(
            log_prob_deriv.Data(),
            static_cast<size_t>(num_pdfs - 1) * log_prob_deriv.Stride() +
                num_sequences);
    triton_chain_hmm_backward_f32(
        ft_first.data(), ft_second.data(),
        trans_hmm_state.data(), trans_pdf_id.data(),
        trans_prob.data(),
        num_sequences, num_hmm_states,
        probs_stage.data(), probs.Stride(),
        this_alpha_stage.data(), next_beta_stage.data(), this_beta_stage.data(),
        log_prob_deriv_stage.data(), log_prob_deriv.Stride(),
        TritonChainHmmStream(stream));
#endif
#endif
    SynchronizeTritonChainHmm(stream, "triton_chain_hmm_backward_f32");
    LogTritonChainHmmEvidence("triton_chain_hmm_backward_f32",
                              "chain_hmm_backward_f32",
                              num_sequences, num_hmm_states);
    return;
#endif
  }
#endif

#if HAVE_CUDA == 1
  if (CuDevice::Instantiate().Enabled()) {
    CuTimer tim;
    dim3 dimBlock(std::min<int32>(CU1DBLOCK, num_sequences), 1, 1);
    dim3 dimGrid(n_blocks(num_sequences, dimBlock.x), num_hmm_states, 1);
    while (1) {
      if (dimGrid.y > 65535)  // the hardware doesn't allow more than this.
        dimGrid.y = 65535;
      cuda_chain_hmm_backward(dimGrid, dimBlock, forward_transitions, transitions,
                              num_sequences, num_hmm_states,
                              probs.Data(), probs.Stride(),
                              this_alpha_dash, next_beta, this_beta_dash,
                              log_prob_deriv.Data(), log_prob_deriv.Stride());
      CU_SAFE_CALL(cudaGetLastError());
      if (dimGrid.y == num_hmm_states) {
        break;  // this is the normal case.
      } else {
        // We reach this code only in the unusual case where num_hmm_states >
        // 65535.  We can compute the betas (and log-prob derivatives) for the
        // remaining HMM states by moving some of the array pointers and making
        // the call again.
        forward_transitions += dimGrid.y;
        this_alpha_dash += dimGrid.y * num_sequences;
        this_beta_dash += dimGrid.y * num_sequences;
        num_hmm_states -= dimGrid.y;
        dimGrid.y = num_hmm_states;
      }
    }
    CuDevice::Instantiate().AccuProfile(__func__, tim);
  } else
#endif
  {
    int32 prob_stride = probs.Stride(),
         deriv_stride = log_prob_deriv.Stride();
    const BaseFloat *prob_data = probs.Data();
    BaseFloat *log_prob_deriv_data = log_prob_deriv.Data();
    for (int32 h = 0; h < num_hmm_states; h++) {
      for (int32 s = 0; s < num_sequences; s++) {
        BaseFloat this_alpha_dash_prob = this_alpha_dash[h * num_sequences + s],
            inv_arbitrary_scale =
            this_alpha_dash[num_hmm_states * num_sequences + s];
        double tot_variable_factor = 0.0;
        BaseFloat occupation_factor = this_alpha_dash_prob /
            inv_arbitrary_scale;
        const DenominatorGraphTransition
            *trans_iter = transitions + forward_transitions[h].first,
            *trans_end = transitions + forward_transitions[h].second;
        for (; trans_iter != trans_end; ++trans_iter) {
          BaseFloat transition_prob = trans_iter->transition_prob;
          int32 pdf_id = trans_iter->pdf_id,
              next_hmm_state = trans_iter->hmm_state;
          BaseFloat variable_factor = transition_prob *
              next_beta[next_hmm_state * num_sequences + s] *
              prob_data[pdf_id * prob_stride + s];
          tot_variable_factor += variable_factor;
          BaseFloat occupation_prob = variable_factor * occupation_factor;
          log_prob_deriv_data[pdf_id * deriv_stride + s] += occupation_prob;
        }
        this_beta_dash[h * num_sequences + s] =
            tot_variable_factor / inv_arbitrary_scale;
      }
    }
  }
}

void DenominatorComputation::BetaGeneralFrameDebug(int32 t) {
  BaseFloat num_hmm_states = den_graph_.NumStates(),
      alpha_beta_size = num_hmm_states * num_sequences_;
  CuSubVector<BaseFloat> this_alpha_dash(alpha_.RowData(t), alpha_beta_size),
      this_beta_dash(beta_.RowData(t % 2), alpha_beta_size);
  int32 t_wrapped = t % static_cast<int32>(kMaxDerivTimeSteps),
      num_pdfs = exp_nnet_output_transposed_.NumRows();
  CuSubMatrix<BaseFloat> this_log_prob_deriv(
      nnet_output_deriv_transposed_, 0, num_pdfs,
      t_wrapped * num_sequences_, num_sequences_);
  CuVector<BaseFloat> alpha_beta_terms(this_alpha_dash);
  alpha_beta_terms.MulElements(this_beta_dash);
  BaseFloat alpha_beta_product = alpha_beta_terms.Sum(),
      this_log_prob_deriv_sum = this_log_prob_deriv.Sum();
  if (!ApproxEqual(alpha_beta_product, num_sequences_)) {
    KALDI_WARN << "On time " << t << ", alpha-beta product "
               << alpha_beta_product << " != " << num_sequences_
               << " alpha-dash-sum = " << this_alpha_dash.Sum()
               << ", beta-dash-sum = " << this_beta_dash.Sum();
    if (fabs(alpha_beta_product - num_sequences_) > 2.0) {
      KALDI_WARN << "Excessive error detected, will abandon this minibatch";
      ok_ = false;
    }
  }
  // use higher tolerance, since we are using randomized pruning for the
  // log-prob derivatives.
  if (!ApproxEqual(this_log_prob_deriv_sum,
                   num_sequences_, 0.01)) {
    KALDI_WARN << "On time " << t << ", log-prob-deriv sum "
               << this_log_prob_deriv_sum << " != " << num_sequences_;
    if (fabs(this_log_prob_deriv_sum - num_sequences_) > 2.0) {
      KALDI_WARN << "Excessive error detected, will abandon this minibatch";
      ok_ = false;
    }
  }
}


}  // namespace chain
}  // namespace kaldi
