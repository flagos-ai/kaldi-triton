// triton/include/kaldi_triton_kernels.h
//
// Master public header: C-callable Triton kernel launchers for Kaldi.
//
// Include this from C++ code that needs to dispatch to Triton implementations.
// Before including this file, the AOT compilation must have been run:
//   cd src/triton && bash compile_all.sh
//
// IMPORTANT: Link against -lcuda (CUDA Driver API) when using Triton kernels.

#ifndef KALDI_TRITON_KERNELS_H_
#define KALDI_TRITON_KERNELS_H_

#if defined(HAVE_TRITON_ADD_DIAG_VEC_MAT)
#  include "../generated/cudamatrix/triton_add_diag_vec_mat.h"
#endif
#if defined(HAVE_TRITON_ELEMENTWISE)
#  include "../generated/cudamatrix/triton_elementwise.h"
#endif
#if defined(HAVE_TRITON_SOFTMAX)
#  include "../generated/cudamatrix/triton_softmax.h"
#endif
#if defined(HAVE_TRITON_VEC_ROWCOL)
#  include "../generated/cudamatrix/triton_vec_rowcol.h"
#endif
#if defined(HAVE_TRITON_REDUCTION)
#  include "../generated/cudamatrix/triton_reduction.h"
#endif
#if defined(HAVE_TRITON_REDUCTION_EXT)
#  include "../generated/cudamatrix/triton_reduction_ext.h"
#endif
#if defined(HAVE_TRITON_ACTIVATION_DIFF)
#  include "../generated/cudamatrix/triton_activation_diff.h"
#endif
#if defined(HAVE_TRITON_TRACE_DIAG)
#  include "../generated/cudamatrix/triton_trace_diag.h"
#endif
#if defined(HAVE_TRITON_COPY_OPS)
#  include "../generated/cudamatrix/triton_copy_ops.h"
#endif
#if defined(HAVE_TRITON_VEC_SEQ_OPS)
#  include "../generated/cudamatrix/triton_vec_seq_ops.h"
#endif
#if defined(HAVE_TRITON_MAT_COPY_EXT)
#  include "../generated/cudamatrix/triton_mat_copy_ext.h"
#endif
#if defined(HAVE_TRITON_TRAINING_OPS)
#  include "../generated/cudamatrix/triton_training_ops.h"
#endif
#if defined(HAVE_TRITON_SPARSE_OPS)
#  include "../generated/cudamatrix/triton_sparse_ops.h"
#endif
#if defined(HAVE_TRITON_INDEXED_OPS)
#  include "../generated/cudamatrix/triton_indexed_ops.h"
#endif
#if defined(HAVE_TRITON_COMPRESS)
#  include "../generated/cudamatrix/triton_compress.h"
#endif
#if defined(HAVE_TRITON_GRAD_OPS)
#  include "../generated/cudamatrix/triton_grad_ops.h"
#endif
#if defined(HAVE_TRITON_LSTM)
#  include "../generated/cudamatrix/triton_lstm.h"
#endif
#if defined(HAVE_TRITON_FUSED_OPS)
#  include "../generated/cudamatrix/triton_fused_ops.h"
#endif

#if defined(HAVE_TRITON_SPECTRAL)
#  include "../generated/cudafeat/triton_spectral.h"
#endif
#if defined(HAVE_TRITON_CMVN)
#  include "../generated/cudafeat/triton_cmvn.h"
#endif
#if defined(HAVE_TRITON_BATCHED_CMVN)
#  include "../generated/cudafeat/triton_batched_cmvn.h"
#endif
#if defined(HAVE_TRITON_IVECTOR)
#  include "../generated/cudafeat/triton_ivector.h"
#endif
#if defined(HAVE_TRITON_BATCHED_IVECTOR)
#  include "../generated/cudafeat/triton_batched_ivector.h"
#endif
#if defined(HAVE_TRITON_BATCHED_SPECTRAL)
#  include "../generated/cudafeat/triton_batched_spectral.h"
#endif

#if defined(HAVE_TRITON_BATCHED_NNET3)
#  include "../generated/cudadecoder/triton_batched_nnet3.h"
#endif
#if defined(HAVE_TRITON_CUDA_DECODER)
#  include "../generated/cudadecoder/triton_cuda_decoder.h"
#endif

#if defined(HAVE_TRITON_CHAIN_HMM)
#  include "../generated/chain/triton_chain_hmm.h"
#endif

#endif  // KALDI_TRITON_KERNELS_H_
