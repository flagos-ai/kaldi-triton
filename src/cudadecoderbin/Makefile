# Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.
all: ;

include ../kaldi.mk

# Mirror the cudafeatbin Makefile: the batched decoder binaries pull in
# kaldi-cudadecoder/kaldi-cudafeat/kaldi-cudamatrix, which reference Triton
# AOT symbols when the triton backend is selected, so the generated .so libs
# must be linked (and resolvable at runtime) here too.
CUDADECODERBIN_KERNEL_BACKEND := $(strip $(KALDI_KERNEL_BACKEND))
ifeq ($(CUDADECODERBIN_KERNEL_BACKEND),)
ifeq ($(ACCELERATOR_PLATFORM),nvidia)
CUDADECODERBIN_KERNEL_BACKEND := cuda
else
CUDADECODERBIN_KERNEL_BACKEND := triton
endif
endif

ifneq ($(filter $(CUDADECODERBIN_KERNEL_BACKEND),cuda triton),$(CUDADECODERBIN_KERNEL_BACKEND))
  $(error unsupported KALDI_KERNEL_BACKEND=$(CUDADECODERBIN_KERNEL_BACKEND); expected cuda or triton)
endif

TRITON_GENERATED_LIBS = \
          ../triton/generated/cudamatrix/triton_elementwise.so \
          ../triton/generated/cudamatrix/triton_vec_rowcol.so \
          ../triton/generated/cudamatrix/triton_vec_seq_ops.so \
          ../triton/generated/cudamatrix/triton_add_diag_vec_mat.so \
          ../triton/generated/cudamatrix/triton_copy_ops.so \
          ../triton/generated/cudamatrix/triton_compress.so \
          ../triton/generated/cudamatrix/triton_softmax.so \
          ../triton/generated/cudamatrix/triton_reduction.so \
          ../triton/generated/cudamatrix/triton_reduction_ext.so \
          ../triton/generated/cudamatrix/triton_mat_copy_ext.so \
          ../triton/generated/cudamatrix/triton_grad_ops.so \
          ../triton/generated/cudamatrix/triton_activation_diff.so \
          ../triton/generated/cudamatrix/triton_trace_diag.so \
          ../triton/generated/cudamatrix/triton_sparse_ops.so \
          ../triton/generated/cudamatrix/triton_indexed_ops.so \
          ../triton/generated/cudamatrix/triton_training_ops.so \
          ../triton/generated/cudamatrix/triton_lstm.so \
          ../triton/generated/chain/triton_chain_hmm.so \
          ../triton/generated/cudafeat/triton_cmvn.so \
          ../triton/generated/cudafeat/triton_batched_cmvn.so \
          ../triton/generated/cudafeat/triton_batched_spectral.so \
          ../triton/generated/cudafeat/triton_batched_ivector.so \
          ../triton/generated/cudafeat/triton_spectral.so \
          ../triton/generated/cudafeat/triton_ivector.so \
          ../triton/generated/cudadecoder/triton_cuda_decoder.so \
          ../triton/generated/cudadecoder/triton_batched_nnet3.so

ifeq ($(CUDADECODERBIN_KERNEL_BACKEND),triton)
EXTRA_CXXFLAGS += -DHAVE_TRITON_ELEMENTWISE -DHAVE_TRITON_VEC_ROWCOL -DHAVE_TRITON_VEC_SEQ_OPS -DHAVE_TRITON_ADD_DIAG_VEC_MAT -DHAVE_TRITON_COPY_OPS -DHAVE_TRITON_COMPRESS -DHAVE_TRITON_SOFTMAX -DHAVE_TRITON_REDUCTION -DHAVE_TRITON_REDUCTION_EXT -DHAVE_TRITON_MAT_COPY_EXT -DHAVE_TRITON_GRAD_OPS -DHAVE_TRITON_ACTIVATION_DIFF -DHAVE_TRITON_TRACE_DIAG -DHAVE_TRITON_SPARSE_OPS -DHAVE_TRITON_INDEXED_OPS -DHAVE_TRITON_CMVN -DHAVE_TRITON_BATCHED_CMVN -DHAVE_TRITON_BATCHED_SPECTRAL -DHAVE_TRITON_IVECTOR -DHAVE_TRITON_TRAINING_OPS -DHAVE_TRITON_LSTM -DHAVE_TRITON_CHAIN_HMM -DHAVE_TRITON_SPECTRAL -DHAVE_TRITON_CUDA_DECODER
EXTRA_LDLIBS += $(TRITON_GENERATED_LIBS)
LDFLAGS += -Wl,-rpath,$(shell readlink -f ../triton/generated/cudamatrix) \
           -Wl,-rpath,$(shell readlink -f ../triton/generated/cudafeat) \
           -Wl,-rpath,$(shell readlink -f ../triton/generated/cudadecoder) \
           -Wl,-rpath,$(shell readlink -f ../triton/generated/chain)
endif

ifeq ($(IS_GPU_BUILD), true)
ifeq ($(WITH_CUDADECODER), true)

# Make sure we have CUDA_ARCH from kaldi.mk,
ifeq ($(CUDA), true)
ifndef CUDA_ARCH
  $(error CUDA_ARCH is undefined, run 'src/configure')
endif
endif

LDFLAGS += $(CUDA_LDFLAGS)
LDLIBS += $(CUDA_LDLIBS)
ifeq ($(HAVE_ACCEL_MUSA), true)
LDLIBS += $(MUSA_LDLIBS) -lmufft -lmurand
endif
EXTRA_LDLIBS += -lrt

# Triton AOT launchers referenced by kaldi-cudadecoder.a (cuda-decoder.o,
# batched-static-nnet3.o) and kaldi-cudafeat.a (batched feature pipeline).
TRITON_GENERATED_LIBS = \
          ../triton/generated/cudamatrix/triton_elementwise.so \
          ../triton/generated/cudamatrix/triton_vec_rowcol.so \
          ../triton/generated/cudamatrix/triton_vec_seq_ops.so \
          ../triton/generated/cudamatrix/triton_add_diag_vec_mat.so \
          ../triton/generated/cudamatrix/triton_copy_ops.so \
          ../triton/generated/cudamatrix/triton_compress.so \
          ../triton/generated/cudamatrix/triton_softmax.so \
          ../triton/generated/cudamatrix/triton_reduction.so \
          ../triton/generated/cudamatrix/triton_reduction_ext.so \
          ../triton/generated/cudamatrix/triton_mat_copy_ext.so \
          ../triton/generated/cudamatrix/triton_grad_ops.so \
          ../triton/generated/cudamatrix/triton_activation_diff.so \
          ../triton/generated/cudamatrix/triton_trace_diag.so \
          ../triton/generated/cudamatrix/triton_sparse_ops.so \
          ../triton/generated/cudamatrix/triton_indexed_ops.so \
          ../triton/generated/cudamatrix/triton_training_ops.so \
          ../triton/generated/cudamatrix/triton_lstm.so \
          ../triton/generated/chain/triton_chain_hmm.so \
          ../triton/generated/cudafeat/triton_cmvn.so \
          ../triton/generated/cudafeat/triton_batched_cmvn.so \
          ../triton/generated/cudafeat/triton_batched_spectral.so \
          ../triton/generated/cudafeat/triton_batched_ivector.so \
          ../triton/generated/cudafeat/triton_spectral.so \
          ../triton/generated/cudafeat/triton_ivector.so \
          ../triton/generated/cudadecoder/triton_cuda_decoder.so \
          ../triton/generated/cudadecoder/triton_batched_nnet3.so
ifeq ($(HAVE_ACCEL_MUSA), true)
EXTRA_LDLIBS += $(TRITON_GENERATED_LIBS)
LDFLAGS += -Wl,-rpath,$(shell readlink -f ../triton/generated/cudamatrix) \
           -Wl,-rpath,$(shell readlink -f ../triton/generated/cudafeat) \
           -Wl,-rpath,$(shell readlink -f ../triton/generated/cudadecoder) \
           -Wl,-rpath,$(shell readlink -f ../triton/generated/chain)
endif

BINFILES = batched-wav-nnet3-cuda2 batched-wav-nnet3-cuda-online

# The legacy batched-wav-nnet3-cuda contains some cuda calls not available on Jetson devices
ifeq ($(HOST_ARCH), x86_64)
  BINFILES += batched-wav-nnet3-cuda
endif

OBJFILES =

TESTFILES =

ADDLIBS = ../cudadecoder/kaldi-cudadecoder.a  ../cudafeat/kaldi-cudafeat.a \
			../online2/kaldi-online2.a ../ivector/kaldi-ivector.a \
			../nnet3/kaldi-nnet3.a ../chain/kaldi-chain.a ../nnet2/kaldi-nnet2.a \
			../cudamatrix/kaldi-cudamatrix.a ../accel/kaldi-accel.a ../decoder/kaldi-decoder.a \
			../lat/kaldi-lat.a ../fstext/kaldi-fstext.a ../hmm/kaldi-hmm.a \
			../feat/kaldi-feat.a ../transform/kaldi-transform.a \
			../gmm/kaldi-gmm.a ../tree/kaldi-tree.a ../util/kaldi-util.a \
			../matrix/kaldi-matrix.a ../base/kaldi-base.a

else
all:
	$(warning "Not building cudadecoder extension -- to build with it, configure with --with-cudadecoder[=true]")
endif

endif

include ../makefiles/default_rules.mk
