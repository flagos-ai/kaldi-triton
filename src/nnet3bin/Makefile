# Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.

all:
EXTRA_CXXFLAGS = -Wno-sign-compare
include ../kaldi.mk
include ../makefiles/triton_cudamatrix.mk

ifeq ($(CUDA), true)
LDFLAGS += $(CUDA_LDFLAGS)
LDLIBS += $(CUDA_LDLIBS)
endif
LDFLAGS += $(ASCEND_LDFLAGS) $(MUSA_LDFLAGS)
LDLIBS += $(ASCEND_LDLIBS)
ifeq ($(HAVE_ACCEL_MUSA), true)
LDLIBS += $(MUSA_LDLIBS) -lmurand
endif
ifeq ($(ROCM), true)
LDFLAGS += $(ROCM_LDFLAGS)
LDLIBS += $(ROCM_LDLIBS)
endif

TRITON_CHAIN_HMM_LIB := $(wildcard ../triton/generated/chain/triton_chain_hmm.so)
ifeq ($(TRITON_CUDAMATRIX_BACKEND),triton)
EXTRA_LDLIBS += $(TRITON_CHAIN_HMM_LIB)
endif
EXTRA_LDLIBS += $(TRITON_CUDAMATRIX_LIBS)

BINFILES = nnet3-init nnet3-info nnet3-get-egs nnet3-copy-egs nnet3-subset-egs \
   nnet3-shuffle-egs nnet3-acc-lda-stats nnet3-merge-egs \
   nnet3-compute-from-egs nnet3-train nnet3-am-init nnet3-am-train-transitions \
   nnet3-am-adjust-priors nnet3-am-copy nnet3-compute-prob \
   nnet3-average nnet3-am-info nnet3-combine nnet3-latgen-faster \
   nnet3-latgen-faster-parallel nnet3-show-progress nnet3-align-compiled \
   nnet3-copy nnet3-get-egs-dense-targets nnet3-compute \
   nnet3-discriminative-get-egs nnet3-discriminative-copy-egs \
   nnet3-discriminative-merge-egs nnet3-discriminative-shuffle-egs \
   nnet3-discriminative-compute-objf nnet3-discriminative-train \
   nnet3-discriminative-subset-egs nnet3-get-egs-simple \
   nnet3-discriminative-compute-from-egs nnet3-latgen-faster-looped \
   nnet3-egs-augment-image nnet3-xvector-get-egs nnet3-xvector-compute \
   nnet3-xvector-compute-batched \
   nnet3-latgen-grammar nnet3-compute-batch nnet3-latgen-faster-batch \
   nnet3-latgen-faster-lookahead cuda-gpu-available cuda-compiled \
   nnet3-latgen-faster-looped-parallel

OBJFILES =

# Add this dependency to force cuda-compiled.o to be rebuilt when we reconfigure.
cuda-compiled.o: ../kaldi.mk

TESTFILES =

ADDLIBS = ../nnet3/kaldi-nnet3.a ../chain/kaldi-chain.a \
          ../nnet2/kaldi-nnet2.a ../online2/kaldi-online2.a \
          ../cudamatrix/kaldi-cudamatrix.a ../accel/kaldi-accel.a ../decoder/kaldi-decoder.a \
          ../lat/kaldi-lat.a ../fstext/kaldi-fstext.a ../hmm/kaldi-hmm.a ../feat/kaldi-feat.a \
          ../transform/kaldi-transform.a ../ivector/kaldi-ivector.a ../gmm/kaldi-gmm.a \
          ../tree/kaldi-tree.a ../util/kaldi-util.a \
          ../matrix/kaldi-matrix.a ../base/kaldi-base.a 


include ../makefiles/default_rules.mk
