# Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.

all:
EXTRA_CXXFLAGS = -Wno-sign-compare
include ../kaldi.mk
include ../makefiles/triton_cudamatrix.mk

LDFLAGS += $(CUDA_LDFLAGS)
LDLIBS += $(CUDA_LDLIBS)

EXTRA_LDLIBS += $(TRITON_CUDAMATRIX_LIBS)
ifeq ($(TRITON_CUDAMATRIX_BACKEND),triton)
EXTRA_LDLIBS += $(wildcard ../triton/generated/chain/triton_chain_hmm.so)
LDFLAGS += -Wl,-rpath,$(shell readlink -f ../triton/generated/chain) \
           -Wl,-rpath,$(shell readlink -f ../triton/generated/cudamatrix) \
           -Wl,-rpath,$(shell readlink -f ../triton/generated/cudafeat)
endif

BINFILES = chain-est-phone-lm chain-get-supervision chain-make-den-fst \
        nnet3-chain-get-egs nnet3-chain-copy-egs nnet3-chain-merge-egs \
        nnet3-chain-shuffle-egs nnet3-chain-subset-egs \
        nnet3-chain-acc-lda-stats nnet3-chain-train nnet3-chain-compute-prob \
        nnet3-chain-combine nnet3-chain-normalize-egs \
        nnet3-chain-e2e-get-egs nnet3-chain-compute-post \
        chain-make-num-fst-e2e \
		nnet3-chain-train2 nnet3-chain-combine2 nnet3-chain-add-post-to-egs


OBJFILES =

# Add this dependency to force cuda-compiled.o to be rebuilt when we reconfigure.
cuda-compiled.o: ../kaldi.mk

TESTFILES =

ADDLIBS = ../nnet3/kaldi-nnet3.a ../chain/kaldi-chain.a \
          ../cudamatrix/kaldi-cudamatrix.a ../accel/kaldi-accel.a ../decoder/kaldi-decoder.a \
          ../lat/kaldi-lat.a ../fstext/kaldi-fstext.a ../hmm/kaldi-hmm.a \
          ../transform/kaldi-transform.a ../gmm/kaldi-gmm.a \
          ../tree/kaldi-tree.a ../util/kaldi-util.a ../matrix/kaldi-matrix.a \
          ../base/kaldi-base.a

include ../makefiles/default_rules.mk

# MUSA: kaldi-cudamatrix.a pulls in murand via CuDevice (musa-compat curand wrappers).
ifeq ($(HAVE_ACCEL_MUSA), true)
LDLIBS += -lmurand
endif
