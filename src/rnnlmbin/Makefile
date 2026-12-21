# Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.

all:
EXTRA_CXXFLAGS = -Wno-sign-compare
include ../kaldi.mk
include ../makefiles/triton_cudamatrix.mk

LDFLAGS += $(CUDA_LDFLAGS)
LDLIBS += $(CUDA_LDLIBS)

EXTRA_LDLIBS += $(TRITON_CUDAMATRIX_LIBS)
ifeq ($(TRITON_CUDAMATRIX_BACKEND),triton)
LDFLAGS += -Wl,-rpath,$(shell readlink -f ../triton/generated/cudamatrix) \
           -Wl,-rpath,$(shell readlink -f ../triton/generated/cudafeat)
endif

BINFILES = rnnlm-get-egs rnnlm-train rnnlm-get-sampling-lm \
           rnnlm-get-word-embedding rnnlm-compute-prob rnnlm-sentence-probs

OBJFILES =

# Add this dependency to force cuda-compiled.o to be rebuilt when we reconfigure.
cuda-compiled.o: ../kaldi.mk

TESTFILES =

ADDLIBS = ../rnnlm/kaldi-rnnlm.a ../nnet3/kaldi-nnet3.a \
          ../cudamatrix/kaldi-cudamatrix.a ../accel/kaldi-accel.a ../decoder/kaldi-decoder.a \
          ../lat/kaldi-lat.a ../lm/kaldi-lm.a ../fstext/kaldi-fstext.a \
          ../hmm/kaldi-hmm.a ../transform/kaldi-transform.a ../gmm/kaldi-gmm.a \
          ../tree/kaldi-tree.a ../util/kaldi-util.a ../matrix/kaldi-matrix.a \
          ../base/kaldi-base.a 

include ../makefiles/default_rules.mk

# MUSA: kaldi-cudamatrix.a pulls in murand via CuDevice (musa-compat curand wrappers).
ifeq ($(HAVE_ACCEL_MUSA), true)
LDLIBS += -lmurand
endif
