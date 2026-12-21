# Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.

all:

include ../kaldi.mk
include ../makefiles/triton_cudamatrix.mk
LDFLAGS += $(CUDA_LDFLAGS)
LDLIBS += $(CUDA_LDLIBS)
EXTRA_LDLIBS += $(TRITON_CUDAMATRIX_LIBS)

TESTFILES = sampler-test sampling-lm-test rnnlm-example-test

OBJFILES = sampler.o rnnlm-example.o rnnlm-example-utils.o \
           rnnlm-core-training.o rnnlm-embedding-training.o rnnlm-core-compute.o \
           rnnlm-utils.o rnnlm-training.o rnnlm-test-utils.o sampling-lm-estimate.o \
           sampling-lm.o rnnlm-compute-state.o rnnlm-lattice-rescoring.o

LIBNAME = kaldi-rnnlm

ACCEL_ADDLIBS =
ifeq ($(HAVE_ACCEL), true)
ACCEL_ADDLIBS = ../accel/kaldi-accel.a
endif

ADDLIBS = ../nnet3/kaldi-nnet3.a ../cudamatrix/kaldi-cudamatrix.a $(ACCEL_ADDLIBS) \
          ../lm/kaldi-lm.a ../hmm/kaldi-hmm.a ../util/kaldi-util.a \
          ../matrix/kaldi-matrix.a ../base/kaldi-base.a 

include ../makefiles/default_rules.mk

# MUSA: kaldi-cudamatrix.a pulls in murand via CuDevice (musa-compat curand wrappers).
ifeq ($(HAVE_ACCEL_MUSA), true)
LDLIBS += -lmurand
endif
