# Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.


all:

include ../kaldi.mk
include ../makefiles/triton_cudamatrix.mk

LDFLAGS += $(CUDA_LDFLAGS)
LDLIBS += $(CUDA_LDLIBS)
EXTRA_LDLIBS += $(TRITON_CUDAMATRIX_LIBS)

TESTFILES = nnet-randomizer-test nnet-component-test

OBJFILES = nnet-nnet.o nnet-component.o nnet-loss.o \
           nnet-pdf-prior.o nnet-randomizer.o

LIBNAME = kaldi-nnet

ACCEL_ADDLIBS =
ifeq ($(HAVE_ACCEL), true)
ACCEL_ADDLIBS = ../accel/kaldi-accel.a
endif

ADDLIBS = ../cudamatrix/kaldi-cudamatrix.a $(ACCEL_ADDLIBS) ../hmm/kaldi-hmm.a \
          ../tree/kaldi-tree.a ../util/kaldi-util.a ../matrix/kaldi-matrix.a \
          ../base/kaldi-base.a 

include ../makefiles/default_rules.mk

# MUSA: kaldi-cudamatrix.a pulls in murand via CuDevice (musa-compat curand wrappers).
ifeq ($(HAVE_ACCEL_MUSA), true)
LDLIBS += -lmurand
endif
