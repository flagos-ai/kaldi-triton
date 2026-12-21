# Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.

all:

include ../kaldi.mk
include ../makefiles/triton_cudamatrix.mk

ifeq ($(CUDA), true)
LDFLAGS += $(CUDA_LDFLAGS)
LDLIBS += $(CUDA_LDLIBS)
endif
EXTRA_LDLIBS += $(TRITON_CUDAMATRIX_LIBS)
ifeq ($(ROCM), true)
LDFLAGS += $(ROCM_LDFLAGS)
LDLIBS += $(ROCM_LDLIBS)
endif

TESTFILES = natural-gradient-online-test nnet-graph-test \
  nnet-descriptor-test nnet-parse-test nnet-component-test \
  nnet-compile-utils-test nnet-nnet-test nnet-utils-test \
  nnet-compile-test nnet-analyze-test nnet-compute-test \
  nnet-optimize-test nnet-derivative-test nnet-example-test \
  nnet-common-test convolution-test attention-test

OBJFILES = nnet-common.o nnet-compile.o nnet-component-itf.o \
  nnet-simple-component.o nnet-combined-component.o nnet-normalize-component.o \
  nnet-general-component.o nnet-parse.o natural-gradient-online.o \
  nnet-descriptor.o nnet-optimize.o nnet-computation.o \
  nnet-computation-graph.o nnet-graph.o am-nnet-simple.o \
  nnet-example.o nnet-nnet.o nnet-compile-utils.o \
  nnet-utils.o nnet-compute.o nnet-test-utils.o nnet-analyze.o \
  nnet-example-utils.o nnet-training.o \
  nnet-diagnostics.o nnet-am-decodable-simple.o \
  nnet-optimize-utils.o nnet-chain-example.o \
  nnet-chain-training.o nnet-chain-diagnostics.o \
  discriminative-supervision.o nnet-discriminative-example.o \
  nnet-discriminative-diagnostics.o \
  discriminative-training.o nnet-discriminative-training.o \
  nnet-compile-looped.o decodable-simple-looped.o \
  decodable-online-looped.o decodable-batch-looped.o convolution.o \
  nnet-convolutional-component.o attention.o \
  nnet-attention-component.o nnet-tdnn-component.o nnet-batch-compute.o \
  nnet-chain-training2.o nnet-chain-diagnostics2.o


LIBNAME = kaldi-nnet3

ACCEL_ADDLIBS =
ifeq ($(HAVE_ACCEL), true)
ACCEL_ADDLIBS = ../accel/kaldi-accel.a
endif

ADDLIBS = ../chain/kaldi-chain.a ../cudamatrix/kaldi-cudamatrix.a $(ACCEL_ADDLIBS) \
          ../decoder/kaldi-decoder.a ../lat/kaldi-lat.a \
          ../fstext/kaldi-fstext.a ../hmm/kaldi-hmm.a \
          ../transform/kaldi-transform.a ../gmm/kaldi-gmm.a \
          ../tree/kaldi-tree.a ../util/kaldi-util.a ../matrix/kaldi-matrix.a \
          ../base/kaldi-base.a 

# Build the batched input packer only when its optional AOT module exists.
ifeq ($(TRITON_CUDAMATRIX_BACKEND),triton)
ifneq ($(filter true,$(CUDA) $(ROCM) $(HAVE_ACCEL)),)
TRITON_BATCH_COPY_LIB = $(wildcard ../triton/generated/cudamatrix/triton_batch_copy.so)
ifneq ($(TRITON_BATCH_COPY_LIB),)
OBJFILES += nnet-batch-copy.o
EXTRA_CXXFLAGS += -DHAVE_TRITON_BATCH_COPY=1
EXTRA_LDLIBS += $(TRITON_BATCH_COPY_LIB)
endif
endif
endif

include ../makefiles/default_rules.mk

ifeq ($(filter nnet-batch-copy.o,$(OBJFILES)),)
CC_SRCS := $(filter-out nnet-batch-copy.cc,$(CC_SRCS))
endif

# MUSA: kaldi-cudamatrix.a pulls in murand via CuDevice (musa-compat curand wrappers).
ifeq ($(HAVE_ACCEL_MUSA), true)
LDLIBS += -lmurand
endif
