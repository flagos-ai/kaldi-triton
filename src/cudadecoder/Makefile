# Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.
EXTRA_CXXFLAGS = -Wno-sign-compare
include ../kaldi.mk

ifneq ($(strip $(KALDI_KERNEL_BACKEND)),)
CUDADECODER_KERNEL_BACKEND := $(strip $(KALDI_KERNEL_BACKEND))
else ifeq ($(ACCELERATOR_PLATFORM),nvidia)
CUDADECODER_KERNEL_BACKEND := cuda
else
CUDADECODER_KERNEL_BACKEND := triton
endif

ifneq ($(filter $(CUDADECODER_KERNEL_BACKEND),cuda triton),$(CUDADECODER_KERNEL_BACKEND))
  $(error unsupported KALDI_KERNEL_BACKEND=$(CUDADECODER_KERNEL_BACKEND); expected cuda or triton)
endif

# Triton AOT artifacts are generated per-worktree (gitignored).  Defining
# -DHAVE_TRITON_* when the corresponding launcher .so is missing breaks the
# cudadecoder link (missing headers/symbols), so gate each macro on the
# artifact actually being present.  The C++ side has a CUDA fallback for
# every Triton-gated site, so a missing .so just means the native path runs.
TRITON_CUDAMATRIX_BATCHED_NNET3_LIB = ../triton/generated/cudadecoder/triton_batched_nnet3.so
TRITON_CUDAMATRIX_CUDA_DECODER_LIB = ../triton/generated/cudadecoder/triton_cuda_decoder.so

ifeq ($(CUDADECODER_KERNEL_BACKEND),triton)
ifneq ($(wildcard $(TRITON_CUDAMATRIX_BATCHED_NNET3_LIB)),)
EXTRA_CXXFLAGS += -DHAVE_TRITON_BATCHED_NNET3
else
$(info [cudadecoder] triton_batched_nnet3.so not found; building without -DHAVE_TRITON_BATCHED_NNET3)
endif
ifneq ($(wildcard $(TRITON_CUDAMATRIX_CUDA_DECODER_LIB)),)
EXTRA_CXXFLAGS += -DHAVE_TRITON_CUDA_DECODER
CUDA_FLAGS += -DHAVE_TRITON_CUDA_DECODER
else
$(info [cudadecoder] triton_cuda_decoder.so not found; building without -DHAVE_TRITON_CUDA_DECODER)
endif
endif

ifeq ($(IS_GPU_BUILD), true)
ifeq ($(WITH_CUDADECODER), true)

# Make sure we have CUDA_ARCH from kaldi.mk,
ifeq ($(CUDA), true)
ifndef CUDA_ARCH
  $(error CUDA_ARCH is undefined, run 'src/configure')
endif
endif

TESTFILES =

OBJFILES = cuda-decoder.o cuda-decoder-kernels.o cuda-fst.o \
	   batched-threaded-nnet3-cuda-online-pipeline.o \
	   batched-threaded-nnet3-cuda-pipeline.o \
	   batched-threaded-nnet3-cuda-pipeline2.o \
	   batched-static-nnet3.o batched-static-nnet3-kernels.o \
	   cuda-online-pipeline-dynamic-batcher.o decodable-cumatrix.o \
	   cuda-pipeline-common.o lattice-postprocessor.o

LIBNAME = kaldi-cudadecoder

TRITON_GENERATED_LIBS := $(wildcard \
          ../triton/generated/cudadecoder/triton_batched_nnet3.so \
          ../triton/generated/cudadecoder/triton_cuda_decoder.so)

ifeq ($(CUDADECODER_KERNEL_BACKEND),triton)
EXTRA_LDLIBS += $(TRITON_GENERATED_LIBS)
ifneq ($(TRITON_GENERATED_LIBS),)
LDFLAGS += -Wl,-rpath,$(shell readlink -f ../triton/generated/cudadecoder)
endif
else
TRITON_GENERATED_LIBS =
endif

ADDLIBS = ../cudamatrix/kaldi-cudamatrix.a ../accel/kaldi-accel.a ../base/kaldi-base.a ../matrix/kaldi-matrix.a \
          ../lat/kaldi-lat.a ../util/kaldi-util.a ../matrix/kaldi-matrix.a ../gmm/kaldi-gmm.a \
          ../fstext/kaldi-fstext.a ../hmm/kaldi-hmm.a ../gmm/kaldi-gmm.a ../transform/kaldi-transform.a \
          ../tree/kaldi-tree.a ../online2/kaldi-online2.a ../nnet3/kaldi-nnet3.a \
					../cudafeat/kaldi-cudafeat.a

LDFLAGS += $(CUDA_LDFLAGS)
LDLIBS += $(CUDA_LDLIBS)


# Implicit rule for kernel compilation
ifeq ($(CUDA), true)
%.o : %.cu
	$(CUDATKDIR)/bin/nvcc -c $< -o $@ $(CUDA_INCLUDE) $(CUDA_FLAGS) $(CUDA_ARCH) -I../ -I$(OPENFSTINC)
endif
ifeq ($(ROCM), true)
%.o : %.cu
	$(HIPCC) -c -x hip $< -o $@ $(ROCM_INCLUDE) $(ROCM_FLAGS) $(ROCM_ARCH_FLAGS) -DOPENFST_VER=$(OPENFSTVER) -I../ -I$(OPENFSTINC)
endif
ifeq ($(HAVE_ACCEL_MUSA), true)
%.o : %.cu
	$(MCC) -c $< -o $@ $(MUSA_INCLUDE) $(MUSA_FLAGS) -I../ -I$(OPENFSTINC)
endif

else
all:
		$(warning "Not building cudadecoder extension -- to build with it, configure with --with-cudadecoder[=true]")
endif

endif

include ../makefiles/default_rules.mk

# MUSA: kaldi-cudamatrix.a pulls in murand via CuDevice (musa-compat curand wrappers).
ifeq ($(HAVE_ACCEL_MUSA), true)
LDLIBS += -lmurand
endif
