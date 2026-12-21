# Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.
include ../kaldi.mk

ifneq ($(strip $(KALDI_KERNEL_BACKEND)),)
CUDAFEAT_KERNEL_BACKEND := $(strip $(KALDI_KERNEL_BACKEND))
else ifeq ($(ACCELERATOR_PLATFORM),nvidia)
CUDAFEAT_KERNEL_BACKEND := cuda
else
CUDAFEAT_KERNEL_BACKEND := triton
endif

ifneq ($(filter $(CUDAFEAT_KERNEL_BACKEND),cuda triton),$(CUDAFEAT_KERNEL_BACKEND))
  $(error unsupported KALDI_KERNEL_BACKEND=$(CUDAFEAT_KERNEL_BACKEND); expected cuda or triton)
endif

# Triton AOT artifacts are generated per-worktree (gitignored).  Defining
# -DHAVE_TRITON_* when the corresponding launcher .so is missing breaks the
# cudafeat compile/link (missing headers/symbols), so gate each macro on the
# artifact actually being present.  The C++ side has a CUDA fallback for every
# Triton-gated site, so a missing .so just means the native path runs.
TRITON_CUDAFEAT_DIR = ../triton/generated/cudafeat
TRITON_CUDAFEAT_LIBS = $(wildcard $(TRITON_CUDAFEAT_DIR)/triton_cmvn.so \
                        $(TRITON_CUDAFEAT_DIR)/triton_batched_cmvn.so \
                        $(TRITON_CUDAFEAT_DIR)/triton_ivector.so \
                        $(TRITON_CUDAFEAT_DIR)/triton_batched_ivector.so \
                        $(TRITON_CUDAFEAT_DIR)/triton_batched_spectral.so \
                        $(TRITON_CUDAFEAT_DIR)/triton_spectral.so)

ifeq ($(CUDAFEAT_KERNEL_BACKEND),triton)
ifneq ($(wildcard $(TRITON_CUDAFEAT_DIR)/triton_cmvn.so),)
EXTRA_CXXFLAGS += -DHAVE_TRITON_CMVN
else
$(info [cudafeat] triton_cmvn.so not found; building without -DHAVE_TRITON_CMVN)
endif
ifneq ($(wildcard $(TRITON_CUDAFEAT_DIR)/triton_batched_cmvn.so),)
EXTRA_CXXFLAGS += -DHAVE_TRITON_BATCHED_CMVN
else
$(info [cudafeat] triton_batched_cmvn.so not found; building without -DHAVE_TRITON_BATCHED_CMVN)
endif
ifneq ($(wildcard $(TRITON_CUDAFEAT_DIR)/triton_ivector.so),)
EXTRA_CXXFLAGS += -DHAVE_TRITON_IVECTOR
else
$(info [cudafeat] triton_ivector.so not found; building without -DHAVE_TRITON_IVECTOR)
endif
ifneq ($(wildcard $(TRITON_CUDAFEAT_DIR)/triton_batched_ivector.so),)
EXTRA_CXXFLAGS += -DHAVE_TRITON_BATCHED_IVECTOR
else
$(info [cudafeat] triton_batched_ivector.so not found; building without -DHAVE_TRITON_BATCHED_IVECTOR)
endif
ifneq ($(wildcard $(TRITON_CUDAFEAT_DIR)/triton_batched_spectral.so),)
EXTRA_CXXFLAGS += -DHAVE_TRITON_BATCHED_SPECTRAL
else
$(info [cudafeat] triton_batched_spectral.so not found; building without -DHAVE_TRITON_BATCHED_SPECTRAL)
endif
# The .cu kernels pull in the generated headers as a set, so only define the
# nvcc defs when every artifact they reference exists.
TRITON_CUDAFEAT_CU_LIBS := $(wildcard $(TRITON_CUDAFEAT_DIR)/triton_cmvn.so \
                            $(TRITON_CUDAFEAT_DIR)/triton_batched_cmvn.so \
                            $(TRITON_CUDAFEAT_DIR)/triton_batched_spectral.so)
ifeq ($(words $(TRITON_CUDAFEAT_CU_LIBS)),3)
TRITON_CMVN_NVCC_DEFS = -DHAVE_TRITON_CMVN -DHAVE_TRITON_BATCHED_CMVN -DHAVE_TRITON_BATCHED_SPECTRAL
else
TRITON_CMVN_NVCC_DEFS =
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

OBJFILES +=  feature-window-cuda.o \
	feature-spectral-cuda.o \
	feature-online-cmvn-cuda.o \
	online-ivector-feature-cuda-kernels.o \
	online-ivector-feature-cuda.o \
	online-cuda-feature-pipeline.o \
	feature-online-batched-spectral-cuda.o \
	feature-online-batched-spectral-cuda-kernels.o \
	feature-online-batched-cmvn-cuda.o \
	feature-online-batched-cmvn-cuda-kernels.o \
	feature-online-batched-ivector-cuda.o \
	feature-online-batched-ivector-cuda-kernels.o  \
	online-batched-feature-pipeline-cuda.o

LIBNAME = kaldi-cudafeat

TRITON_GENERATED_LIBS = $(TRITON_CUDAFEAT_LIBS)

ifeq ($(CUDAFEAT_KERNEL_BACKEND),triton)
EXTRA_LDLIBS += $(TRITON_GENERATED_LIBS)
ifneq ($(TRITON_GENERATED_LIBS),)
LDFLAGS += -Wl,-rpath,$(shell readlink -f ../triton/generated/cudafeat)
endif
else
TRITON_GENERATED_LIBS =
endif

ADDLIBS = ../feat/kaldi-feat.a ../util/kaldi-util.a ../matrix/kaldi-matrix.a \
          ../base/kaldi-base.a ../cudamatrix/kaldi-cudamatrix.a ../accel/kaldi-accel.a \
          ../gmm/kaldi-gmm.a ../ivector/kaldi-ivector.a ../online2/kaldi-online2.a

LDFLAGS += $(CUDA_LDFLAGS)
LDLIBS += $(CUDA_LDLIBS)
ifeq ($(HAVE_ACCEL_MUSA), true)
LDLIBS += $(MUSA_LDLIBS) -lmurand -lmufft
endif


# Implicit rule for kernel compilation
ifeq ($(CUDA), true)
%.o : %.cu
	$(CUDATKDIR)/bin/nvcc -c -g $< -o $@ $(CUDA_INCLUDE) $(CUDA_FLAGS) $(TRITON_CMVN_NVCC_DEFS) $(CUDA_ARCH) -I../ -I$(OPENFSTINC)
endif
ifeq ($(ROCM), true)
%.o : %.cu
	$(HIPCC) -c -x hip $< -o $@ $(ROCM_INCLUDE) $(ROCM_FLAGS) $(ROCM_ARCH_FLAGS) -DOPENFST_VER=$(OPENFSTVER) -DHAVE_ACCEL=1 -DHAVE_ACCEL_HYGON=1 -DHAVE_ACCEL_HIP=1 -DHAVE_ACCEL_RUNTIME_HIP=1 -I../ -I$(OPENFSTINC)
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
