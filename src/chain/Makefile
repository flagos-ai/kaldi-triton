# Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.

all:

include ../kaldi.mk
include ../makefiles/triton_cudamatrix.mk
LDFLAGS += $(CUDA_LDFLAGS) $(ASCEND_LDFLAGS) $(MUSA_LDFLAGS)
LDLIBS += $(CUDA_LDLIBS) $(ASCEND_LDLIBS)
ifeq ($(HAVE_ACCEL_MUSA), true)
LDLIBS += $(MUSA_LDLIBS) -lmurand
endif

TRITON_CHAIN_HMM_HEADER := $(wildcard ../triton/generated/chain/triton_chain_hmm.h)
TRITON_CHAIN_HMM_LIB := $(wildcard ../triton/generated/chain/triton_chain_hmm.so)
TRITON_CHAIN_HMM_MANIFEST := ../triton/generated/chain/triton_chain_hmm_manifest.json

ifeq ($(TRITON_CUDAMATRIX_BACKEND),triton)
ifeq ($(ACCELERATOR_PLATFORM),cambricon)
ifeq ($(strip $(TRITON_CHAIN_HMM_HEADER)),)
  $(error missing required Cambricon chain Triton header: ../triton/generated/chain/triton_chain_hmm.h. Run src/triton/aot/cambricon/compile_chain.py)
endif
ifeq ($(strip $(TRITON_CHAIN_HMM_LIB)),)
  $(error missing required Cambricon chain Triton C ABI library: ../triton/generated/chain/triton_chain_hmm.so. Run src/triton/aot/cambricon/compile_chain.py)
endif
ifeq ($(wildcard $(TRITON_CHAIN_HMM_MANIFEST)),)
  $(error missing required Cambricon chain Triton manifest: $(TRITON_CHAIN_HMM_MANIFEST). Do not reuse NVIDIA/Ascend generated artifacts for Cambricon official validation)
endif
TRITON_CHAIN_HMM_BAD_MANIFEST := $(strip $(shell python3 -c 'import json,sys; p=sys.argv[1]; d=json.load(open(p)); ok=d.get("platform")=="cambricon" and d.get("runtime_device")=="mlu" and d.get("status")=="ready" and int(d.get("compiled_count",-1)) == int(d.get("kernel_count", d.get("expected_count", -2))) and int(d.get("failed_count",-1)) == 0; sys.stdout.write("" if ok else p)' "$(TRITON_CHAIN_HMM_MANIFEST)" 2>/dev/null || printf '%s' "$(TRITON_CHAIN_HMM_MANIFEST)"))
ifneq ($(strip $(TRITON_CHAIN_HMM_BAD_MANIFEST)),)
  $(error Cambricon chain Triton manifest is not ready for official validation: $(TRITON_CHAIN_HMM_BAD_MANIFEST). Required fields: platform=cambricon runtime_device=mlu status=ready compiled_count==kernel_count failed_count=0)
endif
endif
endif

ifeq ($(TRITON_CUDAMATRIX_BACKEND),triton)
EXTRA_CXXFLAGS += $(if $(and $(TRITON_CHAIN_HMM_HEADER),$(TRITON_CHAIN_HMM_LIB)),-DHAVE_TRITON_CHAIN_HMM)
endif

TESTFILES = chain-supervision-test language-model-test

OBJFILES = chain-supervision.o chain-numerator.o chain-den-graph.o \
          language-model.o chain-denominator.o chain-training.o \
          chain-generic-numerator.o
ifeq ($(CUDA), true)
  OBJFILES += chain-kernels.o
endif
ifeq ($(ROCM), true)
  OBJFILES += chain-kernels.o
endif
ifeq ($(HAVE_ACCEL_MUSA), true)
  OBJFILES += chain-kernels.o
endif

LIBNAME = kaldi-chain

ADDLIBS = ../cudamatrix/kaldi-cudamatrix.a ../accel/kaldi-accel.a ../lat/kaldi-lat.a \
          ../fstext/kaldi-fstext.a ../hmm/kaldi-hmm.a ../tree/kaldi-tree.a \
          ../util/kaldi-util.a ../matrix/kaldi-matrix.a ../base/kaldi-base.a
# NOTE: Triton .so is in EXTRA_LDLIBS only (not ADDLIBS) because
# default_rules.mk auto-transforms ADDLIBS entries to lib<name>.so which
# does not match our triton_<module>.so naming convention.
ifeq ($(TRITON_CUDAMATRIX_BACKEND),triton)
EXTRA_LDLIBS += $(TRITON_CHAIN_HMM_LIB)
EXTRA_LDLIBS += $(TRITON_CUDAMATRIX_LIBS)
LDFLAGS += -Wl,-rpath,$(shell readlink -f ../triton/generated/chain) \
           -Wl,-rpath,$(shell readlink -f ../triton/generated/cudamatrix) \
           -Wl,-rpath,$(shell readlink -f ../triton/generated/cudafeat)
endif

# Make sure we have CUDA_ARCH from kaldi.mk,
ifeq ($(CUDA), true)
  ifndef CUDA_ARCH
    $(error CUDA_ARCH is undefined, run 'src/configure')
  endif
endif

# Implicit rule for kernel compilation,
ifeq ($(CUDA), true)
%.o : %.cu
	$(CUDATKDIR)/bin/nvcc -c $< -o $@ $(CUDA_INCLUDE) $(CUDA_FLAGS) $(CUDA_ARCH) -I../
endif
ifeq ($(ROCM), true)
%.o : %.cu
	$(HIPCC) -c -x hip $< -o $@ $(ROCM_INCLUDE) $(ROCM_FLAGS) $(ROCM_ARCH_FLAGS) -I../
endif
ifeq ($(HAVE_ACCEL_MUSA), true)
%.o : %.cu
	$(MCC) -c $< -o $@ $(MUSA_INCLUDE) $(MUSA_FLAGS) -I../
endif


include ../makefiles/default_rules.mk
