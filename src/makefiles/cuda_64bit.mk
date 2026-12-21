# Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.
ifndef DOUBLE_PRECISION
$(error DOUBLE_PRECISION not defined.)
endif
ifndef CUDATKDIR
$(error CUDATKDIR not defined.)
endif

CXXFLAGS += -DHAVE_CUDA -DOPENFST_VER=$(OPENFSTVER) -I$(CUDATKDIR)/include -fPIC -pthread -isystem $(OPENFSTINC)

CUDA_INCLUDE= -I$(CUDATKDIR)/include -I$(CUBROOT) -I.. -isystem $(OPENFSTINC)
# OpenFst >= 1.8 is compiled as C++17 by configure.  Keep CUDA sources on
# the same language level so CUDA 12/13's bundled CCCL/CUB headers (which
# require C++17) can be consumed without a per-host kaldi.mk edit.  Older
# OpenFst releases retain the historical C++14 setting for compatibility
# with older CUDA toolkits.
CUDA_CXX_STANDARD = c++14
ifneq ($(shell test "$(OPENFSTVER)" -ge 10800 2>/dev/null && echo yes),)
  CUDA_CXX_STANDARD = c++17
endif
CUDA_FLAGS = --compiler-options -fPIC --machine 64 -DHAVE_CUDA -DOPENFST_VER=$(OPENFSTVER)\
             -ccbin $(lastword $(CXX)) -DKALDI_DOUBLEPRECISION=$(DOUBLE_PRECISION) \
             -std=$(CUDA_CXX_STANDARD) -DCUDA_API_PER_THREAD_DEFAULT_STREAM -lineinfo \
             --verbose -Wno-deprecated-gpu-targets

CUDA_LDFLAGS += -L$(CUDATKDIR)/lib64/stubs -L$(CUDATKDIR)/lib64 -Wl,-rpath,$(CUDATKDIR)/lib64
CUDA_LDFLAGS += -L$(CUDATKDIR)/lib/stubs -L$(CUDATKDIR)/lib -Wl,-rpath,$(CUDATKDIR)/lib

CUDA_LDLIBS += -lcuda -lcublas -lcusparse -lcusolver -lcudart -lcurand -lcufft
