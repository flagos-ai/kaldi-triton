# Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.
EXTRA_CXXFLAGS = -Wno-sign-compare
include ../kaldi.mk

ifneq ($(strip $(KALDI_KERNEL_BACKEND)),)
CUDAFEATBIN_KERNEL_BACKEND := $(strip $(KALDI_KERNEL_BACKEND))
else ifeq ($(ACCELERATOR_PLATFORM),nvidia)
CUDAFEATBIN_KERNEL_BACKEND := cuda
else
CUDAFEATBIN_KERNEL_BACKEND := triton
endif

ifneq ($(filter $(CUDAFEATBIN_KERNEL_BACKEND),cuda triton),$(CUDAFEATBIN_KERNEL_BACKEND))
  $(error unsupported KALDI_KERNEL_BACKEND=$(CUDAFEATBIN_KERNEL_BACKEND); expected cuda or triton)
endif

TRITON_GENERATED_LIBS = \
          ../triton/generated/cudamatrix/triton_elementwise.so \
          ../triton/generated/cudamatrix/triton_vec_rowcol.so \
          ../triton/generated/cudamatrix/triton_vec_seq_ops.so \
          ../triton/generated/cudamatrix/triton_add_diag_vec_mat.so \
          ../triton/generated/cudamatrix/triton_copy_ops.so \
          ../triton/generated/cudamatrix/triton_compress.so \
          ../triton/generated/cudamatrix/triton_softmax.so \
          ../triton/generated/cudamatrix/triton_reduction.so \
          ../triton/generated/cudamatrix/triton_reduction_ext.so \
          ../triton/generated/cudamatrix/triton_mat_copy_ext.so \
          ../triton/generated/cudamatrix/triton_grad_ops.so \
          ../triton/generated/cudamatrix/triton_activation_diff.so \
          ../triton/generated/cudamatrix/triton_trace_diag.so \
          ../triton/generated/cudamatrix/triton_sparse_ops.so \
          ../triton/generated/cudamatrix/triton_indexed_ops.so \
          ../triton/generated/cudamatrix/triton_training_ops.so \
          ../triton/generated/cudamatrix/triton_lstm.so \
          ../triton/generated/chain/triton_chain_hmm.so \
          ../triton/generated/cudafeat/triton_cmvn.so \
          ../triton/generated/cudafeat/triton_batched_cmvn.so \
          ../triton/generated/cudafeat/triton_batched_spectral.so \
          ../triton/generated/cudafeat/triton_batched_ivector.so \
          ../triton/generated/cudafeat/triton_spectral.so \
          ../triton/generated/cudafeat/triton_ivector.so \
          ../triton/generated/cudadecoder/triton_cuda_decoder.so

ifeq ($(CUDAFEATBIN_KERNEL_BACKEND),triton)
EXTRA_CXXFLAGS += -DHAVE_TRITON_ELEMENTWISE -DHAVE_TRITON_VEC_ROWCOL -DHAVE_TRITON_VEC_SEQ_OPS -DHAVE_TRITON_ADD_DIAG_VEC_MAT -DHAVE_TRITON_COPY_OPS -DHAVE_TRITON_COMPRESS -DHAVE_TRITON_SOFTMAX -DHAVE_TRITON_REDUCTION -DHAVE_TRITON_REDUCTION_EXT -DHAVE_TRITON_MAT_COPY_EXT -DHAVE_TRITON_GRAD_OPS -DHAVE_TRITON_ACTIVATION_DIFF -DHAVE_TRITON_TRACE_DIAG -DHAVE_TRITON_SPARSE_OPS -DHAVE_TRITON_INDEXED_OPS -DHAVE_TRITON_CMVN -DHAVE_TRITON_BATCHED_CMVN -DHAVE_TRITON_BATCHED_SPECTRAL -DHAVE_TRITON_IVECTOR -DHAVE_TRITON_TRAINING_OPS -DHAVE_TRITON_LSTM -DHAVE_TRITON_CHAIN_HMM -DHAVE_TRITON_SPECTRAL -DHAVE_TRITON_CUDA_DECODER
EXTRA_LDLIBS += $(TRITON_GENERATED_LIBS)
LDFLAGS += -Wl,-rpath,$(shell readlink -f ../triton/generated/cudamatrix) \
           -Wl,-rpath,$(shell readlink -f ../triton/generated/cudafeat) \
           -Wl,-rpath,$(shell readlink -f ../triton/generated/cudadecoder) \
           -Wl,-rpath,$(shell readlink -f ../triton/generated/chain)
endif

ifeq ($(IS_GPU_BUILD), true)
ifeq ($(WITH_CUDADECODER), true)

# Make sure we have CUDA_ARCH from kaldi.mk,
ifeq ($(CUDA), true)
  ifndef CUDA_ARCH
    $(error CUDA_ARCH is undefined, run 'src/configure')
  endif
endif

LDFLAGS += $(CUDA_LDFLAGS)
LDLIBS += $(CUDA_LDLIBS)
ifeq ($(HAVE_ACCEL_MUSA), true)
LDLIBS += $(MUSA_LDLIBS) -lmufft -lmurand
endif

BINFILES = compute-mfcc-feats-cuda \
           compute-online-feats-cuda \
           compute-fbank-feats-cuda \
           apply-batched-cmvn-online-cuda \
           compute-mfcc-online-batched-cuda \
           compute-fbank-online-batched-cuda \
           compute-online-feats-batched-cuda \
           ivector-solve-benchmark

ifeq ($(CUDAFEATBIN_KERNEL_BACKEND),triton)
BINFILES += triton-dispatch-probe
# These are standalone CUDA native harnesses, not shared kernel-test
# operators.  They require CUDA headers, nvcc, and the CUDA driver/runtime;
# keep them out of non-NVIDIA builds (which still replay cuda_decoder's
# transportable native tensor baseline through the Python comparator).
# t-head PPU ships a CUDA-compatible SDK (nvcc + cudart + driver API), so its
# L1 cuda_decoder collection builds the same native harness binaries; the
# committed NVIDIA native baseline uses integer projections so the checksum
# contract stays cross-platform.
ifneq ($(filter $(ACCELERATOR_PLATFORM),nvidia t-head),)
BINFILES += cuda-decoder-api-benchmark
BINFILES += cuda-decoder-kernel-benchmark
endif
ifeq ($(ACCELERATOR_PLATFORM),hygon)
# Local hygon repair (run kaldi-a0d54d940d6f4535a52c5c3344cb4c6f): the L2
# decoder API contract requires the native adapter harness on every platform.
# Built with the DTK/HIP toolchain like the production cudadecoder kernels;
# see the hygon rule after default_rules.mk.
BINFILES += cuda-decoder-api-benchmark
# Local hygon repair (performance run): the L1 decoder kernel-level rows
# (expand_arcs_emit_basic / expand_arcs_nonemit_basic) drive the same native
# per-kernel harness as nvidia/t-head.
BINFILES += cuda-decoder-kernel-benchmark
endif
endif

OBJFILES =

TESTFILES =

ADDLIBS = ../cudafeat/kaldi-cudafeat.a \
          ../cudadecoder/kaldi-cudadecoder.a ../online2/kaldi-online2.a \
          ../ivector/kaldi-ivector.a ../decoder/kaldi-decoder.a \
          ../lat/kaldi-lat.a ../cudamatrix/kaldi-cudamatrix.a ../accel/kaldi-accel.a \
          ../chain/kaldi-chain.a \
          ../hmm/kaldi-hmm.a ../feat/kaldi-feat.a \
          ../transform/kaldi-transform.a ../gmm/kaldi-gmm.a \
          ../tree/kaldi-tree.a ../fstext/kaldi-fstext.a \
          ../util/kaldi-util.a ../matrix/kaldi-matrix.a \
          ../base/kaldi-base.a

else
all:
	$(warning "Not building cudadecoder extension -- to build with it, configure with --with-cudadecoder[=true]")
endif

endif

include ../makefiles/default_rules.mk

# L2 API benchmark embeds the real decoder control plane and dual-dispatch
# kernels. Existing ASR shared libraries are never rebuilt/overwritten here.
# (Same nvidia/t-head exception as the BINFILES gate above.)
ifneq ($(filter $(ACCELERATOR_PLATFORM),nvidia t-head),)
cuda-decoder-api-kernels.o: ../cudadecoder/cuda-decoder-kernels.cu ../cudadecoder/cuda-decoder-kernels.h
ifeq ($(HAVE_ACCEL_MUSA), true)
	$(MCC) -c $< -o $@ $(MUSA_INCLUDE) $(MUSA_FLAGS) -DHAVE_TRITON_CUDA_DECODER -I../ -I$(OPENFSTINC)
else
	$(CUDATKDIR)/bin/nvcc -c $< -o $@ $(CUDA_INCLUDE) $(CUDA_FLAGS) $(CUDA_ARCH) -DHAVE_TRITON_CUDA_DECODER -I../ -I$(OPENFSTINC)
endif
cuda-decoder-api-control.o: ../cudadecoder/cuda-decoder.cc ../cudadecoder/cuda-decoder-kernels.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
cuda-decoder-api-fst.o: ../cudadecoder/cuda-fst.cc ../cudadecoder/cuda-fst.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
cuda-decoder-api-benchmark: cuda-decoder-api-benchmark.o cuda-decoder-api-control.o cuda-decoder-api-kernels.o cuda-decoder-api-fst.o
	$(CXX) $(LDFLAGS) -o $@ $^ ../triton/generated/cudadecoder/triton_cuda_decoder.so -Wl,-rpath,$(shell readlink -f ../triton/generated/cudadecoder) $(filter-out ../cudadecoder/libkaldi-cudadecoder.so ../cudadecoder/kaldi-cudadecoder.a,$(LDLIBS)) ../nnet3/libkaldi-nnet3.so

# L1 decoder fixtures use the same native wrapper object as the API-flow
# benchmark.  Keeping this target separate makes the per-kernel denominator
# independently auditable and avoids changing the production decoder library.
cuda-decoder-kernel-benchmark: cuda-decoder-kernel-benchmark.o cuda-decoder-api-kernels.o
	$(CXX) $(LDFLAGS) -o $@ $^ ../triton/generated/cudadecoder/triton_cuda_decoder.so -Wl,-rpath,$(shell readlink -f ../triton/generated/cudadecoder) -L$(CUDATKDIR)/lib64 -lcudart -lcuda -ldl -lpthread
else ifeq ($(ACCELERATOR_PLATFORM),hygon)
# Local hygon repair (run kaldi-a0d54d940d6f4535a52c5c3344cb4c6f): same
# dual-dispatch API-flow harness as the nvidia rule, compiled with the
# DTK/HIP toolchain exactly like the production cudadecoder kernels
# (see ../cudadecoder/Makefile's ROCM %.o : %.cu rule). The generated Triton
# launcher headers `#include <cuda.h>` under HAVE_CUDA==1; the local
# hygon-cuda-shim provides an empty cuda.h because CUstream is already
# macro-defined by kaldi's hipify.h at that point.
cuda-decoder-api-kernels.o: ../cudadecoder/cuda-decoder-kernels.cu ../cudadecoder/cuda-decoder-kernels.h
	$(HIPCC) -c -x hip $< -o $@ -Ihygon-cuda-shim $(ROCM_INCLUDE) $(ROCM_FLAGS) $(ROCM_ARCH_FLAGS) -DOPENFST_VER=$(OPENFSTVER) -DHAVE_TRITON_CUDA_DECODER -I../ -I$(OPENFSTINC)
cuda-decoder-api-control.o: ../cudadecoder/cuda-decoder.cc ../cudadecoder/cuda-decoder-kernels.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
cuda-decoder-api-fst.o: ../cudadecoder/cuda-fst.cc ../cudadecoder/cuda-fst.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
cuda-decoder-api-benchmark.o: cuda-decoder-api-benchmark.cc
	$(CXX) $(CXXFLAGS) -c $< -o $@
cuda-decoder-api-benchmark: cuda-decoder-api-benchmark.o cuda-decoder-api-control.o cuda-decoder-api-kernels.o cuda-decoder-api-fst.o
	$(CXX) $(LDFLAGS) -o $@ $^ ../triton/generated/cudadecoder/triton_cuda_decoder.so -Wl,-rpath,$(shell readlink -f ../triton/generated/cudadecoder) $(filter-out ../cudadecoder/libkaldi-cudadecoder.so ../cudadecoder/kaldi-cudadecoder.a,$(LDLIBS)) ../nnet3/libkaldi-nnet3.so
# Local hygon repair (performance run): L1 decoder per-kernel harness. Same
# dual-dispatch kernel wrapper object and generated Triton launcher library as
# the API-flow benchmark; links the kaldi libraries the way the hygon
# api-benchmark rule does because DTK has no standalone libcudart.
cuda-decoder-kernel-benchmark.o: cuda-decoder-kernel-benchmark.cc
	$(CXX) $(CXXFLAGS) -c $< -o $@
cuda-decoder-kernel-benchmark: cuda-decoder-kernel-benchmark.o cuda-decoder-api-kernels.o
	$(CXX) $(LDFLAGS) -o $@ $^ ../triton/generated/cudadecoder/triton_cuda_decoder.so -Wl,-rpath,$(shell readlink -f ../triton/generated/cudadecoder) $(filter-out ../cudadecoder/libkaldi-cudadecoder.so ../cudadecoder/kaldi-cudadecoder.a,$(LDLIBS)) ../nnet3/libkaldi-nnet3.so
else
# Keep an explicit non-NVIDIA rule so a manually requested native harness
# fails before make's implicit C++ rule tries to include CUDA headers.
cuda-decoder-api-benchmark cuda-decoder-kernel-benchmark:
	@echo "$@ is only supported on ACCELERATOR_PLATFORM=nvidia" >&2
	@exit 2
endif
