# Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.

all:

include ../kaldi.mk
include ../makefiles/triton_cudamatrix.mk
LDFLAGS += $(CUDA_LDFLAGS) $(ASCEND_LDFLAGS) $(MUSA_LDFLAGS)
LDLIBS += $(CUDA_LDLIBS) $(ASCEND_LDLIBS) $(MUSA_LDLIBS)
# MUSA: CuDevice owns a muRAND generator (cu-device.cc) through the
# musa-compat curand wrappers.
ifeq ($(HAVE_ACCEL_MUSA), true)
LDLIBS += -lmurand
endif

TESTFILES = cu-vector-test cu-matrix-test cu-matrix-resident-view-test cu-math-test cu-test cu-sp-matrix-test cu-packed-matrix-test cu-tp-matrix-test \
            cu-block-matrix-test cu-matrix-speed-test cu-vector-speed-test cu-sp-matrix-speed-test cu-array-test \
	    cu-sparse-matrix-test cu-device-test cu-rand-speed-test cu-compressed-matrix-test

OBJFILES = cu-device.o cu-math.o cu-rand.o cu-matrix.o cu-packed-matrix.o cu-sp-matrix.o \
           cu-vector.o cu-common.o cu-tp-matrix.o cu-block-matrix.o \
           cu-sparse-matrix.o cu-array.o cu-compressed-matrix.o
ifeq ($(CUDA), true)
  OBJFILES += cu-kernels.o
endif
ifeq ($(ROCM), true)
  OBJFILES += cu-kernels.o
endif
ifeq ($(HAVE_ACCEL_MUSA), true)
  OBJFILES += cu-kernels.o
endif

LIBNAME = kaldi-cudamatrix

EXTRA_LDLIBS += $(TRITON_CUDAMATRIX_LIBS)
ifeq ($(TRITON_CUDAMATRIX_BACKEND),triton)
LDFLAGS += -Wl,-rpath,$(shell readlink -f ../triton/generated/cudamatrix) \
           -Wl,-rpath,$(shell readlink -f ../triton/generated/cudafeat)
endif

ADDLIBS = ../accel/kaldi-accel.a ../util/kaldi-util.a ../matrix/kaldi-matrix.a ../base/kaldi-base.a
# NOTE: Triton .so libs are in EXTRA_LDLIBS only (not ADDLIBS) because
# default_rules.mk auto-transforms ADDLIBS entries to lib<name>.so which
# does not match our triton_<module>.so naming convention.

# Make sure we have CUDA_ARCH from kaldi.mk,
ifeq ($(CUDA), true)
  ifndef CUDA_ARCH
    $(error CUDA_ARCH is undefined, run 'src/configure')
  endif
endif

ifeq ($(CUDA), true)
# Implicit rule for kernel compilation,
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
