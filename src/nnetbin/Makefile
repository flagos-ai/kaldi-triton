# Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.

# cuda-gpu-available was moved to nnet3bin/; remove it in case an outdated
# version persists.
all:
	-rm -f cuda-gpu-available

EXTRA_CXXFLAGS = -Wno-sign-compare
include ../kaldi.mk
include ../makefiles/triton_cudamatrix.mk

LDFLAGS += $(CUDA_LDFLAGS)
LDLIBS += $(CUDA_LDLIBS)

ACCEL_ADDLIBS =
ifeq ($(HAVE_ACCEL), true)
ACCEL_ADDLIBS = ../accel/kaldi-accel.a
endif

EXTRA_LDLIBS += $(TRITON_CUDAMATRIX_LIBS)
ifeq ($(TRITON_CUDAMATRIX_BACKEND),triton)
LDFLAGS += -Wl,-rpath,$(shell readlink -f ../triton/generated/cudamatrix) \
           -Wl,-rpath,$(shell readlink -f ../triton/generated/cudafeat)
ifeq ($(ACCELERATOR_PLATFORM),ascend)
LDFLAGS += -Wl,-rpath,/usr/local/Ascend/driver/lib64/driver \
           -Wl,-rpath-link,/usr/local/Ascend/driver/lib64/driver
endif
endif

BINFILES = nnet-train-frmshuff \
        nnet-train-perutt \
        nnet-train-mmi-sequential \
        nnet-train-mpe-sequential \
        nnet-train-multistream nnet-train-multistream-perutt \
        rbm-train-cd1-frmshuff rbm-convert-to-nnet \
        nnet-forward nnet-copy nnet-info nnet-concat \
        transf-to-nnet cmvn-to-nnet nnet-initialize \
	feat-to-post paste-post train-transitions \
	nnet-set-learnrate

OBJFILES =



TESTFILES =

ADDLIBS = ../nnet/kaldi-nnet.a ../cudamatrix/kaldi-cudamatrix.a $(ACCEL_ADDLIBS) \
          ../lat/kaldi-lat.a ../hmm/kaldi-hmm.a ../tree/kaldi-tree.a \
          ../util/kaldi-util.a ../matrix/kaldi-matrix.a ../base/kaldi-base.a

include ../makefiles/default_rules.mk

# MUSA: kaldi-cudamatrix.a pulls in murand via CuDevice (musa-compat curand wrappers).
ifeq ($(HAVE_ACCEL_MUSA), true)
LDLIBS += -lmurand
endif
