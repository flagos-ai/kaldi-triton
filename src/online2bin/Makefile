# Modified in 2026 by the iFLYTEK Audio Project Team for Kaldi Triton.

all:

include ../kaldi.mk
include ../makefiles/triton_cudamatrix.mk

LDFLAGS += $(CUDA_LDFLAGS)
LDLIBS += $(CUDA_LDLIBS)

BINFILES = online2-wav-gmm-latgen-faster apply-cmvn-online \
     extend-wav-with-silence compress-uncompress-speex \
     online2-wav-nnet2-latgen-faster ivector-extract-online2 \
     online2-wav-dump-features ivector-randomize \
     online2-wav-nnet2-am-compute  online2-wav-nnet2-latgen-threaded \
     online2-wav-nnet3-latgen-faster online2-wav-nnet3-latgen-grammar \
     online2-tcp-nnet3-decode-faster online2-wav-nnet3-latgen-incremental \
     online2-wav-nnet3-wake-word-decoder-faster

# ARCH is defined in kaldi.mk
ifeq ($(ARCH), WASM)
    BINFILES += online2-tcp-nnet3-decode-faster-emscripten
endif

OBJFILES =

TESTFILES =

ADDLIBS = ../online2/kaldi-online2.a ../ivector/kaldi-ivector.a \
          ../nnet3/kaldi-nnet3.a ../chain/kaldi-chain.a ../nnet2/kaldi-nnet2.a \
          ../cudamatrix/kaldi-cudamatrix.a ../accel/kaldi-accel.a ../decoder/kaldi-decoder.a \
          ../lat/kaldi-lat.a ../fstext/kaldi-fstext.a ../hmm/kaldi-hmm.a \
          ../feat/kaldi-feat.a ../transform/kaldi-transform.a \
          ../gmm/kaldi-gmm.a ../tree/kaldi-tree.a ../util/kaldi-util.a \
          ../matrix/kaldi-matrix.a ../base/kaldi-base.a 

# online2 binaries consume cudamatrix through kaldi-online2.a; carry the
# Triton AOT libraries into their executable link commands as well.
EXTRA_LDLIBS += $(TRITON_CUDAMATRIX_LIBS)
include ../makefiles/default_rules.mk

# MUSA: kaldi-cudamatrix.a pulls in murand via CuDevice (musa-compat curand wrappers).
ifeq ($(HAVE_ACCEL_MUSA), true)
LDLIBS += -lmurand
endif
