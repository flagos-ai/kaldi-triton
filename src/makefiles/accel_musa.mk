# Moore Threads MUSA accelerator build facts.
#
HAVE_ACCEL = true
HAVE_ACCEL_MTT = true
HAVE_ACCEL_MUSA = true
HAVE_ACCEL_RUNTIME_MUSA = true
ACCELERATOR_PLATFORM = mtt
ACCELERATOR_RUNTIME = musa
ACCELERATOR_RUNTIME_IMPLEMENTED = true
IS_GPU_BUILD = true

MUSA_HOME ?= /usr/local/musa
MUSA_ARCH ?= mp_31
MUSA_LIBDEVICE_PATH ?= $(MUSA_HOME)/mtgpu/bitcode/libdevice.31.bc
CUBROOT ?= ../../tools/cub
MCC ?= $(MUSA_HOME)/bin/mcc
MUSA_INCLUDE = -I../musa-compat -I$(MUSA_HOME)/include -I$(CUBROOT)
MUSA_LDFLAGS = -L$(MUSA_HOME)/lib -Wl,-rpath,$(MUSA_HOME)/lib
MUSA_LDLIBS = -lmusart
MUSA_FLAGS = -fPIC -DHAVE_ACCEL=1 -DHAVE_ACCEL_MTT=1 -DHAVE_ACCEL_MUSA=1 -DHAVE_ACCEL_RUNTIME_MUSA=1 \
             -DOPENFST_VER=$(OPENFSTVER) -DKALDI_DOUBLEPRECISION=$(DOUBLE_PRECISION) \
             -std=c++14 -mtgpu -include ../musa-compat/cuda.h \
             --musa-path=$(MUSA_HOME) --musa-inc-path=$(MUSA_HOME)/include \
             --musa-rt-lib-path=$(MUSA_HOME)/lib --musa-libdevice-path=$(MUSA_LIBDEVICE_PATH) \
             --offload-arch=$(MUSA_ARCH)

CXXFLAGS += -DHAVE_ACCEL=1 -DHAVE_ACCEL_MTT=1 -DHAVE_ACCEL_MUSA=1 -DHAVE_ACCEL_RUNTIME_MUSA=1 $(MUSA_INCLUDE)
LDFLAGS += $(MUSA_LDFLAGS)
LDLIBS += $(MUSA_LDLIBS)
