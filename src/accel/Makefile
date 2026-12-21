all:

include ../kaldi.mk

ifneq ($(HAVE_ACCEL), true)
$(error accel requires HAVE_ACCEL=true in ../kaldi.mk)
endif

ifneq ($(HAVE_ACCEL_CUDA), true)
ifneq ($(HAVE_ACCEL_RUNTIME_HIP), true)
ifneq ($(HAVE_ACCEL_RUNTIME_ACL), true)
ifneq ($(HAVE_ACCEL_RUNTIME_CNRT), true)
ifneq ($(HAVE_ACCEL_RUNTIME_MUSA), true)
ifneq ($(HAVE_ACCEL_RUNTIME_HGGC), true)
$(error accel currently supports CUDA, HIP, ACL, CNRT, MUSA, or HGGC accelerator runtime builds)
endif
endif
endif
endif
endif
endif

LDFLAGS += $(CUDA_LDFLAGS) $(ASCEND_LDFLAGS) $(CNRT_LDFLAGS) $(MUSA_LDFLAGS)
LDLIBS += $(CUDA_LDLIBS) $(ASCEND_LDLIBS) $(CNRT_LDLIBS) $(MUSA_LDLIBS)

TESTFILES = accel-runtime-test

OBJFILES = accel-runtime.o accel-allocator.o

LIBNAME = kaldi-accel

ADDLIBS = ../base/kaldi-base.a

include ../makefiles/default_rules.mk
