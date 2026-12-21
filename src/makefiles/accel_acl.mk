# Ascend ACL accelerator build facts.
#
# The unified unit-test runner treats ACCELERATOR_RUNTIME_IMPLEMENTED=false as
# explicit not_configured instead of attempting a CPU fallback.

HAVE_ACCEL = true
HAVE_ACCEL_ASCEND = true
HAVE_ACCEL_ACL = true
HAVE_ACCEL_RUNTIME_ACL = true
ACCELERATOR_PLATFORM = ascend
ACCELERATOR_RUNTIME = acl
ACCELERATOR_RUNTIME_IMPLEMENTED = true
IS_GPU_BUILD = true

ASCEND_HOME ?= $(if $(ASCEND_HOME_PATH),$(ASCEND_HOME_PATH),$(if $(ASCEND_TOOLKIT_HOME),$(ASCEND_TOOLKIT_HOME),/usr/local/Ascend/ascend-toolkit/latest))
ASCEND_INCLUDE = -I$(ASCEND_HOME)/aarch64-linux/include
ASCEND_LDFLAGS = -L$(ASCEND_HOME)/aarch64-linux/lib64 -Wl,-rpath,$(ASCEND_HOME)/aarch64-linux/lib64 -L$(ASCEND_HOME)/lib64 -Wl,-rpath,$(ASCEND_HOME)/lib64
ASCEND_LDLIBS = -lascendcl

CXXFLAGS += -DHAVE_ACCEL=1 -DHAVE_ACCEL_ASCEND=1 -DHAVE_ACCEL_ACL=1 -DHAVE_ACCEL_RUNTIME_ACL=1 $(ASCEND_INCLUDE)
LDFLAGS += $(ASCEND_LDFLAGS)
LDLIBS += $(ASCEND_LDLIBS)
