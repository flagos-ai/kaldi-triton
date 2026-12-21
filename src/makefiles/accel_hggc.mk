# T-Head PPU HGGC accelerator runtime facts.
#
# T-Head uses the CUDA-compatible PPU SDK toolchain for compilation, so this
# fragment is appended after the regular CUDA makefile facts to record the
# logical platform/runtime used by validation.

HAVE_ACCEL = true
HAVE_ACCEL_THEAD = true
HAVE_ACCEL_HGGC = true
HAVE_ACCEL_RUNTIME_HGGC = true
ACCELERATOR_PLATFORM = t-head
ACCELERATOR_RUNTIME = hggc
ACCELERATOR_RUNTIME_IMPLEMENTED = true
IS_GPU_BUILD = true

CXXFLAGS += -DHAVE_ACCEL=1 -DHAVE_ACCEL_THEAD=1 -DHAVE_ACCEL_HGGC=1 -DHAVE_ACCEL_RUNTIME_HGGC=1
CUDA_FLAGS += -DHAVE_ACCEL=1 -DHAVE_ACCEL_THEAD=1 -DHAVE_ACCEL_HGGC=1 -DHAVE_ACCEL_RUNTIME_HGGC=1
