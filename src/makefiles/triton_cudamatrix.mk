TRITON_GENERATED_DIR := $(abspath ../triton/generated)

TRITON_CUDAMATRIX_ELEMENTWISE_LIB = $(wildcard $(TRITON_GENERATED_DIR)/cudamatrix/triton_elementwise.so)
TRITON_CUDAMATRIX_VEC_ROWCOL_LIB = $(wildcard $(TRITON_GENERATED_DIR)/cudamatrix/triton_vec_rowcol.so)
TRITON_CUDAMATRIX_VEC_SEQ_OPS_LIB = $(wildcard $(TRITON_GENERATED_DIR)/cudamatrix/triton_vec_seq_ops.so)
TRITON_CUDAMATRIX_ADD_DIAG_VEC_MAT_LIB = $(wildcard $(TRITON_GENERATED_DIR)/cudamatrix/triton_add_diag_vec_mat.so)
TRITON_CUDAMATRIX_COPY_OPS_LIB = $(wildcard $(TRITON_GENERATED_DIR)/cudamatrix/triton_copy_ops.so)
TRITON_CUDAMATRIX_ACTIVATION_DIFF_LIB = $(wildcard $(TRITON_GENERATED_DIR)/cudamatrix/triton_activation_diff.so)
TRITON_CUDAMATRIX_COMPRESS_LIB = $(wildcard $(TRITON_GENERATED_DIR)/cudamatrix/triton_compress.so)
TRITON_CUDAMATRIX_SOFTMAX_LIB = $(wildcard $(TRITON_GENERATED_DIR)/cudamatrix/triton_softmax.so)
TRITON_CUDAMATRIX_REDUCTION_LIB = $(wildcard $(TRITON_GENERATED_DIR)/cudamatrix/triton_reduction.so)
TRITON_CUDAMATRIX_REDUCTION_EXT_LIB = $(wildcard $(TRITON_GENERATED_DIR)/cudamatrix/triton_reduction_ext.so)
TRITON_CUDAMATRIX_TRACE_DIAG_LIB = $(wildcard $(TRITON_GENERATED_DIR)/cudamatrix/triton_trace_diag.so)
TRITON_CUDAMATRIX_SPARSE_OPS_LIB = $(wildcard $(TRITON_GENERATED_DIR)/cudamatrix/triton_sparse_ops.so)
TRITON_CUDAMATRIX_INDEXED_OPS_LIB = $(wildcard $(TRITON_GENERATED_DIR)/cudamatrix/triton_indexed_ops.so)
TRITON_CUDAMATRIX_MAT_COPY_EXT_LIB = $(wildcard $(TRITON_GENERATED_DIR)/cudamatrix/triton_mat_copy_ext.so)
TRITON_CUDAMATRIX_GRAD_OPS_LIB = $(wildcard $(TRITON_GENERATED_DIR)/cudamatrix/triton_grad_ops.so)
TRITON_CUDAMATRIX_TRAINING_OPS_LIB = $(wildcard $(TRITON_GENERATED_DIR)/cudamatrix/triton_training_ops.so)
TRITON_CUDAMATRIX_LSTM_LIB = $(wildcard $(TRITON_GENERATED_DIR)/cudamatrix/triton_lstm.so)
TRITON_CUDAMATRIX_IVECTOR_LIB = $(wildcard $(TRITON_GENERATED_DIR)/cudafeat/triton_ivector.so)
TRITON_CUDAMATRIX_FUSED_OPS_LIB = $(wildcard $(TRITON_GENERATED_DIR)/cudamatrix/triton_fused_ops.so)

TRITON_CUDAMATRIX_REQUIRED_CAMBRICON_LIBS = \
          ../triton/generated/cudamatrix/triton_elementwise.so \
          ../triton/generated/cudamatrix/triton_vec_rowcol.so \
          ../triton/generated/cudamatrix/triton_vec_seq_ops.so \
          ../triton/generated/cudamatrix/triton_add_diag_vec_mat.so \
          ../triton/generated/cudamatrix/triton_copy_ops.so \
          ../triton/generated/cudamatrix/triton_activation_diff.so \
          ../triton/generated/cudamatrix/triton_compress.so \
          ../triton/generated/cudamatrix/triton_softmax.so \
          ../triton/generated/cudamatrix/triton_reduction.so \
          ../triton/generated/cudamatrix/triton_reduction_ext.so \
          ../triton/generated/cudamatrix/triton_trace_diag.so \
          ../triton/generated/cudamatrix/triton_sparse_ops.so \
          ../triton/generated/cudamatrix/triton_indexed_ops.so \
          ../triton/generated/cudamatrix/triton_mat_copy_ext.so \
          ../triton/generated/cudamatrix/triton_grad_ops.so \
          ../triton/generated/cudamatrix/triton_training_ops.so \
          ../triton/generated/cudamatrix/triton_lstm.so \
          ../triton/generated/cudafeat/triton_ivector.so \
          ../triton/generated/cudamatrix/triton_fused_ops.so

TRITON_CUDAMATRIX_REQUIRED_CAMBRICON_MANIFESTS = \
          ../triton/generated/cudamatrix/triton_elementwise_manifest.json \
          ../triton/generated/cudamatrix/triton_vec_rowcol_manifest.json \
          ../triton/generated/cudamatrix/triton_vec_seq_ops_manifest.json \
          ../triton/generated/cudamatrix/triton_add_diag_vec_mat_manifest.json \
          ../triton/generated/cudamatrix/triton_copy_ops_manifest.json \
          ../triton/generated/cudamatrix/triton_activation_diff_manifest.json \
          ../triton/generated/cudamatrix/triton_compress_manifest.json \
          ../triton/generated/cudamatrix/triton_softmax_manifest.json \
          ../triton/generated/cudamatrix/triton_reduction_manifest.json \
          ../triton/generated/cudamatrix/triton_reduction_ext_manifest.json \
          ../triton/generated/cudamatrix/triton_trace_diag_manifest.json \
          ../triton/generated/cudamatrix/triton_sparse_ops_manifest.json \
          ../triton/generated/cudamatrix/triton_indexed_ops_manifest.json \
          ../triton/generated/cudamatrix/triton_mat_copy_ext_manifest.json \
          ../triton/generated/cudamatrix/triton_grad_ops_manifest.json \
          ../triton/generated/cudamatrix/triton_training_ops_manifest.json \
          ../triton/generated/cudamatrix/triton_lstm_manifest.json \
          ../triton/generated/cudafeat/triton_ivector_manifest.json \
          ../triton/generated/cudamatrix/triton_fused_ops_manifest.json

ifneq ($(strip $(KALDI_KERNEL_BACKEND)),)
TRITON_CUDAMATRIX_BACKEND := $(strip $(KALDI_KERNEL_BACKEND))
else ifeq ($(ACCELERATOR_PLATFORM),nvidia)
TRITON_CUDAMATRIX_BACKEND := cuda
else
TRITON_CUDAMATRIX_BACKEND := triton
endif

ifneq ($(filter $(TRITON_CUDAMATRIX_BACKEND),cuda triton),$(TRITON_CUDAMATRIX_BACKEND))
  $(error unsupported KALDI_KERNEL_BACKEND=$(TRITON_CUDAMATRIX_BACKEND); expected cuda or triton)
endif

ifneq ($(ACCELERATOR_PLATFORM),nvidia)
ifeq ($(TRITON_CUDAMATRIX_BACKEND),cuda)
  $(error KALDI_KERNEL_BACKEND=cuda is only supported with ACCELERATOR_PLATFORM=nvidia)
endif
endif

TRITON_CUDAMATRIX_ALL_LIBS = \
          $(TRITON_CUDAMATRIX_ELEMENTWISE_LIB) \
          $(TRITON_CUDAMATRIX_VEC_ROWCOL_LIB) \
          $(TRITON_CUDAMATRIX_VEC_SEQ_OPS_LIB) \
          $(TRITON_CUDAMATRIX_ADD_DIAG_VEC_MAT_LIB) \
          $(TRITON_CUDAMATRIX_COPY_OPS_LIB) \
          $(TRITON_CUDAMATRIX_ACTIVATION_DIFF_LIB) \
          $(TRITON_CUDAMATRIX_COMPRESS_LIB) \
          $(TRITON_CUDAMATRIX_SOFTMAX_LIB) \
          $(TRITON_CUDAMATRIX_REDUCTION_LIB) \
          $(TRITON_CUDAMATRIX_REDUCTION_EXT_LIB) \
          $(TRITON_CUDAMATRIX_TRACE_DIAG_LIB) \
          $(TRITON_CUDAMATRIX_SPARSE_OPS_LIB) \
          $(TRITON_CUDAMATRIX_INDEXED_OPS_LIB) \
          $(TRITON_CUDAMATRIX_MAT_COPY_EXT_LIB) \
          $(TRITON_CUDAMATRIX_GRAD_OPS_LIB) \
          $(TRITON_CUDAMATRIX_TRAINING_OPS_LIB) \
          $(TRITON_CUDAMATRIX_LSTM_LIB) \
          $(TRITON_CUDAMATRIX_IVECTOR_LIB) \
          $(TRITON_CUDAMATRIX_FUSED_OPS_LIB)

ifeq ($(TRITON_CUDAMATRIX_BACKEND),triton)
ifeq ($(ACCELERATOR_PLATFORM),nvidia)
TRITON_CUDAMATRIX_NVIDIA_INCOMPATIBLE_RE = PyRun_|PyImport_|PyObject|PyErr_|PyGILState|Py_Initialize|torch_npu|torch[.]npu|(^|[^[:alnum:]_])npu_|_npu|NPU|Ascend|ASCEND|aclnn|aclrt

define TRITON_CUDAMATRIX_NVIDIA_INCOMPATIBLE_LIB
$(strip $(shell lib="$(1)"; if [ -n "$$lib" ] && [ -f "$$lib" ]; then if { nm -D "$$lib" 2>/dev/null; strings "$$lib" 2>/dev/null; } | grep -E -q '$(TRITON_CUDAMATRIX_NVIDIA_INCOMPATIBLE_RE)'; then printf '%s' "$$lib"; fi; fi))
endef

TRITON_CUDAMATRIX_INCOMPATIBLE_NVIDIA_LIBS := $(foreach lib,$(TRITON_CUDAMATRIX_ALL_LIBS),$(call TRITON_CUDAMATRIX_NVIDIA_INCOMPATIBLE_LIB,$(lib)))
ifneq ($(strip $(TRITON_CUDAMATRIX_INCOMPATIBLE_NVIDIA_LIBS)),)
  $(error NVIDIA Triton backend found incompatible generated artifact(s): $(TRITON_CUDAMATRIX_INCOMPATIBLE_NVIDIA_LIBS). Rebuild src/triton/generated for NVIDIA before using KALDI_KERNEL_BACKEND=triton)
endif
endif

TRITON_CUDAMATRIX_LIBS = \
          $(TRITON_CUDAMATRIX_ELEMENTWISE_LIB) \
          $(TRITON_CUDAMATRIX_VEC_ROWCOL_LIB) \
          $(TRITON_CUDAMATRIX_VEC_SEQ_OPS_LIB) \
          $(TRITON_CUDAMATRIX_ADD_DIAG_VEC_MAT_LIB) \
          $(TRITON_CUDAMATRIX_COPY_OPS_LIB) \
          $(TRITON_CUDAMATRIX_ACTIVATION_DIFF_LIB) \
          $(TRITON_CUDAMATRIX_COMPRESS_LIB) \
          $(TRITON_CUDAMATRIX_SOFTMAX_LIB) \
          $(TRITON_CUDAMATRIX_REDUCTION_LIB) \
          $(TRITON_CUDAMATRIX_REDUCTION_EXT_LIB) \
          $(TRITON_CUDAMATRIX_TRACE_DIAG_LIB) \
          $(TRITON_CUDAMATRIX_SPARSE_OPS_LIB) \
          $(TRITON_CUDAMATRIX_INDEXED_OPS_LIB) \
          $(TRITON_CUDAMATRIX_MAT_COPY_EXT_LIB) \
          $(TRITON_CUDAMATRIX_GRAD_OPS_LIB) \
          $(TRITON_CUDAMATRIX_TRAINING_OPS_LIB) \
          $(TRITON_CUDAMATRIX_LSTM_LIB) \
          $(TRITON_CUDAMATRIX_IVECTOR_LIB) \
          $(TRITON_CUDAMATRIX_FUSED_OPS_LIB)

# Every library that includes this fragment may acquire direct DT_NEEDED
# entries for the generated AOT libraries.  Keep their resolution independent
# of the process working directory.
LDFLAGS += -Wl,-rpath,$(shell readlink -f ../triton/generated/cudamatrix) \
           -Wl,-rpath,$(shell readlink -f ../triton/generated/cudafeat)

ifeq ($(ACCELERATOR_PLATFORM),ascend)
TRITON_CUDAMATRIX_REQUIRED_ASCEND_LIBS = \
          ../triton/generated/cudamatrix/triton_softmax.so \
          ../triton/generated/cudamatrix/triton_reduction.so

TRITON_CUDAMATRIX_MISSING_ASCEND_LIBS = $(filter-out $(wildcard $(TRITON_CUDAMATRIX_REQUIRED_ASCEND_LIBS)),$(TRITON_CUDAMATRIX_REQUIRED_ASCEND_LIBS))
ifneq ($(strip $(TRITON_CUDAMATRIX_MISSING_ASCEND_LIBS)),)
  $(error missing required triton artifact(s) for Ascend cudamatrix: $(TRITON_CUDAMATRIX_MISSING_ASCEND_LIBS). Run src/triton/aot/ascend/compile_reduction.py and compile_softmax.py on Ascend)
endif
endif

ifeq ($(ACCELERATOR_PLATFORM),cambricon)
TRITON_CUDAMATRIX_MISSING_CAMBRICON_LIBS = $(filter-out $(wildcard $(TRITON_CUDAMATRIX_REQUIRED_CAMBRICON_LIBS)),$(TRITON_CUDAMATRIX_REQUIRED_CAMBRICON_LIBS))
ifneq ($(strip $(TRITON_CUDAMATRIX_MISSING_CAMBRICON_LIBS)),)
  $(error missing required Cambricon Triton C ABI artifact(s): $(TRITON_CUDAMATRIX_MISSING_CAMBRICON_LIBS). Run src/triton/aot/cambricon/compile_*.py with a Python environment that provides triton.tools.mlu_compile)
endif

TRITON_CUDAMATRIX_MISSING_CAMBRICON_MANIFESTS = $(filter-out $(wildcard $(TRITON_CUDAMATRIX_REQUIRED_CAMBRICON_MANIFESTS)),$(TRITON_CUDAMATRIX_REQUIRED_CAMBRICON_MANIFESTS))
ifneq ($(strip $(TRITON_CUDAMATRIX_MISSING_CAMBRICON_MANIFESTS)),)
  $(error missing required Cambricon Triton manifest(s): $(TRITON_CUDAMATRIX_MISSING_CAMBRICON_MANIFESTS). Do not reuse NVIDIA/Ascend generated artifacts for Cambricon official validation)
endif

define TRITON_CUDAMATRIX_BAD_CAMBRICON_MANIFEST
$(strip $(shell python3 -c 'import json,sys; p=sys.argv[1]; d=json.load(open(p)); kernel=int(d.get("kernel_count", d.get("expected_count", -1))); compiled=int(d.get("compiled_count",-1)); dispatch=int(d.get("dispatch_covered_count",0)); unsupported=int(d.get("unsupported_optional_count", d.get("unsupported_count",0))); ok=d.get("platform")=="cambricon" and d.get("runtime_device")=="mlu" and d.get("status") in {"ready","ready_with_unsupported"} and int(d.get("failed_count",-1)) == 0 and compiled + dispatch + unsupported == kernel; sys.stdout.write("" if ok else p)' "$(1)" 2>/dev/null || printf '%s' "$(1)"))
endef

TRITON_CUDAMATRIX_BAD_CAMBRICON_MANIFESTS := $(foreach manifest,$(TRITON_CUDAMATRIX_REQUIRED_CAMBRICON_MANIFESTS),$(call TRITON_CUDAMATRIX_BAD_CAMBRICON_MANIFEST,$(manifest)))
ifneq ($(strip $(TRITON_CUDAMATRIX_BAD_CAMBRICON_MANIFESTS)),)
  $(error Cambricon Triton manifest(s) are not ready for official validation: $(TRITON_CUDAMATRIX_BAD_CAMBRICON_MANIFESTS). Required fields: platform=cambricon runtime_device=mlu status=ready|ready_with_unsupported failed_count=0 compiled_count+dispatch_covered_count+unsupported_optional_count==kernel_count)
endif
endif

EXTRA_CXXFLAGS += $(if $(TRITON_CUDAMATRIX_ELEMENTWISE_LIB),-DHAVE_TRITON_ELEMENTWISE)
EXTRA_CXXFLAGS += $(if $(TRITON_CUDAMATRIX_VEC_ROWCOL_LIB),-DHAVE_TRITON_VEC_ROWCOL)
EXTRA_CXXFLAGS += $(if $(TRITON_CUDAMATRIX_VEC_SEQ_OPS_LIB),-DHAVE_TRITON_VEC_SEQ_OPS)
EXTRA_CXXFLAGS += $(if $(TRITON_CUDAMATRIX_ADD_DIAG_VEC_MAT_LIB),-DHAVE_TRITON_ADD_DIAG_VEC_MAT)
EXTRA_CXXFLAGS += $(if $(TRITON_CUDAMATRIX_COPY_OPS_LIB),-DHAVE_TRITON_COPY_OPS)
EXTRA_CXXFLAGS += $(if $(TRITON_CUDAMATRIX_ACTIVATION_DIFF_LIB),-DHAVE_TRITON_ACTIVATION_DIFF)
EXTRA_CXXFLAGS += $(if $(TRITON_CUDAMATRIX_COMPRESS_LIB),-DHAVE_TRITON_COMPRESS)

# Platform-specific kernel stability control
# Use explicit KALDI_PLATFORM_THEAD flag instead of path string matching
# to avoid false positives on other platforms with similar CUDA paths.
ifdef KALDI_PLATFORM_THEAD
  TRITON_CUDAMATRIX_ENABLE_UNSTABLE_THEAD_KERNELS ?= 0
  $(info [triton_cudamatrix.mk] T-Head platform detected: disabling unstable kernels)
else
  TRITON_CUDAMATRIX_ENABLE_UNSTABLE_THEAD_KERNELS ?= 1
  $(info [triton_cudamatrix.mk] Non-T-Head platform: enabling all Triton kernels)
endif

ifeq ($(TRITON_CUDAMATRIX_ENABLE_UNSTABLE_THEAD_KERNELS),1)
EXTRA_CXXFLAGS += $(if $(TRITON_CUDAMATRIX_SOFTMAX_LIB),-DHAVE_TRITON_SOFTMAX)
EXTRA_CXXFLAGS += $(if $(TRITON_CUDAMATRIX_REDUCTION_LIB),-DHAVE_TRITON_REDUCTION)
EXTRA_CXXFLAGS += $(if $(TRITON_CUDAMATRIX_REDUCTION_EXT_LIB),-DHAVE_TRITON_REDUCTION_EXT)
EXTRA_CXXFLAGS += $(if $(TRITON_CUDAMATRIX_TRACE_DIAG_LIB),-DHAVE_TRITON_TRACE_DIAG)
endif
EXTRA_CXXFLAGS += $(if $(TRITON_CUDAMATRIX_SPARSE_OPS_LIB),-DHAVE_TRITON_SPARSE_OPS)
EXTRA_CXXFLAGS += $(if $(TRITON_CUDAMATRIX_INDEXED_OPS_LIB),-DHAVE_TRITON_INDEXED_OPS)
EXTRA_CXXFLAGS += $(if $(TRITON_CUDAMATRIX_MAT_COPY_EXT_LIB),-DHAVE_TRITON_MAT_COPY_EXT)
EXTRA_CXXFLAGS += $(if $(TRITON_CUDAMATRIX_GRAD_OPS_LIB),-DHAVE_TRITON_GRAD_OPS)
EXTRA_CXXFLAGS += $(if $(TRITON_CUDAMATRIX_TRAINING_OPS_LIB),-DHAVE_TRITON_TRAINING_OPS)
EXTRA_CXXFLAGS += $(if $(TRITON_CUDAMATRIX_LSTM_LIB),-DHAVE_TRITON_LSTM)
EXTRA_CXXFLAGS += $(if $(TRITON_CUDAMATRIX_IVECTOR_LIB),-DHAVE_TRITON_IVECTOR)
EXTRA_CXXFLAGS += $(if $(TRITON_CUDAMATRIX_FUSED_OPS_LIB),-DHAVE_TRITON_FUSED_OPS)
else
TRITON_CUDAMATRIX_LIBS =
endif
