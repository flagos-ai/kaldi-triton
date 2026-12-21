# Optional native FP32 inference paths

The Triton C ABI is retained, but the selected implementation may be a vendor
library. A `triton_*` ABI name or `KALDI_KERNEL_BACKEND=triton` does not prove
that every device kernel was compiled by Triton. Use the device profiler for
actual kernel names, counts and execution durations.

## Dispatch

* MUSA GEMM: muBLAS SGEMM with `MUBLAS_PEDANTIC_MATH`; FP32 inputs,
  accumulation and output. The native library is resolved dynamically.
  Missing muBLAS or unsupported dimensions retain the existing Triton path.
* MLU: CNNL applies inference BatchNorm with mean zero, inverse standard
  deviation one, and the existing derived scale/bias. Contiguous large
  matrices use this path. Unsupported strided views retain Triton.
  CNNL also handles supported large matrix add, bias add, scale, ReLU and
  vector-to-rows broadcast operations.
* NPU: CANN Addcmul applies the already-derived inference scale/bias.
  Native add, scalar multiply and expand implement the corresponding large
  elementary operations. These are C++ runtime calls; no Python/GIL is used.
  Existing call-boundary stream synchronization is preserved.
* NPU GEMM: ten observed official-AISHELL CNN/TDNN-F weight shapes additionally
  select the existing IEEE-FP32 128x128x32 grouped kernel. No arithmetic or
  accumulation precision is changed. The same broad dispatch was tested on
  MLU but was not retained because whole-model gains were not stable.

Native large-operation dispatch starts at 8192 output elements. The original
implementation remains the fallback for smaller or unsupported cases.
MLU native paths require a compatible CNNL installation; NPU native paths
require the corresponding CANN `aclnn` headers and libopapi. Missing build-time
dependencies leave the original Triton implementation available.

Set `KALDI_DISABLE_NATIVE_INFERENCE=1` to disable optional vendor fast paths.
This does not undo the independent resident-view or NPU GEMM-shape changes.
Do not set this variable to `0` expecting it to enable native paths: its
presence disables them.

## Numerical and lifetime contracts

* FP32 precision is retained. TP32, TF32, FP16 and BF16 down-conversion are
  not enabled by these changes.
* Kaldi Floor has max-number behavior: with a finite floor, a NaN input yields
  that floor. CNNL ReLU uses `CNNL_NOT_PROPAGATE_NAN`. NPU ClampMin alone differs,
  so a device-side NanToNum step repairs NaNs while preserving infinities.
  Nonfinite floor parameters retain Triton.
* CNNL scratch is local to a host thread, device and queue. Immutable BN
  constants and native GEMM handles live for the process lifetime. NPU
  temporary workspaces are released only after stream completion.
* `ContiguousReshape` and `PackedPrefixView` share the parent matrix's resident
  storage and dirty state. Metadata-only convolution/BN reshapes no longer
  call `Data()` and force device/host transfers. Packed-prefix bounds and
  contiguous strides are checked. No input samples, output frames or model
  layers are removed.
* The public matrix layout and ABI are unchanged. The added resident-view unit
  test checks device writes, nested views, untouched suffixes and empty views.

## Validation scope

Changes were isolated from the original build and test scripts. Operator
checks include CPU-FP64 references, masked boundaries, padded strides,
in-place updates and relevant NaN/infinity cases. Matrix-copy broadcast checks
also require bitwise equality and untouched padding.

Whole-model comparisons use the same frozen 256 utterances per official
model, one device/process, four CPU search threads and fixed batch 128.
Only the final batch may be padded. Preparation, loading, warmup, archive
writes and scoring are outside the throughput interval; chunk formation,
transfers, model inference and CPU decoding are inside it. Report whole-model
throughput separately from profiler device-kernel duration sums.
