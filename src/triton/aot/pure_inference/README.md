# Optional pure-Triton inference implementations

These optional AOT libraries retain the
resident matrix views and optimized CopyCols. They do not call CNNL, CANN
`aclnn` arithmetic operators, or muBLAS for the replaced operations. Device
runtime/driver APIs (CNRT, CANN runtime and MUSA Driver API) are still required
to allocate memory and launch Triton-generated kernels.

## Build and use

Build in the already validated platform environment, with its current device
selected. Do not replace a shared object that is currently mapped by a worker.

```bash
# MLU or NPU (choose the actual platform):
python3 src/triton/aot/pure_inference/compile_device.py \
  --platform NPU --output-dir /path/to/new-build

# MUSA:
python3 src/triton/aot/pure_inference/compile_musa.py \
  --output-dir /path/to/new-build
```

For MLU/NPU, prepend `/path/to/new-build/triton_pure_inference.so` to the
application's `LD_PRELOAD`. For MUSA, prepend `triton_pure_gemm.so` instead.
Set these variables for the application:

```bash
KALDI_DISABLE_NATIVE_INFERENCE=1
KALDI_PURE_BASELINE_DIR=/path/to/current-kaldi/src/triton/generated/cudamatrix
```

The baseline directory is used to resolve the original Triton fallback entry
points explicitly, including their initialization functions. It must refer to
the same build as the running Kaldi binary. In the absence of the explicit
directory, the wrapper uses `RTLD_NEXT`. The disable-native variable is required
so unsupported cases also stay on the original Triton implementation.

Run numerical and edge-case checks before model measurements:

```bash
python3 src/triton/tests/pure-inference/test_inference.py \
  --platform NPU --library /path/to/new-build/triton_pure_inference.so \
  --reference-generated-dir /path/to/current-kaldi/src/triton/generated \
  --output /path/to/new-build/unit-results.json
```

This is an opt-in AOT replacement route. The pre-existing platform build entry
points and native-library reference implementation remain available.

## Implementation

MLU/NPU compile persistent vector and two-dimensional tiles. Known contiguous
column widths have compile-time strides, allowing vectorized device copies
instead of general strided copies. Unsupported strides/widths use the original
Triton ABI. This does not alter the matrix layout or infer contiguity from the
pointer alone. Scale, Floor, add/residual, bias broadcast and BN preserve FP32.
MLU Floor uses integer bit selection to prevent a compiler max rewrite from
changing positive-zero floor behavior; NPU retains the validated comparison.
The NPU generator follows the installed driver's FFTS argument layout and
retains completion synchronization, explicit kernel failure reporting and
symbol isolation. All logical work is covered by the persistent loops.

MUSA uses an on-device Triton transpose of the weight matrix followed by a
shape-specialized IEEE FP32 GEMM. K reductions retain 32-element blocks. Alpha,
beta and output tails are preserved. Reordering is performed on every call
and counted as part of the GEMM cost; no unverified immutable-weight cache is
used. Scratch belongs to a host-thread/device/stream and survives asynchronous
use; it is reused in stream order and synchronized before growth/free.
