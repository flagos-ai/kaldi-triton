# Batched FP32 input packing

`NnetBatchComputer::FormatInputs()` packs each batch's feature matrices and
iVectors with two native device kernel launches, rather than launching a
separate copy for every chunk. The existing single-matrix copy kernels and
ordinary model-internal copies remain available and unchanged.

## Build and select

Generate the optional AOT library before building `kaldi-nnet3`:

```sh
python3 src/triton/aot/compile_batch_copy.py --platform nvidia
# Other values: ascend, hygon, mtt, cambricon, t-head.
make -C src/nnet3 KALDI_KERNEL_BACKEND=triton -j8
```

The platform `compile_*.py` entrypoints and `compile_all.sh` discover the new
module automatically. Ascend also supports the standard central entrypoint:

```sh
python3 src/triton/aot/ascend/compile_npu_rt.py --only batch_copy
```

With `generated/cudamatrix/triton_batch_copy.so` present, a Triton GPU build
links the batch packer and selects it by default. Explicit selection:

```sh
export KALDI_BATCH_COPY_MODE=batched
```

Use `KALDI_BATCH_COPY_MODE=baseline` for the original packing path in an A/B
comparison. CPU execution, CUDA-backend selection, double-precision Kaldi,
and builds without the optional AOT module keep their existing path.
Existing binaries must be rebuilt to incorporate the source change.

## Implementation

- Each device launch copies at most 128 independent, strided FP32 matrices.
  Larger tables are split into launches of at most 128 descriptors.
- Feature and iVector packing remain separate; partial-batch padding remains
  zero-filled by Kaldi. Model outputs and all other operators are unchanged.
- MLU/MUSA/NPU preserve device-residency dirty flags and use the actual
  per-thread computation stream under the existing dispatch mutex.
- NVIDIA keeps its pinned descriptor ring with completion events. NPU and
  the other accelerators use immutable descriptor tables so asynchronous
  readers never observe a table overwritten by a later submission.
- Immutable descriptor storage is bounded to 4096 tables per thread, at
  most 32 MiB. Reaching the bound logs a warning and falls back to the
  existing per-matrix copy ABI; no fallback occurred in the recorded runs.
- Ascend retains the verified 16x16 access pattern and audited logical-task
  mapping. Other platforms retain their verified flat 256-element kernel.

## Functional checks

Use identical FP32 inputs for the original and batched paths. Check ordering, valid frame counts, padding, i-vector placement and host-visible outputs. Verify both the enabled and fallback configurations. See the [validation guide](../../docs/testing-guide.en.md).
