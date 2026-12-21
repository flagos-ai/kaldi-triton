# NPU RT logical grid and physical launch

The caller's logical grid is not the CANN launch block count. For reviewed
independent math kernels the generator preserves the math body, adds three
runtime logical-grid arguments, and emits this explicit task schedule:

```
for task in range(physical_program_id, gx * gy * gz, physical_program_count):
    logical_x = task % gx
    logical_y = (task // gx) % gy
    logical_z = task // gx // gy
    original_math_body(logical_x, logical_y, logical_z)
```

The three logical coordinates substitute only the original `tl.program_id`
expressions. Original `tl.num_programs` expressions receive the corresponding
logical dimensions. The outer loop alone uses the physical launch dimensions.
Its count and arithmetic use int64; logical coordinates retain Triton's int32
program-ID type. The C++ wrapper supplies the original grid in the explicit
arguments and `(min(logical_tasks, device_cores), 1, 1)` in the backend launch
grid. Thus each logical ID has exactly one physical owner and one iteration.

Do not clamp an unmodified binary's grid. The sidecar and KernelInfo record
whether this explicit loop is present. Unconverted kernels keep their original
grid; a logical grid above CANN's 65535 block limit terminates with a diagnostic.
The conversion has an explicit audited module scope. State-machine decoder kernels, kernels
with early returns, dynamic program-ID axes and custom host launch layouts are
not silently converted. Future additions need an independence review and device
coverage tests before enabling conversion.

The installed triton-ascend backend's automatic blockify path repeated the
first output tile in an inplace column-scaling regression. Consequently this
generator disables that pass and does not rely on a launch-only clamp. Compiled
objects use a separate `kaldi-npu-rt-explicit-loop-v3` cache namespace to prevent
reuse of older unmapped binaries. Environment overrides are scoped and restored.

Workspace capacity remains in logical-grid space, matching the original Python
launcher, and has overflow checks. Exported math functions have a void ABI:
registration, allocation, launch and synchronization failures must never return
apparently valid output. Runtime launch/synchronization failures terminate the
process with an explicit `[npu_rt] FATAL` message and nonzero exit status.

Host tests (no NPU required):

```
python3 src/triton/aot/ascend/tests/test_npu_rt_launch.py
```

Device coverage test (rebuilds a small C ABI module and atomically counts visits
to every logical task, including 65535, 65536, 97536, 118080 and a 3D grid):

```
python3 src/triton/aot/ascend/tests/test_npu_rt_grid_coverage.py
```

The launch mapping for the 27-module runtime build also covers add_diag_vec_mat, grad_ops, training_ops, trace_diag,
indexed_ops, reduction_ext, activation_diff, batched_cmvn, batched_spectral,
batched_ivector and batched_nnet3. Their kernels write disjoint output tiles
or use atomic reductions; they do not spin on another program's progress.
For channel-indexed state, the existing caller contract requires distinct
active channels per lane/batch slot. The per-task sequential frame scan stays
inside the task loop. Caller initialization of reduction outputs, ABI argument
order and the existing inter-kernel stream synchronization are unchanged.
Floating-point atomic reductions may differ in summation order and use the
existing numerical tolerances rather than requiring bit-identical sums.

The following test loads the production generated C ABI libraries (not the
transformed Python launcher as its numerical oracle). Each of the 11 modules
runs more than 65535 logical tasks. It checks complete outputs against CPU
oracles, strided padding, an atomic task counter, 3D batch indexing and CMVN
ring-buffer continuation/wraparound:

```
python3 src/triton/aot/ascend/tests/test_npu_rt_r2_grid.py /tmp/r2-grid.json
python3 src/triton/aot/ascend/tests/test_npu_rt_inplace_grid.py
```

The 30-case upstream dispatch suite is additional regression coverage. Some
cases call Python JIT wrappers; a dispatch-suite pass alone is not evidence
that the C ABI mapping is correct. Keep the native C ABI tests above.

The r2 integration also corrects two NPU-runtime spectral paths:

- Window-processing constexpr variants use the same bit order as the C++
  selector (first flag is bit 0). All 32 flag combinations are compared
  against the original JIT on identical fixtures, including inactive frames.
- The batched power-spectrum NPU lowering combines DC, interior bins and
  Nyquist into one masked vector store per tile. Mixed scalar/vector stores
  lost outputs in device regressions, including on the original unmapped
  JIT path. The dedicated lowering leaves shared kernel sources untouched,
  preserves endpoint abs() magnitude semantics and the explicit Nyquist
  input offset, and is checked against CPU oracles with strided padding,
  large finite endpoints and more than 65535 rows.

Run the isolated variant-selection test with:

```
python3 src/triton/aot/ascend/tests/test_npu_rt_spectral_flags.py
```

Rebuild the actual runtime libraries after changing the generator or headers:

```
python3 src/triton/aot/ascend/compile_npu_rt.py
```

Generated libraries carry their basename as ELF SONAME. A consumer linked
through a relative path therefore records `triton_<module>.so` in DT_NEEDED,
and resolves it via RUNPATH/LD_LIBRARY_PATH instead of the process working
directory. Rebuild the runtime libraries and relink any Kaldi libraries or
executables previously linked against artifacts without this SONAME.

Reference: [CANN 8.5 kernel launch and logical-core limits](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/850/opdevg/Ascendcopdevg/atlas_ascendc_10_00021.html).
