# Kaldi Triton functional validation

[简体中文](testing-guide.md) · [Build guide](multi-platform.en.md) · [Results](../README_EN.md#functional-test-results)

Start with section 1 to check the installation. Run sections 2–4 in order to validate device execution. Section 5 requires a corpus and model. For the native Kaldi workflow, go to [official recipes](#kaldi-recipes).

## 1. Inspect the test plan

Start at the root of the [configured checkout](multi-platform.en.md). Keep the build environment active and use the same Bash session. The default platform is `nvidia`. Other keys are `ascend`, `cambricon`, `hygon`, `mtt` and `t-head`.

```bash
export KALDI_ROOT="$PWD"
export PLATFORM="${PLATFORM:-nvidia}"
export KALDI_KERNEL_BACKEND=triton
export JOBS="${JOBS:-4}"
T="$KALDI_ROOT/src/triton/tests"
K="$T/kernel-test"
OUT="$T/output/$PLATFORM"
FULL="$K/kernel-test-case/kernel-test.yaml"
python3 "$K/run-kernel-test.py" --platform "$PLATFORM" --manifest "$FULL" --list-cases
python3 "$T/unit-test/run-unit-test.py" --help
python3 "$T/asr-test/run-asr-test.py" --platform "$PLATFORM" --backend triton --suite chinese-smoke --list
```

The full manifest lists 27 kernel cases and `smoke.yaml` lists 12. Listing cases and using `--dry-run` only establish the plan. Verify device visibility, the Python interpreter and `src/kaldi.mk` before running on hardware.

## 2. Kernel checks

Start with one module to check compilation and loading. Then replay the full [CUDA reference data](../src/triton/tests/kernel-test/cuda-baseline/) without a module filter.

```bash
python3 "$K/run-kernel-test.py" --platform "$PLATFORM" --manifest "$FULL" \
  --module reduction --out-dir "$OUT/focused" --force-rebuild
python3 "$K/run-kernel-test.py" --platform "$PLATFORM" --manifest "$FULL" \
  --out-dir "$T/output" --force-rebuild
```

Inspect `kernel-summary.json`, `kernel-report.md` and `build/artifacts.json` in the run directory. Check execution counts, assertions, tolerances and library paths. Distinguish unsupported data types, skipped cases and load failures. For missing public libraries on NVIDIA, run `make -C src -j"$JOBS" cudamatrix chain cudafeat cudadecoder` in the build environment.

## 3. Dispatch checks

These tests exercise the platform entry points, memory layout, C ABI and device outputs. The default is the full suite. Append `--module reduction` to narrow the scope. NVIDIA uses the active interpreter. Other launchers accept an explicit path.

```bash
dispatch="$T/platform-test/$PLATFORM/dispatch-test/dispatch-test-launch.py"
args=()
if [[ "$PLATFORM" != nvidia ]]; then
  args+=(--python-executable "$(command -v python3)")
fi
python3 "$dispatch" "${args[@]}"
```

Follow the launcher output to `dispatch-test-result/`. Check whether the denominator counts individual checks or modules. For a numerical mismatch, record the input, module, maximum error and build details. Reproduce the failing module before rerunning the suite. For asynchronous calls, wait for the correct stream before reading results.

## 4. Native Kaldi unit tests

The [runner](../src/triton/tests/unit-test/run-unit-test.py) selects modules from its [manifest](../src/triton/tests/unit-test/unit-test-manifest/kaldi-official-make-test.json) and discovers tests through Makefile `TESTFILES`. Inspect the plan for `cudamatrix`, then run the full backend suite.

```bash
python3 "$T/unit-test/run-unit-test.py" --platform "$PLATFORM" --backend triton \
  --src-root "$KALDI_ROOT/src" --module cudamatrix --list
python3 "$T/unit-test/run-unit-test.py" --platform "$PLATFORM" --backend triton \
  --src-root "$KALDI_ROOT/src" --force-rebuild --make-jobs "$JOBS" \
  --output-root "$OUT/unit-test"
```

On NVIDIA only, run the following comparison from a separate native CUDA build.

```bash
KALDI_KERNEL_BACKEND=cuda python3 src/triton/tests/unit-test/run-unit-test.py \
  --platform nvidia --backend cuda --src-root "$PWD/src" --force-rebuild \
  --make-jobs 4 --output-root "$PWD/src/triton/tests/output/nvidia/unit-cuda"
```

In `summary.json` and `report.md`, check the backend, passes, failures, skips, build failures and fallback counts. Classify `fstext/lattice-utils-test` as `known_failed` only if the test identity, environment and assertion match the [known issues](../src/triton/tests/unit-test/whitelist.yaml). Keep the assertion unchanged and exclude known failures from passes.

## 5. Chinese ASR inference

`chinese-smoke` uses the AISHELL TDNN model for AISHELL-1 and KeSpeech Mandarin. Both use character error rate (CER).

- Edit a copy of the [ASR manifest](../src/triton/tests/asr-test/asr-test-case/asr-test-manifest.json) outside the checkout. Set `models.aishell_s5_tdnn.bundle_dir` and its fallback paths. Check all `required_paths`, including the configuration, model, tree, HCLG graph, vocabulary and i-vector extractor.
- Set `ASR_ROOT` to the absolute resource directory and `ASR_MANIFEST` to the absolute path of your JSON copy. The data root option does not rewrite absolute model paths.
- Prepare the authorized corpora and model. Ensure that the files and pipes in `wav.scp` work in the decoding environment. The [runner](../src/triton/tests/asr-test/asr-test-framework/core/runner.py) checks for both export scripts under `tools/` in the resource directory. Copy the [bundled tools](../src/triton/tests/asr-test/asr-test-framework/tools/) into your writable resource directory. LMDB export also requires the Python package `lmdb`. If these resources are unavailable, try the official recipe below.

```bash
mkdir -p "${ASR_ROOT:?}/tools"
cp -n "$T/asr-test/asr-test-framework/tools/"export_{lmdb,aishell_csv}_to_kaldi_data.py "$ASR_ROOT/tools/"
```

Return to the Triton checkout and the environment from section 1. Inspect the plan, prepare data, then decode with a single job to verify device selection. Resolve any preparation errors first.

```bash
(
  set -e
  cd "$KALDI_ROOT"
  asr=(python3 "$T/asr-test/run-asr-test.py" --platform "$PLATFORM" --backend triton
       --suite chinese-smoke --kaldi-root "$KALDI_ROOT" --resource-root "${ASR_ROOT:?}"
       --manifest "${ASR_MANIFEST:?}" --nj 1)
  "${asr[@]}" --dry-run
  "${asr[@]}" --prepare-data-only --output-root "$OUT/asr-prepare"
  "${asr[@]}" --output-root "$OUT/asr-test"
)
```

Check the dataset, backend, decoded utterance count and CER in `summary.json`, `report.md` and `artifacts/`. Data preparation, limited utterance subsets and Vosk smoke runs have different scopes. For `--backend both`, confirm that both backends ran. The adapter accepts comparable error rates when `Triton ≤ CUDA × 1.05`. Single-backend completion alone cannot establish parity.

## Kaldi recipes

Integration tests use [official Kaldi scripts](../egs/). Review each `run.sh` for data paths, job commands, required programs and stage options. Use a fresh checkout for YesNo. Its script deletes the recipe's `data/`, `exp/` and `mfcc/` directories and attempts to download the corpus if missing.

```bash
(
  cd "$KALDI_ROOT/egs/yesno/s5" || exit 1
  . ./path.sh
  bash run.sh
)
```

YesNo trains and decodes on the CPU. Check the final WER and `exp/mono0a/decode_test_yesno/`. See the [19 recipes and metrics](../src/triton/PROGRESS_RECIPE_TEST_ALL.md) for other tasks. When reusing a model, keep the original decoding and scoring parameters and record which stages were reused.

## Record the results

Record the revision, device, software versions, commands, input scope, backend, counts, skip reasons and error rates. Distinguish a single full run from results consolidated across retests. Keep outputs in [ignored directories](../src/triton/tests/platform-test/ARTIFACTS.md) or external storage. Remove local paths and identifiers before sharing reports.
