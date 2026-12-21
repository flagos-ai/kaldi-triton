# Kaldi Triton for multiple accelerator platforms

> The iFLYTEK Audio Project Team adapted this document for Kaldi Triton in 2026. See the [original Kaldi README](README_UPSTREAM.md).

[简体中文](README.md) | English · [Build guide](docs/multi-platform.en.md) · [Functional validation](docs/testing-guide.en.md) · [Architecture](src/triton/README.md)

Kaldi Triton brings the [Kaldi Speech Recognition Toolkit](https://github.com/kaldi-asr/kaldi) to NVIDIA, Huawei Ascend, Cambricon, Hygon, Moore Threads and Alibaba T-Head accelerators. All six platforms share Triton kernel source code. Each platform compiles that source ahead of time (AOT) and exposes the resulting kernels to Kaldi through its dispatch layer.

The port aims to preserve Kaldi's command-line tools, C++ API and ABI, `egs/*` recipe layout, model formats and scoring conventions. Tests range from numerical checks on individual kernels to decoding and scoring with Kaldi recipes.

This release is `kaldi-triton-1.0.0`.

## Porting and validation team

The **iFLYTEK Audio Project Team** (科大讯飞音频国产化项目组) maintains this port. The team implements Kaldi's CUDA kernels in Triton, adapts AOT compilation to each platform and integrates the resulting kernels with Kaldi through C and C++ launchers, the C ABI and device runtimes.

On each target platform, the team validates builds, operators, Kaldi modules and recipes. It compares numerical results, behavior, library dependencies and end-to-end scores with native CUDA and CPU baselines. Upstream Kaldi retains its original copyright notices.

## Upstream project and versions

- [kaldi-asr/kaldi](https://github.com/kaldi-asr/kaldi) is the upstream project.
- `src/.version` specifies Kaldi `5.5`. [`src/triton/tools/get_version.sh`](src/triton/tools/get_version.sh) computes the Git-derived version.
- [`src/triton/VERSION`](src/triton/VERSION) specifies the port's release identifier, `kaldi-triton-1.0.0`.
- [Original upstream README](README_UPSTREAM.md)
- [License and copyright notices](COPYING)

Run `bash src/triton/tools/get_version.sh` to see the release identifier, Kaldi version, Git commit and build version. The following example shows selected fields. The derived version depends on the checked-out commit and the Git history available locally.

```text
RELEASE_VERSION=kaldi-triton-1.0.0
KALDI_BASE_VERSION=5.5.223
BUILD_VERSION=kaldi-triton-1.0.0+kaldi.5.5.223.gee873
```

## Why port Kaldi's GPU kernels?

Kaldi's GPU code uses CUDA-specific device pointers, C++ data layouts, dynamic shared memory and vendor libraries. Maintaining separate implementations on each platform would make it harder to keep numerical behavior consistent. A successful program exit also tells us little about which kernels ran.

Kaldi Triton separates the shared computation from platform-specific compilation and launch code. Manifests identify the artifacts Kaldi loads. Tests check both the output and the execution path.

## Porting strategy

### 1. Share kernel implementations

The platforms use the Triton source in `src/triton/kernels/`. AOT compilers, C and C++ launchers, runtime adapters, manifests and platform tests handle hardware differences.

The port preserves function signatures, argument order, data types, strides, grid dimensions, boundary handling, synchronization and stream semantics. Tests compare outputs with CPU or CUDA references within the specified tolerances. Platform reports document unsupported types and pointer layouts.

### 2. Integrate and validate each module

1. Implement the shared Triton JIT kernel in `src/triton/kernels/<subsystem>/`.
2. Compile it with `src/triton/aot/<platform>/` to produce PTX, cubin, HSACO, mubin, MLU objects or the target platform's equivalent.
3. Expose a stable entry point to Kaldi through a C or C++ wrapper or the C ABI.
4. Record kernels, entry points, generated files, dynamic shared memory requirements and the primary artifact in a manifest.
5. Add Triton dispatch to the original Kaldi module and retain the native CUDA and CPU baselines.
6. Run `kernel-test` to compare numerical results and boundary cases with the reference.
7. Run `dispatch-test` to verify the ABI and check that the intended build artifacts load through the dispatch path.
8. Run `agent-isolation-test` to check that independent builds, caches and manifests stay separate.
9. Run Kaldi unit tests and the relevant stages of the official recipes.
10. Check runtime markers and library dependencies to confirm that the intended device path ran.

### 3. Keep backend selection explicit

- Select Triton through the build and runtime configuration. Keep native CUDA and CPU implementations available for comparison.
- Use `backend=triton` across accelerators. The `platform` and runtime device identify the hardware.
- Keep platform-specific logic in adapters so the shared runner, baseline comparisons, kernel cases and Kaldi application code remain portable.
- Record the source, toolchain, platform and manifest for each AOT build.
- Exclude run outputs, models, weights, datasets, and temporary shared libraries from source releases.

### 4. Criteria for platform support

For each module and platform, the following checks apply where relevant.

- The environment, device and toolchain checks pass.
- Triton JIT and AOT compilation succeed.
- Kernel tests or equivalent direct numerical checks pass.
- Dispatch tests confirm that Kaldi loads artifacts built for the target platform.
- Build isolation tests pass, or the platform report explains why they do not apply.
- System-level unit and integration tests pass, with reasons recorded for any skips.
- Runtime markers and device logs confirm that the selected backend ran without an unexpected CPU fallback.
- Each applicable recipe meets its acceptance criteria for decoding, scoring, data processing or training example generation against its reference.

## Coverage

### Kernels and modules

The port covers four Kaldi GPU subsystems.

| Subsystem | Representative modules |
|---|---|
| `cudamatrix` | Elementwise operations, row and column operations, reductions, softmax, copies, training, sparse and indexed operations, LSTM, compression and gradients |
| `cudafeat` | Spectral features, cepstral mean and variance normalization (CMVN), i-vectors and their batched variants |
| `chain` | Chain HMM, supervision and related matrix operations |
| `cudadecoder` | Batched nnet3 and CUDA decoder kernels for lanes, state, hash maps and beam search |

The NVIDIA inventory records Triton JIT, AOT and dispatch integration for **183/183** entries, including 179 Kaldi CUDA kernels and 4 `fused_ops` kernels. Reference counts and acceptance criteria vary with the AOT ABI, data types, available tests and compiler backend.

### Test environments

The table lists the devices and software recorded in the 2026-12-15 functional test reports. Image names identify the builds used for testing. NVIDIA used H20 GPUs with an image whose name contains `a40`.

| Device | Image and tag | PyTorch and extensions | Triton | Runtime |
|---|---|---|---|---|
| NVIDIA H20 | `triton-nvidia-a40-py310:v1.0.0-amd64` | `2.4.1+cu124` | `3.0.0` | CUDA |
| Huawei Ascend 910B3 | `triton-ascend-910b-py310:v1.0.1-arm64` | `2.5.1` + `torch_npu 2.5.1` | `3.2.0` | CANN / ACL |
| Hygon BW1000 | `triton-hygon-bw1000-py310:v1.0.0-amd64` | `2.5.1` | `3.0.0` | DTK / HIP |
| Cambricon MLU590-M9 | `triton-cambricon-mlu590-py310:v1.0.1-amd` | `2.9.1+cpu` + `torch_mlu 1.30.2+torch2.9.1` | `3.2.0` | Neuware / CNRT |
| Moore Threads S5000 | `triton-mtt-s5000-py310:v1.0.0-amd64` | `2.7.1` | `3.1.0` | MUSA |
| Alibaba T-Head ZW810E | `triton-t-head-zw810e-py310:v1.0.0-amd64` | `2.6.0` | `3.2.0` | PPU SDK / HGGC |

Platform notes are available for [NVIDIA](src/triton/PROGRESS_NVIDIA.md), [Ascend](src/triton/PROGRESS_ASCEND.md), [Cambricon](src/triton/PROGRESS_CAMBRICON.md), [Hygon](src/triton/PROGRESS_HYGON.md), [Moore Threads](src/triton/PROGRESS_MTT.md) and [T-Head](src/triton/PROGRESS_T-HEAD.md).

## Test suites

| Test | Entry point or report | What it checks | Prerequisites |
|---|---|---|---|
| Kernel | `src/triton/tests/kernel-test/run-kernel-test.py` | Numerical accuracy, boundary cases, AOT compilation and baseline replay | Usually no full ASR model |
| Dispatch | `src/triton/tests/platform-test/<platform>/dispatch-test/` | Dispatch, C ABI, manifest integrity and artifact loading | Platform artifacts and test inputs |
| Build isolation | `src/triton/tests/platform-test/<platform>/agent-isolation-test/` | Independent builds, caches, manifests and staging directories | Usually no full recipe |
| Official unit tests | `src/triton/tests/unit-test/run-unit-test.py` | Kaldi's Makefile-based tests and fallback detection | A Kaldi build |
| ASR | [`run-asr-test.py`](src/triton/tests/asr-test/run-asr-test.py) | Inference and scoring on AISHELL-1 and KeSpeech Mandarin | Prepared models and corpora |
| Recipe integration | [Official Kaldi recipe entry points](#official-kaldi-recipe-entry-points) | Decoding, scoring and generated training examples | Recipe-specific data or previously prepared inputs |

## Building and running Kaldi Triton

For an accelerator build, follow the [multi-platform build guide](docs/multi-platform.en.md) in a fresh checkout to select the SDK, configure Kaldi and build the AOT libraries. Then use the [validation guide](docs/testing-guide.en.md) for kernel, dispatch, unit and ASR tests.

For a CPU build, follow [INSTALL](INSTALL) to prepare the compiler and math libraries. The following commands build and test native Kaldi.

```bash
git clone https://github.com/ifly-audio-native/kaldi-triton.git kaldi-triton
cd kaldi-triton
make -C tools
cd src
./configure --shared
make depend
make -j"$(nproc)"
make test
cd ..
```

Store test outputs outside version control. Keep model weights, datasets, credentials and machine logs out of the source tree.

### Official Kaldi recipe entry points

Integration tests use [Kaldi's own recipes](egs/). Start a full run with `run.sh` in the recipe directory. When reusing a model, decoding graph or features, run the relevant stages with the parameters from that recipe. The following examples cover workflows in the retest matrix.

| Recipe | Official scripts and stages |
|---|---|
| [YesNo](egs/yesno/s5/run.sh) | `run.sh` prepares data, extracts features, trains a monophone model and builds the graph. It calls [`steps/decode.sh`](egs/wsj/s5/steps/decode.sh) for decoding and [`utils/best_wer.sh`](egs/wsj/s5/utils/best_wer.sh) to report the best WER. |
| [AISHELL-1](egs/aishell/s5/run.sh) | For TDNN decoding, [`local/nnet3/run_tdnn.sh`](egs/aishell/s5/local/nnet3/run_tdnn.sh) calls [`steps/nnet3/decode.sh`](egs/wsj/s5/steps/nnet3/decode.sh). |
| [AISHELL speaker verification](egs/aishell/v1/run.sh) | `ivector-plda-scoring` scores the trials and `compute-eer` calculates the EER. |
| [Mini LibriSpeech](egs/mini_librispeech/s5/run.sh) | [`steps/decode_fmllr.sh`](egs/wsj/s5/steps/decode_fmllr.sh) decodes the audio. The recipe then runs `steps/lmrescore.sh` and `steps/lmrescore_const_arpa.sh` for language model rescoring. |
| [CHiME-6 s5b Track 2](egs/chime6/s5b_track2/run.sh) | [`local/nnet3/decode.sh`](egs/chime6/s5b_track2/local/nnet3/decode.sh) runs two-stage decoding. [`local/score_for_submit.sh`](egs/chime6/s5b_track2/local/score_for_submit.sh) produces the official scores. |

To try YesNo after building Kaldi, start at the root of a fresh checkout. Save any previous results first. The script clears `data/`, `exp/` and `mfcc/` in the recipe directory and downloads the corpus if `waves_yesno/` is missing.

```bash
(
  cd egs/yesno/s5 || exit 1
  . ./path.sh
  bash run.sh
)
```

YesNo exercises the CPU-based GMM pipeline. Use dispatch results and device logs to verify accelerator execution.

## Functional test results

### Cross-platform results as of 2026-12-17

The table summarizes the latest result for each check across six platforms. The tested builds share base revision `ee873e8` and include platform-specific local changes.

**All six platforms passed the functional checks overall.** Each platform passed 27 kernel cases covering 432 assertions and both datasets in the `chinese-smoke` inference suite.

| Triton device | Kernel | Dispatch | Kaldi unit tests | Known failures | AISHELL-1 CER (%) | KeSpeech Mandarin CER (%) | Overall |
|---|---:|---:|---:|---:|---:|---:|---|
| NVIDIA H20 | 27/27 | 1234/1234 checks | 128/129 | 1 | 8.68 | 37.29 | **PASS** |
| Huawei Ascend 910B3 | 27/27 | 1301/1301 checks | 129/129 | 0 | 8.69 | 36.91 | **PASS** |
| Hygon BW1000 | 27/27 | 27/27 modules | 128/129 | 1 | 8.71 | 36.99 | **PASS** |
| Cambricon MLU590-M9 | 27/27 | 27/27 modules | 128/129 | 1 | 8.69 | 36.96 | **PASS** |
| Moore Threads S5000 | 27/27 | 27/27 modules | 128/129 | 1 | 8.70 | 37.00 | **PASS** |
| Alibaba T-Head ZW810E | 27/27 | 27/27 modules | 128/129 | 1 | 8.69 | 36.96 | **PASS** |

- Counts show passes over the total. NVIDIA and Ascend count individual dispatch checks. The other four reports count modules.
- All known failures in the table were in `fstext/lattice-utils-test` and are excluded from the pass counts. The original comparison checked only total path cost and could overlook differences in graph and acoustic costs when totals were equal.
- The native CUDA run on H20 passed 128/129 unit tests with the same known failure. Its CER was 8.69% on AISHELL-1 and 37.04% on KeSpeech Mandarin.
- The [recipe comparison](#comparison-with-cuda) below comes from a separate set of runs. Compare scores within each table because the decoding and scoring conditions can differ.

**Targeted retest on 2026-12-21** — After the weight comparison fix, CUDA and Triton on NVIDIA A800 each passed all seven tests covering lattice weights and path selection, including `fstext/lattice-utils-test`. The table above retains the original December 17 results.

### Recipe retests (results compiled on 2026-12-17)

We retested **19 Kaldi recipes** on 6 hardware platforms. Each comparison includes native CUDA on NVIDIA as the baseline and Triton on all 6 platforms. Across dataset splits, decoding configurations and metrics, the 31 results cover 27 word error rates (WER), 2 character error rates (CER), 1 speaker verification equal error rate (EER) and 1 training example file comparison.

- All 7 configurations recorded **8.72%** CER on the AISHELL-1 test set and **61.24%** WER on the CHiME-5 evaluation set.
- Hygon showed the largest increase on the CHiME-6 `s5_track2` development set. WER rose from 82.38% on CUDA to 84.51% on Hygon, a difference of **2.13 percentage points** or **2.59%** relative to CUDA.
- For `egs/cifar/v1`, the generated **egs files matched** across all 7 configurations. This test compares training examples and has no error rate.

#### Comparison with CUDA

Lower error rates are better. Each row classifies 30 measurements as equal to, lower than or higher than the CUDA baseline at the precision recorded in the test data. A single recipe can contribute several measurements. For example, `mini_librispeech/s5` contributes one WER for each of three language models.

| Triton platform | Equal | Lower | Higher | Metric with the largest increase | Increase (percentage points) |
| --- | ---: | ---: | ---: | --- | ---: |
| NVIDIA | 23 | 4 | 3 | `chime6/s5b_track2` eval WER | +0.71 |
| Ascend | 20 | 6 | 4 | `chime6/s5_track2` eval WER | +0.82 |
| Cambricon | 17 | 9 | 4 | `chime6/s5b_track2` eval WER | +0.62 |
| Hygon | 18 | 8 | 4 | `chime6/s5_track2` dev WER | +2.13 |
| Moore Threads | 16 | 12 | 2 | `chime6/s5_track2` eval WER | +0.23 |
| T-Head | 17 | 11 | 2 | `chime6/s5_track1` eval WER, `sprakbanken/s5` test WER | +0.01 |

#### Error rates by recipe (%)

Recipe paths are relative to [`egs/`](egs/). The first numeric column gives the native CUDA baseline on NVIDIA. The remaining six columns report Triton results. Compare values within a row for the same dataset and decoding configuration.

**Speech recognition, speaker verification and handwriting recognition**

| Recipe | Metric | NVIDIA CUDA | NVIDIA Triton | Ascend | Cambricon | Hygon | Moore Threads | T-Head |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `aishell/s5` | test CER | 8.72 | 8.72 | 8.72 | 8.72 | 8.72 | 8.72 | 8.72 |
| `aishell/s5` | test WER | 17.70 | 17.70 | 17.70 | 17.69 | 17.70 | 17.70 | 17.70 |
| `aishell/v1` | EER | 0.1827 | 0.1827 | 0.1827 | 0.1686 | 0.1546 | 0.154581 | 0.154581 |
| `an4/s5` | test tri3 WER | 5.95 | 5.95 | 4.14 | 4.27 | 4.14 | 5.95 | 5.56 |
| `casia_hwdb/v1` | test WER | 25.58 | 25.58 | 25.58 | 25.58 | 25.57 | 25.58 | 25.58 |
| `casia_hwdb/v1` | test CER | 3.40 | 3.40 | 3.40 | 3.40 | 3.40 | 3.40 | 3.40 |
| `iban/s5` | dev WER | 17.45 | 17.45 | 17.45 | 17.45 | 17.39 | 17.45 | 17.45 |
| `mgb2_arabic/s5` | test WER | 1951.74 | 1951.74 | 1951.74 | 1951.74 | 1951.74 | 1951.74 | 1951.74 |
| `mini_librispeech/s5` | tgsmall WER | 17.43 | 17.43 | 17.43 | 17.43 | 17.43 | 17.07 | 17.13 |
| `mini_librispeech/s5` | tgmed WER | 15.76 | 15.76 | 15.76 | 15.76 | 15.76 | 15.49 | 15.33 |
| `mini_librispeech/s5` | tglarge WER | 13.07 | 13.07 | 13.07 | 13.07 | 13.07 | 13.01 | 12.89 |
| `spanish_dimex100/s5` | test WER | 7.89 | 7.89 | 7.89 | 7.89 | 7.89 | 7.89 | 7.89 |
| `sprakbanken/s5` | dev WER | 26.80 | 26.80 | 26.80 | 26.79 | 26.80 | 26.70 | 26.80 |
| `sprakbanken/s5` | test WER | 25.53 | 25.53 | 25.54 | 25.54 | 25.54 | 25.10 | 25.54 |
| `thchs30/s5` | test word WER | 23.50 | 23.50 | 23.50 | 23.50 | 23.50 | 23.70 | 23.50 |
| `thchs30/s5` | test phone WER | 10.30 | 10.30 | 10.30 | 10.30 | 10.32 | 10.24 | 10.30 |
| `voxforge/online_demo` | Sample WER | 6.83 | 6.83 | 6.83 | 6.83 | 6.83 | 6.83 | 6.83 |
| `yesno/s5` | test WER | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

The EER for `aishell/v1` retains the precision of the source data. All 7 configurations report 1951.74% WER for `mgb2_arabic/s5`. The [historical test report](src/triton/PROGRESS_RECIPE_TEST_ALL.md) records the same value for a cross-corpus test. The retest data does not specify how text was normalized. Use this row only to check agreement between platforms. It cannot establish recognition quality on the standard MGB2 test set.

**CHiME far-field speech recognition**

`dev` denotes the development set and `eval` the evaluation set. Separate rows for each version and track allow comparisons across platforms for the same pipeline.

| Recipe | Metric | NVIDIA CUDA | NVIDIA Triton | Ascend | Cambricon | Hygon | Moore Threads | T-Head |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `chime5/s5b` | dev WER | 69.66 | 69.66 | 69.65 | 69.66 | 69.66 | 69.66 | 69.66 |
| `chime5/s5b` | eval WER | 61.24 | 61.24 | 61.24 | 61.24 | 61.24 | 61.24 | 61.24 |
| `chime6/s5_track1` | dev WER | 70.10 | 70.08 | 70.07 | 70.08 | 70.07 | 70.08 | 70.07 |
| `chime6/s5_track1` | eval WER | 62.06 | 62.06 | 62.06 | 62.07 | 62.06 | 62.06 | 62.07 |
| `chime6/s5_track2` | dev WER | 82.38 | 82.26 | 82.05 | 81.52 | 84.51 | 82.29 | 80.94 |
| `chime6/s5_track2` | eval WER | 76.06 | 76.41 | 76.88 | 75.80 | 77.23 | 76.29 | 75.87 |
| `chime6/s5b_track1` | dev WER | 46.87 | 46.86 | 46.86 | 46.86 | 46.85 | 46.86 | 46.86 |
| `chime6/s5b_track1` | eval WER | 49.41 | 49.37 | 49.37 | 49.37 | 49.36 | 49.32 | 49.37 |
| `chime6/s5b_track2` | dev WER | 71.26 | 71.82 | 71.80 | 71.80 | 71.25 | 71.25 | 71.25 |
| `chime6/s5b_track2` | eval WER | 69.86 | 70.57 | 70.48 | 70.48 | 69.86 | 69.86 | 69.86 |
| `chime6/s5c_track2` | dev WER | 79.03 | 79.03 | 79.03 | 79.03 | 79.03 | 79.03 | 79.03 |
| `chime6/s5c_track2` | eval WER | 61.46 | 61.46 | 61.46 | 61.46 | 61.46 | 61.46 | 61.46 |

<details>
<summary>Relative change in error rate vs. CUDA (%, showing the 21 measurements that differ)</summary>

Relative change = (platform error rate − CUDA error rate) ÷ CUDA error rate × 100%. Positive values indicate higher error rates and negative values indicate lower ones. The remaining 9 measurements matched CUDA on every platform. For `yesno/s5`, the CUDA error rate was zero, so only absolute values are compared.

| Recipe | Metric | NVIDIA Triton | Ascend | Cambricon | Hygon | Moore Threads | T-Head |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `aishell/s5` | test WER | 0.00 | 0.00 | -0.06 | 0.00 | 0.00 | 0.00 |
| `aishell/v1` | EER | 0.00 | 0.00 | -7.72 | -15.38 | -15.39 | -15.39 |
| `an4/s5` | test tri3 WER | 0.00 | -30.42 | -28.24 | -30.42 | 0.00 | -6.55 |
| `casia_hwdb/v1` | test WER | 0.00 | 0.00 | 0.00 | -0.04 | 0.00 | 0.00 |
| `chime5/s5b` | dev WER | 0.00 | -0.01 | 0.00 | 0.00 | 0.00 | 0.00 |
| `chime6/s5_track1` | dev WER | -0.03 | -0.04 | -0.03 | -0.04 | -0.03 | -0.04 |
| `chime6/s5_track1` | eval WER | 0.00 | 0.00 | +0.02 | 0.00 | 0.00 | +0.02 |
| `chime6/s5_track2` | dev WER | -0.15 | -0.40 | -1.04 | +2.59 | -0.11 | -1.75 |
| `chime6/s5_track2` | eval WER | +0.46 | +1.08 | -0.34 | +1.54 | +0.30 | -0.25 |
| `chime6/s5b_track1` | dev WER | -0.02 | -0.02 | -0.02 | -0.04 | -0.02 | -0.02 |
| `chime6/s5b_track1` | eval WER | -0.08 | -0.08 | -0.08 | -0.10 | -0.18 | -0.08 |
| `chime6/s5b_track2` | dev WER | +0.79 | +0.76 | +0.76 | -0.01 | -0.01 | -0.01 |
| `chime6/s5b_track2` | eval WER | +1.02 | +0.89 | +0.89 | 0.00 | 0.00 | 0.00 |
| `iban/s5` | dev WER | 0.00 | 0.00 | 0.00 | -0.34 | 0.00 | 0.00 |
| `mini_librispeech/s5` | tgsmall WER | 0.00 | 0.00 | 0.00 | 0.00 | -2.07 | -1.72 |
| `mini_librispeech/s5` | tgmed WER | 0.00 | 0.00 | 0.00 | 0.00 | -1.71 | -2.73 |
| `mini_librispeech/s5` | tglarge WER | 0.00 | 0.00 | 0.00 | 0.00 | -0.46 | -1.38 |
| `sprakbanken/s5` | dev WER | 0.00 | 0.00 | -0.04 | 0.00 | -0.37 | 0.00 |
| `sprakbanken/s5` | test WER | 0.00 | +0.04 | +0.04 | +0.04 | -1.68 | +0.04 |
| `thchs30/s5` | test word WER | 0.00 | 0.00 | 0.00 | 0.00 | +0.85 | 0.00 |
| `thchs30/s5` | test phone WER | 0.00 | 0.00 | 0.00 | +0.19 | -0.58 | 0.00 |

</details>

#### Scope of the retests

The results cover scores and file comparisons. Some recipes reuse models, decoding graphs or features. The matrix does not specify every stage run on each device. A matching score alone cannot establish that a particular kernel ran on an accelerator.

The [historical recipe and corpus inventory](src/triton/PROGRESS_RECIPE_TEST_ALL.md) describes the data requirements for 126 candidate recipes. The tables above cover the 19 recipes in the December retest.

## Repository layout

```text
src/triton/
  kernels/                 # Shared Triton JIT kernels
  aot/<platform>/          # AOT compilers and toolchain adapters
  generated/               # Wrappers, manifests and device artifacts
  include/                 # Public Triton headers for Kaldi
  tests/
    kernel-test/           # Numerical tests, AOT and baseline replay
    unit-test/             # Official Makefile-based Kaldi tests
    platform-test/         # Dispatch and build isolation tests
    asr-test/              # ASR evaluation framework
  PROGRESS_*.md            # Platform notes, kernel maps and corpus inventory
  VERSION                  # Kaldi Triton release identifier
  tools/get_version.sh     # Version and build information
```

## Limitations and interpretation

- The 183 entries in the NVIDIA inventory include 179 original kernels and 4 fused operators. Platforms may reuse entry points, generate several typed C ABI variants, restrict data types or implement an operation with a dispatch loop.
- Some official test manifests have no independent test for a given Triton module. Reports distinguish parent-module passes from skips. A skipped test counts as neither a pass nor a failure.
- In historical reports, `inference-only` runs reuse existing models and `score-only` runs compute scores. Both exclude full model training.
- Source releases exclude generated shared libraries, PTX, cubin, HSACO, mubin, model weights, corpora, bundles, and logs.
- Obtain platform-specific SDKs, container images and model resources separately under the applicable terms. Supply paths through environment variables or command-line options.

## Upstream and license

Kaldi Triton preserves upstream Kaldi copyright notices and license text. Read [`COPYING`](COPYING) before modifying or redistributing the code. Kaldi, OpenFst, BLAS/LAPACK, Triton, vendor SDKs and test datasets each have their own terms.

The **iFLYTEK Audio Project Team** (科大讯飞音频国产化项目组) contributed platform ports, runtime integration, tests and validation documentation. See the source file headers, [`COPYING`](COPYING) and [`README_UPSTREAM.md`](README_UPSTREAM.md) for upstream authorship and copyright information.
