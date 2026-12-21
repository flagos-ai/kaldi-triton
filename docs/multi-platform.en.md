# Building Kaldi Triton on Linux

[简体中文](multi-platform.md) · [Project overview](../README_EN.md) · [Functional validation](testing-guide.en.md)

Generate device artifacts before building the Kaldi shared libraries and executables. For a CPU-only recipe, follow [INSTALL](../INSTALL) and try [YesNo](testing-guide.en.md#kaldi-recipes).

## 1. Select the target

Use a clean checkout and a dedicated Python environment for each platform. When switching SDKs, architectures or backends, start with fresh objects, `src/kaldi.mk` and `src/triton/generated/`. Start at the repository root and run the examples in order in the same Bash session. Change the first line to select a different device family.

```bash
export PLATFORM=nvidia
export KALDI_ROOT="$PWD"
export KALDI_KERNEL_BACKEND=triton
export JOBS=4
test -x "$KALDI_ROOT/src/configure"
bash src/triton/tools/get_version.sh
```

Load the vendor SDK environment, then activate its matching Python environment. In a container, check driver and device visibility first. Set SDK paths to the actual installation directories. See the [tested software versions](../README_EN.md#test-environments).

| `PLATFORM` | SDK and device checks | Configuration |
|---|---|---|
| `nvidia` | CUDA Toolkit, `nvidia-smi`, `nvcc --version` | Set `CUDA_HOME`. AOT detects the device architecture by default. Use the physical GPU architecture even when the image name mentions another GPU. |
| `ascend` | CANN, `npu-smi info`, `torch_npu` | Source CANN's `set_env.sh`. Check `ASCEND_HOME_PATH` or `ASCEND_TOOLKIT_HOME` and use the Ascend Triton distribution. |
| `cambricon` | Neuware, `cnmon`, `torch_mlu` | Check `NEUWARE_HOME`, its `include/` and `lib64/` directories, and MLU Triton compilation tools. |
| `hygon` | DTK/HIP, `hipcc --version`, `hipconfig -v` | Set `DTKROOT` or `ROCM_PATH`. The BW1000 example targets `gfx936`. Check the actual architecture for other devices. |
| `mtt` | MUSA, `mthreads-gmi`, `torch_musa` | Set `MUSA_HOME`. The S5000 targets `mp_31`. Make `libmusa.so` available to the linker and set `MUSA_DRIVER_LIB` if needed. |
| `t-head` | PPU SDK, `ppu-smi` | Set `T_HEAD_CUDA_PATH` to the PPU CUDA-compatible SDK. Select `t-head` explicitly. The ZW810E targets `sm_80`. |

The Cambricon kernel launcher sets `PYTHONNOUSERSITE=1`. Install NumPy and other dependencies in the active environment or container. Run `python3 -s -c "import numpy"` to check access without the user site directory.

Hygon and T-Head can also expose devices through `torch.cuda`. This small allocation checks whether your interpreter can reach the selected device.

```bash
python3 - <<'PY'
import importlib, os, torch, triton
platform = os.environ["PLATFORM"]
device = {"nvidia": "cuda", "hygon": "cuda", "t-head": "cuda",
          "ascend": "npu", "cambricon": "mlu", "mtt": "musa"}[platform]
if device != "cuda":
    importlib.import_module("torch_" + device)
print(torch.__version__, triton.__version__, torch.ones(1, device=device).device)
PY
```

## 2. Prepare dependencies

Use a C/C++ toolchain, GNU Make, Python 3.10, NumPy, PyYAML and SDK-compatible PyTorch and Triton builds. Building OpenBLAS requires gfortran. Check [tools/Makefile](../tools/Makefile) and the [dependency checker](../tools/extras/check_dependencies.sh). Individual recipes may also require SoX, FLAC, SCTK or other utilities.

For installed OpenFst and OpenBLAS libraries, set `FST_ROOT` and `OPENBLAS_ROOT` to their installation prefixes. Otherwise, run the following in a **fresh checkout**. Installers may download archives and remove earlier build directories. For local archives, set `DOWNLOAD_DIR` to an absolute directory outside the checkout. The bundled tools select OpenFst 1.8.4 and OpenBLAS 0.3.13.

```bash
(
  set -e
  cd "$KALDI_ROOT/tools"
  bash extras/check_dependencies.sh
  make -j"$JOBS" openfst
  bash extras/install_openblas.sh
)
export FST_ROOT="$KALDI_ROOT/tools/openfst"
export OPENBLAS_ROOT="$KALDI_ROOT/tools/OpenBLAS/install"
```

Run the applicable commands below. NVIDIA and T-Head need CUB, and MUSA compatibility headers also use this directory. Install PortAudio from inside `tools/` so its patch applies correctly before running `online/online-feat-test`.

```bash
make -C tools cub
(cd tools && bash extras/install_portaudio.sh)
```

## 3. Configure Kaldi

The following options match [src/configure](../src/configure). The tests expect a `--shared` build. If an external OpenFst installation has no Makefile containing its version, add the installed version to the common options, for example `--fst-version=1.8.4`.

```bash
(
  set -e
  cd "$KALDI_ROOT/src"
  common=(--shared --mathlib=OPENBLAS --openblas-root="${OPENBLAS_ROOT:?}" --fst-root="${FST_ROOT:?}")
  case "$PLATFORM" in
    nvidia)
      device=(--use-cuda=yes --cudatk-dir="${CUDA_HOME:?}" --cub-root="$KALDI_ROOT/tools/cub") ;;
    ascend)
      device=(--accelerator-platform=ascend --accelerator-runtime=acl) ;;
    cambricon)
      device=(--accelerator-platform=cambricon --accelerator-runtime=cnrt) ;;
    hygon)
      device=(--use-rocm --rocm-dir="${DTKROOT:-${ROCM_PATH:?}}" --rocm-targets="${HYGON_ARCH:-gfx936}") ;;
    mtt)
      device=(--accelerator-platform=mtt --accelerator-runtime=musa) ;;
    t-head)
      device=(--use-cuda=yes --cudatk-dir="${T_HEAD_CUDA_PATH:?}" --cub-root="$KALDI_ROOT/tools/cub"
              --cuda-arch=-arch=sm_80 --accelerator-platform=t-head --accelerator-runtime=hggc) ;;
    *) echo "Unknown PLATFORM: $PLATFORM" >&2; exit 2 ;;
  esac
  ./configure "${common[@]}" "${device[@]}"
  grep -E '^(ACCELERATOR_PLATFORM|ACCELERATOR_RUNTIME|CUDA|ROCM|OPENFSTVER) *=' kaldi.mk
)
```

Resolve any errors before continuing. Check the generated configuration for your device. Hygon uses `--use-rocm`. T-Head requires both CUDA-compatible compilation and HGGC.

## 4. Generate and link AOT artifacts

Run [compile_all.sh](../src/triton/compile_all.sh) from the repository root. The command passes the active interpreter explicitly. For `--venv`, supply a directory containing `bin/activate`. Specify the platform to avoid confusing CUDA-compatible devices with NVIDIA hardware.

```bash
cd "$KALDI_ROOT"
case "$PLATFORM" in
  nvidia) export CUDA_PATH="$CUDA_HOME" ;;
  t-head) export CUDA_HOME="$T_HEAD_CUDA_PATH" CUDA_PATH="$T_HEAD_CUDA_PATH" ;;
  hygon) export ROCM_PATH="${DTKROOT:-${ROCM_PATH:?}}" ;;
  mtt) export MUSA_PATH="${MUSA_HOME:?}" ;;
esac
PYTHON="$(command -v python3)" bash src/triton/compile_all.sh --platform "$PLATFORM"
```

Ascend uses `compile_npu_rt.py`. On Cambricon and Hygon, check the libraries produced by the platform scripts. Some NVIDIA, T-Head and Moore Threads scripts generate only `.cc` and `.h` files. In a fresh checkout, the following snippet resolves the full manifest through the [target registry](../src/triton/tests/kernel-test/kernel-test-script/builders/aot_registry.py) and reuses the [launcher linking code](../src/triton/tests/kernel-test/kernel-test-script/builders/invoke_aot.py). It calls an internal helper in this revision. Check its signature when upgrading.

```bash
python3 - "$PLATFORM" <<'PY'
import json, sys
from pathlib import Path
platform = sys.argv[1]
tests = Path("src/triton/tests/kernel-test")
sys.path.insert(0, str((tests / "kernel-test-script").resolve()))
from builders.aot_registry import get_module_target
from builders.invoke_aot import _build_nvidia_shared_artifact
cases = json.loads((tests / "kernel-test-case/kernel-test.yaml").read_text())["cases"]
for case in cases:
    spec = get_module_target(platform, case["id"])
    target = spec.generated_artifact_path
    if platform in {"nvidia", "t-head", "mtt"}:
        result = _build_nvidia_shared_artifact(
            script=spec.script_path, expected_artifact=target, platform=platform)
        if result["status"] == "failed":
            raise SystemExit(result["stderr"])
    if not target.is_file() or not target.stat().st_size:
        raise SystemExit(f"Missing AOT artifact: {target}")
print("Checked", len(cases), "AOT targets")
PY
```

## 5. Build Kaldi and check linkage

The [Make rules](../src/makefiles/triton_cudamatrix.mk) detect AOT libraries when Make reads them. Verify reduction and softmax before building. Some platforms also check module manifests. On Hygon with OpenFst 1.8.4, the example passes the configured version to the C++ and HIP compilers through `ROCM_USEROCTX` to select the correct headers.

```bash
(
  set -e
  test -s src/triton/generated/cudamatrix/triton_reduction.so
  test -s src/triton/generated/cudamatrix/triton_softmax.so
  opts=(-C src -j"$JOBS" KALDI_KERNEL_BACKEND=triton)
  if [[ "$PLATFORM" == hygon ]]; then
    opts+=('ROCM_USEROCTX=-DOPENFST_VER=$(OPENFSTVER)')
  fi
  make "${opts[@]}" depend
  make "${opts[@]}" all
  test -s src/cudamatrix/libkaldi-cudamatrix.so
  test -x src/nnet3bin/nnet3-latgen-faster
)
export LD_LIBRARY_PATH="$KALDI_ROOT/src/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ldd src/cudamatrix/libkaldi-cudamatrix.so
```

Check for `not found` in the `ldd` output and verify the SDK and kernel library paths. The full NVIDIA kernel suite also requires the Kaldi libraries for `cudafeat`, `cudadecoder` and `chain`. For optional online decoding and SGMM2 tools, install PortAudio and run `make -C src ext`. Retain the same Make options on Hygon.

## 6. Switch backends and troubleshoot

- **Native CUDA on NVIDIA.** In another checkout, configure for CUDA, set `export KALDI_KERNEL_BACKEND=cuda`, skip Triton AOT and run `make -C src depend` followed by `make -C src -j"$JOBS" all`. A runtime variable cannot add missing compiled entry points.
- **Missing headers or libraries.** Check the SDK, OpenFst and OpenBLAS paths in `src/kaldi.mk`. For missing `fst/types.h`, compare `OPENFSTVER` with the compiler definition of `OPENFST_VER`.
- **Stale artifacts.** Verify the target, driver libraries, generated files and Kaldi libraries. Rebuild dependent modules in the same environment after regenerating AOT artifacts. Use the actual driver libraries at runtime.
- **Backend selection.** Some FP32 operations have [native inference paths](../src/triton/aot/NATIVE_INFERENCE.md). Use dispatch tests, device logs and numerical checks to confirm execution.

Continue with [functional validation](testing-guide.en.md).
