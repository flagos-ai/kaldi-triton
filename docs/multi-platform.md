# Kaldi Triton 多平台构建指南

[English](multi-platform.en.md) · [项目首页](../README.md) · [功能验证](testing-guide.md)

本文面向 Linux 上的源码构建。先在目标设备上编译 Triton 算子，再构建 Kaldi 共享库和程序。只想运行 CPU recipe 时，可直接按 [Kaldi 安装说明](../INSTALL) 构建并运行 [YesNo](testing-guide.md#kaldi-recipes)。

## 1. 选择平台和工作目录

每个平台使用一份干净的源码副本和独立的 Python 环境。更换设备架构、SDK 或后端时不要沿用另一份构建的 `src/kaldi.mk`、目标文件或 `src/triton/generated/`。以下命令假定从仓库根目录开始，按顺序在同一个 Bash 会话执行。示例默认选择 NVIDIA，其他平台只需修改第一行。

```bash
export PLATFORM=nvidia
export KALDI_ROOT="$PWD"
export KALDI_KERNEL_BACKEND=triton
export JOBS=4
test -x "$KALDI_ROOT/src/configure"
bash src/triton/tools/get_version.sh
```

先用厂商提供的环境脚本加载 SDK，再激活匹配的 Python 环境。用容器时，先确认容器内能访问宿主机驱动和设备。下表的目录变量应指向目标机上实际安装的位置。各平台实测的 PyTorch 和 Triton 版本见[环境表](../README.md#功能测试环境)。

| `PLATFORM` | SDK 与设备检查 | 配置要点 |
|---|---|---|
| `nvidia` | CUDA Toolkit，`nvidia-smi`、`nvcc --version` | 设置 `CUDA_HOME`。AOT 默认探测设备架构。H20 的架构与镜像名里的 A40 不同。 |
| `ascend` | CANN，`npu-smi info`，`torch_npu` | 加载 CANN 的 `set_env.sh`，检查 `ASCEND_HOME_PATH` 或 `ASCEND_TOOLKIT_HOME`。使用适配昇腾的 Triton。 |
| `cambricon` | Neuware，`cnmon`，`torch_mlu` | 设置 `NEUWARE_HOME`，检查 `include/`、`lib64/` 和 MLU Triton 编译工具。 |
| `hygon` | DTK/HIP，`hipcc --version`、`hipconfig -v` | 设置 `DTKROOT` 或 `ROCM_PATH`。BW1000 示例使用 `gfx936`，其他型号先确认目标架构。 |
| `mtt` | MUSA，`mthreads-gmi`，`torch_musa` | 设置 `MUSA_HOME`。S5000 使用 `mp_31`，确保 `libmusa.so` 可链接。可用 `MUSA_DRIVER_LIB` 指定驱动库目录。 |
| `t-head` | PPU SDK，`ppu-smi` | 设置 `T_HEAD_CUDA_PATH` 指向 PPU 的 CUDA 兼容 SDK。ZW810E 使用 `sm_80`，显式选择 `t-head`。 |

寒武纪 kernel 测试启动器设置 `PYTHONNOUSERSITE=1`。请在所选虚拟环境或容器中安装 NumPy 等依赖，避免只装在用户目录中。用 `python3 -s -c "import numpy"` 检查该解释器是否能找到 NumPy。

海光与平头哥的 PyTorch 也可能通过 `torch.cuda` 暴露设备。以下检查会在所选后端分配一个小张量，确认当前解释器能够访问设备。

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

## 2. 准备依赖

需要 C/C++ 编译器、GNU Make、Python 3.10、NumPy、PyYAML 和与 SDK 配套的 PyTorch、Triton。编译 OpenBLAS 还需要 gfortran。按 [tools/Makefile](../tools/Makefile) 和 [依赖检查脚本](../tools/extras/check_dependencies.sh) 的提示安装缺失工具。语音 recipe 还可能需要 SoX、FLAC、SCTK 或其他专用工具。

已有 OpenFst 与 OpenBLAS 时，直接设置 `FST_ROOT` 和 `OPENBLAS_ROOT` 指向安装前缀。否则可在**新副本**中执行下列命令。安装脚本可能下载依赖、清理同名构建目录。使用本地归档时，先把 `DOWNLOAD_DIR` 设为源码树外的绝对目录。OpenFst 1.8.4、OpenBLAS 0.3.13 是仓库工具使用的版本。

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

NVIDIA 和平头哥构建需要 CUB，摩尔线程兼容头也使用该目录。若运行包含 `online/online-feat-test` 的官方单测，请从 `tools/` 内安装 PortAudio，使补丁路径能正确解析。仅在需要时执行相应命令。

```bash
make -C tools cub
(cd tools && bash extras/install_portaudio.sh)
```

## 3. 配置 Kaldi

以下配置使用 [src/configure](../src/configure) 支持的参数。用 `--shared` 生成测试框架所需的 Kaldi 动态库。若外部 OpenFst 安装不含可读取版本的 Makefile，在公共参数中增加与实际安装一致的 `--fst-version=1.8.4`。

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

任一步骤失败时先解决报错。检查生成的配置是否匹配目标设备，特别是海光使用 `--use-rocm`，平头哥同时启用 CUDA 兼容编译与 HGGC。

## 4. 生成并链接 AOT 产物

从仓库根目录调用 [compile_all.sh](../src/triton/compile_all.sh)。已激活 Python 环境时，传入当前解释器即可。若使用 `--venv`，确保目录包含 `bin/activate`。显式传入平台可避免兼容设备被自动识别为 NVIDIA。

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

昇腾由 `compile_npu_rt.py` 统一构建。寒武纪和海光检查对应平台脚本输出的动态库。NVIDIA、平头哥和摩尔线程的部分模块只生成 `.cc` 与 `.h`。在干净的工作区中，以下命令按[注册表](../src/triton/tests/kernel-test/kernel-test-script/builders/aot_registry.py)查找全量清单中的目标，复用仓库的[链接逻辑](../src/triton/tests/kernel-test/kernel-test-script/builders/invoke_aot.py)补齐动态库。这段代码使用当前版本的内部构建接口，升级后请核对函数签名。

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

## 5. 构建 Kaldi 并检查链接

[构建规则](../src/makefiles/triton_cudamatrix.mk)在 Make 读取时检查已存在的 AOT 库。先确认 `reduction` 和 `softmax` 生成成功。部分平台还会检查其他模块的 manifest。海光使用 OpenFst 1.8.4 时，通过 Make 的 `ROCM_USEROCTX` 将配置中的版本号传给 C++ 与 HIP 编译器，避免误选旧版头文件。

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

检查 `ldd` 输出中是否有 `not found`，确认 SDK 和算子库来自当前环境。NVIDIA 完整 kernel 测试还需要 `cudafeat`、`cudadecoder` 和 `chain` 的 Kaldi 共享库。需要额外的在线解码或 SGMM2 工具时，准备 PortAudio 后再执行 `make -C src ext`。海光继续使用相同的 Make 参数。

## 6. 切换后端与排错

- **NVIDIA 原生 CUDA 对照**。另用一份源码执行相同的 CUDA 配置，设置 `export KALDI_KERNEL_BACKEND=cuda`，跳过 Triton AOT 步骤，执行 `make -C src depend` 和 `make -C src -j"$JOBS" all`。仅切换已编译程序的环境变量无法补上编译时缺失的入口。
- **找不到头文件或库**。核对 `src/kaldi.mk` 的 SDK、OpenFst 和 OpenBLAS 路径。若出现 `fst/types.h` 缺失，请同时核对 `OPENFSTVER` 与编译命令里的 `OPENFST_VER`。
- **加载旧产物**。检查当前平台、驱动库、生成文件和 Kaldi 库的来源。重新生成 AOT 后若公共库过旧，在同一构建环境重编所需模块。使用驱动实际提供的动态库运行程序。
- **核对后端**。部分 FP32 路径可以使用厂商库，详见[原生推理分支](../src/triton/aot/NATIVE_INFERENCE.md)。要确认某个算子实际执行，请结合调度测试、设备日志和数值结果。

构建通过后继续阅读[功能验证指南](testing-guide.md)。
