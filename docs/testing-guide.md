# Kaldi Triton 功能验证指南

[English](testing-guide.en.md) · [构建指南](multi-platform.md) · [六平台结果](../README.md#功能测试结果)

想确认安装是否完整，先运行第 1 节。验证设备上的计算路径，依次运行第 2 至 4 节。已有语料和模型时再执行第 5 节。只需测试 Kaldi 原生流程时可直接使用[官方 recipe](#kaldi-recipes)。

## 1. 检查测试入口

在完成[构建](multi-platform.md)的仓库根目录执行。以下 Bash 命令沿用构建时的环境，默认平台为 `nvidia`，其他平台使用 `ascend`、`cambricon`、`hygon`、`mtt` 或 `t-head`。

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

全量清单含 27 个 kernel 用例。`smoke.yaml` 仅列出 12 个。列出用例和 `--dry-run` 用于核对参数，实际结果以正式运行的报告为准。硬件测试前检查设备可见性、目标平台、Python 解释器及 `src/kaldi.mk` 是否匹配。请在同一 Bash 会话中执行后续命令。

## 2. Kernel 数值验证

先用一个模块核对编译与加载，再用全量清单回放仓库中的 [CUDA 参考数据](../src/triton/tests/kernel-test/cuda-baseline/)。正式执行时去掉 `--module`。

```bash
python3 "$K/run-kernel-test.py" --platform "$PLATFORM" --manifest "$FULL" \
  --module reduction --out-dir "$OUT/focused" --force-rebuild
python3 "$K/run-kernel-test.py" --platform "$PLATFORM" --manifest "$FULL" \
  --out-dir "$T/output" --force-rebuild
```

在输出的运行目录检查 `kernel-summary.json`、`kernel-report.md` 和 `build/artifacts.json`。核对实际执行数、逐项断言、容差和加载的库。设备不支持的类型、跳过项和加载失败要分开记录。NVIDIA 若提示缺少公共库，先在构建环境执行 `make -C src -j"$JOBS" cudamatrix chain cudafeat cudadecoder`。

## 3. Dispatch 调度验证

调度测试检查平台入口、内存布局、C ABI 和设备结果。默认运行全部模块。定位问题时可追加 `--module reduction`。NVIDIA 入口使用当前 Python，其他入口可显式指定解释器。

```bash
dispatch="$T/platform-test/$PLATFORM/dispatch-test/dispatch-test-launch.py"
args=()
if [[ "$PLATFORM" != nvidia ]]; then
  args+=(--python-executable "$(command -v python3)")
fi
python3 "$dispatch" "${args[@]}"
```

从启动器输出定位 `dispatch-test-result/`。有的平台统计检查项，有的平台统计模块。对比结果前核对分母和执行范围。若设备数值不一致，保存输入、模块名、最大误差和关联的构建信息，单模块复现后再回归全量。直接调用异步设备接口时要确认读取输出前已完成流同步。

## 4. Kaldi 原生单元测试

[单元测试入口](../src/triton/tests/unit-test/run-unit-test.py) 按 [manifest](../src/triton/tests/unit-test/unit-test-manifest/kaldi-official-make-test.json) 和各模块 Makefile 的 `TESTFILES` 组织测试。先看 `cudamatrix` 测试计划，再运行完整后端。

```bash
python3 "$T/unit-test/run-unit-test.py" --platform "$PLATFORM" --backend triton \
  --src-root "$KALDI_ROOT/src" --module cudamatrix --list
python3 "$T/unit-test/run-unit-test.py" --platform "$PLATFORM" --backend triton \
  --src-root "$KALDI_ROOT/src" --force-rebuild --make-jobs "$JOBS" \
  --output-root "$OUT/unit-test"
```

NVIDIA 原生 CUDA 对照请在独立的 CUDA 构建目录执行下列命令。其他平台跳过此段。

```bash
KALDI_KERNEL_BACKEND=cuda python3 src/triton/tests/unit-test/run-unit-test.py \
  --platform nvidia --backend cuda --src-root "$PWD/src" --force-rebuild \
  --make-jobs 4 --output-root "$PWD/src/triton/tests/output/nvidia/unit-cuda"
```

检查 `summary.json` 和 `report.md` 的后端、通过、失败、跳过、编译失败及回退数量。仅当用例名、环境和断言与[已知问题](../src/triton/tests/unit-test/whitelist.yaml)匹配时，才将 `fstext/lattice-utils-test` 记作 `known_failed`。不要改变断言或将已知失败计为通过。

## 5. 使用已有模型验证中文识别

`chinese-smoke` 使用 AISHELL-1 和 KeSpeech 普通话。两者复用 AISHELL TDNN 模型，按字符错误率（CER）评分。准备以下材料。

- 在仓库外复制并编辑 [ASR 清单](../src/triton/tests/asr-test/asr-test-case/asr-test-manifest.json)。将 `models.aishell_s5_tdnn.bundle_dir` 和备用路径指向实际模型目录。按 `required_paths` 核对配置、模型、决策树、HCLG 图、词表和 i-vector 提取器。
- `ASR_ROOT` 指向资源根目录，`ASR_MANIFEST` 指向修改后的 JSON 文件。两者均使用绝对路径。`--resource-root` 只改变数据根目录，不会自动替换清单中的模型绝对路径。
- 准备清单中的语料和导出目录，确保 `wav.scp` 的文件或管道在当前环境可读。[启动检查](../src/triton/tests/asr-test/asr-test-framework/core/runner.py)还会检查资源根目录下的 `tools/export_lmdb_to_kaldi_data.py` 和 `tools/export_aishell_csv_to_kaldi_data.py`。两个脚本均在[仓库工具目录](../src/triton/tests/asr-test/asr-test-framework/tools/)内。将它们放入自己可写的资源目录，LMDB 导出还需要 Python 的 `lmdb` 包。请自行准备获授权的模型与语料。若没有这些资源，可使用下方的官方 recipe。

```bash
mkdir -p "${ASR_ROOT:?}/tools"
cp -n "$T/asr-test/asr-test-framework/tools/"export_{lmdb,aishell_csv}_to_kaldi_data.py "$ASR_ROOT/tools/"
```

回到 Triton 构建目录和第 1 节的环境。按顺序检查计划、准备数据和正式解码。先用单任务确认设备绑定。准备失败时停止并查阅报告。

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

检查 `summary.json`、`report.md` 和 `artifacts/` 中的数据集、实际后端、解码条数及 CER。仅准备数据、限制条数或运行 Vosk 冒烟用例不能替代两个数据集的完整解码。若在支持双后端的环境使用 `--backend both`，请核对两套结果均存在。该适配器对可比错误率采用 `Triton ≤ CUDA × 1.05`，仅运行单后端时不能据此声称与 CUDA 等价。

## Kaldi recipes

集成测试直接调用 [Kaldi 官方脚本](../egs/)。先阅读对应的 `run.sh`，确认数据路径、作业命令、所需程序和阶段开关。请在干净副本运行 YesNo，脚本会删除该 recipe 的 `data/`、`exp/` 和 `mfcc/`，缺少语料时会尝试下载。

```bash
(
  cd "$KALDI_ROOT/egs/yesno/s5" || exit 1
  . ./path.sh
  bash run.sh
)
```

YesNo 在 CPU 上训练并解码，检查最终 WER 和 `exp/mono0a/decode_test_yesno/`。其他任务见 [19 个 recipe 与评分方式](../src/triton/PROGRESS_RECIPE_TEST_ALL.md)。复用模型时，按原脚本的参数选择解码或评分阶段，并在报告中说明哪些阶段已复用。

## 记录结果

保留源版本、设备、软件环境、实际命令、输入范围、后端、通过数、跳过原因和错误率。区分单次全量结果与逐项复测后的汇总。运行产物保存在 [忽略目录](../src/triton/tests/platform-test/ARTIFACTS.md) 或外部存储，发布前移除本地路径和身份信息。
