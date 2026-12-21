# Kaldi Triton：多平台移植与验证版本

> 本文件由科大讯飞音频国产化项目组（iFLYTEK Audio Project Team）于 2026 年在上游 Kaldi 说明的基础上改写。原文见 [README_UPSTREAM.md](README_UPSTREAM.md)。

简体中文 | [English](README_EN.md) · [六平台构建](docs/multi-platform.md) · [功能验证](docs/testing-guide.md) · [移植架构](src/triton/README.md)

Kaldi Triton 基于 [Kaldi Speech Recognition Toolkit](https://github.com/kaldi-asr/kaldi)，面向 NVIDIA、华为昇腾、寒武纪、海光、摩尔线程和阿里平头哥等平台，提供共享 Triton kernel、多平台 AOT 编译、Kaldi dispatch 接入以及从 kernel 到 recipe 的分层验证能力。

本仓库不是重新实现 Kaldi，而是在保持 Kaldi 原有命令行接口、C++ API/ABI、`egs/*` recipe 结构、模型格式和评分口径基本不变的前提下，将可迁移的 Kaldi GPU kernel 接入统一 Triton 路径，并在国产化加速平台上完成编译、运行和结果一致性验证。

当前发布版本：`kaldi-triton-1.0.0`。

## 移植验证团队

本项目由移植验证团队（科大讯飞音频国产化项目组，iFLYTEK Audio Project Team）维护，工作范围包括：

- Kaldi CUDA kernel 的 Triton 共享实现和多平台 AOT 适配；
- C/C++ launcher、C-ABI、runtime 和 dispatch 接入；
- 国产化平台上的编译、单元、算子、系统和 recipe 级验证；
- 与原生 CUDA/CPU 基线的数值、功能、依赖和端到端结果对比。

上游 Kaldi 代码、原始作者和版权声明仍归上游项目及其贡献者所有。移植验证团队的贡献覆盖本仓库中新增或修改的移植、运行时、测试和文档内容。

## 上游信息与版本

- 上游项目：[kaldi-asr/kaldi](https://github.com/kaldi-asr/kaldi)
- 上游基线版本：`src/.version` 为 `5.5`；Git 派生基线版本由 [`src/triton/tools/get_version.sh`](src/triton/tools/get_version.sh) 计算。
- 本项目发布版本：[`src/triton/VERSION`](src/triton/VERSION)，当前为 `kaldi-triton-1.0.0`。
- 上游原始 README：[`README_UPSTREAM.md`](README_UPSTREAM.md)
- 许可证和版权声明：[`COPYING`](COPYING)

运行 `bash src/triton/tools/get_version.sh` 可查看发布号、Kaldi 基线、Git 提交和构建版本。以下为脚本的部分示例输出，派生版本会随检出的提交和可用的 Git 历史变化。

```text
RELEASE_VERSION=kaldi-triton-1.0.0
KALDI_BASE_VERSION=5.5.223
BUILD_VERSION=kaldi-triton-1.0.0+kaldi.5.5.223.gee873
```

## 解决的问题

Kaldi 原生 GPU 路径中存在大量与 CUDA kernel、设备指针、结构体布局、动态共享内存、vendor library 和平台工具链相关的实现。直接把 CUDA kernel 复制到其他平台会导致 kernel 分叉、C++ 结构体指针无法映射、平台 runtime 散落在业务代码中，以及测试无法证明真实命中了目标平台 kernel。

Kaldi Triton 通过共享 kernel、平台 AOT adapter、稳定 artifact manifest、统一 dispatch 和分层测试链路解决这些问题。

## 移植策略

### 1. 共享 kernel 优先

所有平台优先复用同一份 `src/triton/kernels/` Triton 源码。平台差异放在 AOT 编译脚本、C/C++ launcher、runtime adapter、manifest 和平台测试目录中，不在每个平台复制一套数学实现。

共享 kernel 必须保持函数签名、参数顺序、dtype、stride、grid、边界、同步和 stream 语义一致，并通过 CPU/CUDA reference 验证数值结果和误差容限。对于 unsupported dtype、指针布局和平台限制，必须显式记录。

### 2. 分层接入

一个模块从 CUDA 移植到 Triton，按以下层次闭环：

1. **共享 Triton JIT**：在 `src/triton/kernels/<subsystem>/` 实现 kernel。
2. **平台 AOT**：在 `src/triton/aot/<platform>/` 生成 PTX、cubin、hsaco、mubin、MLU object 或平台等价产物。
3. **C/C++ wrapper 或 C-ABI**：将平台产物包装成 Kaldi 可调用的稳定入口。
4. **artifact manifest**：声明 kernel、入口、产物、动态共享内存和 primary artifact。
5. **Kaldi dispatch**：在原模块中增加 Triton 分支，同时保留 native CUDA/CPU baseline。
6. **kernel-test**：与 CUDA/CPU baseline 做数值和边界等价验证。
7. **dispatch-test**：从真实 Kaldi 调用路径加载当前构建产物并验证 ABI/dispatch。
8. **agent-isolation-test**：验证独立构建、缓存和 manifest 不互相污染。
9. 运行 Kaldi 单元测试和官方 recipe 的相应阶段。
10. 检查运行时标记和动态库依赖，确认使用了预期的设备路径。

### 3. 最小改动与显式后端

- native CUDA/CPU 路径继续保留，Triton 通过明确的 backend/platform 配置选择；
- 非 NVIDIA 平台仍使用统一的 `backend=triton` 语义，平台由 `platform` 和 runtime device 表达；
- 将平台差异集中在编译脚本、运行时适配层和平台测试中。
- AOT 生成物必须能追溯到源码、工具链、平台和 manifest；
- 运行输出、模型、权重、数据集、和临时 `.so` 不进入源代码发布快照。

### 4. “支持”的判定条件

一个模块或平台的“支持”至少需要满足适用的以下条件：

- 环境、设备和工具链检查通过；
- Triton JIT/AOT 编译成功；
- kernel-test 或平台等价的直连数值测试通过；
- dispatch-test 证明真实 Kaldi 调用路径加载了当前平台产物；
- agent-isolation-test 通过，或明确记录不适用原因；
- 系统级单元测试和适用的官方 recipe 验证通过，跳过项有明确原因。
- 运行时标记和设备日志确认实际使用了所选后端，未意外回退至 CPU。
- 适用 recipe 完成解码、评分、数据处理或 egs 生成，并与 CUDA/reference 结果满足该 recipe 的验收规则。

## 覆盖范围

### Kernel 和模块范围

当前清单覆盖四类 Kaldi GPU 子系统：

| 子系统 | 代表模块 |
|---|---|
| `cudamatrix` | elementwise、vec_rowcol、reduction、softmax、copy、training、sparse、indexed、LSTM、compress、grad 等 |
| `cudafeat` | spectral、CMVN、ivector、batched spectral、batched CMVN、batched ivector |
| `chain` | chain HMM 和相关 supervision/矩阵计算路径 |
| `cudadecoder` | batched nnet3、CUDA decoder、lane/state/hashmap/beam 相关 kernel |

NVIDIA 移植清单包含 179 个自研 CUDA kernel 和 4 个 `fused_ops` 融合算子，合计 `183/183` 个已接入 Triton JIT、AOT 和 Dispatch。国产化平台由于 AOT ABI、dtype、系统测试入口和 vendor backend 约束，使用各自的参考 kernel 数和验收口径；这些差异在平台适配说明中分别介绍。

### 功能测试环境

下表列出 2026-12-15 功能测试报告记录的实机和软件版本。镜像名用于标识测试环境。NVIDIA 实测设备为 H20，所用镜像的名称中含有 `a40`。

| 实测设备 | 镜像及标签 | PyTorch 及设备扩展 | Triton | 运行环境 |
|---|---|---|---|---|
| NVIDIA H20 | `triton-nvidia-a40-py310:v1.0.0-amd64` | `2.4.1+cu124` | `3.0.0` | CUDA |
| 华为昇腾 910B3 | `triton-ascend-910b-py310:v1.0.1-arm64` | `2.5.1` + `torch_npu 2.5.1` | `3.2.0` | CANN / ACL |
| 海光 BW1000 | `triton-hygon-bw1000-py310:v1.0.0-amd64` | `2.5.1` | `3.0.0` | DTK / HIP |
| 寒武纪 MLU590-M9 | `triton-cambricon-mlu590-py310:v1.0.1-amd` | `2.9.1+cpu` + `torch_mlu 1.30.2+torch2.9.1` | `3.2.0` | Neuware / CNRT |
| 摩尔线程 S5000 | `triton-mtt-s5000-py310:v1.0.0-amd64` | `2.7.1` | `3.1.0` | MUSA |
| 阿里平头哥 ZW810E | `triton-t-head-zw810e-py310:v1.0.0-amd64` | `2.6.0` | `3.2.0` | PPU SDK / HGGC |

各平台的构建要求与已知限制见以下说明。

- [NVIDIA](src/triton/PROGRESS_NVIDIA.md)
- [昇腾](src/triton/PROGRESS_ASCEND.md)
- [寒武纪](src/triton/PROGRESS_CAMBRICON.md)
- [海光](src/triton/PROGRESS_HYGON.md)
- [摩尔线程](src/triton/PROGRESS_MTT.md)
- [平头哥](src/triton/PROGRESS_T-HEAD.md)

## 测试体系

| 层级 | 主要入口 | 目的 | 是否需要模型/数据 |
|---|---|---|---|
| Kernel test | `src/triton/tests/kernel-test/run-kernel-test.py` | 共享 kernel 数值、边界、AOT 和 baseline replay | 通常不需要完整 ASR 模型 |
| Dispatch test | `src/triton/tests/platform-test/<platform>/dispatch-test/` | 验证真实 Kaldi dispatch、C-ABI、manifest 和产物加载 | 使用平台产物和测试输入 |
| Agent isolation | `src/triton/tests/platform-test/<platform>/agent-isolation-test/` | 验证独立构建、缓存、manifest 和 stage directory 隔离 | 通常不需要完整 recipe |
| Official unit test | `src/triton/tests/unit-test/run-unit-test.py` | 运行 Kaldi 原生 make-based 单元测试并识别 fallback | 需要编译 Kaldi |
| ASR 测试 | [`run-asr-test.py`](src/triton/tests/asr-test/run-asr-test.py) | 在 AISHELL-1 和 KeSpeech 普通话上推理与评分 | 需要模型与语料 |
| Recipe 集成测试 | [Kaldi 官方 recipe 入口](#kaldi-官方-recipe-入口) | 对比解码、评分和训练样本生成结果 | 需要对应语料或已准备的输入 |

## 安装与运行

使用加速器时，请从干净的源码副本按[多平台构建指南](docs/multi-platform.md)选择 SDK、配置 Kaldi、编译并链接 AOT 产物。随后按[功能验证指南](docs/testing-guide.md)运行 Kernel、Dispatch、原生单元测试和 ASR 测试。

仅运行原生 CPU 流程时，请按 [INSTALL](INSTALL) 准备编译环境和数学库，再执行以下命令。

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

测试输出请保存在版本控制之外，模型权重、数据集、凭据和机器日志不随源码发布。

### Kaldi 官方 recipe 入口

集成测试直接调用 [Kaldi 自带的 recipe](egs/)。完整流程从各自目录的 `run.sh` 启动。复用模型、解码图或特征时，按该 recipe 的参数调用相应阶段的脚本。以下列出本轮复测涉及的几条典型路径。

| Recipe | 官方入口与执行阶段 |
|---|---|
| [YesNo](egs/yesno/s5/run.sh) | `run.sh` 准备数据、提取特征、训练单音素模型并构图，调用 [`steps/decode.sh`](egs/wsj/s5/steps/decode.sh) 解码，用 [`utils/best_wer.sh`](egs/wsj/s5/utils/best_wer.sh) 汇总 WER。 |
| [AISHELL-1](egs/aishell/s5/run.sh) | TDNN 路径由 [`local/nnet3/run_tdnn.sh`](egs/aishell/s5/local/nnet3/run_tdnn.sh) 调用 [`steps/nnet3/decode.sh`](egs/wsj/s5/steps/nnet3/decode.sh) 解码。 |
| [AISHELL 说话人验证](egs/aishell/v1/run.sh) | 用 `ivector-plda-scoring` 计算试验对得分，调用 `compute-eer` 计算 EER。 |
| [Mini LibriSpeech](egs/mini_librispeech/s5/run.sh) | 用 [`steps/decode_fmllr.sh`](egs/wsj/s5/steps/decode_fmllr.sh) 解码，再用 `steps/lmrescore.sh` 和 `steps/lmrescore_const_arpa.sh` 重打分。 |
| [CHiME-6 s5b Track 2](egs/chime6/s5b_track2/run.sh) | 调用 [`local/nnet3/decode.sh`](egs/chime6/s5b_track2/local/nnet3/decode.sh) 两阶段解码，再用 [`local/score_for_submit.sh`](egs/chime6/s5b_track2/local/score_for_submit.sh) 生成官方评分。 |

在已完成编译的干净副本中，可以用 YesNo 检查原生流程。脚本会清理当前 recipe 下的 `data/`、`exp/` 和 `mfcc/`，请先保留已有结果。缺少 `waves_yesno/` 时脚本会下载语料。

```bash
(
  cd egs/yesno/s5 || exit 1
  . ./path.sh
  bash run.sh
)
```

YesNo 验证 CPU 上的 GMM 流程。确认加速器执行路径时，请结合 Dispatch 结果和设备日志。

## 功能测试结果

### 跨平台功能验证（截至 2026-12-17）

下表按各检查项的最终结果汇总。六个平台的实测构建均以 `ee873e8` 为基准，部分平台包含本地调整。

**六个平台的综合结果均为 PASS。** 每个平台均通过 27 个 kernel 用例，覆盖 432 项断言。中文推理测试 `chinese-smoke` 的两个数据集也都通过。

| Triton 实测设备 | Kernel | Dispatch | Kaldi 单元测试 | 已知失败 | AISHELL-1 CER (%) | KeSpeech 普通话 CER (%) | 综合结果 |
|---|---:|---:|---:|---:|---:|---:|---|
| NVIDIA H20 | 27/27 | 1234/1234 项 | 128/129 | 1 | 8.68 | 37.29 | **PASS** |
| 华为昇腾 910B3 | 27/27 | 1301/1301 项 | 129/129 | 0 | 8.69 | 36.91 | **PASS** |
| 海光 BW1000 | 27/27 | 27/27 模块 | 128/129 | 1 | 8.71 | 36.99 | **PASS** |
| 寒武纪 MLU590-M9 | 27/27 | 27/27 模块 | 128/129 | 1 | 8.69 | 36.96 | **PASS** |
| 摩尔线程 S5000 | 27/27 | 27/27 模块 | 128/129 | 1 | 8.70 | 37.00 | **PASS** |
| 阿里平头哥 ZW810E | 27/27 | 27/27 模块 | 128/129 | 1 | 8.69 | 36.96 | **PASS** |

- 分数表示通过数 / 总数。Dispatch 在 NVIDIA 和昇腾上按检查项统计，另四个平台按模块统计。
- 表中的已知失败均为 `fstext/lattice-utils-test`，不计入通过数。排查发现，原来的比较只检查路径总成本，可能忽略图成本和声学成本不同的等成本路径。
- H20 原生 CUDA 对照组的单元测试通过 128/129，另有同一项已知失败。AISHELL-1 和 KeSpeech 普通话的 CER 分别为 8.69% 和 37.04%。
- 下方的 [recipe 复测](#各平台与-cuda-的比较) 来自另一批实验，解码和评分条件可能不同，请在同一张表内比较。

**2026-12-21 定向复测**：修复权重比较后，NVIDIA A800 上的 CUDA 和 Triton 后端均通过了 7 个与格权重和路径选择相关的用例，包括 `fstext/lattice-utils-test`。上表保留 12 月 17 日的原始统计。

### Recipe 复测结果（2026-12-17 汇总）

本轮在 6 个硬件平台上复测了 **19 个 Kaldi recipe**，用 NVIDIA 原生 CUDA 作为基线，分别记录 6 个平台的 Triton 结果。按数据集划分、解码配置和指标拆分后，共有 31 项结果，包括 27 项词错误率（WER）、2 项字符错误率（CER）、1 项说话人验证等错误率（EER）和 1 项训练样本文件一致性检查。

- AISHELL-1 的测试集 CER 在 7 组结果中均为 **8.72%**。CHiME-5 的评测集 WER 均为 **61.24%**。
- 最大升幅出现在海光的 CHiME-6 `s5_track2` 开发集。WER 从 CUDA 的 82.38% 升至 84.51%，相差 **2.13 个百分点**，相对升高 **2.59%**。
- `egs/cifar/v1` 的 7 组记录均为 **egs 文件一致**。该项检查生成的训练样本文件，不计算错误率。

#### 各平台与 CUDA 的比较

按工作表保留的精度逐项比较，错误率越低越好。每个平台的持平、降低和升高三列合计 30 项。同一 recipe 可以包含多个指标，例如 `mini_librispeech/s5` 的三种语言模型分别计数。

| Triton 平台 | 持平 | 降低 | 升高 | 升幅最大的指标 | 升幅（百分点） |
| --- | ---: | ---: | ---: | --- | ---: |
| NVIDIA | 23 | 4 | 3 | `chime6/s5b_track2` eval WER | +0.71 |
| 昇腾 | 20 | 6 | 4 | `chime6/s5_track2` eval WER | +0.82 |
| 寒武纪 | 17 | 9 | 4 | `chime6/s5b_track2` eval WER | +0.62 |
| 海光 | 18 | 8 | 4 | `chime6/s5_track2` dev WER | +2.13 |
| 摩尔线程 | 16 | 12 | 2 | `chime6/s5_track2` eval WER | +0.23 |
| 平头哥 | 17 | 11 | 2 | `chime6/s5_track1` eval WER、`sprakbanken/s5` test WER | +0.01 |

#### 分项错误率（%）

下表的路径均相对于 [`egs/`](egs/)。第一列数值为 NVIDIA CUDA 基线，其余六列均使用 Triton。每行应在相同的数据集和解码配置下横向比较。

**语音识别、说话人验证和手写识别**

| Recipe | 指标 | NVIDIA CUDA | NVIDIA Triton | 昇腾 | 寒武纪 | 海光 | 摩尔线程 | 平头哥 |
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
| `voxforge/online_demo` | 样例 WER | 6.83 | 6.83 | 6.83 | 6.83 | 6.83 | 6.83 | 6.83 |
| `yesno/s5` | test WER | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

`aishell/v1` 使用 EER，表中保留原始数值精度。`mgb2_arabic/s5` 的 7 组 WER 在复测表中均为 1951.74%。[历史测试记录](src/triton/PROGRESS_RECIPE_TEST_ALL.md) 中同值对应跨语料测试，本轮表格未注明文本归一化方式。该行仅用于核对平台间结果，不能据此评价模型在 MGB2 标准测试集上的识别质量。

**CHiME 远场语音识别**

`dev` 为开发集，`eval` 为评测集。不同版本和赛道分别列出，便于核对同一流程在各平台的结果。

| Recipe | 指标 | NVIDIA CUDA | NVIDIA Triton | 昇腾 | 寒武纪 | 海光 | 摩尔线程 | 平头哥 |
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
<summary>查看相对 CUDA 的错误率变化（%，仅列出有差异的 21 项）</summary>

相对变化 =（平台错误率 − CUDA 错误率）÷ CUDA 错误率 × 100%。正值表示错误率升高，负值表示降低。其余 9 项在各平台均与基线持平，其中 `yesno/s5` 的基线为零，只比较绝对值。

| Recipe | 指标 | NVIDIA Triton | 昇腾 | 寒武纪 | 海光 | 摩尔线程 | 平头哥 |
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

#### 测试范围

复测表记录了评分和文件一致性。部分流程会复用已有模型、解码图或特征，表中没有逐项记录各设备执行的阶段。仅凭评分一致无法判断某个算子是否在加速器上执行。

[历史 recipe 测试与语料清单](src/triton/PROGRESS_RECIPE_TEST_ALL.md) 介绍了 126 个候选 recipe 的语料需求。上表列出 12 月复测的 19 个 recipe。

## 目录结构

```text
src/triton/
  kernels/                 # 多平台共享 Triton JIT kernel
  aot/<platform>/          # 各平台 AOT 编译脚本和工具链适配
  generated/               # wrapper、manifest 和平台产物位置
  include/                 # Kaldi 侧公共 Triton 头文件
  tests/
    kernel-test/           # kernel 数值/AOT/baseline 测试
    unit-test/             # Kaldi official make-based unit-test
    platform-test/         # 平台调度与构建隔离测试
    asr-test/              # ASR 场景测试框架
  PROGRESS_*.md            # 平台适配、算子映射与语料索引
  VERSION                  # Kaldi Triton 发布号
  tools/get_version.sh     # 版本和构建信息 helper
```

## 已知边界与解释

- NVIDIA 清单中的 183 项包括 179 个原有 kernel 和 4 个融合算子。各平台的 C ABI 可能按数据类型展开或复用入口，不能由符号数量推算测试通过数。
- 一些平台的 official make-based unit-test manifest 没有为每个 Triton 模块提供独立入口，因此平台文档会记录“父级测试通过”或“无模块级用例跳过”，不能把跳过误写成失败或通过。
- 历史记录中，`inference-only` 表示复用模型做推理，`score-only` 表示仅评分。两者都不包含完整训练。
- 生成的 `.so`、PTX/cubin/hsaco/mubin、模型权重、语料、bundle、和运行日志不属于源代码发布内容。
- 私有或平台专属 SDK、镜像和模型资源不随仓库发布；用户需要根据目标硬件和厂商许可自行准备，并通过环境变量或命令行参数传给测试工具。

## 上游与许可证

Kaldi Triton 保留上游 Kaldi 的版权声明和许可证文本。重新发布或修改代码前请阅读 [`COPYING`](COPYING)，并同时遵守上游 Kaldi、OpenFst、BLAS/LAPACK、Triton、厂商 SDK 以及测试数据各自的许可证和使用条款。

移植验证团队（科大讯飞音频国产化项目组，iFLYTEK Audio Project Team）负责本仓库中的平台移植、运行时集成、测试和验证文档；上游作者和版权持有者仍以源文件版权头、[`COPYING`](COPYING) 和 [`README_UPSTREAM.md`](README_UPSTREAM.md) 为准。
