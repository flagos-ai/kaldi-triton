# 功能测试入口

先阅读[构建指南](../../../docs/multi-platform.md)，然后按[功能验证指南](../../../docs/testing-guide.md)依次执行。所有命令从仓库根目录运行，平台键为 `nvidia`、`ascend`、`cambricon`、`hygon`、`mtt` 或 `t-head`。

| 想确认的问题 | 入口 | 主要证据 |
|---|---|---|
| 算子能否正确处理同一组输入 | [Kernel](kernel-test/README.md) | 数值断言、输入形状、容差、构建清单 |
| 目标平台是否能加载并调用产物 | [平台测试](platform-test/) | Dispatch 的设备、模块、实际执行检查数和错误 |
| Kaldi 原有模块是否正常 | [Unit](unit-test/README.md) | 原生测试程序结果、已知失败、跳过和回退 |
| 已有模型能否正确解码 | [ASR](asr-test/README.md) | 数据集、解码条数、后端、WER 或 CER |
| 数据准备、训练、解码和评分能否组合运行 | [官方 recipe](integration-test/README.md) | 实际执行阶段、评分和输出文件 |

## 如何解读报告

`--list`、`--list-cases` 和 `--dry-run` 用于检查执行计划。正式结果应记录实际运行的后端、通过数和总数。区分未执行、构建失败、已知失败和数值不一致。仅完成数据准备时不能报告解码成功。

在 [platform-test/](platform-test/) 下，各平台还提供构建隔离或接口一致性检查。NVIDIA 和昇腾的静态检查与其他平台的双工作区构建检查覆盖范围不同。详见各平台目录和[产物管理说明](platform-test/ARTIFACTS.md)。

查看[功能验证结果](../../../README.md#功能测试结果)时，按同一批次、同一模型、同一数据划分比较。
