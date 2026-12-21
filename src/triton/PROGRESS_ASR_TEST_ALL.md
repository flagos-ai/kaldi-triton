# ASR 验证范围

[运行指南](../../docs/testing-guide.md) · [数据集和模型清单](tests/asr-test/asr-test-case/asr-test-manifest.json) · [实测结果](../../README.md#功能测试结果)

ASR 测试复用模型、特征配置、解码图和词表。检查模型准备、特征处理、解码和评分，训练流程由各自的 [Kaldi recipe](PROGRESS_RECIPE_TEST_ALL.md) 提供。

| 任务 | 输入与模型 | 结果解释 |
|---|---|---|
| 中文识别 | `chinese-smoke` 将 AISHELL-1 和 KeSpeech 普通话送入 AISHELL TDNN | 按字符错误率 CER 比较，核对参考文本、有效语句数和分词方式 |
| 英文识别 | LibriSpeech chain 模型及清单指定的英文数据 | 核对语言模型和文本规范化方式后比较 WER |
| 阿拉伯语识别 | MGB2 模型及清单指定的阿拉伯语数据 | 原始 WER 与规范化 WER 分开报告 |
| Vosk 多语言 | Vosk 模型目录和模型索引 | 检查 Vosk 的模型兼容性，不计入 Kaldi Triton 调度覆盖 |

## 比较原则

同一条语音应使用相同的采样率、模型、解码参数和评分规则。CER 和 WER 分别以参考字符数和参考词数为分母，插入错误较多时错误率可能超过 100%。先核对文本规范化与语言，再解释跨语料结果。

如果使用单平台推理，结果说明该模型在该平台完成解码。双后端比较时还要确认两组实际运行记录、结果条数与评分指标。解码失败或缺少评分文件时，先检查[ASR 入口说明](tests/asr-test/README.md)。
