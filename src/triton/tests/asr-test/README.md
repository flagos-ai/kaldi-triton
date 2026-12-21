# 已有模型的 ASR 验证

[功能验证指南](../../../../docs/testing-guide.md) · [运行入口](run-asr-test.py) · [清单](asr-test-case/asr-test-manifest.json) · [模型和指标](../../PROGRESS_ASR_TEST_ALL.md)

先从仓库根目录检查测试计划，无需加载模型。

```bash
python3 src/triton/tests/asr-test/run-asr-test.py --platform "${PLATFORM:?}" --backend triton --suite chinese-smoke --list
```

## 资源目录

```text
ASR_ROOT/
  tools/
    export_lmdb_to_kaldi_data.py
    export_aishell_csv_to_kaldi_data.py
  speech_recognition/
    aishell1/
    kespeech-mandarin/
  kaldi_data_exports/
    data/
    audio/
```

导出工具见 [tools/](asr-test-framework/tools/)。LMDB 输入使用 `meta.json` 和 `data_*.lmdb`，需要安装 Python 的 `lmdb` 包。准备阶段还会调用 Kaldi 的 [validate_data_dir.sh](../../../../egs/wsj/s5/utils/validate_data_dir.sh)。请确保导出目录可写，音频路径在解码环境可读。

在自己的 JSON 清单副本中指定模型路径。对于 `aishell_s5_tdnn`，检查 `required_paths` 中的图、词表、特征配置和 i-vector 提取器。若复用之前导出的数据，检查 `wav.scp` 是否指向当前挂载点。对照运行需固定输入、模型和评分规则。

## 报告

检查 `summary.json` 和 `report.md` 中的测试集、语句数、后端和 CER/WER。使用 `--prepare-data-only` 时只准备数据。`--max-utts` 适用于快速排查，不能代表完整语料。只有复用同一运行目录且输入未变时才使用 `--resume` 与原始 `--run-id`。
