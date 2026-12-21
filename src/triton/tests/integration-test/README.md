# 使用 Kaldi 官方 recipe 做集成测试

集成测试按 [`egs/`](../../../../egs/) 中各任务的 `run.sh` 和阶段脚本执行。每个任务的输入、训练步骤和评分规则不同。运行前阅读脚本，并在独立副本中准备所需语料和工具。

- [YesNo 示例与完整步骤](../../../../docs/testing-guide.md#kaldi-recipes) 展示从已有 Kaldi 构建启动 CPU 流程的方法。
- [官方入口列表](../../PROGRESS_RECIPE_TEST_ALL.md) 列出 19 个任务和评分指标。
- [模型推理检查](../asr-test/README.md) 适合已有模型、图和测试语料的环境。

[历史用例清单](integration-test-case/README.md) 仅供查询脚本与产物。需要复现单个阶段时，从对应官方脚本复制该阶段的参数和前置条件。
