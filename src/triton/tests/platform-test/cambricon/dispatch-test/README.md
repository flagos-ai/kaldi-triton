# 寒武纪 Dispatch 测试

[平台环境与运行示例](../README.md) · [启动器](dispatch-test-launch.py) · [用例目录](dispatch-test-script/)

设置 `NEUWARE_HOME`，检查 `torch_mlu` 与 MLU Triton。运行前核对生成的 `.so`、manifest 及其 CNRT 依赖。

默认执行全套检查，指定 `--module` 可缩小范围。检查报告中的设备选择、用例数量、失败断言与动态库来源。调度测试使用构造输入验证平台入口。端到端解码和评分请使用 [Kaldi 官方 recipe](../../../integration-test/README.md)。

对 `indexed_ops` 检查被跳过的索引位置是否仍保持原值。
