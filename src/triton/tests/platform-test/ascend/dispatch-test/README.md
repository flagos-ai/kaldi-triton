# 华为昇腾 Dispatch 测试

[平台环境与运行示例](../README.md) · [启动器](dispatch-test-launch.py) · [用例目录](cases/)

使用 CANN 环境和 `torch_npu`。检查 `aot/ascend/compile_npu_rt.py` 生成的库，确认设备输出读取前已完成流同步。

默认执行全套检查，指定 `--module` 可缩小范围。检查报告中的设备选择、用例数量、失败断言与动态库来源。调度测试使用构造输入验证平台入口。端到端解码和评分请使用 [Kaldi 官方 recipe](../../../integration-test/README.md)。

[平台清单](manifests/README.md) 中的 native 用例直接消费 npu_rt C ABI。
