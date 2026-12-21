# NVIDIA Dispatch 测试

[平台环境与运行示例](../README.md) · [启动器](dispatch-test-launch.py) · [用例目录](dispatch-test-script/)

使用匹配 GPU 架构的 CUDA 环境。运行调度测试前，先用完整的 kernel 清单构建本机产物。

默认执行全套检查，指定 `--module` 可缩小范围。检查报告中的设备选择、用例数量、失败断言与动态库来源。调度测试使用构造输入验证平台入口。端到端解码和评分请使用 [Kaldi 官方 recipe](../../../integration-test/README.md)。

确认生成的目标架构和启动参数对应当前设备，尤其注意动态共享内存。
