# 华为昇腾 功能验证

[平台适配](../../../PROGRESS_ASCEND.md) · [构建](../../../../../docs/multi-platform.md) · [完整验证流程](../../../../../docs/testing-guide.md)

使用 CANN 环境和 `torch_npu`。检查 `aot/ascend/compile_npu_rt.py` 生成的库，确认设备输出读取前已完成流同步。

从仓库根目录执行。当前命令只验证归约模块，去掉 `--module reduction` 可运行完整调度测试。

```bash
KALDI_KERNEL_BACKEND=triton python3 src/triton/tests/platform-test/ascend/dispatch-test/dispatch-test-launch.py --python-executable "$(command -v python3)" --module reduction
```

- [调度测试入口](dispatch-test/dispatch-test-launch.py)
- [接口一致性检查](agent-isolation-test/agent-isolation-test-launch.py)
- [输出目录约定](../ARTIFACTS.md)
