# NVIDIA 功能验证

[平台适配](../../../PROGRESS_NVIDIA.md) · [构建](../../../../../docs/multi-platform.md) · [完整验证流程](../../../../../docs/testing-guide.md)

使用匹配 GPU 架构的 CUDA 环境。运行调度测试前，先用完整的 kernel 清单构建本机产物。

从仓库根目录执行。当前命令只验证归约模块，去掉 `--module reduction` 可运行完整调度测试。

```bash
KALDI_KERNEL_BACKEND=triton python3 src/triton/tests/platform-test/nvidia/dispatch-test/dispatch-test-launch.py --module reduction
```

- [调度测试入口](dispatch-test/dispatch-test-launch.py)
- [接口一致性检查](agent-isolation-test/agent-isolation-test-launch.py)
- [输出目录约定](../ARTIFACTS.md)
