# 阿里平头哥 功能验证

[平台适配](../../../PROGRESS_T-HEAD.md) · [构建](../../../../../docs/multi-platform.md) · [完整验证流程](../../../../../docs/testing-guide.md)

将 `T_HEAD_CUDA_PATH` 指向 PPU SDK，使用与 PPU 匹配的 `libcuda.so`。显式指定 `t-head`。

从仓库根目录执行。当前命令只验证归约模块，去掉 `--module reduction` 可运行完整调度测试。

```bash
KALDI_KERNEL_BACKEND=triton python3 src/triton/tests/platform-test/t-head/dispatch-test/dispatch-test-launch.py --python-executable "$(command -v python3)" --module reduction
```

- [调度测试入口](dispatch-test/dispatch-test-launch.py)
- [构建隔离检查](agent-isolation-test/run-agent-isolation-test.py)
- [输出目录约定](../ARTIFACTS.md)
