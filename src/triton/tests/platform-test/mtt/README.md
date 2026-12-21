# 摩尔线程 功能验证

[平台适配](../../../PROGRESS_MTT.md) · [构建](../../../../../docs/multi-platform.md) · [完整验证流程](../../../../../docs/testing-guide.md)

设置 `MUSA_HOME` 和 `MUSA_PATH`。S5000 使用 `mp_31`，检查 `MUSA_LIBDEVICE_PATH` 与驱动库的兼容性。

从仓库根目录执行。当前命令只验证归约模块，去掉 `--module reduction` 可运行完整调度测试。

```bash
KALDI_KERNEL_BACKEND=triton python3 src/triton/tests/platform-test/mtt/dispatch-test/dispatch-test-launch.py --python-executable "$(command -v python3)" --module reduction
```

- [调度测试入口](dispatch-test/dispatch-test-launch.py)
- [构建隔离检查](agent-isolation-test/run-agent-isolation-test.py)
- [输出目录约定](../ARTIFACTS.md)
