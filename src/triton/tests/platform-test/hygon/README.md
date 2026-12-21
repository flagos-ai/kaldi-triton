# 海光 功能验证

[平台适配](../../../PROGRESS_HYGON.md) · [构建](../../../../../docs/multi-platform.md) · [完整验证流程](../../../../../docs/testing-guide.md)

保持 `DTKROOT`、`ROCM_PATH`、HIP 编译器与实际架构一致。BW1000 的验证环境使用 `gfx936`。

从仓库根目录执行。当前命令只验证归约模块，去掉 `--module reduction` 可运行完整调度测试。

```bash
KALDI_KERNEL_BACKEND=triton python3 src/triton/tests/platform-test/hygon/dispatch-test/dispatch-test-launch.py --python-executable "$(command -v python3)" --module reduction
```

- [调度测试入口](dispatch-test/dispatch-test-launch.py)
- [构建隔离检查](agent-isolation-test/run-agent-isolation-test.py)
- [输出目录约定](../ARTIFACTS.md)
