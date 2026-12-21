# 寒武纪 功能验证

[平台适配](../../../PROGRESS_CAMBRICON.md) · [构建](../../../../../docs/multi-platform.md) · [完整验证流程](../../../../../docs/testing-guide.md)

设置 `NEUWARE_HOME`，检查 `torch_mlu` 与 MLU Triton。运行前核对生成的 `.so`、manifest 及其 CNRT 依赖。

从仓库根目录执行。当前命令只验证归约模块，去掉 `--module reduction` 可运行完整调度测试。

```bash
KALDI_KERNEL_BACKEND=triton python3 src/triton/tests/platform-test/cambricon/dispatch-test/dispatch-test-launch.py --python-executable "$(command -v python3)" --module reduction
```

- [调度测试入口](dispatch-test/dispatch-test-launch.py)
- [构建隔离检查](agent-isolation-test/run-agent-isolation-test.py)
- [输出目录约定](../ARTIFACTS.md)
