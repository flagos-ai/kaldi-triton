# 华为昇腾 910B3 适配说明

[构建指南](../../docs/multi-platform.md) · [验证指南](../../docs/testing-guide.md) · [功能结果](../../README.md#功能测试结果)

## 执行路径

平台键为 `ascend`，运行环境为 CANN / ACL。由 [compile_npu_rt.py](aot/ascend/compile_npu_rt.py) 将共享 kernel 编译为设备程序，生成 C ABI 与原生运行时入口。模块的 `*_npu_rt.json` 记录入口信息，Kaldi 加载同平台生成的 `triton_*.so`。

## 构建检查

编译前在目标环境执行 `python3 src/triton/aot/ascend/env_check.py`。确认 `torch_npu`、CANN 头文件和运行库匹配。旧版的 `libnpu_*` 桥接库不适用于当前入口。

- [平台编译脚本](aot/ascend/)
- [平台调度测试](tests/platform-test/ascend/dispatch-test/dispatch-test-launch.py)
- [共享 kernel 清单](tests/kernel-test/kernel-test-case/kernel-test.yaml)

## 功能验证

完成构建后，从仓库根目录运行单模块检查。去掉 `--module reduction` 可运行该平台的完整调度测试。

```bash
KALDI_KERNEL_BACKEND=triton python3 src/triton/tests/platform-test/ascend/dispatch-test/dispatch-test-launch.py --module reduction
```

[原生启动约定](aot/ascend/npu_rt_launch.md) 区分逻辑 grid 和实际启动规模。直接调用异步 C ABI 时，调用方需要在读取结果或复用缓冲区前等待相应流完成。解码器的掩码原子操作应同时检查无效索引与有效位置写入。
