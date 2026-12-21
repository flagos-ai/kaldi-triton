# 阿里平头哥 ZW810E 适配说明

[构建指南](../../docs/multi-platform.md) · [验证指南](../../docs/testing-guide.md) · [功能结果](../../README.md#功能测试结果)

## 执行路径

平台键为 `t-head`，运行环境为 PPU SDK / HGGC。PPU 通过 CUDA 兼容接口加载 cubin。选择 `t-head` 后，平台 AOT 脚本使用 PPU SDK，构建配置同时启用 CUDA 兼容编译和 HGGC。

## 构建检查

使用 `ppu-smi` 确认设备。确保 `T_HEAD_CUDA_PATH`、`CUDA_HOME` 和 `CUDA_PATH` 指向同一套 PPU SDK。ZW810E 的验证配置使用 `sm_80`。

- [平台编译脚本](aot/t-head/)
- [平台调度测试](tests/platform-test/t-head/dispatch-test/dispatch-test-launch.py)
- [共享 kernel 清单](tests/kernel-test/kernel-test-case/kernel-test.yaml)

## 功能验证

完成构建后，从仓库根目录运行单模块检查。去掉 `--module reduction` 可运行该平台的完整调度测试。

```bash
KALDI_KERNEL_BACKEND=triton python3 src/triton/tests/platform-test/t-head/dispatch-test/dispatch-test-launch.py --module reduction
```

检查 launcher 是否带有 `HAVE_CUDA=1`，并确认 `libcuda.so` 来自 PPU SDK。若出现动态共享内存越界，检查编译元数据和实际启动参数。
