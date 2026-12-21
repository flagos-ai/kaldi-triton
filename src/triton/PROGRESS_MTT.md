# 摩尔线程 S5000 适配说明

[构建指南](../../docs/multi-platform.md) · [验证指南](../../docs/testing-guide.md) · [功能结果](../../README.md#功能测试结果)

## 执行路径

平台键为 `mtt`，运行环境为 MUSA。共享源码通过 MTGPU 后端生成 mubin，C++ launcher 使用 MUSA Driver API 加载。S5000 使用 `mp_31`。

## 构建检查

确认 `MUSA_HOME` 和 `MUSA_PATH` 指向同一个工具链，检查 `MUSA_LIBDEVICE_PATH` 对应的 bitcode 文件和 `torch_musa` 设备扩展。运行时使用与宿主机驱动匹配的 `libmusa.so`。

- [平台编译脚本](aot/mtt/)
- [平台调度测试](tests/platform-test/mtt/dispatch-test/dispatch-test-launch.py)
- [共享 kernel 清单](tests/kernel-test/kernel-test-case/kernel-test.yaml)

## 功能验证

完成构建后，从仓库根目录运行单模块检查。去掉 `--module reduction` 可运行该平台的完整调度测试。

```bash
KALDI_KERNEL_BACKEND=triton python3 src/triton/tests/platform-test/mtt/dispatch-test/dispatch-test-launch.py --module reduction
```

检查 `src/musa-compat/` 的兼容头文件，以及 `triton_reduction.so`、`triton_softmax.so` 的动态依赖。部分脚本包含额外的默认搜索目录，运行前应核对实际加载的库。
