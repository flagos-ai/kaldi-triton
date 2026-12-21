# 寒武纪 MLU590 适配说明

[构建指南](../../docs/multi-platform.md) · [验证指南](../../docs/testing-guide.md) · [功能结果](../../README.md#功能测试结果)

## 执行路径

平台键为 `cambricon`，运行环境为 Neuware / CNRT。平台脚本将共享实现编译为 MLU 目标文件，再链接成 C ABI 动态库。与 `.so` 一同生成的 manifest 记录入口、支持的数据类型和主产物。

## 构建检查

在同一 Python 环境导入 `torch`、`torch_mlu` 和 `triton`。核对 `NEUWARE_HOME`、`libcnrt.so` 和 `triton.tools.mlu_compile`。构建规则会检查 manifest 的状态，避免混用其他设备生成的库。

- [平台编译脚本](aot/cambricon/)
- [平台调度测试](tests/platform-test/cambricon/dispatch-test/dispatch-test-launch.py)
- [共享 kernel 清单](tests/kernel-test/kernel-test-case/kernel-test.yaml)

## 功能验证

完成构建后，从仓库根目录运行单模块检查。去掉 `--module reduction` 可运行该平台的完整调度测试。

```bash
KALDI_KERNEL_BACKEND=triton python3 src/triton/tests/platform-test/cambricon/dispatch-test/dispatch-test-launch.py --module reduction
```

先验证 `reduction`，再验证 `indexed_ops`。对于索引值为 `-1` 的跳过行，检查原矩阵第 0 列保持不变。遇到不支持的 FP64 入口时，单独记录该类型的结果。
