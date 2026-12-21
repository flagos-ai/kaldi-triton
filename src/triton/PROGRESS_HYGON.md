# 海光 BW1000 适配说明

[构建指南](../../docs/multi-platform.md) · [验证指南](../../docs/testing-guide.md) · [功能结果](../../README.md#功能测试结果)

## 执行路径

平台键为 `hygon`，运行环境为 DTK / HIP。Triton HIP 后端生成 HSACO，HIP launcher 将设备代码封装为共享库。PyTorch 可能通过 `torch.cuda` 访问设备，平台参数仍为 `hygon`。

## 构建检查

用 `hipconfig -v` 和 `hipcc --version` 检查 DTK。让 `HYGON_ARCH` 和 `--rocm-targets` 指向同一实际架构。BW1000 的验证配置使用 `gfx936`。

- [平台编译脚本](aot/hygon/)
- [平台调度测试](tests/platform-test/hygon/dispatch-test/dispatch-test-launch.py)
- [共享 kernel 清单](tests/kernel-test/kernel-test-case/kernel-test.yaml)

## 功能验证

完成构建后，从仓库根目录运行单模块检查。去掉 `--module reduction` 可运行该平台的完整调度测试。

```bash
KALDI_KERNEL_BACKEND=triton python3 src/triton/tests/platform-test/hygon/dispatch-test/dispatch-test-launch.py --module reduction
```

若找不到 `cc1` 或 `crtbegin.o`，检查 `ROCM_HOST_GCC_INSTALL_DIR` 是否包含版本号。使用 OpenFst 1.8.4 时核对 HIP 与 C++ 的版本宏。验证 `cudafeat` 前检查其链接依赖。
