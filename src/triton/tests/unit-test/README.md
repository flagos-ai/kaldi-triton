# Kaldi 原生单元测试

[执行步骤](../../../../docs/testing-guide.md) · [启动器](run-unit-test.py) · [测试清单](unit-test-manifest/kaldi-official-make-test.json) · [已知问题](whitelist.yaml)

在目标设备的独立工作区配置并构建 Kaldi，确认 `src/kaldi.mk` 属于当前设备。测试框架从清单中的模块读取 Makefile 的 `TESTFILES`。例如 LSTM 的系统测试归属 `cudamatrix`，模块级数值验证另见 [kernel-test](../kernel-test/README.md)。

从仓库根目录运行，先按构建指南设置 `PLATFORM`。单测的后端参数和构建时的 `KALDI_KERNEL_BACKEND` 应一致。

```bash
U=src/triton/tests/unit-test/run-unit-test.py
python3 "$U" --platform "${PLATFORM:?}" --backend triton --src-root src --module cudamatrix --list
python3 "$U" --platform "$PLATFORM" --backend triton --src-root src --module cudamatrix --force-rebuild --make-jobs 4
```

查看 `summary.json` 与 `report.md`。若出现 `not_configured`，核对平台、运行时、共享库和配置文件。若缺少 PortAudio，先从 `tools/` 运行其安装脚本。遇到 `known_failed`，核对用例、错误签名和依赖版本，不能将所有同名用例失败都视为已知问题。

更换构建环境后，应在新环境重新生成 AOT 库和 Kaldi 目标文件。不要跨平台复制已编译的库、工具和缓存。
