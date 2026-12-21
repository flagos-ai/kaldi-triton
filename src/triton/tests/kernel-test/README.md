# Kernel 数值验证

[构建](../../../../docs/multi-platform.md) · [完整操作步骤](../../../../docs/testing-guide.md) · [入口](run-kernel-test.py)

## 选择测试范围

- [smoke.yaml](kernel-test-case/smoke.yaml) 选取 12 个用例，适合检查环境。
- [kernel-test.yaml](kernel-test-case/kernel-test.yaml) 包含 27 个用例。一个用例可能包含多个数据类型、输入形状和断言。
- [cuda-baseline/](cuda-baseline/) 保存参考张量和元数据。重放时使用已有基线，保留原始输入、容差和比较规则。

从仓库根目录运行。先选择完成构建的平台，再列出用例或执行归约测试。

```bash
K=src/triton/tests/kernel-test
python3 "$K/run-kernel-test.py" --platform "${PLATFORM:?}" --manifest "$K/kernel-test-case/kernel-test.yaml" --list-cases
python3 "$K/run-kernel-test.py" --platform "$PLATFORM" --manifest "$K/kernel-test-case/kernel-test.yaml" --module reduction --force-rebuild
```

## 定位失败

1. 在 [AOT 注册表](kernel-test-script/builders/aot_registry.py) 核对模块 ID、脚本和产物名。NVIDIA 还会检查 Kaldi 公共动态库的存在性和新旧程度。
2. 查看构建目录中的 `build-plan.json`、`build-signature.json` 和 `artifacts.json`。区分编译失败、目标缺失和加载失败。
3. 在报告中定位首个失败断言，检查形状、dtype、stride、最大差值和边界输入。修复后先回归对应模块，再去掉 `--module` 执行全部用例。
