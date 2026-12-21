# NVIDIA 接口一致性检查

静态检查对照 [模块清单](modules.json)、共享 JIT 源码、AOT 入口与调用参数。它不执行解码，也无法替代设备上的数值检查。在仓库根目录运行。

```bash
python3 src/triton/tests/platform-test/nvidia/agent-isolation-test/agent-isolation-test-launch.py vec_rowcol --mode static
```

去掉 `vec_rowcol` 可检查清单中的所有模块。核对生成报告中的函数名、参数顺序、类型、未匹配项与跳过原因。优先使用本地静态模式。其他模式可能调用外部服务。
