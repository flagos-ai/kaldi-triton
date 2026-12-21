# Kaldi Triton 性能测试

L1 使用直接 operator 调用，L2 汇总代表尺寸的模块吞吐，L3 采集 ASR decode RTF/THR，L4 编排并发与稳定性。

当前处于摸底期：使用 `--perf-no-gate`（或 L4 的 `--no-gate`）保留性能 FAIL 而不中断批量执行。它不改变报告中的失败结论。

运行前需要当前 worktree 的 Kaldi 动态库和所选 AOT 产物可用；ASR 可通过 `--kaldi-root` 指向已构建运行时。
