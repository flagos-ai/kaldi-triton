# 性能测试示例

```bash
# L1
python src/triton/tests/kernel-test/run-kernel-test.py --platform nvidia --manifest src/triton/tests/kernel-test/kernel-test-case/smoke.yaml --module elementwise --perf-mode --perf-level l1 --perf-sizes 1024x512 --perf-repeat 5 --perf-warmup 2 --perf-no-gate

# L2
python src/triton/tests/kernel-test/run-kernel-test.py --platform nvidia --manifest src/triton/tests/kernel-test/kernel-test-case/smoke.yaml --module reduction --perf-mode --perf-level l2 --perf-no-gate

# L3
python src/triton/tests/asr-test/run-asr-test.py --suite chinese-smoke --dataset aishell1 --backend both --nj 1 --perf-mode rtf --perf-no-gate --kaldi-root "$PWD"

# L4 plan (safe for CI)
python src/triton/tests/l4-system/run-l4-system-validation.py --platform nvidia --kaldi-root "$PWD" --output-root /tmp/kaldi-l4 --dry-run
```
