#!/usr/bin/env python3
"""
昇腾 NPU 开发环境自检脚本。

运行方式：
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export PATH=/usr/local/Ascend/cann-8.5.0/aarch64-linux/bin:$PATH
    source "$ASCEND_VENV/bin/activate"
    python src/triton/aot/ascend/env_check.py
"""

import shutil
import subprocess
import sys

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
WARN = "\033[33mWARN\033[0m"

results = []


def check(name, ok, detail=""):
    tag = PASS if ok else FAIL
    msg = f"[{tag}] {name}"
    if detail:
        msg += f"  ({detail})"
    print(msg)
    results.append(ok)


# --- 1. CANN 环境变量 ---
import os
ascend_home = os.environ.get("ASCEND_HOME_PATH") or os.environ.get("ASCEND_TOOLKIT_HOME")
check("CANN 环境变量已 source", bool(ascend_home), ascend_home or "未找到 ASCEND_HOME_PATH")

# --- 2. ccec 编译器 ---
ccec = shutil.which("ccec")
check("ccec 在 PATH 中", bool(ccec), ccec or "请执行: export PATH=/usr/local/Ascend/cann-8.5.0/aarch64-linux/bin:$PATH")

# --- 3. torch ---
try:
    import torch
    check("torch", True, torch.__version__)
except ImportError as e:
    check("torch", False, str(e))

# --- 4. torch_npu ---
try:
    import torch_npu
    check("torch_npu", True, torch_npu.__version__)
except ImportError as e:
    check("torch_npu", False, str(e))

# --- 5. triton-ascend ---
try:
    import triton
    from triton.backends.ascend import driver as ascend_driver
    check("triton-ascend", True, triton.__version__)
except ImportError as e:
    check("triton-ascend", False, str(e))

# --- 6. NPU 设备数 ---
try:
    import torch_npu  # noqa
    npu_count = torch.npu.device_count()
    check("NPU 设备", npu_count > 0, f"{npu_count} 张 NPU 可用")
except Exception as e:
    check("NPU 设备", False, str(e))

# --- 7. triton-ascend JIT 端到端 ---
try:
    import torch
    import torch_npu  # noqa
    import triton
    import triton.language as tl

    @triton.jit
    def _add_kernel(x_ptr, y_ptr, out_ptr, n: tl.constexpr):
        pid = tl.program_id(0)
        x = tl.load(x_ptr + pid, mask=pid < n)
        y = tl.load(y_ptr + pid, mask=pid < n)
        tl.store(out_ptr + pid, x + y, mask=pid < n)

    n = 128
    x = torch.ones(n, device="npu", dtype=torch.float32)
    y = torch.ones(n, device="npu", dtype=torch.float32)
    out = torch.zeros(n, device="npu", dtype=torch.float32)
    _add_kernel[(n,)](x, y, out, n=n)
    ok = abs(out[0].item() - 2.0) < 1e-5
    check("triton-ascend JIT 端到端", ok, f"out[0]={out[0].item():.4f}")
except Exception as e:
    check("triton-ascend JIT 端到端", False, str(e))

# --- 汇总 ---
print()
total = len(results)
passed = sum(results)
status = PASS if passed == total else FAIL
print(f"[{status}] {passed}/{total} 项检查通过")
if passed < total:
    print("请修复上述 FAIL 项后再开始开发。")
    sys.exit(1)
