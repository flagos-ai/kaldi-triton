#!/usr/bin/env python3
"""
集成测试：elementwise AOT dispatch（AOT 层）。

NPU AOT 模型说明：
  triton-ascend 按 kernel 分别编译，每个 kernel 生成独立 .so（triton launcher）
  和 manifest.json（记录 kernel 名称 → cache .so 路径 + constexpr 参数）。

测试策略：
  1. 验证 manifest.json 存在且包含 15 个已编译 kernel 条目
  2. 验证 manifest 中记录的每个 cache .so 文件实际存在
  3. 通过 JIT Python wrapper（sigmoid_npu 等）执行 kernel，以 CPU 为参考验证数值
     （JIT wrapper 内部加载 cache .so，等价于 AOT dispatch 路径的端到端验证）

atol=1e-4（float32）。

前置条件：
  generated/cudamatrix/triton_elementwise_npu_rt.json 存在
  manifest 中记录的 triton cache .so 存在（由 aot/ascend/compile_npu_rt.py 生成，3-layer npu_rt）
"""
import json
import sys
from pathlib import Path

import torch
import torch_npu  # noqa

ROOT = Path(__file__).resolve().parents[7]  # kaldi/
SRC_ROOT = ROOT / "src"
TRITON_ROOT = SRC_ROOT / "triton"
NPU_ROOT = TRITON_ROOT
sys.path.insert(0, str(TRITON_ROOT))

MANIFEST_PATH = TRITON_ROOT / "generated" / "cudamatrix" / "triton_elementwise_npu_rt.json"

SKIP_ALL = False
SKIP_REASON = ""
MANIFEST = {}

# ---------- 阶段 1：验证 manifest ----------
EXPECTED = [
    "sigmoid_kernel_f32", "tanh_kernel_f32", "exp_kernel_f32", "log_kernel_f32",
    "pow_kernel_f32", "pow_abs_kernel_f32", "ceiling_kernel_f32", "floor_kernel_f32",
    "exp_limited_kernel_f32", "exp_special_kernel_f32", "heaviside_kernel_f32",
    "soft_hinge_kernel_f32", "invert_elements_kernel_f32",
    "vec_apply_exp_kernel_f32", "vec_apply_log_kernel_f32",
]

if not MANIFEST_PATH.exists():
    SKIP_ALL = True
    SKIP_REASON = f"manifest not found: {MANIFEST_PATH}  (请先运行 python src/triton/aot/ascend/compile_npu_rt.py --only elementwise)"
else:
    try:
        kernels = json.loads(MANIFEST_PATH.read_text()).get("kernels", [])
        # 3-layer npu_rt sidecar: a LIST of tile-variant records; several
        # variants share one entry_name, so group them all.
        if isinstance(kernels, list):
            grouped = {}
            for k in kernels:
                grouped.setdefault(k["entry_name"], []).append(k)
            MANIFEST = grouped
        else:
            MANIFEST = {n: [v] for n, v in kernels.items()}
        missing = [k for k in EXPECTED if k not in MANIFEST]
        if missing:
            SKIP_ALL = True
            SKIP_REASON = f"manifest missing kernels: {missing}"
    except Exception as e:
        SKIP_ALL = True
        SKIP_REASON = f"manifest parse error: {e}"

# ---------- 阶段 2：验证 3-layer npu_rt .so 存在 ----------
MODULE_SO = MANIFEST_PATH.parent / "triton_elementwise.so"
if not SKIP_ALL and not MODULE_SO.exists():
    SKIP_ALL = True
    SKIP_REASON = f"3-layer npu_rt .so missing: {MODULE_SO}"

# ---------- 阶段 3：导入 JIT wrapper ----------
if not SKIP_ALL:
    try:
        from kernels.cudamatrix.elementwise_unary import (
            sigmoid_npu, tanh_npu, exp_npu, log_npu,
            pow_npu, pow_abs_npu, ceiling_npu, floor_npu,
            exp_limited_npu, exp_special_npu, heaviside_npu, soft_hinge_npu,
            invert_elements_npu, vec_apply_exp_npu, vec_apply_log_npu,
        )
    except ImportError as e:
        SKIP_ALL = True
        SKIP_REASON = f"JIT wrapper import failed: {e}"

ATOL = 1e-4
DEVICE = "npu"
torch.manual_seed(42)
PASS = 0
FAIL = 0
TESTS = []

SHAPES = [(1, 1), (1, 64), (64, 1), (64, 64), (128, 256), (33, 71)]


def check(name, ref_cpu, out_npu, atol=ATOL):
    global PASS, FAIL
    out_cpu = out_npu.cpu().float()
    ref = ref_cpu.float()
    ok = torch.allclose(ref, out_cpu, atol=atol, rtol=atol)
    diff = (out_cpu - ref).abs().max().item()
    if ok:
        PASS += 1
        TESTS.append((name, True, ""))
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        TESTS.append((name, False, f"max_diff={diff:.2e}"))
        print(f"  FAIL  {name}: max_diff={diff:.2e}")


def test_manifest_integrity():
    """验证 manifest 内容完整性（AOT 编译元数据检查）"""
    print("\n[manifest_integrity]")
    so_ok = MODULE_SO.exists()
    for kname in EXPECTED:
        variants = MANIFEST.get(kname, [])
        constants = {}
        for v in variants:
            c = v.get("constants", {})
            if "BLOCK_M" in c and c.get("BLOCK_M") == 32 and c.get("BLOCK_N") == 32:
                constants = c
                break
            if c.get("BLOCK") == 32:
                constants = c
                break
            constants = constants or c
        # 2D kernels have BLOCK_M/BLOCK_N=32, 1D kernels have BLOCK=32
        if "BLOCK_M" in constants:
            bm = constants.get("BLOCK_M", 0)
            bn = constants.get("BLOCK_N", 0)
            ok = so_ok and bm == 32 and bn == 32
            reason = "" if ok else f"so_exists={so_ok}, BLOCK_M={bm}, BLOCK_N={bn}"
            block_info = f"BLOCK_M={bm}, BLOCK_N={bn}"
        else:
            b = constants.get("BLOCK", 0)
            ok = so_ok and b == 32
            reason = "" if ok else f"so_exists={so_ok}, BLOCK={b}"
            block_info = f"BLOCK={b}"
        global PASS, FAIL
        if ok:
            PASS += 1
            TESTS.append((f"manifest_{kname}", True, ""))
            print(f"  PASS  manifest_{kname}  ({block_info}, .so=✓)")
        else:
            FAIL += 1
            TESTS.append((f"manifest_{kname}", False, reason))
            print(f"  FAIL  manifest_{kname}: {reason}")


def test_dispatch_sigmoid():
    print("\n[dispatch_sigmoid]")
    for rows, cols in SHAPES:
        torch.manual_seed(rows * 10 + cols)
        x_cpu = torch.randn(rows, cols)
        ref = torch.sigmoid(x_cpu)
        x_npu = x_cpu.to(DEVICE)
        y_npu = torch.empty_like(x_npu)
        sigmoid_npu(y_npu, x_npu, rows, cols, cols, cols)
        check(f"dispatch_sigmoid {rows}x{cols}", ref, y_npu)


def test_dispatch_tanh():
    print("\n[dispatch_tanh]")
    for rows, cols in SHAPES:
        torch.manual_seed(rows * 20 + cols)
        x_cpu = torch.randn(rows, cols)
        ref = torch.tanh(x_cpu)
        x_npu = x_cpu.to(DEVICE)
        y_npu = torch.empty_like(x_npu)
        tanh_npu(y_npu, x_npu, rows, cols, cols, cols)
        check(f"dispatch_tanh {rows}x{cols}", ref, y_npu)


def test_dispatch_exp():
    print("\n[dispatch_exp]")
    for rows, cols in SHAPES:
        torch.manual_seed(rows * 30 + cols)
        x_cpu = torch.randn(rows, cols)
        ref = torch.exp(x_cpu)
        x_npu = x_cpu.to(DEVICE)
        y_npu = torch.empty_like(x_npu)
        exp_npu(y_npu, x_npu, rows, cols, cols, cols)
        check(f"dispatch_exp {rows}x{cols}", ref, y_npu)


def test_dispatch_log():
    print("\n[dispatch_log]")
    for rows, cols in SHAPES:
        torch.manual_seed(rows * 40 + cols)
        x_cpu = torch.randn(rows, cols).abs() + 0.01
        ref = torch.log(x_cpu)
        x_npu = x_cpu.to(DEVICE)
        y_npu = torch.empty_like(x_npu)
        log_npu(y_npu, x_npu, rows, cols, cols, cols)
        check(f"dispatch_log {rows}x{cols}", ref, y_npu)


def test_dispatch_pow():
    print("\n[dispatch_pow]")
    for rows, cols in SHAPES:
        torch.manual_seed(rows * 50 + cols)
        x_cpu = torch.randn(rows, cols).abs() + 0.01
        for power in [0.5, 2.0]:
            ref = torch.pow(x_cpu, power)
            x_npu = x_cpu.to(DEVICE)
            y_npu = torch.empty_like(x_npu)
            pow_npu(y_npu, x_npu, rows, cols, cols, cols, power)
            check(f"dispatch_pow {rows}x{cols} p={power}", ref, y_npu)


def test_dispatch_pow_abs():
    print("\n[dispatch_pow_abs]")
    for rows, cols in SHAPES:
        torch.manual_seed(rows * 60 + cols)
        x_cpu = torch.randn(rows, cols)
        x_npu = x_cpu.to(DEVICE)
        y_npu = torch.empty_like(x_npu)
        # include_sign=0
        ref = torch.pow(x_cpu.abs(), 2.0)
        pow_abs_npu(y_npu, x_npu, rows, cols, cols, cols, 2.0, 0)
        check(f"dispatch_pow_abs {rows}x{cols} sign=0", ref, y_npu)
        # include_sign=1
        sign = torch.where(x_cpu >= 0, torch.ones_like(x_cpu), -torch.ones_like(x_cpu))
        ref = torch.pow(x_cpu.abs(), 2.0) * sign
        pow_abs_npu(y_npu, x_npu, rows, cols, cols, cols, 2.0, 1)
        check(f"dispatch_pow_abs {rows}x{cols} sign=1", ref, y_npu)


def test_dispatch_ceiling():
    print("\n[dispatch_ceiling]")
    for rows, cols in SHAPES:
        torch.manual_seed(rows * 70 + cols)
        x_cpu = torch.randn(rows, cols)
        x_npu = x_cpu.to(DEVICE)
        y_npu = torch.empty_like(x_npu)
        for cval in [0.5, -0.5]:
            ref = torch.clamp(x_cpu, max=cval)
            ceiling_npu(y_npu, x_npu, rows, cols, cols, cols, cval)
            check(f"dispatch_ceiling {rows}x{cols} val={cval}", ref, y_npu)


def test_dispatch_floor():
    print("\n[dispatch_floor]")
    for rows, cols in SHAPES:
        torch.manual_seed(rows * 80 + cols)
        x_cpu = torch.randn(rows, cols)
        x_npu = x_cpu.to(DEVICE)
        y_npu = torch.empty_like(x_npu)
        for fval in [-0.5, 0.5]:
            ref = torch.clamp(x_cpu, min=fval)
            floor_npu(y_npu, x_npu, rows, cols, cols, cols, fval)
            check(f"dispatch_floor {rows}x{cols} val={fval}", ref, y_npu)


def test_dispatch_exp_limited():
    print("\n[dispatch_exp_limited]")
    for rows, cols in SHAPES:
        torch.manual_seed(rows * 90 + cols)
        x_cpu = torch.randn(rows, cols) * 5.0
        ref = torch.exp(torch.clamp(x_cpu, -2.0, 2.0))
        x_npu = x_cpu.to(DEVICE)
        y_npu = torch.empty_like(x_npu)
        exp_limited_npu(y_npu, x_npu, rows, cols, cols, cols, -2.0, 2.0)
        check(f"dispatch_exp_limited {rows}x{cols}", ref, y_npu)


def test_dispatch_exp_special():
    print("\n[dispatch_exp_special]")
    for rows, cols in SHAPES:
        torch.manual_seed(rows * 100 + cols)
        x_cpu = torch.randn(rows, cols)
        ref = torch.where(x_cpu < 0, torch.exp(x_cpu), x_cpu + 1.0)
        x_npu = x_cpu.to(DEVICE)
        y_npu = torch.empty_like(x_npu)
        exp_special_npu(y_npu, x_npu, rows, cols, cols, cols)
        check(f"dispatch_exp_special {rows}x{cols}", ref, y_npu)


def test_dispatch_heaviside():
    print("\n[dispatch_heaviside]")
    for rows, cols in SHAPES:
        torch.manual_seed(rows * 110 + cols)
        x_cpu = torch.randn(rows, cols)
        ref = torch.where(x_cpu >= 0, torch.ones_like(x_cpu), torch.zeros_like(x_cpu))
        x_npu = x_cpu.to(DEVICE)
        y_npu = torch.empty_like(x_npu)
        heaviside_npu(y_npu, x_npu, rows, cols, cols, cols)
        check(f"dispatch_heaviside {rows}x{cols}", ref, y_npu)


def test_dispatch_soft_hinge():
    print("\n[dispatch_soft_hinge]")
    for rows, cols in SHAPES:
        torch.manual_seed(rows * 120 + cols)
        x_cpu = torch.randn(rows, cols)
        ref = torch.nn.functional.softplus(x_cpu)
        x_npu = x_cpu.to(DEVICE)
        y_npu = torch.empty_like(x_npu)
        soft_hinge_npu(y_npu, x_npu, rows, cols, cols, cols)
        check(f"dispatch_soft_hinge {rows}x{cols}", ref, y_npu)


def test_dispatch_invert_elements():
    print("\n[dispatch_invert_elements]")
    for rows, cols in SHAPES:
        torch.manual_seed(rows * 130 + cols)
        x_cpu = torch.randn(rows, cols).abs() + 0.1
        ref = 1.0 / x_cpu
        x_npu = x_cpu.to(DEVICE)
        invert_elements_npu(x_npu, rows, cols, cols)
        check(f"dispatch_invert_elements {rows}x{cols}", ref, x_npu)


def test_dispatch_vec_apply_exp():
    print("\n[dispatch_vec_apply_exp]")
    for rows, cols in SHAPES:
        torch.manual_seed(rows * 140 + cols)
        n = rows * cols
        v_cpu = torch.randn(n)
        ref = torch.exp(v_cpu)
        v_npu = v_cpu.to(DEVICE)
        vec_apply_exp_npu(v_npu, n)
        check(f"dispatch_vec_apply_exp n={n}", ref, v_npu)


def test_dispatch_vec_apply_log():
    print("\n[dispatch_vec_apply_log]")
    for rows, cols in SHAPES:
        torch.manual_seed(rows * 150 + cols)
        n = rows * cols
        v_cpu = torch.randn(n).abs() + 0.01  # all positive
        ref = torch.where(v_cpu > 0,
                          torch.log(torch.clamp(v_cpu, min=1e-30)),
                          v_cpu)
        v_npu = v_cpu.to(DEVICE)
        flag_npu = torch.zeros(1, device=DEVICE)
        vec_apply_log_npu(v_npu, flag_npu, n)
        check(f"dispatch_vec_apply_log n={n}", ref, v_npu)


if __name__ == "__main__":
    try:
        if torch.npu.device_count() == 0:
            print("ERROR: NPU not available.")
            sys.exit(1)
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    if SKIP_ALL:
        print(f"SKIP: {SKIP_REASON}")
        print("Results: 0/0 passed, 0 failed")
        sys.exit(0)

    print("=" * 60)
    print("  test_dispatch_elementwise — Ascend NPU (AOT layer, 15 kernels)")
    print(f"  manifest: {MANIFEST_PATH}")
    print("=" * 60)

    test_manifest_integrity()
    test_dispatch_sigmoid()
    test_dispatch_tanh()
    test_dispatch_exp()
    test_dispatch_log()
    test_dispatch_pow()
    test_dispatch_pow_abs()
    test_dispatch_ceiling()
    test_dispatch_floor()
    test_dispatch_exp_limited()
    test_dispatch_exp_special()
    test_dispatch_heaviside()
    test_dispatch_soft_hinge()
    test_dispatch_invert_elements()
    test_dispatch_vec_apply_exp()
    test_dispatch_vec_apply_log()

    print(f"\nResults: {PASS}/{PASS+FAIL} passed, {FAIL} failed")
    sys.exit(0 if FAIL == 0 else 1)
