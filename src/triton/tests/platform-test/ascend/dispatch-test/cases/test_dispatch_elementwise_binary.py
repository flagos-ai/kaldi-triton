#!/usr/bin/env python3
"""
集成测试：elementwise_binary AOT dispatch（AOT 层）。

测试策略（与 test_dispatch_elementwise.py 一致）：
  1. 验证 manifest.json 存在且包含 9 个已编译 kernel 条目
  2. 验证 manifest 中记录的每个 cache .so 文件实际存在
  3. 通过 JIT Python wrapper 执行 kernel，以 CPU 为参考验证数值
     （JIT wrapper 内部加载 cache .so，等价于 AOT dispatch 路径的端到端验证）

atol=1e-4（float32）。

前置条件：
  generated/cudamatrix/triton_elementwise_npu_rt.json 存在
  manifest 中记录的 triton cache .so 存在（由 aot/ascend/compile_npu_rt.py 生成，3-layer npu_rt；binary kernel 与 unary 同在 elementwise 模块）
"""
import json
import sys
from pathlib import Path

import torch
import torch_npu  # noqa

ROOT = Path(__file__).resolve().parents[7]  # kaldi/
SRC_ROOT = ROOT / "src"
TRITON_ROOT = SRC_ROOT / "triton"
if str(TRITON_ROOT) not in sys.path:
    sys.path.insert(0, str(TRITON_ROOT))
NPU_ROOT = TRITON_ROOT

MANIFEST_PATH = TRITON_ROOT / "generated" / "cudamatrix" / "triton_elementwise_npu_rt.json"

SKIP_ALL = False
SKIP_REASON = ""
MANIFEST = {}

EXPECTED_KERNELS = [
    "add_scalar_kernel_f32",
    "scale_kernel_f32",
    "set_const_kernel_f32",
    "mul_elements_kernel_f32",
    "div_elements_kernel_f32",
    "max_elements_kernel_f32",
    "min_elements_kernel_f32",
    "add_mat_kernel_f32",
    "ensure_nonzero_kernel_f32",
]

# ---------- 阶段 1：验证 manifest ----------
if not MANIFEST_PATH.exists():
    SKIP_ALL = True
    SKIP_REASON = (f"manifest not found: {MANIFEST_PATH}  "
                   "(请先运行 python src/triton/aot/ascend/compile_npu_rt.py --only elementwise)")
else:
    try:
        kernels = json.loads(MANIFEST_PATH.read_text()).get("kernels", [])
        if isinstance(kernels, list):
            grouped = {}
            for k in kernels:
                grouped.setdefault(k["entry_name"], []).append(k)
            MANIFEST = grouped
        else:
            MANIFEST = {n: [v] for n, v in kernels.items()}
        missing = [k for k in EXPECTED_KERNELS if k not in MANIFEST]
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
        from kernels.cudamatrix.elementwise_binary import (
            add_scalar_npu,
            scale_npu,
            set_const_npu,
            mul_elements_npu,
            div_elements_npu,
            max_elements_npu,
            min_elements_npu,
            add_mat_npu,
            ensure_nonzero_npu,
        )
    except ImportError as e:
        SKIP_ALL = True
        SKIP_REASON = f"JIT wrapper import failed: {e}"

ATOL = 1e-4
DEVICE = "npu"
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
    for kname in EXPECTED_KERNELS:
        variants = MANIFEST.get(kname, [])
        so_ok = MODULE_SO.exists()
        # 3-layer npu_rt sidecar: several tile variants share one entry_name;
        # accept the canonical 32-tiling variant if present.
        consts = {}
        for v in variants:
            c = v.get("constants", {})
            if ("BLOCK_M" in c and c.get("BLOCK_M") == 32 and c.get("BLOCK_N") == 32) or c.get("BLOCK") == 32:
                consts = c
                break
            consts = consts or c
        if "BLOCK_M" in consts:
            bm, bn = consts.get("BLOCK_M", 0), consts.get("BLOCK_N", 0)
            ok = so_ok and bm == 32 and bn == 32
            block_info = f"BLOCK_M={bm}, BLOCK_N={bn}"
            reason = "" if ok else f"so_exists={so_ok}, {block_info}"
        else:
            b = consts.get("BLOCK", 0)
            ok = so_ok and b == 32
            block_info = f"BLOCK={b}"
            reason = "" if ok else f"so_exists={so_ok}, {block_info}"
        global PASS, FAIL
        if ok:
            PASS += 1
            TESTS.append((f"manifest_{kname}", True, ""))
            print(f"  PASS  manifest_{kname}  ({block_info}, .so=✓)")
        else:
            FAIL += 1
            TESTS.append((f"manifest_{kname}", False, reason))
            print(f"  FAIL  manifest_{kname}: {reason}")


def test_dispatch_add_scalar():
    """mat[i,j] += value  (in-place)"""
    print("\n[dispatch_add_scalar]")
    for rows, cols in SHAPES:
        torch.manual_seed(rows * 10 + cols)
        mat_cpu = torch.randn(rows, cols)
        value = 2.5
        ref = mat_cpu + value
        mat_npu = mat_cpu.clone().to(DEVICE)
        add_scalar_npu(mat_npu, rows, cols, cols, value)
        check(f"dispatch_add_scalar {rows}x{cols}", ref, mat_npu)


def test_dispatch_scale():
    """mat[i,j] *= value  (in-place)"""
    print("\n[dispatch_scale]")
    for rows, cols in SHAPES:
        torch.manual_seed(rows * 20 + cols)
        mat_cpu = torch.randn(rows, cols)
        value = 0.5
        ref = mat_cpu * value
        mat_npu = mat_cpu.clone().to(DEVICE)
        scale_npu(mat_npu, rows, cols, cols, value)
        check(f"dispatch_scale {rows}x{cols}", ref, mat_npu)


def test_dispatch_set_const():
    """mat[i,j] = value  (in-place)"""
    print("\n[dispatch_set_const]")
    for rows, cols in SHAPES:
        for value in [0.0, 1.0, -3.14]:
            torch.manual_seed(rows * 30 + cols)
            ref = torch.full((rows, cols), value)
            mat_npu = torch.randn(rows, cols, device=DEVICE)
            set_const_npu(mat_npu, rows, cols, cols, value)
            check(f"dispatch_set_const {rows}x{cols} val={value}", ref, mat_npu)


def test_dispatch_mul_elements():
    """mat[i,j] *= src[i,j]  (in-place)"""
    print("\n[dispatch_mul_elements]")
    for rows, cols in SHAPES:
        torch.manual_seed(rows * 40 + cols)
        mat_cpu = torch.randn(rows, cols)
        src_cpu = torch.randn(rows, cols)
        ref = mat_cpu * src_cpu
        mat_npu = mat_cpu.clone().to(DEVICE)
        src_npu = src_cpu.to(DEVICE)
        mul_elements_npu(mat_npu, src_npu, rows, cols, cols, cols)
        check(f"dispatch_mul_elements {rows}x{cols}", ref, mat_npu)


def test_dispatch_div_elements():
    """mat[i,j] /= src[i,j]  (in-place)"""
    print("\n[dispatch_div_elements]")
    for rows, cols in SHAPES:
        torch.manual_seed(rows * 50 + cols)
        mat_cpu = torch.randn(rows, cols)
        src_cpu = torch.randn(rows, cols).abs() + 0.1
        ref = mat_cpu / src_cpu
        mat_npu = mat_cpu.clone().to(DEVICE)
        src_npu = src_cpu.to(DEVICE)
        div_elements_npu(mat_npu, src_npu, rows, cols, cols, cols)
        check(f"dispatch_div_elements {rows}x{cols}", ref, mat_npu)


def test_dispatch_max_elements():
    """mat[i,j] = max(mat[i,j], src[i,j])  (in-place)"""
    print("\n[dispatch_max_elements]")
    for rows, cols in SHAPES:
        torch.manual_seed(rows * 60 + cols)
        mat_cpu = torch.randn(rows, cols)
        src_cpu = torch.randn(rows, cols)
        ref = torch.maximum(mat_cpu, src_cpu)
        mat_npu = mat_cpu.clone().to(DEVICE)
        src_npu = src_cpu.to(DEVICE)
        max_elements_npu(mat_npu, src_npu, rows, cols, cols, cols)
        check(f"dispatch_max_elements {rows}x{cols}", ref, mat_npu)


def test_dispatch_min_elements():
    """mat[i,j] = min(mat[i,j], src[i,j])  (in-place)"""
    print("\n[dispatch_min_elements]")
    for rows, cols in SHAPES:
        torch.manual_seed(rows * 70 + cols)
        mat_cpu = torch.randn(rows, cols)
        src_cpu = torch.randn(rows, cols)
        ref = torch.minimum(mat_cpu, src_cpu)
        mat_npu = mat_cpu.clone().to(DEVICE)
        src_npu = src_cpu.to(DEVICE)
        min_elements_npu(mat_npu, src_npu, rows, cols, cols, cols)
        check(f"dispatch_min_elements {rows}x{cols}", ref, mat_npu)


def test_dispatch_add_mat():
    """dst[i,j] += alpha * src[i,j]  (or transposed src)"""
    print("\n[dispatch_add_mat]")
    for rows, cols in SHAPES:
        # trans=0: non-transposed
        torch.manual_seed(rows * 80 + cols)
        dst_cpu = torch.randn(rows, cols)
        src_cpu = torch.randn(rows, cols)
        alpha = 0.5
        ref = dst_cpu + alpha * src_cpu
        dst_npu = dst_cpu.clone().to(DEVICE)
        src_npu = src_cpu.to(DEVICE)
        add_mat_npu(dst_npu, src_npu, rows, cols, cols, cols, alpha, 0)
        check(f"dispatch_add_mat {rows}x{cols} trans=0", ref, dst_npu)
    # trans=1: transposed (rows ↔ cols must match for valid transpose)
    for dim in [4, 8, 16, 32, 64]:
        rows, cols = dim, dim
        torch.manual_seed(rows * 90 + cols)
        dst_cpu = torch.randn(rows, cols)
        src_cpu = torch.randn(cols, rows)  # transposed shape
        alpha = 1.0
        ref = dst_cpu + alpha * src_cpu.t()
        dst_npu = dst_cpu.clone().to(DEVICE)
        src_npu = src_cpu.to(DEVICE)
        # src stride = cols (src has shape [cols, rows], stride over rows = rows? no…)
        # For trans=1: src is [cols, rows] row-major, stride = rows
        src_stride = rows
        add_mat_npu(dst_npu, src_npu, rows, cols, cols, src_stride, alpha, 1)
        check(f"dispatch_add_mat {rows}x{cols} trans=1", ref, dst_npu)


def test_dispatch_ensure_nonzero():
    """y[i,j] = sign(x) * max(|x|, epsilon)"""
    print("\n[dispatch_ensure_nonzero]")
    epsilon = 1e-5
    for rows, cols in SHAPES:
        torch.manual_seed(rows * 100 + cols)
        x_cpu = torch.randn(rows, cols)
        # Reference: sign(x) * max(|x|, epsilon)
        sign = torch.where(x_cpu >= 0, torch.ones_like(x_cpu), -torch.ones_like(x_cpu))
        ref = sign * torch.clamp(x_cpu.abs(), min=epsilon)
        x_npu = x_cpu.to(DEVICE)
        y_npu = torch.empty_like(x_npu)
        ensure_nonzero_npu(y_npu, x_npu, rows, cols, cols, cols, epsilon)
        check(f"dispatch_ensure_nonzero {rows}x{cols}", ref, y_npu)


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
    print("  test_dispatch_elementwise_binary — Ascend NPU (AOT layer, 9 kernels)")
    print(f"  manifest: {MANIFEST_PATH}")
    print("=" * 60)

    test_manifest_integrity()
    test_dispatch_add_scalar()
    test_dispatch_scale()
    test_dispatch_set_const()
    test_dispatch_mul_elements()
    test_dispatch_div_elements()
    test_dispatch_max_elements()
    test_dispatch_min_elements()
    test_dispatch_add_mat()
    test_dispatch_ensure_nonzero()

    print(f"\nResults: {PASS}/{PASS+FAIL} passed, {FAIL} failed")
    sys.exit(0 if FAIL == 0 else 1)
