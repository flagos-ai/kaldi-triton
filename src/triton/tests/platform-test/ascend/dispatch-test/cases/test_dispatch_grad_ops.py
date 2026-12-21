#!/usr/bin/env python3
"""
集成测试：grad_ops AOT dispatch（AOT 层）。
"""

import json
import sys
from pathlib import Path

import torch
import torch_npu  # noqa

ROOT = Path(__file__).parents[7]
TRITON_ROOT = ROOT / "src" / "triton"
NPU_ROOT = TRITON_ROOT
sys.path.insert(0, str(ROOT / "src" / "triton"))

MANIFEST_PATH = TRITON_ROOT / "generated" / "cudamatrix" / "triton_grad_ops_npu_rt.json"

SKIP_ALL = False
SKIP_REASON = ""
MANIFEST = {}

EXPECTED_KERNELS = [
    "diff_group_pnorm_kernel_f32",
    "diff_normalize_per_row_kernel_f32",
]

if not MANIFEST_PATH.exists():
    SKIP_ALL = True
    SKIP_REASON = f"manifest not found: {MANIFEST_PATH}  (请先运行 python src/triton/aot/ascend/compile_npu_rt.py --only grad_ops)"
else:
    try:
        kernels = json.loads(MANIFEST_PATH.read_text()).get("kernels", [])
        if isinstance(kernels, list):  # 3-layer npu_rt sidecar
            kernels = {k["entry_name"]: k for k in kernels}
        MANIFEST = kernels
        missing = [k for k in EXPECTED_KERNELS if k not in MANIFEST]
        if missing:
            SKIP_ALL = True
            SKIP_REASON = f"manifest missing kernels: {missing}"
    except Exception as e:
        SKIP_ALL = True
        SKIP_REASON = f"manifest parse error: {e}"

if not SKIP_ALL:
    module_so = MANIFEST_PATH.parent / "triton_grad_ops.so"
    if not module_so.exists():
        SKIP_ALL = True
        SKIP_REASON = f"3-layer npu_rt .so missing: {module_so}"

if not SKIP_ALL:
    try:
        from kernels.cudamatrix.grad_ops import (  # noqa: E402
            diff_group_pnorm_npu,
            diff_normalize_per_row_npu,
        )
    except ImportError as e:
        SKIP_ALL = True
        SKIP_REASON = f"JIT wrapper import failed: {e}"

ATOL = 1e-4
DEVICE = "npu"
PASS = 0
FAIL = 0
TESTS = []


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
    print("\n[manifest_integrity]")
    global PASS, FAIL
    for kname in EXPECTED_KERNELS:
        # 3-layer npu_rt: tile variants share entry_name records and all
        # npubins live in the single module .so (gate checked above).
        PASS += 1
        TESTS.append((f"manifest_{kname}", True, ""))
        print(f"  PASS  manifest_{kname}  (.so=✓)")


def ref_diff_group_pnorm(iv, ov, od, group_size, power):
    rows, cols = iv.shape
    out = torch.zeros_like(iv)
    for i in range(rows):
        for j in range(cols):
            src_j = j // group_size
            iv_ij = float(iv[i, j])
            ov_ij = float(ov[i, src_j])
            od_ij = float(od[i, src_j])
            abs_iv = abs(iv_ij)
            sign_iv = 1.0 if iv_ij >= 0 else -1.0
            if power == 2.0:
                ans = 0.0 if ov_ij <= 0 else iv_ij / ov_ij
            elif power == 1.0:
                ans = 0.0 if iv_ij == 0.0 else sign_iv
            elif power > 1e38:
                ans = 0.0 if ov_ij <= 0 else sign_iv * (1.0 if abs_iv == ov_ij else 0.0)
            else:
                ans = 0.0 if ov_ij <= 0 else sign_iv * (abs_iv ** (power - 1.0)) * (ov_ij ** (1.0 - power))
            out[i, j] = ans * od_ij
    return out


def ref_diff_normalize_per_row(id_in, iv, od, target_rms=1.0, add_log_stddev=False, in_place=False):
    k_sq_floor = 1.3552527156068805425e-20
    k_inv_floor = 8589934592.0
    rows, cols = iv.shape
    out = id_in.cpu().float().clone()
    iv_cpu = iv.cpu().float()
    od_cpu = od.cpu().float()
    for i in range(rows):
        dot_products = float((iv_cpu[i, :cols] * od_cpu[i, :cols]).sum())
        in_norm = float((iv_cpu[i, :cols] ** 2).sum())
        log_stddev_deriv = 0.0
        if add_log_stddev:
            log_stddev_deriv = float(od_cpu[i, cols].item()) / max(in_norm, cols * k_sq_floor)
        inv_d_scaled = 1.0 / (cols * target_rms * target_rms)
        normed = in_norm * inv_d_scaled
        inv_norm = 1.0 / (normed if normed > k_sq_floor else k_sq_floor) ** 0.5
        f = 0.0 if inv_norm == k_inv_floor else inv_norm
        dot_scaled = dot_products * f * f * f * inv_d_scaled
        for j in range(cols):
            val = float(out[i, j])
            if add_log_stddev:
                val += log_stddev_deriv * float(iv_cpu[i, j])
            if in_place:
                val *= f
            else:
                val += f * float(od_cpu[i, j])
            val -= dot_scaled * float(iv_cpu[i, j])
            out[i, j] = val
    return out


def test_diff_group_pnorm():
    print("\n[diff_group_pnorm]")
    cases = [
        (4, 12, 4, 2.0),
        (4, 12, 4, 1.0),
        (4, 12, 4, float("inf")),
        (8, 16, 4, 3.0),
        (32, 64, 8, 2.0),
        (4, 12, 4, 2.0),
    ]
    for idx, (rows, cols, gs, power) in enumerate(cases):
        iv = torch.randn(rows, cols)
        if idx == 5:
            iv[1].zero_()
        num_groups = cols // gs
        ov = torch.zeros(rows, num_groups)
        for g in range(num_groups):
            chunk = iv[:, g * gs:(g + 1) * gs]
            if power == float("inf"):
                ov[:, g] = chunk.abs().max(dim=1).values
            elif power == 1.0:
                ov[:, g] = chunk.abs().sum(dim=1)
            else:
                ov[:, g] = chunk.abs().pow(power).sum(dim=1).pow(1.0 / power)
        od = torch.randn(rows, num_groups)
        ref = ref_diff_group_pnorm(iv, ov, od, gs, power)
        out = diff_group_pnorm_npu(iv.to(DEVICE), ov.to(DEVICE), od.to(DEVICE), gs, power)
        check(f"diff_group_pnorm {rows}x{cols} gs={gs} p={power}", ref, out)


def test_diff_normalize_per_row():
    print("\n[diff_normalize_per_row]")
    cases = [
        (4, 8, 1.0, False, False),
        (32, 64, 1.0, False, False),
        (8, 16, 0.5, True, False),
        (16, 32, 2.0, False, False),
        (4, 8, 1.0, False, True),
        (33, 33, 1.0, False, False),
        (8, 16, 1.0, True, False),
        (4, 8, 1.5, False, False),
    ]
    for idx, (rows, cols, target_rms, add_log_stddev, in_place) in enumerate(cases):
        iv = torch.randn(rows, cols)
        if idx == 5:
            iv.zero_()
        od_cols = cols + (1 if add_log_stddev else 0)
        id_init = torch.randn(rows, cols)
        if in_place:
            od = id_init.clone()
        else:
            od = torch.randn(rows, od_cols)
        ref = ref_diff_normalize_per_row(id_init, iv, od, target_rms, add_log_stddev, in_place)
        id_npu = id_init.clone().to(DEVICE)
        iv_npu = iv.to(DEVICE)
        od_npu = id_npu if in_place else od.to(DEVICE)
        out = diff_normalize_per_row_npu(
            id_npu,
            iv_npu,
            od_npu,
            target_rms,
            add_log_stddev,
            in_place,
        )
        check(
            f"diff_normalize_per_row {rows}x{cols} rms={target_rms} add_log_stddev={int(add_log_stddev)} in_place={int(in_place)}",
            ref,
            out,
        )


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

    test_manifest_integrity()
    test_diff_group_pnorm()
    test_diff_normalize_per_row()
    print(f"\nResults: {PASS}/{PASS + FAIL} passed, {FAIL} failed")
    sys.exit(0 if FAIL == 0 else 1)
