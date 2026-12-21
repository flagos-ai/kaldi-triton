#!/usr/bin/env python3
"""Dispatch-test case for cudamatrix/training_ops on Ascend NPU."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401


ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = ROOT / "src" / "triton"
if str(TRITON_ROOT) not in sys.path:
    sys.path.insert(0, str(TRITON_ROOT))

from kernels.cudamatrix.training_ops import (  # noqa: E402
    find_row_max_id_triton,
    regularize_l1_triton,
    set_bias_params_triton,
)


MANIFEST_PATH = TRITON_ROOT / "generated" / "cudamatrix" / "triton_training_ops_npu_rt.json"
ATOL = 1e-4
DEVICE = "npu"
PASS = 0
FAIL = 0
EXPECTED_KERNELS = {
    # npu_rt sidecar entry names (JIT kernel function names).
    "set_bias_params_kernel_f32",
    "regularize_l1_kernel_f32",
    "find_row_max_id_kernel_f32",
}


def _check(name: str, ref_cpu: torch.Tensor, out_npu: torch.Tensor, atol: float = ATOL) -> None:
    global PASS, FAIL
    out_cpu = out_npu.cpu().float()
    ref = ref_cpu.float()
    ok = torch.allclose(ref, out_cpu, atol=atol, rtol=atol)
    diff = (out_cpu - ref).abs().max().item()
    if ok:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}: max_diff={diff:.2e}")


def _check_int(name: str, ref_cpu: torch.Tensor, out_npu: torch.Tensor) -> None:
    global PASS, FAIL
    out_cpu = out_npu.cpu()
    ok = bool((ref_cpu == out_cpu).all().item())
    if ok:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}: n_wrong={(ref_cpu != out_cpu).sum().item()}")


def _check_manifest() -> None:
    global PASS, FAIL
    if not MANIFEST_PATH.exists():
        FAIL += 1
        print(f"  FAIL  manifest_missing: {MANIFEST_PATH}")
        return
    payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    kernels = payload.get("kernels", {})
    if isinstance(kernels, list):  # 3-layer npu_rt sidecar
        kernels = {k["entry_name"]: k for k in kernels}
    missing = [k for k in EXPECTED_KERNELS if k not in kernels]
    if missing:
        FAIL += 1
        print(f"  FAIL  manifest_missing_kernels: {missing}")
        return
    # 3-layer npu_rt sidecar has no artifacts.primary; the module .so is
    # the shipping artifact.
    primary = MANIFEST_PATH.parent / "triton_training_ops.so"
    if not primary.exists():
        FAIL += 1
        print(f"  FAIL  npu_rt_so_missing: {primary}")
        return
    PASS += 1
    print(f"  PASS  manifest_loaded kernels={sorted(EXPECTED_KERNELS)} primary={primary}")


def _run_set_bias_params() -> None:
    print("\n[dispatch_set_bias_params]")
    cases = [
        (16, 0.1, 2.0, 10.0),
        (32, 0.3, 4.0, 20.0),
        (64, 0.5, 8.0, 64.0),
        (128, 0.8, 1.5, 128.0),
        (33, 0.25, 3.0, 11.0),
    ]
    for n, param_1, param_2, param_3 in cases:
        v_cpu = torch.randn(n)
        ratio_target = torch.rand(n) * 0.9 + 0.05
        a_cpu = ratio_target * param_3
        ref = v_cpu.clone()
        ratio = a_cpu / param_3
        low = ratio < param_1
        high = ratio > param_1
        factor_low = torch.minimum(torch.tensor(param_1) / ratio.clamp_min(1e-12), torch.tensor(param_2))
        factor_high = torch.minimum(ratio / torch.tensor(param_1), torch.tensor(param_2))
        ref[low] = ref[low] / factor_low[low]
        ref[high] = ref[high] * factor_high[high]

        v_npu = v_cpu.to(DEVICE)
        a_npu = a_cpu.to(DEVICE)
        flag = torch.zeros(1, dtype=torch.int32, device=DEVICE)
        set_bias_params_triton(v_npu, a_npu, param_1, param_2, param_3, flag, n)
        torch.npu.synchronize()
        _check(f"dispatch_set_bias_params n={n}", ref, v_npu)


def _run_regularize_l1() -> None:
    print("\n[dispatch_regularize_l1]")
    cases = [
        (1, 16, 0.01, 0.1),
        (1, 64, 0.1, 0.01),
        (4, 32, 0.001, 0.5),
        (8, 64, 0.05, 0.25),
        (3, 33, 0.02, 0.2),
    ]
    for rows, cols, l1, lr in cases:
        wei_cpu = torch.randn(rows, cols)
        grad_cpu = torch.randn(rows, cols)
        ref_wei = wei_cpu.clone()
        ref_grad = grad_cpu.clone()
        nonzero = ref_wei != 0.0
        l1_signed = torch.where(ref_wei >= 0.0, torch.full_like(ref_wei, l1), torch.full_like(ref_wei, -l1))
        after = ref_wei - lr * ref_grad - l1_signed
        sign_changed = ((after > 0.0) != (ref_wei > 0.0)) & nonzero
        ref_wei = torch.where(sign_changed, torch.zeros_like(ref_wei), torch.where(nonzero, ref_wei - l1_signed, ref_wei))
        ref_grad = torch.where(sign_changed, torch.zeros_like(ref_grad), ref_grad)

        wei_npu = wei_cpu.to(DEVICE)
        grad_npu = grad_cpu.to(DEVICE)
        regularize_l1_triton(wei_npu, grad_npu, l1, lr, rows, cols, wei_npu.stride(0), grad_npu.stride(0))
        torch.npu.synchronize()
        _check(f"dispatch_regularize_l1 wei {rows}x{cols}", ref_wei, wei_npu)
        _check(f"dispatch_regularize_l1 grad {rows}x{cols}", ref_grad, grad_npu)


def _run_find_row_max_id() -> None:
    print("\n[dispatch_find_row_max_id]")
    cases = [(4, 8), (16, 32), (32, 64), (128, 256), (33, 33)]
    for rows, cols in cases:
        mat_cpu = torch.randn(rows, cols)
        ref_id = mat_cpu.argmax(dim=1).to(torch.int32)
        ref_val = mat_cpu.max(dim=1).values
        mat_npu = mat_cpu.to(DEVICE)
        out_val = torch.zeros(rows, device=DEVICE)
        out_id = torch.zeros(rows, dtype=torch.int32, device=DEVICE)
        find_row_max_id_triton(mat_npu, out_val, out_id, rows, cols, mat_npu.stride(0))
        torch.npu.synchronize()
        _check(f"dispatch_find_row_max_val {rows}x{cols}", ref_val, out_val)
        _check_int(f"dispatch_find_row_max_id {rows}x{cols}", ref_id, out_id)


def main() -> int:
    try:
        if torch.npu.device_count() == 0:
            print("ERROR: NPU not available.")
            return 1
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1

    _check_manifest()
    if FAIL:
        print(f"\nResults: {PASS}/{PASS + FAIL} passed, {FAIL} failed")
        return 1

    _run_set_bias_params()
    _run_regularize_l1()
    _run_find_row_max_id()

    print(f"\nResults: {PASS}/{PASS + FAIL} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
