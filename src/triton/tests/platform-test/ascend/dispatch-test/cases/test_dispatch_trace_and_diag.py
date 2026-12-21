#!/usr/bin/env python3
"""Dispatch-test case for cudamatrix/trace_diag on Ascend NPU."""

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

from kernels.cudamatrix.trace_and_diag import (  # noqa: E402
    add_diag_mat_mat_MN_npu,
    add_diag_mat_mat_MTN_npu,
    add_diag_mat_mat_npu,
    add_diag_packed_npu,
    scale_diag_packed_npu,
    set_diag_npu,
    set_diag_packed_npu,
    trace_mat_mat_npu,
    trace_mat_mat_trans_npu,
    vec_copy_diag_from_packed_npu,
)


MANIFEST_PATH = TRITON_ROOT / "generated" / "cudamatrix" / "triton_trace_diag_npu_rt.json"
DEVICE = "npu"
ATOL = 1e-4
PASS = 0
FAIL = 0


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


def _check_scalar(name: str, ref_val: float, out_npu: torch.Tensor, atol: float = ATOL) -> None:
    global PASS, FAIL
    out_val = out_npu.cpu().item()
    ok = abs(out_val - ref_val) < atol
    if ok:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}: diff={abs(out_val - ref_val):.2e}")


def _check_manifest() -> None:
    global PASS, FAIL
    if not MANIFEST_PATH.exists():
        FAIL += 1
        print(f"  FAIL  manifest_missing: {MANIFEST_PATH}")
        return
    payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if payload.get("module") != "trace_diag":
        FAIL += 1
        print(f"  FAIL  manifest_module_mismatch: {payload.get('module')!r}")
        return
    module_so = MANIFEST_PATH.parent / "triton_trace_diag.so"
    if not module_so.exists():
        FAIL += 1
        print(f"  FAIL  npu_rt_so_missing: {module_so}")
        return
    # ABI completeness: the sidecar lists npubin variants, so the real
    # contract is the triton_* entry points exported by the 3-layer .so.
    import ctypes
    lib = ctypes.CDLL(str(module_so))
    expected = [
        "triton_trace_mat_mat_trans_f32",
        "triton_trace_mat_mat_f32",
        "triton_add_diag_mat_mat_MNT_f32",
        "triton_add_diag_mat_mat_MTN_f32",
        "triton_add_diag_mat_mat_MN_f32",
        "triton_set_diag_f32",
        "triton_set_diag_packed_f32",
        "triton_add_diag_packed_f32",
        "triton_scale_diag_packed_f32",
        "triton_vec_copy_diag_from_packed_f32",
    ]
    missing = [k for k in expected if not hasattr(lib, k)]
    if missing:
        FAIL += 1
        print(f"  FAIL  npu_rt_symbols_missing: {missing}")
        return
    PASS += 1
    print(f"  PASS  manifest_loaded kernels={len(expected)}")


def _pi(i: int, j: int) -> int:
    return i * (i + 1) // 2 + j


def _run_trace_mat_mat_trans() -> None:
    print("\n[dispatch_trace_mat_mat_trans]")
    for n in [4, 16, 32, 64, 33]:
        A_cpu = torch.randn(n, n)
        B_cpu = torch.randn(n, n)
        ref = float((A_cpu * B_cpu).sum().item())
        out_npu = torch.zeros(1, device=DEVICE)
        trace_mat_mat_trans_npu(out_npu, A_cpu.to(DEVICE), B_cpu.to(DEVICE), n, n)
        _check_scalar(f"dispatch_trace_mat_mat_trans n={n}", ref, out_npu)


def _run_trace_mat_mat() -> None:
    print("\n[dispatch_trace_mat_mat]")
    for n in [4, 16, 32, 64, 33]:
        A_cpu = torch.randn(n, n)
        B_cpu = torch.randn(n, n)
        ref = float(torch.mm(A_cpu, B_cpu).diagonal().sum().item())
        out_npu = torch.zeros(1, device=DEVICE)
        trace_mat_mat_npu(out_npu, A_cpu.to(DEVICE), B_cpu.to(DEVICE), n, n)
        _check_scalar(f"dispatch_trace_mat_mat n={n}", ref, out_npu)


def _run_add_diag_mat_mat() -> None:
    print("\n[dispatch_add_diag_mat_mat]")
    for n in [4, 16, 32, 64, 33]:
        A_cpu = torch.randn(n, n)
        B_cpu = torch.randn(n, n)
        d_cpu = torch.randn(n)
        alpha = 0.5
        beta = 1.0
        ref = alpha * (A_cpu * B_cpu).sum(dim=1) + beta * d_cpu
        d_npu = d_cpu.clone().to(DEVICE)
        add_diag_mat_mat_npu(d_npu, A_cpu.to(DEVICE), B_cpu.to(DEVICE), alpha, beta, n, n, n, n)
        _check(f"dispatch_add_diag_mat_mat n={n}", ref, d_npu)


def _run_add_diag_mat_mat_mtn() -> None:
    print("\n[dispatch_add_diag_mat_mat_MTN]")
    for n in [4, 16, 32, 64, 33]:
        A_cpu = torch.randn(n, n)
        B_cpu = torch.randn(n, n)
        d_cpu = torch.randn(n)
        alpha = 0.25
        beta = 0.75
        ref = alpha * (A_cpu * B_cpu).sum(dim=0) + beta * d_cpu
        d_npu = d_cpu.clone().to(DEVICE)
        add_diag_mat_mat_MTN_npu(d_npu, A_cpu.to(DEVICE), B_cpu.to(DEVICE), alpha, beta, n, n, n, n)
        _check(f"dispatch_add_diag_mat_mat_MTN n={n}", ref, d_npu)


def _run_add_diag_mat_mat_mn() -> None:
    print("\n[dispatch_add_diag_mat_mat_MN]")
    for n in [4, 16, 32, 64, 33]:
        A_cpu = torch.randn(n, n)
        B_cpu = torch.randn(n, n)
        d_cpu = torch.randn(n)
        alpha = 1.25
        beta = 0.5
        ref = alpha * torch.sum(A_cpu * B_cpu.transpose(0, 1), dim=1) + beta * d_cpu
        d_npu = d_cpu.clone().to(DEVICE)
        add_diag_mat_mat_MN_npu(d_npu, A_cpu.to(DEVICE), B_cpu.to(DEVICE), alpha, beta, n, n, n, n)
        _check(f"dispatch_add_diag_mat_mat_MN n={n}", ref, d_npu)


def _run_set_diag() -> None:
    print("\n[dispatch_set_diag]")
    for n in [4, 16, 32, 64, 33]:
        mat_cpu = torch.randn(n, n)
        vec_cpu = torch.randn(n)
        ref = mat_cpu.clone()
        ref.diagonal().copy_(vec_cpu)
        mat_npu = mat_cpu.clone().to(DEVICE)
        set_diag_npu(mat_npu, vec_cpu.to(DEVICE), n)
        _check(f"dispatch_set_diag n={n}", ref, mat_npu)


def _run_set_diag_packed() -> None:
    print("\n[dispatch_set_diag_packed]")
    for n in [4, 8, 16, 32, 33]:
        size = n * (n + 1) // 2
        packed_cpu = torch.randn(size)
        vec_cpu = torch.randn(n)
        ref = packed_cpu.clone()
        for i in range(n):
            ref[_pi(i, i)] = vec_cpu[i]
        packed_npu = packed_cpu.clone().to(DEVICE)
        set_diag_packed_npu(packed_npu, vec_cpu.to(DEVICE), n)
        _check(f"dispatch_set_diag_packed n={n}", ref, packed_npu)


def _run_add_diag_packed() -> None:
    print("\n[dispatch_add_diag_packed]")
    for n in [4, 8, 16, 32, 33]:
        size = n * (n + 1) // 2
        packed_cpu = torch.randn(size)
        vec_cpu = torch.randn(n)
        alpha = 0.5
        ref = packed_cpu.clone()
        for i in range(n):
            ref[_pi(i, i)] += alpha * vec_cpu[i]
        packed_npu = packed_cpu.clone().to(DEVICE)
        add_diag_packed_npu(packed_npu, vec_cpu.to(DEVICE), alpha, n)
        _check(f"dispatch_add_diag_packed n={n}", ref, packed_npu)


def _run_scale_diag_packed() -> None:
    print("\n[dispatch_scale_diag_packed]")
    for n in [4, 8, 16, 32, 33]:
        size = n * (n + 1) // 2
        packed_cpu = torch.randn(size)
        alpha = 2.0
        ref = packed_cpu.clone()
        for i in range(n):
            ref[_pi(i, i)] *= alpha
        packed_npu = packed_cpu.clone().to(DEVICE)
        scale_diag_packed_npu(packed_npu, alpha, n)
        _check(f"dispatch_scale_diag_packed n={n}", ref, packed_npu)


def _run_vec_copy_diag_from_packed() -> None:
    print("\n[dispatch_vec_copy_diag_from_packed]")
    for n in [4, 8, 16, 32, 33]:
        size = n * (n + 1) // 2
        packed_cpu = torch.randn(size)
        ref = torch.tensor([packed_cpu[_pi(i, i)] for i in range(n)], dtype=torch.float32)
        packed_npu = packed_cpu.to(DEVICE)
        out_npu = torch.zeros(n, device=DEVICE)
        vec_copy_diag_from_packed_npu(out_npu, packed_npu, n)
        _check(f"dispatch_vec_copy_diag_from_packed n={n}", ref, out_npu)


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

    _run_trace_mat_mat_trans()
    _run_trace_mat_mat()
    _run_add_diag_mat_mat()
    _run_add_diag_mat_mat_mtn()
    _run_add_diag_mat_mat_mn()
    _run_set_diag()
    _run_set_diag_packed()
    _run_add_diag_packed()
    _run_scale_diag_packed()
    _run_vec_copy_diag_from_packed()

    print(f"\nResults: {PASS}/{PASS + FAIL} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
