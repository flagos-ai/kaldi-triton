#!/usr/bin/env python3
"""Dispatch-test case for cudamatrix/softmax_norm on Ascend NPU."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401


ROOT = Path(__file__).resolve().parents[7]
SRC_ROOT = ROOT / "src"
TRITON_ROOT = SRC_ROOT / "triton"
NPU_ROOT = TRITON_ROOT
if str(TRITON_ROOT) not in sys.path:
    sys.path.insert(0, str(TRITON_ROOT))

from kernels.cudamatrix.softmax_norm import (  # noqa: E402
    diff_log_softmax_npu,
    diff_softmax_npu,
    log_softmax_npu,
    normalize_per_row_npu,
    softmax_npu,
)


MANIFEST_PATH = TRITON_ROOT / "generated" / "cudamatrix" / "triton_softmax_npu_rt.json"
COMPILE_SCRIPT = TRITON_ROOT / "aot" / "ascend" / "compile_npu_rt.py"
EXPECTED_KERNELS = [
    "softmax_kernel_f32",
    "log_softmax_kernel_f32",
    "diff_softmax_kernel_f32",
    "diff_log_softmax_kernel_f32",
    "normalize_per_row_kernel_f32",
]
DEVICE = "npu"
PASS = 0
FAIL = 0
SHAPES = [(4, 8), (32, 64), (128, 256), (33, 33), (1, 16)]


def _check(name: str, ref_cpu: torch.Tensor, out_npu: torch.Tensor, atol: float = 1e-4) -> None:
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


def _ensure_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        proc = subprocess.run(
            [sys.executable, str(COMPILE_SCRIPT), "--only", "softmax"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            env=os.environ.copy(),
        )
        if proc.returncode != 0:
            raise RuntimeError(
                "AOT compile failed: "
                + (proc.stderr or proc.stdout or f"exit={proc.returncode}")
            )
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"manifest missing after compile: {MANIFEST_PATH}")
    payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if payload.get("module") != "softmax":
        raise RuntimeError(f"manifest module mismatch: {payload.get('module')!r}")
    kernels = payload.get("kernels")
    if isinstance(kernels, list):  # 3-layer npu_rt sidecar
        kernels = {k["entry_name"]: k for k in kernels}
    if not isinstance(kernels, dict):
        raise RuntimeError("manifest missing kernels object")
    missing = [name for name in EXPECTED_KERNELS if name not in kernels]
    if missing:
        raise RuntimeError(f"manifest missing kernels: {missing}")
    module_so = MANIFEST_PATH.parent / "triton_softmax.so"
    if not module_so.exists():
        raise RuntimeError(f"3-layer npu_rt .so missing: {module_so}")
    return kernels


def _run_case(rows: int, cols: int, name: str) -> None:
    torch.manual_seed(rows * cols)
    inp = torch.randn(rows, cols)
    ref = torch.softmax(inp, dim=1)
    inp_npu = inp.to(DEVICE)
    out_npu = torch.empty_like(inp_npu)
    softmax_npu(out_npu, inp_npu, rows, cols)
    torch.npu.synchronize()
    _check(name, ref, out_npu)


def _run_case_log(rows: int, cols: int, name: str) -> None:
    torch.manual_seed(rows * cols)
    inp = torch.randn(rows, cols)
    ref = torch.log_softmax(inp, dim=1)
    inp_npu = inp.to(DEVICE)
    out_npu = torch.empty_like(inp_npu)
    log_softmax_npu(out_npu, inp_npu, rows, cols)
    torch.npu.synchronize()
    _check(name, ref, out_npu)


def _run_case_diff_softmax(rows: int, cols: int, name: str) -> None:
    torch.manual_seed(rows * cols)
    value = torch.randn(rows, cols, requires_grad=True)
    ref_out = torch.softmax(value, dim=1)
    grad_out = torch.randn(rows, cols)
    ref_out.backward(grad_out)
    ref = value.grad.detach()
    value_npu = value.detach().to(DEVICE)
    softmax_npu_out = torch.empty_like(value_npu)
    softmax_npu(softmax_npu_out, value_npu, rows, cols)
    diff_npu = grad_out.to(DEVICE)
    out_npu = torch.empty_like(value_npu)
    diff_softmax_npu(out_npu, softmax_npu_out, diff_npu, rows, cols)
    torch.npu.synchronize()
    _check(name, ref, out_npu)


def _run_case_diff_log_softmax(rows: int, cols: int, name: str) -> None:
    torch.manual_seed(rows * cols)
    out_value = torch.randn(rows, cols, requires_grad=True)
    ref_out = torch.log_softmax(out_value, dim=1)
    grad_out = torch.randn(rows, cols)
    ref_out.backward(grad_out)
    ref = out_value.grad.detach()
    out_value_npu = out_value.detach().to(DEVICE)
    log_softmax_out = torch.empty_like(out_value_npu)
    log_softmax_npu(log_softmax_out, out_value_npu, rows, cols)
    out_deriv_npu = grad_out.to(DEVICE)
    out_npu = torch.empty_like(out_value_npu)
    diff_log_softmax_npu(out_npu, log_softmax_out, out_deriv_npu, rows, cols)
    torch.npu.synchronize()
    _check(name, ref, out_npu)


def _run_case_normalize(rows: int, cols: int, name: str, *, target_rms: float = 1.0, add_log_stddev: bool = False) -> None:
    torch.manual_seed(rows * cols)
    inp = torch.randn(rows, cols)
    rms = torch.sqrt((inp * inp).sum(dim=1, keepdim=True) / cols).clamp(min=1e-8)
    ref = inp * (target_rms / rms)
    inp_npu = inp.to(DEVICE)
    out_npu = torch.empty((rows, cols), device=DEVICE)
    normalize_per_row_npu(out_npu, inp_npu, rows, cols, target_rms=target_rms, add_log_stddev=add_log_stddev)
    torch.npu.synchronize()
    _check(name, ref, out_npu)


def main() -> int:
    try:
        if torch.npu.device_count() == 0:
            print("ERROR: NPU not available.")
            return 1
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1

    try:
        manifest = _ensure_manifest()
        print(f"  PASS  manifest_loaded kernels={list(manifest.keys())}")
        global PASS
        PASS += 1
    except Exception as exc:
        print(f"  FAIL  manifest_check: {exc}")
        print("Results: 0/1 passed, 1 failed")
        return 1

    print("=" * 70)
    print("  test_dispatch_softmax_norm — Ascend NPU (dispatch-test)")
    print(f"  manifest: {MANIFEST_PATH}")
    print("=" * 70)

    for rows, cols in SHAPES:
        _run_case(rows, cols, f"dispatch_softmax {rows}x{cols}")
    for rows, cols in SHAPES:
        _run_case_log(rows, cols, f"dispatch_log_softmax {rows}x{cols}")
    for rows, cols in SHAPES:
        _run_case_diff_softmax(rows, cols, f"dispatch_diff_softmax {rows}x{cols}")
    for rows, cols in SHAPES:
        _run_case_diff_log_softmax(rows, cols, f"dispatch_diff_log_softmax {rows}x{cols}")
    for rows, cols in SHAPES:
        _run_case_normalize(rows, cols, f"dispatch_normalize_per_row {rows}x{cols}")

    print(f"\nResults: {PASS}/{PASS+FAIL} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
