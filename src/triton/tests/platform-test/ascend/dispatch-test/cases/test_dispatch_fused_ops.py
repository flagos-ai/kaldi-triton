#!/usr/bin/env python3
"""Ascend dispatch smoke tests for cudamatrix/fused_ops."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

ROOT = Path(__file__).parents[7]
TRITON_ROOT = ROOT / "src" / "triton"
GENERATED = TRITON_ROOT / "generated" / "cudamatrix"
COMPILE = ROOT / "src" / "triton" / "aot" / "ascend" / "compile_npu_rt.py"
COMPILE_ARGS = ["--only", "fused_ops"]
MANIFEST = GENERATED / "triton_fused_ops_npu_rt.json"
sys.path.insert(0, str(TRITON_ROOT))

from kernels.cudamatrix import fused_ops  # noqa: E402


def _ensure_artifact() -> None:
    # Build the 3-layer npu_rt artifact (the shipping path on this branch).
    # The former bridge compiler (compile_fused_ops.py) would overwrite
    # triton_fused_ops.so with a 4-layer bridge image and leave the tree
    # in a mixed state for later cases (e.g. npu_rt_ops_native).
    env = os.environ.copy()
    env.setdefault("KALDI_NPU_ROOT", str(TRITON_ROOT))
    env["PYTHONPATH"] = f"{TRITON_ROOT}{os.pathsep}" + env.get("PYTHONPATH", "")
    result = subprocess.run([sys.executable, str(COMPILE), *COMPILE_ARGS],
                            cwd=str(ROOT), env=env,
                            capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr or result.stdout)
    payload = json.loads(MANIFEST.read_text())
    kernels = payload.get("kernels", [])
    if len(kernels) != 4:
        raise RuntimeError("fused_ops manifest does not contain four kernels")
    so = GENERATED / "triton_fused_ops.so"
    if not so.is_file():
        raise RuntimeError(f"missing C-ABI artifact: {so}")


def _check(name: str, got: torch.Tensor, ref: torch.Tensor, failures: list[str]) -> None:
    if not torch.allclose(got.cpu().float(), ref.cpu().float(), atol=2e-3, rtol=2e-3):
        failures.append(name)
    else:
        print(f"  PASS  {name}")


def _direct(failures: list[str]) -> None:
    device = "npu"
    m, n, k = 19, 23, 17
    a = torch.randn(m, k, device=device) * 0.1
    b = torch.randn(n, k, device=device) * 0.1
    bias = torch.randn(n, device=device) * 0.1
    c = torch.empty(m, n, device=device)
    fused_ops.matmul_bias_relu(a, b, bias, c, m, n, k, k, k, n, 1)
    _check("direct matmul_bias_relu", c, torch.relu(a.cpu() @ b.cpu().t() + bias.cpu()), failures)

    rows, cols, stride = 21, 37, 40
    x = torch.randn((rows, stride), device=device)
    scale = torch.randn(cols, device=device)
    add = torch.randn(cols, device=device)
    y = torch.empty((rows, stride), device=device)
    fused_ops.scale_bias(x, scale, add, y, rows, cols, stride, stride, 1)
    _check("direct scale_bias", y[:, :cols], x[:, :cols].cpu() * scale.cpu() + add.cpu(), failures)

    residual = torch.randn((rows, stride), device=device)
    z = torch.empty((rows, stride), device=device)
    fused_ops.residual_add_relu(x, residual, z, rows, cols, stride, stride, stride)
    _check("direct residual_add_relu", z[:, :cols], torch.relu(x[:, :cols].cpu() + residual[:, :cols].cpu()), failures)

    order = torch.tensor([(i * 7 + 3) % m for i in range(m)], dtype=torch.int32, device=device)
    q = torch.empty((m, n), device=device)
    fused_ops.reorder_matmul(a, order, b, q, m, n, k, k, 1, k, n)
    _check("direct reorder_matmul", q, a.cpu()[order.cpu().long()] @ b.cpu().t(), failures)


def _cabi(failures: list[str]) -> None:
    lib = ctypes.CDLL(str(GENERATED / "triton_fused_ops.so"))
    ptr = lambda t: ctypes.c_void_p(t.data_ptr())
    rows, cols = 7, 11
    x = torch.randn((rows, cols), device="npu")
    scale = torch.randn(cols, device="npu")
    bias = torch.randn(cols, device="npu")
    y = torch.empty_like(x)
    fn = lib.triton_scale_bias_f32
    fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    fn(ptr(x), ptr(scale), ptr(bias), ptr(y), rows, cols, cols, cols, 1, None)
    torch.npu.synchronize()
    _check("C-ABI scale_bias", y, x.cpu() * scale.cpu() + bias.cpu(), failures)


def main() -> int:
    if not torch.npu.is_available():
        print("SKIP: Ascend NPU is unavailable")
        return 0
    _ensure_artifact()
    failures: list[str] = []
    _direct(failures)
    _cabi(failures)
    if failures:
        print(f"Results: {5 - len(failures)}/5 passed, {len(failures)} failed")
        return 1
    print("Results: 5/5 passed, 0 failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
