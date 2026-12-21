#!/usr/bin/env python3
"""Dispatch-test case for add_diag_vec_mat on Ascend NPU."""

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
if str(TRITON_ROOT) not in sys.path:
    sys.path.insert(0, str(TRITON_ROOT))

from kernels.cudamatrix.add_diag_vec_mat import add_diag_vec_mat_npu  # noqa: E402


MANIFEST_PATH = ROOT / "src" / "triton" / "generated" / "cudamatrix" / "triton_add_diag_vec_mat_npu_rt.json"
COMPILE_SCRIPT = ROOT / "src" / "triton" / "aot" / "ascend" / "compile_npu_rt.py"
EXPECTED_KERNELS = [
    "add_diag_vec_mat_kernel_f32",
]
ATOL = 1e-4
DEVICE = "npu"
PASS = 0
FAIL = 0
SHAPES = [(32, 32), (64, 64), (128, 128), (33, 33), (4, 8)]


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


def _ensure_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        proc = subprocess.run(
            [sys.executable, str(COMPILE_SCRIPT), "--only", "add_diag_vec_mat"],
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
    kernels = payload.get("kernels", {})
    if isinstance(kernels, list):  # 3-layer npu_rt sidecar
        kernels = {k["entry_name"]: k for k in kernels}
    missing = [name for name in EXPECTED_KERNELS if name not in kernels]
    if missing:
        raise RuntimeError(f"manifest missing kernels: {missing}")
    module_so = MANIFEST_PATH.parent / "triton_add_diag_vec_mat.so"
    if not module_so.exists():
        raise RuntimeError(f"3-layer npu_rt .so missing: {module_so}")
    return payload


def _run_case(rows: int, cols: int, alpha: float, beta: float, name: str) -> None:
    torch.manual_seed(rows * cols)
    vec_cpu = torch.randn(rows)
    mat2_cpu = torch.randn(rows, cols)
    mat_cpu = torch.randn(rows, cols)
    ref = alpha * vec_cpu.unsqueeze(1) * mat2_cpu + beta * mat_cpu
    mat_npu = mat_cpu.clone().to(DEVICE)
    vec_npu = vec_cpu.to(DEVICE)
    mat2_npu = mat2_cpu.to(DEVICE)
    add_diag_vec_mat_npu(alpha, mat_npu, rows, cols, cols, vec_npu, mat2_npu, cols, 1, beta)
    _check(name, ref, mat_npu)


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
        print(f"  PASS  manifest_loaded kernels={list((manifest.get('kernels') if isinstance(manifest.get('kernels'), dict) else [k.get('entry_name') for k in manifest.get('kernels', [])]))}")
        global PASS
        PASS += 1
    except Exception as exc:
        print(f"  FAIL  manifest_check: {exc}")
        print("Results: 0/1 passed, 1 failed")
        return 1

    for rows, cols in SHAPES:
        _run_case(rows, cols, 0.5, 1.0, f"dispatch_normal {rows}x{cols}")
    for rows, cols in [(32, 32), (64, 64), (33, 33)]:
        _run_case(rows, cols, 0.0, 2.0, f"dispatch_alpha=0 {rows}x{cols}")
    for rows, cols in [(32, 32), (64, 64), (33, 33)]:
        _run_case(rows, cols, 1.0, 0.0, f"dispatch_beta=0 {rows}x{cols}")
    for rows, cols in [(256, 512), (512, 256), (128, 1024)]:
        _run_case(rows, cols, 0.1, 0.9, f"dispatch_large {rows}x{cols}")

    print(f"\nResults: {PASS}/{PASS+FAIL} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
