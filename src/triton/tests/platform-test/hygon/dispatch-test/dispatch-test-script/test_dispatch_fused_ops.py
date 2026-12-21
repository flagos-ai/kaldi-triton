#!/usr/bin/env python3
"""Hygon dispatch tests for the fused cudamatrix AOT/C ABI."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
GENERATED = TRITON_ROOT / "generated" / "cudamatrix"
DEFAULT_PYTHON = Path(os.environ.get("KERNEL_TEST_HYGON_PYTHON", sys.executable))
SEED = 20261124
ATOL = 2e-3
RTOL = 2e-3


def _env() -> dict[str, str]:
    env = os.environ.copy()
    dtk_root = Path(env.get("DTKROOT", "/opt/dtk-25.04.2"))
    hyhal_path = Path(env.get("HYHAL_PATH", "/opt/dtk-25.04.2/.hyhal"))
    env["DTKROOT"] = str(dtk_root)
    env["ROCM_PATH"] = str(dtk_root)
    env["HIP_PATH"] = str(dtk_root / "hip")
    env["HYHAL_PATH"] = str(hyhal_path)
    env["AMDGPU_TARGETS"] = env.get("AMDGPU_TARGETS", "gfx906;gfx926;gfx928;gfx936")
    env["PATH"] = ":".join(str(p) for p in (
        dtk_root / "bin", dtk_root / "llvm" / "bin", dtk_root / "hip" / "bin",
        dtk_root / "hip" / "bin" / "hipify", hyhal_path / "bin",
        dtk_root / "opencl" / "bin")) + ":" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(str(p) for p in (
        dtk_root / "dcc" / "gcvm" / "lib", dtk_root / "hip" / "lib",
        dtk_root / "llvm" / "lib", dtk_root / "lib", dtk_root / "lib64",
        hyhal_path / "lib", hyhal_path / "lib64", dtk_root / "opencl" / "lib")) + ":" + env.get("LD_LIBRARY_PATH", "")
    return env


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def _matrix(rows: int, cols: int, stride: int, seed: int, scale: float = 1.0) -> torch.Tensor:
    torch.manual_seed(seed)
    storage = torch.empty(rows * stride, dtype=torch.float32, device="cuda")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(torch.randn(rows, cols, dtype=torch.float32, device="cuda") * scale)
    return view


def _check(name: str, ref: torch.Tensor, got: torch.Tensor) -> dict[str, object]:
    ref_cpu = ref.detach().cpu().float()
    got_cpu = got.detach().cpu().float()
    diff = (ref_cpu - got_cpu).abs()
    passed = torch.allclose(ref_cpu, got_cpu, atol=ATOL, rtol=RTOL)
    return {
        "name": name,
        "passed": bool(passed),
        "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
    }


def _load() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(GENERATED / "triton_fused_ops.so"), mode=ctypes.RTLD_GLOBAL)
    vp, i32 = ctypes.c_void_p, ctypes.c_int
    lib.triton_matmul_bias_relu_f32.argtypes = [vp, vp, vp, vp, i32, i32, i32, i32, i32, i32, i32, vp]
    lib.triton_scale_bias_f32.argtypes = [vp, vp, vp, vp, i32, i32, i32, i32, i32, vp]
    lib.triton_residual_add_relu_f32.argtypes = [vp, vp, vp, i32, i32, i32, i32, i32, vp]
    lib.triton_reorder_matmul_f32.argtypes = [vp, vp, vp, vp, i32, i32, i32, i32, i32, i32, i32, vp]
    for name in ("triton_matmul_bias_relu_f32", "triton_scale_bias_f32",
                 "triton_residual_add_relu_f32", "triton_reorder_matmul_f32"):
        getattr(lib, name).restype = None
    return lib


def _run_direct(lib: ctypes.CDLL) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for case_id, (m, n, k, relu, seed) in enumerate(((19, 23, 17, 1, 1), (32, 48, 40, 0, 2), (8, 8, 64, 1, 3))):
        a, b = _matrix(m, k, k + (seed % 3), seed, 0.1), _matrix(n, k, k + (seed % 2), seed + 10, 0.1)
        bias = torch.randn(n, device="cuda") * 0.1
        c = _matrix(m, n, n + (seed % 3), seed + 20, 0.0)
        lib.triton_matmul_bias_relu_f32(_ptr(a), _ptr(b), _ptr(bias), _ptr(c), m, n, k,
                                        a.stride(0), b.stride(0), c.stride(0), relu, None)
        torch.cuda.synchronize()
        ref = a.detach().cpu() @ b.detach().cpu().t() + bias.detach().cpu()
        if relu:
            ref = torch.relu(ref)
        results.append(_check(f"matmul_bias_relu_{case_id}", ref, c))

    for case_id, (rows, cols, stride) in enumerate(((21, 37, 40), (8, 16, 16), (33, 17, 20))):
        x = _matrix(rows, cols, stride, SEED + 20 + case_id)
        scale = 0.5 + 0.01 * torch.arange(cols, dtype=torch.float32, device="cuda")
        bias = -0.2 + 0.005 * torch.arange(cols, dtype=torch.float32, device="cuda")
        y = _matrix(rows, cols, stride, SEED + 30 + case_id, 0.0)
        lib.triton_scale_bias_f32(_ptr(x), _ptr(scale), _ptr(bias), _ptr(y), rows, cols,
                                  x.stride(0), y.stride(0), 1, None)
        torch.cuda.synchronize()
        results.append(_check(f"scale_bias_{case_id}", x.detach().cpu() * scale.cpu() + bias.cpu(), y))

    for case_id, (rows, cols, stride) in enumerate(((15, 29, 32), (8, 8, 8), (33, 41, 44))):
        x = _matrix(rows, cols, stride, SEED + 40 + case_id)
        residual = _matrix(rows, cols, stride, SEED + 50 + case_id)
        y = _matrix(rows, cols, stride, SEED + 60 + case_id, 0.0)
        lib.triton_residual_add_relu_f32(_ptr(x), _ptr(residual), _ptr(y), rows, cols,
                                         x.stride(0), residual.stride(0), y.stride(0), None)
        torch.cuda.synchronize()
        results.append(_check(f"residual_add_relu_{case_id}", torch.relu(x.cpu() + residual.cpu()), y))

    for case_id, (m, n, k) in enumerate(((13, 11, 19), (24, 32, 40), (5, 7, 33))):
        a, b = _matrix(m, k, k, SEED + 70 + case_id, 0.1), _matrix(n, k, k, SEED + 80 + case_id, 0.1)
        order = torch.tensor([(i * 7 + 3) % m for i in range(m)], dtype=torch.int32, device="cuda")
        c = _matrix(m, n, n, SEED + 90 + case_id, 0.0)
        lib.triton_reorder_matmul_f32(_ptr(a), _ptr(order), _ptr(b), _ptr(c), m, n, k,
                                      a.stride(0), 1, b.stride(0), c.stride(0), None)
        torch.cuda.synchronize()
        ref = a.detach().cpu()[order.cpu().long()] @ b.detach().cpu().t()
        results.append(_check(f"reorder_matmul_{case_id}", ref, c))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--python-executable", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    env = _env()
    command = [str(args.python_executable), str(TRITON_ROOT / "tests" / "kernel-test" / "run-kernel-test.py"),
               "--platform", "hygon", "--manifest", str(TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-case" / "kernel-test.yaml"),
               "--module", "fused_ops", "--out-dir", str(args.out_dir), "--python-executable", str(args.python_executable)]
    if args.force_rebuild:
        command.append("--force-rebuild")
    completed = subprocess.run(command, cwd=REPO_ROOT, env=env, text=True, capture_output=True, check=False)
    (args.out_dir / "kernel-stdout.log").write_text(completed.stdout, encoding="utf-8")
    (args.out_dir / "kernel-stderr.log").write_text(completed.stderr, encoding="utf-8")
    if completed.returncode != 0 or not torch.cuda.is_available() or not (GENERATED / "triton_fused_ops.so").exists():
        result = {"status": "failed", "reason": "kernel-test or fused AOT artifact unavailable", "passed": 0, "failed": 1,
                  "seed": SEED, "kernel_returncode": completed.returncode, "cases": []}
    else:
        cases = _run_direct(_load())
        failed = [case for case in cases if not case["passed"]]
        result = {"status": "passed" if not failed else "failed", "reason": "Hygon fused AOT C ABI direct cases",
                  "passed": len(cases) - len(failed), "failed": len(failed), "seed": SEED, "cases": cases,
                  "kernel_returncode": completed.returncode}
    (args.out_dir / "direct-hygon-summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "dispatch-module-summary.json").write_text(json.dumps({"schema_version": "1.0", "platform": "hygon",
        "module": "fused_ops", **result}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
