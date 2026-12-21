#!/usr/bin/env python3
"""T-HEAD dispatch-test module for cudamatrix/fused_ops."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
DEFAULT_PYTHON = Path(sys.executable)
SEED = 20261124
ATOL = 2e-3
RTOL = 2e-3

sys.path.insert(0, str(TRITON_ROOT))
from kernels.cudamatrix.fused_ops import (  # noqa: E402
    matmul_bias_relu,
    residual_add_relu,
    reorder_matmul,
    scale_bias,
)


def _env() -> dict[str, str]:
    env = os.environ.copy()
    thead_cuda = env.get("T_HEAD_CUDA_PATH", "/usr/local/PPU_SDK/CUDA_SDK")
    env["CUDA_PATH"] = thead_cuda
    if "PPU_SDK" not in env:
        env["PPU_SDK"] = str(Path(thead_cuda).parent)
    ld_path = f"{thead_cuda}/lib64:{thead_cuda}/lib"
    env["LD_LIBRARY_PATH"] = ld_path + ":" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{thead_cuda}/bin:" + env.get("PATH", "")
    return env


def _check(name: str, ref: torch.Tensor, got: torch.Tensor) -> dict[str, object]:
    ref_cpu = ref.detach().cpu().float()
    got_cpu = got.detach().cpu().float()
    diff = (ref_cpu - got_cpu).abs()
    passed = bool(torch.allclose(ref_cpu, got_cpu, atol=ATOL, rtol=RTOL))
    return {
        "name": name,
        "passed": passed,
        "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
    }


def _make_matrix(rows: int, cols: int, stride: int | None = None, *, scale: float = 1.0) -> torch.Tensor:
    torch.manual_seed(SEED + rows * 31 + cols)
    stride = stride or cols
    storage = torch.randn(rows * stride, device="cuda", dtype=torch.float32) * scale
    return torch.as_strided(storage, (rows, cols), (stride, 1))


def _case_matmul_bias_relu(m: int, n: int, k: int, relu: bool, stride_pad: int = 0) -> dict[str, object]:
    a = _make_matrix(m, k, k + stride_pad, scale=0.1)
    b = _make_matrix(n, k, k + (stride_pad % 2), scale=0.1)
    torch.manual_seed(SEED + m + n)
    bias = torch.randn(n, device="cuda", dtype=torch.float32) * 0.1
    c = _make_matrix(m, n, n + stride_pad, scale=0.0)
    matmul_bias_relu(a, b, bias, c, m, n, k,
                     a.stride(0), b.stride(0), c.stride(0), 1 if relu else 0)
    torch.cuda.synchronize()
    ref = a.detach().cpu() @ b.detach().cpu().t() + bias.detach().cpu()
    if relu:
        ref = torch.relu(ref)
    return _check(f"matmul_bias_relu_{m}x{n}x{k}_relu{int(relu)}", ref, c)


def _case_scale_bias(rows: int, cols: int, stride: int) -> dict[str, object]:
    x = _make_matrix(rows, cols, stride)
    scale = 0.5 + 0.01 * torch.arange(cols, dtype=torch.float32, device="cuda")
    bias = -0.2 + 0.005 * torch.arange(cols, dtype=torch.float32, device="cuda")
    y = _make_matrix(rows, cols, stride, scale=0.0)
    scale_bias(x, scale, bias, y, rows, cols, x.stride(0), y.stride(0), 1)
    torch.cuda.synchronize()
    ref = x.detach().cpu() * scale.cpu() + bias.cpu()
    return _check(f"scale_bias_{rows}x{cols}", ref, y)


def _case_residual_add_relu(rows: int, cols: int, stride: int) -> dict[str, object]:
    x = _make_matrix(rows, cols, stride)
    residual = _make_matrix(rows, cols, stride)
    y = _make_matrix(rows, cols, stride, scale=0.0)
    residual_add_relu(x, residual, y, rows, cols,
                      x.stride(0), residual.stride(0), y.stride(0))
    torch.cuda.synchronize()
    ref = torch.relu(x.detach().cpu() + residual.detach().cpu())
    return _check(f"residual_add_relu_{rows}x{cols}", ref, y)


def _case_reorder_matmul(m: int, n: int, k: int, with_minus_one: bool = False) -> dict[str, object]:
    a = _make_matrix(m, k, k, scale=0.1)
    b = _make_matrix(n, k, k, scale=0.1)
    torch.manual_seed(SEED + m * 7 + n)
    order = torch.tensor([(i * 7 + 3) % m for i in range(m)], dtype=torch.int32, device="cuda")
    if with_minus_one:
        order = order.clone()
        for i in range(0, m, 5):
            order[i] = -1
    c = _make_matrix(m, n, n, scale=0.0)
    reorder_matmul(a, order, b, c, m, n, k, a.stride(0), 1, b.stride(0), c.stride(0))
    torch.cuda.synchronize()
    a_cpu = a.detach().cpu()
    ref = a_cpu[order.cpu().long().clamp(min=0)] @ b.detach().cpu().t()
    if with_minus_one:
        mask = order.cpu() == -1
        ref[mask] = 0.0
    return _check(f"reorder_matmul_{m}x{n}x{k}_minusone{int(with_minus_one)}", ref, c)


def _run_direct_thead_cases() -> dict[str, object]:
    cases = [
        _case_matmul_bias_relu(19, 23, 17, relu=True),
        _case_matmul_bias_relu(32, 48, 40, relu=False, stride_pad=3),
        _case_matmul_bias_relu(8, 8, 64, relu=True, stride_pad=1),
        _case_scale_bias(21, 37, 40),
        _case_scale_bias(8, 16, 16),
        _case_scale_bias(33, 17, 20),
        _case_residual_add_relu(15, 29, 32),
        _case_residual_add_relu(8, 8, 8),
        _case_residual_add_relu(33, 41, 44),
        _case_reorder_matmul(13, 11, 19),
        _case_reorder_matmul(24, 32, 40),
        _case_reorder_matmul(5, 7, 33, with_minus_one=True),
    ]
    failed = [item for item in cases if not item["passed"]]
    return {
        "status": "passed" if not failed else "failed",
        "passed": len(cases) - len(failed),
        "failed": len(failed),
        "seed": SEED,
        "cases": cases,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--python-executable", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    command = [
        str(args.python_executable),
        str(TRITON_ROOT / "tests" / "kernel-test" / "run-kernel-test.py"),
        "--platform",
        "t-head",
        "--manifest",
        str(TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-case" / "kernel-test.yaml"),
        "--module",
        "fused_ops",
        "--out-dir",
        str(args.out_dir),
        "--python-executable",
        str(args.python_executable),
    ]
    if args.force_rebuild:
        command.append("--force-rebuild")

    completed = subprocess.run(command, cwd=REPO_ROOT, env=_env(), text=True, capture_output=True, check=False)
    (args.out_dir / "stdout.log").write_text(completed.stdout, encoding="utf-8")
    (args.out_dir / "stderr.log").write_text(completed.stderr, encoding="utf-8")
    print(completed.stdout, end="")
    print(completed.stderr, end="", file=sys.stderr)

    direct_summary = _run_direct_thead_cases() if torch.cuda.is_available() else {
        "status": "skipped",
        "passed": 0,
        "failed": 1,
        "seed": SEED,
        "cases": [],
        "reason": "T-HEAD CUDA device not available",
    }
    (args.out_dir / "direct-thead-summary.json").write_text(
        json.dumps(direct_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    kernel_summaries = sorted(args.out_dir.rglob("kernel-summary.json"))
    summary_path = kernel_summaries[-1] if kernel_summaries else (args.out_dir / "kernel-summary.json")
    status = "failed"
    passed = 0
    failed = 1
    reason = f"kernel-test exited {completed.returncode}"
    if completed.returncode == 0 and kernel_summaries:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        run = summary.get("run", {})
        totals = run.get("totals", {})
        status = run.get("overall_status", "unknown")
        passed = int(totals.get("passed", 0) or totals.get("case_passed", 0) or (1 if status == "passed" else 0))
        failed = int(totals.get("failed", 0) or totals.get("case_failed", 0) or 0)
        reason = "kernel-test summary available"
    if status in {"passed", "passed_with_known_failures"} and direct_summary["status"] != "passed":
        status = "failed"
        reason = "direct T-HEAD fused_ops cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "t-head",
        "module": "fused_ops",
        "status": status,
        "reason": reason,
        "returncode": completed.returncode,
        "passed": passed,
        "failed": failed,
        "summary": str(summary_path) if summary_path.exists() else "",
        "direct_thead_summary": str(args.out_dir / "direct-thead-summary.json"),
        "direct_thead": direct_summary,
        "command": " ".join(command),
        "stdout": str(args.out_dir / "stdout.log"),
        "stderr": str(args.out_dir / "stderr.log"),
    }
    (args.out_dir / "dispatch-module-summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0 if completed.returncode == 0 and status in {"passed", "passed_with_known_failures"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
