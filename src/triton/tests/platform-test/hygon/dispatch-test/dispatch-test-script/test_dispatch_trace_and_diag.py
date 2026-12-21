#!/usr/bin/env python3
"""Hygon dispatch-test module for cudamatrix/trace_and_diag."""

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
DEFAULT_PYTHON = Path(os.environ.get("KERNEL_TEST_HYGON_PYTHON", sys.executable))
ATOL = 2e-3
RTOL = 2e-3

sys.path.insert(0, str(TRITON_ROOT))
from kernels.cudamatrix.trace_and_diag import (  # noqa: E402
    add_diag_mat_mat_MN_triton,
    add_diag_mat_mat_MNT_triton,
    add_diag_mat_mat_MTN_triton,
    add_diag_packed_triton,
    scale_diag_packed_triton,
    set_diag_packed_triton,
    set_diag_triton,
    trace_mat_mat_trans_triton,
    trace_mat_mat_triton,
    vec_copy_diag_from_packed_triton,
)


def _env() -> dict[str, str]:
    env = os.environ.copy()
    dtk_root = Path(env.get("DTKROOT", "/opt/dtk-25.04.2"))
    hyhal_path = Path(env.get("HYHAL_PATH", "/opt/dtk-25.04.2/.hyhal"))
    env["DTKROOT"] = str(dtk_root)
    env["ROCM_PATH"] = str(dtk_root)
    env["HIP_PATH"] = str(dtk_root / "hip")
    env["HYHAL_PATH"] = str(hyhal_path)
    env["AMDGPU_TARGETS"] = env.get("AMDGPU_TARGETS", "gfx906;gfx926;gfx928;gfx936")
    env["PATH"] = ":".join(
        str(path)
        for path in [
            dtk_root / "bin",
            dtk_root / "llvm" / "bin",
            dtk_root / "hip" / "bin",
            dtk_root / "hip" / "bin" / "hipify",
            hyhal_path / "bin",
            dtk_root / "opencl" / "bin",
        ]
    ) + ":" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(
        str(path)
        for path in [
            dtk_root / "dcc" / "gcvm" / "lib",
            dtk_root / "hip" / "lib",
            dtk_root / "llvm" / "lib",
            dtk_root / "lib",
            dtk_root / "lib64",
            hyhal_path / "lib",
            hyhal_path / "lib64",
            dtk_root / "opencl" / "lib",
        ]
    ) + ":" + env.get("LD_LIBRARY_PATH", "")
    return env


def _make_mat(rows: int, cols: int, stride: int | None = None, *, bias: bool = False) -> torch.Tensor:
    stride = stride or cols
    storage = torch.empty(rows * stride, dtype=torch.float32, device="cuda")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(torch.randn(rows, cols, dtype=torch.float32, device="cuda"))
    if bias:
        view.add_(0.1)
    return view


def _clone_strided(mat: torch.Tensor, rows: int, cols: int, stride: int) -> torch.Tensor:
    storage = torch.empty(rows * stride, dtype=mat.dtype, device=mat.device)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(mat)
    return view


def _packed_diag_indices(dim: int, device: torch.device) -> torch.Tensor:
    offs = torch.arange(dim, device=device, dtype=torch.long)
    return offs * (offs + 3) // 2


def _check(name: str, ref: torch.Tensor, got: torch.Tensor, *, atol: float = ATOL, rtol: float = RTOL) -> dict[str, object]:
    ref_cpu = ref.detach().cpu().float()
    got_cpu = got.detach().cpu().float()
    diff = (ref_cpu - got_cpu).abs()
    passed = torch.allclose(ref_cpu, got_cpu, atol=atol, rtol=rtol)
    return {
        "name": name,
        "passed": bool(passed),
        "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
        "atol": atol,
        "rtol": rtol,
    }


def _run_direct_hygon_cases() -> dict[str, object]:
    results: list[dict[str, object]] = []

    for rows, cols, a_stride, b_stride, bias in [(1, 1, 1, 1, False), (7, 13, 16, 16, False), (128, 256, 256, 256, False), (200, 200, 200, 200, True)]:
        a = _make_mat(rows, cols, a_stride, bias=bias)
        b = _make_mat(rows, cols, b_stride, bias=bias)
        got = torch.tensor([trace_mat_mat_trans_triton(a, b, rows, cols, a_stride, b_stride)], dtype=torch.float32, device="cuda")
        torch.cuda.synchronize()
        ref = torch.sum(a[:, :cols] * b[:, :cols]).reshape(1)
        results.append(_check(f"trace_mat_mat_trans_{rows}x{cols}", ref, got, atol=5e-2, rtol=5e-3))

    for rows, cols, a_stride, b_stride, bias in [(8, 8, 8, 8, False), (16, 32, 32, 16, False), (33, 17, 24, 40, False), (250, 250, 250, 250, True)]:
        a = _make_mat(rows, cols, a_stride, bias=bias)
        b = _make_mat(cols, rows, b_stride, bias=bias)
        got = torch.tensor([trace_mat_mat_triton(a, b, rows, cols, a_stride, b_stride)], dtype=torch.float32, device="cuda")
        torch.cuda.synchronize()
        ref = torch.sum(a[:, :cols] * b[:, :rows].transpose(0, 1)).reshape(1)
        results.append(_check(f"trace_mat_mat_{rows}x{cols}", ref, got, atol=5e-2, rtol=5e-3))

    for rows, cols, m_stride, n_stride, alpha, beta in [(8, 16, 16, 16, 0.5, 2.0), (33, 17, 24, 24, -0.5, 0.25), (100, 50, 50, 50, 0.5, 2.0)]:
        m = _make_mat(rows, cols, m_stride)
        n = _make_mat(rows, cols, n_stride)
        v = torch.randn(rows, dtype=torch.float32, device="cuda")
        got = v.clone()
        add_diag_mat_mat_MNT_triton(got, m, n, alpha, beta, rows, cols, m_stride, n_stride)
        torch.cuda.synchronize()
        ref = alpha * torch.sum(m[:, :cols] * n[:, :cols], dim=1) + beta * v
        results.append(_check(f"add_diag_mat_mat_mnt_{rows}x{cols}", ref, got))

    for rows, cols, m_stride, n_stride, alpha, beta in [(8, 16, 16, 16, 1.5, 0.5), (33, 17, 24, 24, 2.0, 0.25), (100, 50, 50, 50, 1.5, 0.5)]:
        m = _make_mat(rows, cols, m_stride)
        n = _make_mat(rows, cols, n_stride)
        v = torch.randn(cols, dtype=torch.float32, device="cuda")
        got = v.clone()
        add_diag_mat_mat_MTN_triton(got, m, n, alpha, beta, cols, rows, m_stride, n_stride)
        torch.cuda.synchronize()
        ref = alpha * torch.sum(m[:, :cols] * n[:, :cols], dim=0) + beta * v
        results.append(_check(f"add_diag_mat_mat_mtn_{rows}x{cols}", ref, got))

    for out_dim, reduce_dim, m_stride, n_stride, alpha, beta in [(8, 16, 16, 8, 2.0, 1.0), (33, 17, 24, 40, -1.0, 0.5), (64, 128, 128, 64, 2.0, 1.0)]:
        m = _make_mat(out_dim, reduce_dim, m_stride)
        n = _make_mat(reduce_dim, out_dim, n_stride)
        v = torch.randn(out_dim, dtype=torch.float32, device="cuda")
        got = v.clone()
        add_diag_mat_mat_MN_triton(got, m, n, alpha, beta, out_dim, reduce_dim, m_stride, n_stride)
        torch.cuda.synchronize()
        ref = alpha * torch.sum(m[:, :reduce_dim] * n[:, :out_dim].transpose(0, 1), dim=1) + beta * v
        results.append(_check(f"add_diag_mat_mat_mn_{out_dim}x{reduce_dim}", ref, got))

    for rows, cols, stride, value in [(64, 64, 64, 0.5), (8, 5, 5, -2.0), (33, 17, 24, 3.0)]:
        mat = _make_mat(rows, cols, stride)
        got = _clone_strided(mat, rows, cols, stride)
        set_diag_triton(got, value, rows, cols, stride)
        torch.cuda.synchronize()
        ref = _clone_strided(mat, rows, cols, stride)
        diag = torch.arange(min(rows, cols), device="cuda")
        ref[diag, diag] = value
        results.append(_check(f"set_diag_{rows}x{cols}", ref, got))

    for dim, value in [(8, -0.5), (16, 0.5), (16, -1.0), (300, 1.0)]:
        packed = torch.randn(dim * (dim + 1) // 2, dtype=torch.float32, device="cuda")
        idx = _packed_diag_indices(dim, packed.device)

        got = packed.clone()
        set_diag_packed_triton(got, value, dim)
        torch.cuda.synchronize()
        ref = packed.clone()
        ref[idx] = value
        results.append(_check(f"set_diag_packed_{dim}", ref, got))

        got = packed.clone()
        add_diag_packed_triton(got, value, dim)
        torch.cuda.synchronize()
        ref = packed.clone()
        ref[idx] += value
        results.append(_check(f"add_diag_packed_{dim}", ref, got))

        got = packed.clone()
        scale_diag_packed_triton(got, value, dim)
        torch.cuda.synchronize()
        ref = packed.clone()
        ref[idx] *= value
        results.append(_check(f"scale_diag_packed_{dim}", ref, got))

        got_vec = torch.empty(dim, dtype=torch.float32, device="cuda")
        vec_copy_diag_from_packed_triton(got_vec, packed, dim)
        torch.cuda.synchronize()
        results.append(_check(f"vec_copy_diag_from_packed_{dim}", packed[idx], got_vec))

    failed = [item for item in results if not item["passed"]]
    return {
        "status": "passed" if not failed else "failed",
        "passed": len(results) - len(failed),
        "failed": len(failed),
        "cases": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--python-executable", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args(argv)

    command = [
        str(args.python_executable),
        str(TRITON_ROOT / "tests" / "kernel-test" / "run-kernel-test.py"),
        "--platform",
        "hygon",
        "--manifest",
        str(TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-case" / "kernel-test.yaml"),
        "--module",
        "trace_diag",
        "--out-dir",
        str(args.out_dir),
        "--python-executable",
        str(args.python_executable),
    ]
    if args.force_rebuild:
        command.append("--force-rebuild")

    completed = subprocess.run(command, cwd=REPO_ROOT, env=_env(), text=True, capture_output=True, check=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "stdout.log").write_text(completed.stdout, encoding="utf-8")
    (args.out_dir / "stderr.log").write_text(completed.stderr, encoding="utf-8")
    print(completed.stdout, end="")
    print(completed.stderr, end="", file=sys.stderr)

    direct_summary = _run_direct_hygon_cases() if completed.returncode == 0 and torch.cuda.is_available() else {
        "status": "skipped",
        "passed": 0,
        "failed": 1,
        "cases": [],
        "reason": "kernel-test failed or Hygon DTK torch.cuda device not available",
    }
    direct_path = args.out_dir / "direct-hygon-summary.json"
    direct_path.write_text(json.dumps(direct_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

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
        reason = "direct Hygon trace_and_diag cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "trace_and_diag",
        "status": status,
        "reason": reason,
        "returncode": completed.returncode,
        "passed": passed,
        "failed": failed,
        "summary": str(summary_path) if summary_path.exists() else "",
        "direct_hygon_summary": str(direct_path),
        "direct_hygon": direct_summary,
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
