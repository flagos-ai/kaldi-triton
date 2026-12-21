#!/usr/bin/env python3
"""Hygon dispatch-test module for cudamatrix/activation_diff."""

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
ATOL = 1e-3
RTOL = 1e-3

sys.path.insert(0, str(TRITON_ROOT))
from kernels.cudamatrix.activation_diff import (  # noqa: E402
    calc_group_max_deriv_triton,
    diff_parametric_relu_triton,
    diff_sigmoid_triton,
    diff_tanh_triton,
    diff_xent_triton,
    group_max_triton,
    group_pnorm_triton,
    mul_rows_group_mat_triton,
    parametric_relu_triton,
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


def _make_mat(rows: int, cols: int, stride: int | None = None, *, preset: str = "normal") -> torch.Tensor:
    stride = stride or cols
    storage = torch.empty(rows * stride, dtype=torch.float32, device="cuda")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    if preset == "sigmoid":
        view.copy_(torch.sigmoid(torch.randn(rows, cols, dtype=torch.float32, device="cuda")))
    elif preset == "tanh":
        view.copy_(torch.tanh(torch.randn(rows, cols, dtype=torch.float32, device="cuda")))
    elif preset == "positive":
        view.copy_(torch.rand(rows, cols, dtype=torch.float32, device="cuda") + 0.1)
    elif preset == "ones":
        view.fill_(1.0)
    else:
        view.copy_(torch.randn(rows, cols, dtype=torch.float32, device="cuda"))
    return view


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

    for rows, cols, stride in [(4, 8, 8), (100, 111, 111), (33, 33, 64)]:
        e = _make_mat(rows, cols, stride)
        y = _make_mat(rows, cols, stride, preset="sigmoid")
        got = diff_sigmoid_triton(e, y)
        torch.cuda.synchronize()
        results.append(_check(f"diff_sigmoid_{rows}x{cols}", e * y * (1.0 - y), got))

    for rows, cols, stride in [(4, 8, 8), (100, 111, 111), (33, 33, 64)]:
        e = _make_mat(rows, cols, stride)
        y = _make_mat(rows, cols, stride, preset="tanh")
        got = diff_tanh_triton(e, y)
        torch.cuda.synchronize()
        results.append(_check(f"diff_tanh_{rows}x{cols}", e * (1.0 - y * y), got))

    for rows, cols, stride in [(4, 8, 8), (64, 128, 128), (33, 33, 64)]:
        x = _make_mat(rows, cols, stride)
        a = torch.rand(cols, dtype=torch.float32, device="cuda") + 0.5
        b = torch.rand(cols, dtype=torch.float32, device="cuda") * 0.1
        got = parametric_relu_triton(x, a, b)
        torch.cuda.synchronize()
        y_ref = torch.where(x >= 0.0, a.unsqueeze(0) * x, b.unsqueeze(0) * x)
        results.append(_check(f"parametric_relu_{rows}x{cols}", y_ref, got))

        e = _make_mat(rows, cols, stride)
        got_diff = diff_parametric_relu_triton(e, y_ref, a, b)
        torch.cuda.synchronize()
        diff_ref = e * torch.where(y_ref >= 0.0, a.unsqueeze(0), b.unsqueeze(0))
        results.append(_check(f"diff_parametric_relu_{rows}x{cols}", diff_ref, got_diff))

    for rows, cols, group_size, power in [(16, 16, 4, 2.0), (100, 250, 5, 1.4), (120, 120, 6, 2.0)]:
        x = _make_mat(rows, cols, preset="positive")
        got = group_pnorm_triton(x, group_size, power)
        torch.cuda.synchronize()
        ref = x.contiguous().view(rows, cols // group_size, group_size).abs().pow(power).sum(dim=2).pow(1.0 / power)
        results.append(_check(f"group_pnorm_{rows}x{cols}_g{group_size}", ref, got, atol=4e-3, rtol=4e-3))

    for rows, cols, group_size in [(16, 16, 4), (100, 250, 5), (120, 120, 8)]:
        x = _make_mat(rows, cols, preset="positive")
        got = group_max_triton(x, group_size)
        torch.cuda.synchronize()
        ref = x.contiguous().view(rows, cols // group_size, group_size).max(dim=2).values
        results.append(_check(f"group_max_{rows}x{cols}_g{group_size}", ref, got))

        got_deriv = calc_group_max_deriv_triton(x, ref.contiguous(), group_size)
        torch.cuda.synchronize()
        ref_deriv = (x == ref.repeat_interleave(group_size, dim=1)).float()
        results.append(_check(f"group_max_deriv_{rows}x{cols}_g{group_size}", ref_deriv, got_deriv))

    for rows, cols, group_size in [(16, 16, 4), (150, 150, 5)]:
        y = _make_mat(rows, cols)
        x = torch.rand((rows, cols // group_size), dtype=torch.float32, device="cuda") + 0.1
        ref = y * x.repeat_interleave(group_size, dim=1)
        got = y.clone()
        mul_rows_group_mat_triton(got, x, group_size)
        torch.cuda.synchronize()
        results.append(_check(f"mul_rows_group_mat_{rows}x{cols}_g{group_size}", ref, got))

    for rows, cols in [(8, 4), (100, 111), (1, 3)]:
        probs = torch.rand((rows, cols), dtype=torch.float32, device="cuda") + 1e-4
        targets = torch.randint(0, cols, (rows,), dtype=torch.int32, device="cuda")
        if rows == 1 and cols == 3:
            probs.copy_(torch.tensor([[0.1, 0.5, 0.4]], dtype=torch.float32, device="cuda"))
            targets.fill_(1)
        ref_log = torch.log(probs[torch.arange(rows, device="cuda"), targets.long()].clamp(min=1e-20))
        ref_mat = probs.clone()
        ref_mat[torch.arange(rows, device="cuda"), targets.long()] -= 1.0
        mat = probs.clone()
        got_log = diff_xent_triton(mat, targets)
        torch.cuda.synchronize()
        results.append(_check(f"diff_xent_log_{rows}x{cols}", ref_log, got_log, atol=1e-4, rtol=1e-4))
        results.append(_check(f"diff_xent_mat_{rows}x{cols}", ref_mat, mat, atol=1e-4, rtol=1e-4))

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
        "activation_diff",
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
        reason = "direct Hygon activation_diff cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "activation_diff",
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
