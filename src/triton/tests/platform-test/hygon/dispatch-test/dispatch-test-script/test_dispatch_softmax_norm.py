#!/usr/bin/env python3
"""Hygon dispatch-test module for cudamatrix/softmax_norm."""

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
ATOL = 7e-4
RTOL = 1e-3

sys.path.insert(0, str(TRITON_ROOT))
from kernels.cudamatrix.softmax_norm import (  # noqa: E402
    diff_log_softmax_triton,
    diff_softmax_triton,
    log_softmax_triton,
    normalize_per_row_triton,
    softmax_triton,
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
    if preset == "normal":
        view.copy_(torch.randn(rows, cols, dtype=torch.float32, device="cuda") * 3.0)
    elif preset == "relu":
        view.copy_(torch.clamp(torch.randn(rows, cols, dtype=torch.float32, device="cuda") * 5.0, min=0.0))
    elif preset == "near_zero":
        view.zero_()
        view[0, 0] = 1e-8
    else:
        raise ValueError(f"Unsupported preset: {preset}")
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


def _normalize_ref(inp: torch.Tensor, target_rms: float, add_log_stddev: bool) -> torch.Tensor:
    rms = (inp * inp).mean(dim=1, keepdim=True).sqrt()
    floor = (1.35525271560688e-20 ** 0.5) * target_rms
    scale = target_rms / rms.clamp(min=floor)
    body = inp * scale
    if not add_log_stddev:
        return body
    log_stddev = torch.log(rms.clamp(min=floor))
    return torch.cat([body, log_stddev], dim=1)


def _run_direct_hygon_cases() -> dict[str, object]:
    results: list[dict[str, object]] = []

    for rows, cols, stride in [(4, 8, 8), (64, 128, 128), (33, 100, 128)]:
        inp = _make_mat(rows, cols, stride)
        got = softmax_triton(inp)
        torch.cuda.synchronize()
        results.append(_check(f"softmax_{rows}x{cols}", torch.softmax(inp, dim=1), got, atol=9e-4))

    for rows, cols, stride in [(4, 8, 8), (64, 128, 128), (33, 100, 128)]:
        inp = _make_mat(rows, cols, stride)
        got = log_softmax_triton(inp)
        torch.cuda.synchronize()
        results.append(_check(f"log_softmax_{rows}x{cols}", torch.log_softmax(inp, dim=1), got, atol=9e-4))

    for rows, cols in [(4, 8), (64, 128), (33, 33)]:
        value = torch.softmax(_make_mat(rows, cols), dim=1)
        diff = torch.randn(rows, cols, dtype=torch.float32, device="cuda")
        got = diff_softmax_triton(value, diff)
        torch.cuda.synchronize()
        dot = (value * diff).sum(dim=1, keepdim=True)
        results.append(_check(f"diff_softmax_{rows}x{cols}", value * (diff - dot), got, atol=1e-3, rtol=1e-3))

    for rows, cols in [(4, 8), (64, 128), (33, 33)]:
        out_value = torch.log_softmax(_make_mat(rows, cols), dim=1)
        out_deriv = torch.randn(rows, cols, dtype=torch.float32, device="cuda")
        got = diff_log_softmax_triton(out_value, out_deriv)
        torch.cuda.synchronize()
        ref = out_deriv - torch.exp(out_value) * out_deriv.sum(dim=1, keepdim=True)
        results.append(_check(f"diff_log_softmax_{rows}x{cols}", ref, got, atol=1e-3, rtol=1e-3))

    normalize_cases = [
        (4, 8, "normal", 1.0, False),
        (20, 30, "normal", 0.3456, True),
        (64, 128, "relu", 0.3456, False),
        (32, 64, "near_zero", 1.0, False),
    ]
    for rows, cols, preset, target_rms, add_log in normalize_cases:
        inp = _make_mat(rows, cols, preset=preset)
        got = normalize_per_row_triton(inp, target_rms=target_rms, add_log_stddev=add_log)
        torch.cuda.synchronize()
        ref = _normalize_ref(inp, target_rms, add_log)
        results.append(_check(f"normalize_{rows}x{cols}_log{int(add_log)}", ref, got, atol=1e-3, rtol=1e-3))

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
        "softmax_norm",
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
        reason = "direct Hygon softmax_norm cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "softmax_norm",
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
