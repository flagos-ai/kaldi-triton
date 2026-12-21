#!/usr/bin/env python3
"""Cambricon dispatch-test module for cudamatrix/activation_diff."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch_mlu  # noqa: F401


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
DEFAULT_PYTHON = Path("python")
ATOL = 2e-3
RTOL = 2e-3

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
    neuware_home = env.get("NEUWARE_HOME", "/usr/local/neuware")
    env["NEUWARE_HOME"] = neuware_home
    env["PYTHONNOUSERSITE"] = "1"
    env["LD_LIBRARY_PATH"] = f"{neuware_home}/lib64:" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{neuware_home}/bin:" + env.get("PATH", "")
    return env


def _make_mat(rows: int, cols: int, stride: int | None = None, *, preset: str = "normal") -> torch.Tensor:
    stride = stride or cols
    storage = torch.empty(rows * stride, dtype=torch.float32, device="mlu")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    if preset == "sigmoid":
        view.copy_(torch.sigmoid(torch.randn(rows, cols, dtype=torch.float32, device="mlu")))
    elif preset == "tanh":
        view.copy_(torch.tanh(torch.randn(rows, cols, dtype=torch.float32, device="mlu")))
    elif preset == "positive":
        view.copy_(torch.rand(rows, cols, dtype=torch.float32, device="mlu") + 0.1)
    elif preset == "ones":
        view.fill_(1.0)
    else:
        view.copy_(torch.randn(rows, cols, dtype=torch.float32, device="mlu"))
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
    }


def _run_direct_mlu_cases() -> dict[str, object]:
    results: list[dict[str, object]] = []

    for rows, cols, stride in [(4, 8, 8), (100, 111, 111), (33, 33, 64)]:
        e = _make_mat(rows, cols, stride)
        y = _make_mat(rows, cols, stride, preset="sigmoid")
        got = diff_sigmoid_triton(e, y)
        torch.mlu.synchronize()
        results.append(_check(f"diff_sigmoid_{rows}x{cols}", e * y * (1.0 - y), got))

    for rows, cols, stride in [(4, 8, 8), (100, 111, 111), (33, 33, 64)]:
        e = _make_mat(rows, cols, stride)
        y = _make_mat(rows, cols, stride, preset="tanh")
        got = diff_tanh_triton(e, y)
        torch.mlu.synchronize()
        results.append(_check(f"diff_tanh_{rows}x{cols}", e * (1.0 - y * y), got))

    for rows, cols, stride in [(4, 8, 8), (64, 128, 128), (33, 33, 64)]:
        x = _make_mat(rows, cols, stride)
        a = torch.rand(cols, dtype=torch.float32, device="mlu") + 0.5
        b = torch.rand(cols, dtype=torch.float32, device="mlu") * 0.1
        got = parametric_relu_triton(x, a, b)
        torch.mlu.synchronize()
        results.append(_check(f"parametric_relu_{rows}x{cols}", torch.where(x >= 0.0, a.unsqueeze(0) * x, b.unsqueeze(0) * x), got))

        e = _make_mat(rows, cols, stride)
        y = torch.where(x >= 0.0, a.unsqueeze(0) * x, b.unsqueeze(0) * x)
        got = diff_parametric_relu_triton(e, y, a, b)
        torch.mlu.synchronize()
        results.append(_check(f"diff_parametric_relu_{rows}x{cols}", e * torch.where(y >= 0.0, a.unsqueeze(0), b.unsqueeze(0)), got))

    for rows, cols, group_size, power in [(16, 16, 4, 2.0), (100, 250, 5, 1.4), (120, 120, 6, 2.0)]:
        x = _make_mat(rows, cols, preset="positive")
        got = group_pnorm_triton(x, group_size, power)
        torch.mlu.synchronize()
        ref = x.contiguous().view(rows, cols // group_size, group_size).abs().pow(power).sum(dim=2).pow(1.0 / power)
        results.append(_check(f"group_pnorm_{rows}x{cols}_g{group_size}", ref, got, atol=4e-3, rtol=4e-3))

    for rows, cols, group_size in [(16, 16, 4), (100, 250, 5), (120, 120, 8)]:
        x = _make_mat(rows, cols, preset="positive")
        got = group_max_triton(x, group_size)
        torch.mlu.synchronize()
        ref = x.contiguous().view(rows, cols // group_size, group_size).max(dim=2).values
        results.append(_check(f"group_max_{rows}x{cols}_g{group_size}", ref, got))

        maxv = ref.contiguous()
        got_deriv = calc_group_max_deriv_triton(x, maxv, group_size)
        torch.mlu.synchronize()
        ref_deriv = (x == maxv.repeat_interleave(group_size, dim=1)).float()
        results.append(_check(f"group_max_deriv_{rows}x{cols}_g{group_size}", ref_deriv, got_deriv))

    for rows, cols, group_size in [(16, 16, 4), (150, 150, 5)]:
        y = _make_mat(rows, cols)
        x = torch.rand((rows, cols // group_size), dtype=torch.float32, device="mlu") + 0.1
        ref = y * x.repeat_interleave(group_size, dim=1)
        got = y.clone()
        mul_rows_group_mat_triton(got, x, group_size)
        torch.mlu.synchronize()
        results.append(_check(f"mul_rows_group_mat_{rows}x{cols}_g{group_size}", ref, got))

    for rows, cols in [(8, 4), (100, 111), (1, 3)]:
        probs = torch.rand((rows, cols), dtype=torch.float32, device="mlu") + 1e-4
        targets = torch.randint(0, cols, (rows,), dtype=torch.int32, device="mlu")
        if rows == 1 and cols == 3:
            probs.copy_(torch.tensor([[0.1, 0.5, 0.4]], dtype=torch.float32, device="mlu"))
            targets.fill_(1)
        ref_log = torch.log(probs[torch.arange(rows, device="mlu"), targets.long()].clamp(min=1e-20))
        ref_mat = probs.clone()
        ref_mat[torch.arange(rows, device="mlu"), targets.long()] -= 1.0
        mat = probs.clone()
        got_log = diff_xent_triton(mat, targets)
        torch.mlu.synchronize()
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
        "cambricon",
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

    direct_summary = _run_direct_mlu_cases() if completed.returncode == 0 else {
        "status": "skipped",
        "passed": 0,
        "failed": 1,
        "cases": [],
        "reason": "kernel-test failed",
    }
    (args.out_dir / "direct-mlu-summary.json").write_text(
        json.dumps(direct_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary_path = args.out_dir / "kernel-summary.json"
    if not summary_path.exists():
        matches = sorted(args.out_dir.rglob("kernel-summary.json"))
        if matches:
            summary_path = matches[-1]
    status = "failed"
    passed = 0
    failed = 1
    reason = f"kernel-test exited {completed.returncode}"
    if completed.returncode == 0 and summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        run = summary.get("run", {})
        totals = run.get("totals", {})
        status = run.get("overall_status", "unknown")
        passed = int(totals.get("passed", 0) or totals.get("case_passed", 0) or (1 if status == "passed" else 0))
        failed = int(totals.get("failed", 0) or totals.get("case_failed", 0) or 0)
        reason = "kernel-test summary available"
    if status in {"passed", "passed_with_known_failures"} and direct_summary["status"] != "passed":
        status = "failed"
        reason = "direct MLU activation_diff cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "cambricon",
        "module": "activation_diff",
        "status": status,
        "reason": reason,
        "returncode": completed.returncode,
        "passed": passed,
        "failed": failed,
        "summary": str(summary_path) if summary_path.exists() else "",
        "direct_mlu_summary": str(args.out_dir / "direct-mlu-summary.json"),
        "direct_mlu": direct_summary,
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
