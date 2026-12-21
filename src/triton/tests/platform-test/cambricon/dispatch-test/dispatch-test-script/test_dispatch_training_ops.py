#!/usr/bin/env python3
"""Cambricon dispatch-test module for cudamatrix/training_ops."""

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
ATOL = 1e-4
RTOL = 1e-4

sys.path.insert(0, str(TRITON_ROOT))
from kernels.cudamatrix.training_ops import (  # noqa: E402
    find_row_max_id_triton,
    regularize_l1_triton,
    set_bias_params_triton,
)


def _env() -> dict[str, str]:
    env = os.environ.copy()
    neuware_home = env.get("NEUWARE_HOME", "/usr/local/neuware")
    env["NEUWARE_HOME"] = neuware_home
    env["PYTHONNOUSERSITE"] = "1"
    env["LD_LIBRARY_PATH"] = f"{neuware_home}/lib64:" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{neuware_home}/bin:" + env.get("PATH", "")
    return env


def _make_matrix(rows: int, cols: int, stride: int | None = None) -> torch.Tensor:
    stride = stride or cols
    storage = torch.empty(rows * stride, dtype=torch.float32, device="mlu")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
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


def _set_bias_params_ref(v: torch.Tensor, a: torch.Tensor, param_1: float, param_2: float, param_3: float) -> tuple[torch.Tensor, int]:
    out = v.detach().cpu().clone()
    a_cpu = a.detach().cpu()
    flag = 0
    for idx in range(out.numel()):
        ratio = float(a_cpu[idx].item()) / param_3
        if ratio < 0.0 or ratio >= 1.01:
            flag += 1
            continue
        if ratio < param_1:
            factor = min(param_1 / ratio, param_2) if ratio > 0.0 else param_2
            out[idx] = out[idx] / factor
        elif ratio > param_1:
            factor = min(ratio / param_1, param_2)
            out[idx] = out[idx] * factor
    return out, flag


def _regularize_l1_ref(wei: torch.Tensor, grad: torch.Tensor, l1: float, lr: float) -> tuple[torch.Tensor, torch.Tensor]:
    out_wei = wei.detach().cpu().clone()
    out_grad = grad.detach().cpu().clone()
    for row in range(out_wei.shape[0]):
        for col in range(out_wei.shape[1]):
            value = float(out_wei[row, col].item())
            grad_value = float(out_grad[row, col].item())
            if value == 0.0:
                continue
            l1_signed = l1 if value > 0.0 else -l1
            after = value - lr * grad_value - l1_signed
            if (after > 0.0) != (value > 0.0):
                out_wei[row, col] = 0.0
                out_grad[row, col] = 0.0
            else:
                out_wei[row, col] = value - l1_signed
    return out_wei, out_grad


def _run_direct_mlu_cases() -> dict[str, object]:
    results: list[dict[str, object]] = []

    param_1, param_2, param_3 = 0.05, 2.0, 1000.0
    for dim_size in (8, 256, 1024):
        a = torch.rand(dim_size, dtype=torch.float32, device="mlu") * param_3 * 0.9 + 1.0
        v = torch.rand(dim_size, dtype=torch.float32, device="mlu") * 2.0 - 1.0
        flag = torch.zeros(1, dtype=torch.int32, device="mlu")
        ref_v, ref_flag = _set_bias_params_ref(v, a, param_1, param_2, param_3)
        set_bias_params_triton(v, a, param_1, param_2, param_3, flag, dim_size)
        torch.mlu.synchronize()
        results.append(_check(f"set_bias_params_valid_{dim_size}", ref_v, v))
        results.append({
            "name": f"set_bias_params_flag_zero_{dim_size}",
            "passed": bool(flag.cpu().item() == ref_flag),
            "expected": int(ref_flag),
            "got": int(flag.cpu().item()),
        })

    dim_size = 128
    a = torch.rand(dim_size, dtype=torch.float32, device="mlu") * param_3 * 0.5 + 1.0
    a[0] = -1.0
    a[dim_size // 2] = param_3 * 1.1
    v = torch.rand(dim_size, dtype=torch.float32, device="mlu")
    flag = torch.zeros(1, dtype=torch.int32, device="mlu")
    set_bias_params_triton(v, a, param_1, param_2, param_3, flag, dim_size)
    torch.mlu.synchronize()
    results.append({
        "name": "set_bias_params_invalid_flag_nonzero",
        "passed": bool(flag.cpu().item() > 0),
        "got": int(flag.cpu().item()),
    })

    for rows, cols, stride in ((4, 4, 4), (33, 17, 24), (64, 64, 80)):
        wei = _make_matrix(rows, cols, stride)
        wei[wei.abs() < 0.1] = 0.3
        grad = _make_matrix(rows, cols, stride) * 0.1
        ref_wei, ref_grad = _regularize_l1_ref(wei, grad, 0.01, 0.001)
        regularize_l1_triton(wei, grad, 0.01, 0.001, rows, cols, stride, stride)
        torch.mlu.synchronize()
        results.append(_check(f"regularize_l1_wei_{rows}x{cols}", ref_wei, wei))
        results.append(_check(f"regularize_l1_grad_{rows}x{cols}", ref_grad, grad))

    rows, cols = 8, 8
    wei = torch.full((rows, cols), 0.005, dtype=torch.float32, device="mlu")
    grad = torch.full((rows, cols), 100.0, dtype=torch.float32, device="mlu")
    ref_wei, ref_grad = _regularize_l1_ref(wei, grad, 0.1, 0.1)
    regularize_l1_triton(wei, grad, 0.1, 0.1, rows, cols, wei.stride(0), grad.stride(0))
    torch.mlu.synchronize()
    results.append(_check("regularize_l1_sign_change_wei", ref_wei, wei, atol=1e-5))
    results.append(_check("regularize_l1_sign_change_grad", ref_grad, grad, atol=1e-5))

    for rows, cols, stride in ((1, 4, 4), (8, 16, 20), (64, 128, 144)):
        mat = _make_matrix(rows, cols, stride)
        mat[0, 0] = 999.0
        ref_vals, ref_ids = mat.max(dim=1)
        vec_val = torch.empty(rows, dtype=torch.float32, device="mlu")
        vec_id = torch.empty(rows, dtype=torch.int32, device="mlu")
        find_row_max_id_triton(mat, vec_val, vec_id, rows, cols, stride)
        torch.mlu.synchronize()
        results.append(_check(f"find_row_max_val_{rows}x{cols}", ref_vals, vec_val, atol=1e-5))
        results.append({
            "name": f"find_row_max_id_{rows}x{cols}",
            "passed": bool(torch.equal(vec_id.cpu(), ref_ids.cpu().to(torch.int32))),
        })

    mat = torch.ones((4, 8), dtype=torch.float32, device="mlu")
    vec_val = torch.empty(4, dtype=torch.float32, device="mlu")
    vec_id = torch.empty(4, dtype=torch.int32, device="mlu")
    find_row_max_id_triton(mat, vec_val, vec_id, 4, 8, mat.stride(0))
    torch.mlu.synchronize()
    results.append(_check("find_row_max_equal_vals", torch.ones(4), vec_val, atol=1e-6))
    results.append({
        "name": "find_row_max_equal_ids",
        "passed": bool(torch.equal(vec_id.cpu(), torch.zeros(4, dtype=torch.int32))),
    })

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
        "training_ops",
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
        passed = int(totals.get("passed_count", 0) or totals.get("case_passed", 0) or (1 if status == "passed" else 0))
        failed = int(totals.get("failed_count", 0) or totals.get("case_failed", 0) or 0)
        reason = "kernel-test summary available"
    if status in {"passed", "passed_with_known_failures"} and direct_summary["status"] != "passed":
        status = "failed"
        reason = "direct MLU training_ops cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "cambricon",
        "module": "training_ops",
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
