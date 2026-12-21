#!/usr/bin/env python3
"""Cambricon dispatch-test module for cudamatrix/grad_ops."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch_mlu  # noqa: F401


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
DEFAULT_PYTHON = Path("python")
ATOL = 3e-4
RTOL = 3e-4

sys.path.insert(0, str(TRITON_ROOT))
from kernels.cudamatrix.grad_ops import (  # noqa: E402
    diff_group_pnorm_triton,
    diff_normalize_per_row_triton,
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


def _group_norms(iv: torch.Tensor, group_size: int, power: float) -> torch.Tensor:
    rows, cols = iv.shape
    groups = cols // group_size
    reshaped = iv.detach().cpu().float().view(rows, groups, group_size)
    if math.isinf(power):
        return reshaped.abs().max(dim=2).values
    if power == 1.0:
        return reshaped.abs().sum(dim=2)
    if power == 2.0:
        return torch.norm(reshaped, p=2, dim=2)
    return torch.norm(reshaped, p=power, dim=2)


def _diff_group_pnorm_ref(iv: torch.Tensor, ov: torch.Tensor, od: torch.Tensor, group_size: int, power: float) -> torch.Tensor:
    iv_cpu = iv.detach().cpu().float()
    ov_cpu = ov.detach().cpu().float()
    od_cpu = od.detach().cpu().float()
    out = torch.zeros_like(iv_cpu)
    rows, cols = iv_cpu.shape
    for row in range(rows):
        for col in range(cols):
            group = col // group_size
            iv_value = float(iv_cpu[row, col].item())
            ov_value = float(ov_cpu[row, group].item())
            od_value = float(od_cpu[row, group].item())
            if ov_value <= 0.0:
                deriv = 0.0
            elif power == 2.0:
                deriv = iv_value / ov_value
            elif power == 1.0:
                deriv = 0.0 if iv_value == 0.0 else (1.0 if iv_value > 0.0 else -1.0)
            elif math.isinf(power):
                deriv = (1.0 if iv_value >= 0.0 else -1.0) if abs(iv_value) == ov_value else 0.0
            else:
                sign = 1.0 if iv_value >= 0.0 else -1.0
                deriv = sign * (max(abs(iv_value), 1e-30) ** (power - 1.0)) * (max(ov_value, 1e-30) ** (1.0 - power))
            out[row, col] = deriv * od_value
    return out


def _diff_normalize_per_row_ref(
    id_init: torch.Tensor,
    iv: torch.Tensor,
    od: torch.Tensor,
    target_rms: float,
    add_log_stddev: bool,
    in_place: bool,
) -> torch.Tensor:
    id_cpu = id_init.detach().cpu().float().clone()
    iv_cpu = iv.detach().cpu().float()
    od_cpu = od.detach().cpu().float()
    rows, cols = iv_cpu.shape
    sq_floor = 1.3552527156068805425e-20
    inv_floor = 8589934592.0
    for row in range(rows):
        iv_row = iv_cpu[row, :cols]
        od_row = od_cpu[row, :cols]
        dot_products = float((iv_row * od_row).sum().item())
        in_norm = float((iv_row * iv_row).sum().item())
        log_deriv = 0.0
        if add_log_stddev:
            log_deriv = float(od_cpu[row, cols].item()) / max(in_norm, cols * sq_floor)
        inv_d_scaled = 1.0 / (cols * target_rms * target_rms)
        normed = in_norm * inv_d_scaled
        inv_norm = 1.0 / math.sqrt(max(normed, sq_floor))
        f = 0.0 if inv_norm == inv_floor else inv_norm
        dot_products = dot_products * f * f * f * inv_d_scaled
        for col in range(cols):
            value = float(id_cpu[row, col].item())
            value += log_deriv * float(iv_cpu[row, col].item()) if add_log_stddev else 0.0
            if in_place:
                value = value * f
            else:
                value = value + f * float(od_cpu[row, col].item())
            value = value - dot_products * float(iv_cpu[row, col].item())
            id_cpu[row, col] = value
    return id_cpu


def _run_direct_mlu_cases() -> dict[str, object]:
    results: list[dict[str, object]] = []

    for rows, cols, group_size, power, stride in (
        (4, 12, 4, 2.0, 16),
        (4, 12, 4, 1.0, 16),
        (4, 12, 4, float("inf"), 16),
        (32, 64, 8, 3.0, 80),
    ):
        iv = _make_matrix(rows, cols, stride)
        ov_cpu = _group_norms(iv, group_size, power)
        ov = torch.empty((rows, cols // group_size), dtype=torch.float32, device="mlu")
        ov.copy_(ov_cpu.to("mlu"))
        od = _make_matrix(rows, cols // group_size, max(cols // group_size, 4))
        ref = _diff_group_pnorm_ref(iv, ov, od, group_size, power)
        got = diff_group_pnorm_triton(iv, ov, od, group_size, power)
        torch.mlu.synchronize()
        results.append(_check(f"diff_group_pnorm_rows{rows}_cols{cols}_p{power}", ref, got))

    for rows, cols, target_rms, add_log_stddev, in_place, stride, od_stride in (
        (4, 8, 1.0, False, False, 8, 8),
        (8, 16, 0.5, True, False, 16, 20),
        (4, 8, 1.0, False, True, 8, 8),
        (33, 33, 1.5, False, False, 40, 40),
    ):
        id_init = _make_matrix(rows, cols, stride)
        iv = _make_matrix(rows, cols, stride)
        od_cols = cols + (1 if add_log_stddev else 0)
        od = _make_matrix(rows, od_cols, od_stride)
        if in_place:
            od[:, :cols].copy_(id_init)
        ref = _diff_normalize_per_row_ref(id_init, iv, od, target_rms, add_log_stddev, in_place)
        got = diff_normalize_per_row_triton(
            id_init.clone(),
            iv,
            od,
            target_rms=target_rms,
            add_log_stddev=add_log_stddev,
            in_place=in_place,
        )
        torch.mlu.synchronize()
        results.append(_check(f"diff_normalize_rows{rows}_cols{cols}_log{int(add_log_stddev)}_inplace{int(in_place)}", ref, got))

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
        "grad_ops",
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
        reason = "direct MLU grad_ops cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "cambricon",
        "module": "grad_ops",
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
