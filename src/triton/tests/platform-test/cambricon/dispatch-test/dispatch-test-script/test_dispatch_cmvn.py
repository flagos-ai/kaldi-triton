#!/usr/bin/env python3
"""Cambricon dispatch-test module for cudafeat/cmvn."""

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
ATOL = 1e-1
RTOL = 1e-3

sys.path.insert(0, str(TRITON_ROOT))
from kernels.cudafeat.cmvn import (  # noqa: E402
    apply_cmvn,
    apply_cmvn_batched_kernel,
    compute_cmvn_stats,
)


def _env() -> dict[str, str]:
    env = os.environ.copy()
    neuware_home = env.get("NEUWARE_HOME", "/usr/local/neuware")
    env["NEUWARE_HOME"] = neuware_home
    env["PYTHONNOUSERSITE"] = "1"
    env["LD_LIBRARY_PATH"] = f"{neuware_home}/lib64:" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{neuware_home}/bin:" + env.get("PATH", "")
    return env


def _make_matrix(rows: int, cols: int, stride: int, *, fill_zero: bool = False) -> torch.Tensor:
    storage = torch.zeros(rows * stride, dtype=torch.float32, device="mlu")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    if not fill_zero:
        view.copy_(torch.randn(rows, cols, dtype=torch.float32, device="mlu"))
    return view


def _prefix_stats(data: torch.Tensor, feat_dim: int, stride: int) -> torch.Tensor:
    rows = data.shape[0]
    stats = _make_matrix(rows, feat_dim * 2, stride, fill_zero=True)
    stats[:, 0 : feat_dim * 2 : 2] = data[:, :feat_dim].cumsum(dim=0)
    stats[:, 1 : feat_dim * 2 : 2] = (data[:, :feat_dim] * data[:, :feat_dim]).cumsum(dim=0)
    return stats


def _apply_ref(data: torch.Tensor, stats: torch.Tensor, feat_dim: int, cmvn_window: int) -> torch.Tensor:
    out = torch.zeros_like(data)
    for frame in range(data.shape[0]):
        window = float(min(frame + 1, cmvn_window))
        sums = stats[frame, 0 : feat_dim * 2 : 2]
        sums2 = stats[frame, 1 : feat_dim * 2 : 2]
        if frame >= cmvn_window:
            old = frame - cmvn_window
            sums = sums - stats[old, 0 : feat_dim * 2 : 2]
            sums2 = sums2 - stats[old, 1 : feat_dim * 2 : 2]
        mean = sums / window
        var = torch.clamp(sums2 / window - mean * mean, min=1e-20)
        out[frame, :feat_dim] = (data[frame, :feat_dim] - mean) / torch.sqrt(var)
    return out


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

    for rows, feat_dim, ldd, lds in ((8, 13, 16, 32), (200, 40, 48, 96)):
        data = _make_matrix(rows, feat_dim, ldd)
        got = _make_matrix(rows, feat_dim * 2, lds, fill_zero=True)
        ref = _prefix_stats(data, feat_dim, lds)
        compute_cmvn_stats(data, got, rows, feat_dim, ldd, lds)
        torch.mlu.synchronize()
        results.append(_check(f"compute_cmvn_stats_{rows}x{feat_dim}", ref[:, : feat_dim * 2], got[:, : feat_dim * 2], atol=2e-4, rtol=2e-4))

    for rows, feat_dim, ldd, lds, ldo, cmvn_window in ((64, 40, 48, 96, 48, 10), (180, 32, 40, 80, 40, 60)):
        feat_in = _make_matrix(rows, feat_dim, ldd)
        stats = _prefix_stats(feat_in, feat_dim, lds)
        got = _make_matrix(rows, feat_dim, ldo, fill_zero=True)
        ref = _apply_ref(feat_in, stats, feat_dim, cmvn_window)
        apply_cmvn(
            feat_in,
            stats,
            got,
            cmvn_window,
            True,
            True,
            rows,
            feat_dim,
            global_stats=None,
            speaker_stats=None,
            ldi=ldd,
            lds=lds,
            ldo=ldo,
            BLOCK=64,
        )
        torch.mlu.synchronize()
        results.append(_check(f"apply_cmvn_{rows}x{feat_dim}_win{cmvn_window}", ref[:, :feat_dim], got[:, :feat_dim]))

    for lanes, rows, feat_dim, cmvn_window in ((2, 32, 16, 8), (4, 48, 24, 16)):
        ldi = feat_dim
        lds = feat_dim * 2
        ldo = feat_dim
        in_data = torch.randn(lanes, rows, feat_dim, dtype=torch.float32, device="mlu")
        stats = torch.zeros(lanes, rows, feat_dim * 2, dtype=torch.float32, device="mlu")
        got = torch.zeros(lanes, rows, feat_dim, dtype=torch.float32, device="mlu")
        refs = []
        for lane in range(lanes):
            lane_stats = _prefix_stats(in_data[lane], feat_dim, lds)
            stats[lane].copy_(lane_stats)
            refs.append(_apply_ref(in_data[lane], lane_stats, feat_dim, cmvn_window))
        ref = torch.stack(refs, dim=0)
        apply_cmvn_batched_kernel[(rows, lanes)](
            in_data,
            stats,
            got,
            cmvn_window,
            True,
            True,
            lanes,
            rows,
            feat_dim,
            ldi,
            lds,
            ldo,
            rows * ldi,
            rows * lds,
            rows * ldo,
            BLOCK=64,
        )
        torch.mlu.synchronize()
        results.append(_check(f"apply_cmvn_batched_l{lanes}_{rows}x{feat_dim}", ref, got))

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
        "cmvn",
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
        reason = "direct MLU cmvn cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "cambricon",
        "module": "cmvn",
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
