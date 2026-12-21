#!/usr/bin/env python3
"""Cambricon dispatch-test module for cudamatrix/compress."""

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
ATOL = 1.0
ATOL_F = 1e-4

sys.path.insert(0, str(TRITON_ROOT))
from kernels.cudamatrix.compress import (  # noqa: E402
    DTYPE_INT8,
    DTYPE_INT16,
    DTYPE_UINT8,
    DTYPE_UINT16,
    compress_bounds_check_npu,
    compress_no_bounds_check_npu,
    compress_uint8_sign_npu,
    uncompress_npu,
)


def _env() -> dict[str, str]:
    env = os.environ.copy()
    neuware_home = env.get("NEUWARE_HOME", "/usr/local/neuware")
    env["NEUWARE_HOME"] = neuware_home
    env["PYTHONNOUSERSITE"] = "1"
    env["LD_LIBRARY_PATH"] = f"{neuware_home}/lib64:" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{neuware_home}/bin:" + env.get("PATH", "")
    return env


def _make_matrix(rows: int, cols: int, stride: int, *, scale: float = 1.0, seed: int = 0) -> torch.Tensor:
    torch.manual_seed(seed)
    storage = torch.empty(rows * stride, dtype=torch.float32, device="mlu")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(torch.randn(rows, cols, dtype=torch.float32, device="mlu") * scale)
    return view


def _int_view(rows: int, cols: int, stride: int, dtype: torch.dtype, *, low: int, high: int, seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    cpu = torch.randint(low, high, (rows, cols), dtype=torch.int16)
    storage = torch.empty(rows * stride, dtype=dtype, device="mlu")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(cpu.to(dtype=dtype, device="mlu"))
    return view


def _check(name: str, ref: torch.Tensor, got: torch.Tensor, *, atol: float = ATOL) -> dict[str, object]:
    ref_cpu = ref.detach().cpu().float()
    got_cpu = got.detach().cpu().float()
    diff = (ref_cpu - got_cpu).abs()
    passed = torch.allclose(ref_cpu, got_cpu, atol=atol, rtol=0.0)
    return {
        "name": name,
        "passed": bool(passed),
        "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
    }


def _ref_round(src: torch.Tensor, inv_scale: float) -> torch.Tensor:
    scaled = src.detach().cpu().float() * inv_scale
    return torch.where(scaled >= 0.0, torch.floor(scaled + 0.5), torch.ceil(scaled - 0.5))


def _run_direct_mlu_cases() -> dict[str, object]:
    results: list[dict[str, object]] = []

    for rows, cols, stride, seed in ((8, 16, 20, 1), (5, 10, 13, 2), (17, 33, 40, 3)):
        src = _make_matrix(rows, cols, stride, seed=seed)
        got = compress_uint8_sign_npu(src)
        torch.mlu.synchronize()
        ref = (src.detach().cpu() > 0.0).to(torch.uint8)
        results.append(_check(f"compress_uint8_sign_r{rows}_c{cols}_s{stride}", ref, got, atol=0.0))

    type_cases = (
        ("int8", DTYPE_INT8, torch.int8, -128, 127, 1.0),
        ("uint8", DTYPE_UINT8, torch.uint8, 0, 255, 64.0),
        ("int16", DTYPE_INT16, torch.int16, -32768, 32767, 1.0),
        ("uint16", DTYPE_UINT16, torch.int16, 0, 65535, 256.0),
    )

    for dtype_name, dtype_code, dtype, min_v, max_v, scale in type_cases:
        inv_scale = 1.0 / scale
        for rows, cols, stride, seed in ((8, 16, 19, 10), (7, 13, 17, 11), (21, 35, 39, 12)):
            src = _make_matrix(rows, cols, stride, scale=scale * 1.5, seed=seed)
            got = compress_bounds_check_npu(src, inv_scale, dtype_code)
            torch.mlu.synchronize()
            ref = torch.clamp(_ref_round(src, inv_scale), min_v, max_v)
            if dtype_name == "uint16":
                ref = torch.where(ref > 32767, ref - 65536, ref)
            results.append(_check(f"compress_bounds_{dtype_name}_r{rows}_c{cols}", ref, got))

    for dtype_name, dtype_code, dtype, min_v, max_v, scale in type_cases:
        inv_scale = 1.0 / scale
        for rows, cols, stride, seed in ((8, 16, 19, 20), (7, 13, 17, 21), (21, 35, 39, 22)):
            torch.manual_seed(seed)
            if min_v < 0:
                src_cpu = (torch.rand(rows, cols) * (max_v - min_v) + min_v) * 0.8
            else:
                high = min(max_v, 32767) if dtype_name == "uint16" else max_v
                src_cpu = torch.rand(rows, cols) * high * 0.8
            src_storage = torch.empty(rows * stride, dtype=torch.float32, device="mlu")
            src = torch.as_strided(src_storage, (rows, cols), (stride, 1))
            src.copy_((src_cpu * scale).to("mlu"))
            got = compress_no_bounds_check_npu(src, inv_scale, dtype_code)
            torch.mlu.synchronize()
            ref = _ref_round(src, inv_scale)
            results.append(_check(f"compress_no_bounds_{dtype_name}_r{rows}_c{cols}", ref, got))

    for dtype_name, dtype_code, dtype, min_v, max_v, scale in type_cases:
        high = min(max_v + 1, 32767)
        low = max(min_v, -32768)
        for rows, cols, stride, seed in ((8, 16, 19, 30), (7, 13, 17, 31), (21, 35, 39, 32)):
            src = _int_view(rows, cols, stride, dtype, low=low, high=high, seed=seed)
            got = uncompress_npu(src, scale, dtype_code)
            torch.mlu.synchronize()
            ref = src.detach().cpu().float() * scale
            results.append(_check(f"uncompress_{dtype_name}_r{rows}_c{cols}", ref, got, atol=ATOL_F))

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
        "compress",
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
        reason = "direct MLU compress cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "cambricon",
        "module": "compress",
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
