#!/usr/bin/env python3
"""T-HEAD dispatch-test module for cudamatrix/elementwise."""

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
ATOL = 1e-4
RTOL = 1e-4

sys.path.insert(0, str(TRITON_ROOT))
from kernels.cudamatrix.elementwise_binary import (  # noqa: E402
    add_scalar_triton,
    div_elements_triton,
    max_elements_triton,
    mul_elements_triton,
    scale_triton,
)
from kernels.cudamatrix.elementwise_unary import (  # noqa: E402
    exp_triton,
    log_triton,
    pow_abs_triton,
    pow_triton,
    sigmoid_triton,
    soft_hinge_triton,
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


def _make_matrix(rows: int, cols: int, *, stride: int | None = None, positive: bool = False) -> torch.Tensor:
    stride = stride or cols
    storage = torch.randn(rows * stride, device="cuda", dtype=torch.float32)
    if positive:
        storage = storage.abs() + 0.1
    return torch.as_strided(storage, (rows, cols), (stride, 1))


def _check(name: str, ref: torch.Tensor, got: torch.Tensor, *, atol: float = ATOL, rtol: float = RTOL) -> dict[str, object]:
    ref_cpu = ref.detach().cpu().float()
    got_cpu = got.detach().cpu().float()
    diff = (ref_cpu - got_cpu).abs()
    passed = bool(torch.allclose(ref_cpu, got_cpu, atol=atol, rtol=rtol))
    return {
        "name": name,
        "passed": passed,
        "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
    }


def _run_unary_output_case(
    name: str,
    op,
    ref_op,
    rows: int,
    cols: int,
    *,
    stride: int | None = None,
    positive: bool = False,
    atol: float = ATOL,
    rtol: float = RTOL,
    **kwargs,
) -> dict[str, object]:
    x = _make_matrix(rows, cols, stride=stride, positive=positive)
    y = torch.empty_strided((rows, cols), (stride or cols, 1), device="cuda", dtype=torch.float32)
    op(y, x, rows, cols, int(y.stride(0)), int(x.stride(0)), **kwargs)
    torch.cuda.synchronize()
    return _check(name, ref_op(x), y, atol=atol, rtol=rtol)


def _run_inplace_scalar_case(name: str, op, ref_op, rows: int, cols: int, value: float, *, stride: int | None = None) -> dict[str, object]:
    mat = _make_matrix(rows, cols, stride=stride)
    got = mat.clone()
    op(got, rows, cols, int(got.stride(0)), value)
    torch.cuda.synchronize()
    return _check(name, ref_op(mat, value), got)


def _run_inplace_binary_case(name: str, op, ref_op, rows: int, cols: int, *, stride: int | None = None, src_stride: int | None = None, positive_src: bool = False) -> dict[str, object]:
    mat = _make_matrix(rows, cols, stride=stride)
    src = _make_matrix(rows, cols, stride=src_stride, positive=positive_src)
    got = mat.clone()
    op(got, src, rows, cols, int(got.stride(0)), int(src.stride(0)))
    torch.cuda.synchronize()
    return _check(name, ref_op(mat, src), got)


def _run_direct_thead_cases() -> dict[str, object]:
    cases = [
        _run_unary_output_case("sigmoid_padded", sigmoid_triton, torch.sigmoid, 33, 17, stride=24),
        _run_unary_output_case("exp_block_boundary", exp_triton, torch.exp, 31, 17),
        _run_unary_output_case("log_positive", log_triton, torch.log, 17, 9, positive=True, stride=16),
        _run_unary_output_case("soft_hinge", soft_hinge_triton, torch.nn.functional.softplus, 16, 31, atol=1e-3, rtol=1e-3),
        _run_unary_output_case("pow_square", pow_triton, lambda x: torch.pow(x, 2.0), 16, 16, positive=True, power=2.0),
        _run_unary_output_case("pow_abs_signed", pow_abs_triton, lambda x: torch.sign(x) * torch.pow(torch.abs(x), 1.5), 17, 9, power=1.5, include_sign=1),
        _run_inplace_scalar_case("add_scalar", add_scalar_triton, lambda x, v: x + v, 20, 12, 3.0, stride=16),
        _run_inplace_scalar_case("scale_negative", scale_triton, lambda x, v: x * v, 33, 17, -1.5),
        _run_inplace_binary_case("mul_padded", mul_elements_triton, lambda x, y: x * y, 16, 31, stride=40, src_stride=36),
        _run_inplace_binary_case("div_positive", div_elements_triton, lambda x, y: x / y, 16, 31, stride=40, src_stride=36, positive_src=True),
        _run_inplace_binary_case("max_wide", max_elements_triton, torch.maximum, 33, 65),
    ]
    failed = [item for item in cases if not item["passed"]]
    return {
        "status": "passed" if not failed else "failed",
        "passed": len(cases) - len(failed),
        "failed": len(failed),
        "cases": cases,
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
        "t-head",
        "--manifest",
        str(TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-case" / "kernel-test.yaml"),
        "--module",
        "elementwise",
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

    direct_summary = _run_direct_thead_cases() if torch.cuda.is_available() else {
        "status": "skipped",
        "passed": 0,
        "failed": 1,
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
        reason = "direct T-HEAD elementwise cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "t-head",
        "module": "elementwise",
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
