#!/usr/bin/env python3
"""Cambricon dispatch-test module for cudamatrix/add_diag_vec_mat."""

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
from kernels.cudamatrix.add_diag_vec_mat import add_diag_vec_mat_triton  # noqa: E402


def _env() -> dict[str, str]:
    env = os.environ.copy()
    neuware_home = env.get("NEUWARE_HOME", "/usr/local/neuware")
    env["NEUWARE_HOME"] = neuware_home
    env["PYTHONNOUSERSITE"] = "1"
    env["LD_LIBRARY_PATH"] = f"{neuware_home}/lib64:" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{neuware_home}/bin:" + env.get("PATH", "")
    return env


def _make_strided(rows: int, cols: int, stride: int | None = None) -> tuple[torch.Tensor, torch.Tensor, int]:
    stride = stride or cols
    storage = torch.randn(rows * stride, dtype=torch.float32, device="mlu")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    return storage, view, stride


def _check(name: str, ref: torch.Tensor, got: torch.Tensor) -> dict[str, object]:
    ref_cpu = ref.detach().cpu().float()
    got_cpu = got.detach().cpu().float()
    diff = (ref_cpu - got_cpu).abs()
    passed = torch.allclose(ref_cpu, got_cpu, atol=ATOL, rtol=RTOL)
    return {
        "name": name,
        "passed": bool(passed),
        "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
    }


def _run_case(
    *,
    name: str,
    rows: int,
    cols: int,
    alpha: float,
    beta: float,
    stride: int | None = None,
    transposed: bool = False,
) -> dict[str, object]:
    mat_storage, mat, mat_stride = _make_strided(rows, cols, stride)
    vec = torch.randn(rows, dtype=torch.float32, device="mlu")
    if transposed:
        mat2_storage = torch.randn(cols * rows, dtype=torch.float32, device="mlu")
        mat2_view = torch.as_strided(mat2_storage, (rows, cols), (1, rows))
        mat2_row_stride = 1
        mat2_col_stride = rows
        mat2_arg = mat2_storage
    else:
        mat2_storage, mat2_view, mat2_stride = _make_strided(rows, cols, stride)
        mat2_row_stride = mat2_stride
        mat2_col_stride = 1
        mat2_arg = mat2_storage

    ref = alpha * vec.unsqueeze(1) * mat2_view + beta * mat
    got_storage = mat_storage.clone()
    got = torch.as_strided(got_storage, (rows, cols), (mat_stride, 1))
    add_diag_vec_mat_triton(
        alpha=alpha,
        mat=got,
        mat_dim_rows=rows,
        mat_dim_cols=cols,
        mat_stride=mat_stride,
        vec=vec,
        mat2=mat2_arg,
        mat2_row_stride=mat2_row_stride,
        mat2_col_stride=mat2_col_stride,
        beta=beta,
    )
    torch.mlu.synchronize()
    return _check(name, ref, got)


def _run_direct_mlu_cases() -> dict[str, object]:
    cases = [
        _run_case(name="normal_square", rows=64, cols=64, alpha=1.0, beta=0.0),
        _run_case(name="alpha_beta_mixed", rows=64, cols=60, alpha=2.5, beta=0.7, stride=64),
        _run_case(name="alpha_zero", rows=64, cols=64, alpha=0.0, beta=1.0),
        _run_case(name="beta_zero", rows=64, cols=64, alpha=1.0, beta=0.0),
        _run_case(name="transposed_square", rows=32, cols=32, alpha=1.0, beta=0.0, transposed=True),
        _run_case(name="kaldi_compat", rows=150, cols=150, alpha=0.43243, beta=1.423),
        _run_case(name="kaldi_compat_transposed", rows=150, cols=150, alpha=0.43243, beta=1.423, transposed=True),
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
        "cambricon",
        "--manifest",
        str(TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-case" / "kernel-test.yaml"),
        "--module",
        "add_diag_vec_mat",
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
        reason = "direct MLU add_diag_vec_mat cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "cambricon",
        "module": "add_diag_vec_mat",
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
