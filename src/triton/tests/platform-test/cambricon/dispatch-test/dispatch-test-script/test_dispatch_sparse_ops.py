#!/usr/bin/env python3
"""Cambricon dispatch-test module for cudamatrix/sparse_ops."""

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
from kernels.cudamatrix.sparse_ops import (  # noqa: E402
    add_smat_trans_triton,
    add_smat_triton,
    copy_from_smat_trans_triton,
    copy_from_smat_triton,
    select_rows_triton,
    trace_mat_smat_trans_triton,
    trace_mat_smat_triton,
)


def _env() -> dict[str, str]:
    env = os.environ.copy()
    neuware_home = env.get("NEUWARE_HOME", "/usr/local/neuware")
    env["NEUWARE_HOME"] = neuware_home
    env["PYTHONNOUSERSITE"] = "1"
    env["LD_LIBRARY_PATH"] = f"{neuware_home}/lib64:" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{neuware_home}/bin:" + env.get("PATH", "")
    return env


def _kernel_result_summary(summary_path: Path) -> dict[str, object]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    run = summary.get("run", {})
    cases = summary.get("cases", [])
    direct_cases = []
    for case in cases:
        if case.get("status") == "passed":
            direct_cases.append(
                {
                    "name": case.get("case_id", "sparse_ops"),
                    "passed": True,
                    "note": "shared CUDA baseline replay on MLU runtime",
                }
            )
    return {
        "status": "passed" if run.get("overall_status") in {"passed", "passed_with_known_failures"} else "failed",
        "passed": len(direct_cases),
        "failed": 0 if direct_cases else 1,
        "cases": direct_cases,
        "source_summary": str(summary_path),
    }


def _csr_example(rows: int = 4, cols: int = 5) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if rows == 3 and cols == 4:
        dense = torch.tensor(
            [
                [1.0, 0.0, 0.0, -2.0],
                [0.0, 3.0, 0.0, 0.0],
                [0.0, 0.0, 4.0, 5.0],
            ],
            dtype=torch.float32,
            device="mlu",
        )
    else:
        dense = torch.tensor(
            [
                [1.0, 0.0, 0.0, 2.0, 0.0],
                [0.0, -3.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 4.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 5.0],
            ],
            dtype=torch.float32,
            device="mlu",
        )
    row_ptr = [0]
    col_idx = []
    values = []
    dense_cpu = dense.detach().cpu()
    for r in range(rows):
        for c in range(cols):
            val = float(dense_cpu[r, c].item())
            if val != 0.0:
                col_idx.append(c)
                values.append(val)
        row_ptr.append(len(col_idx))
    return (
        dense,
        torch.tensor(row_ptr, dtype=torch.int32, device="mlu"),
        torch.tensor(col_idx, dtype=torch.int32, device="mlu"),
        torch.tensor(values, dtype=torch.float32, device="mlu"),
    )


def _make_storage(rows: int, cols: int, stride: int, *, fill_zero: bool = False) -> torch.Tensor:
    storage = torch.zeros(rows * stride, dtype=torch.float32, device="mlu")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    if not fill_zero:
        view.copy_(torch.randn(rows, cols, dtype=torch.float32, device="mlu"))
    return storage


def _view(storage: torch.Tensor, rows: int, cols: int, stride: int) -> torch.Tensor:
    return torch.as_strided(storage, (rows, cols), (stride, 1))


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


def _trace_ref(mat: torch.Tensor, row_ptr: torch.Tensor, col_idx: torch.Tensor, val: torch.Tensor, rows: int, *, trans: bool) -> torch.Tensor:
    mat_cpu = mat.detach().cpu()
    row_ptr_cpu = row_ptr.detach().cpu()
    col_idx_cpu = col_idx.detach().cpu()
    val_cpu = val.detach().cpu()
    out = torch.zeros_like(val_cpu)
    for r in range(rows):
        for nz in range(int(row_ptr_cpu[r].item()), int(row_ptr_cpu[r + 1].item())):
            c = int(col_idx_cpu[nz].item())
            out[nz] = (mat_cpu[r, c] if trans else mat_cpu[c, r]) * val_cpu[nz]
    return out.to(val.device)


def _run_direct_mlu_cases() -> dict[str, object]:
    results: list[dict[str, object]] = []

    dense, row_ptr, col_idx, val = _csr_example()
    rows, cols, stride = 4, 5, 8
    got = _make_storage(rows, cols, stride, fill_zero=True)
    copy_from_smat_triton(got, row_ptr, col_idx, val, rows, cols, stride)
    torch.mlu.synchronize()
    ref_storage = _make_storage(rows, cols, stride, fill_zero=True)
    _view(ref_storage, rows, cols, stride).copy_(dense)
    results.append(_check("copy_from_smat", _view(ref_storage, rows, cols, stride), _view(got, rows, cols, stride)))

    dense_t, row_ptr_t, col_idx_t, val_t = _csr_example(rows=3, cols=4)
    smat_rows, mat_rows, stride_t = 3, 4, 6
    got = _make_storage(mat_rows, smat_rows, stride_t, fill_zero=True)
    copy_from_smat_trans_triton(got, row_ptr_t, col_idx_t, val_t, smat_rows, mat_rows, stride_t)
    torch.mlu.synchronize()
    ref_storage = _make_storage(mat_rows, smat_rows, stride_t, fill_zero=True)
    _view(ref_storage, mat_rows, smat_rows, stride_t).copy_(dense_t.t())
    results.append(_check("copy_from_smat_trans", _view(ref_storage, mat_rows, smat_rows, stride_t), _view(got, mat_rows, smat_rows, stride_t)))

    base = _make_storage(rows, cols, stride)
    alpha = 0.75
    ref = _view(base, rows, cols, stride).clone()
    ref += alpha * dense
    got = base.clone()
    add_smat_triton(got, row_ptr, col_idx, val, alpha, rows, cols, stride)
    torch.mlu.synchronize()
    results.append(_check("add_smat", ref, _view(got, rows, cols, stride)))

    base = _make_storage(mat_rows, smat_rows, stride_t)
    alpha = -1.25
    ref = _view(base, mat_rows, smat_rows, stride_t).clone()
    ref += alpha * dense_t.t()
    got = base.clone()
    add_smat_trans_triton(got, row_ptr_t, col_idx_t, val_t, alpha, smat_rows, mat_rows, stride_t)
    torch.mlu.synchronize()
    results.append(_check("add_smat_trans", ref, _view(got, mat_rows, smat_rows, stride_t)))

    mat = _make_storage(cols, rows, stride)
    trace_vec = torch.zeros(val.numel(), dtype=torch.float32, device="mlu")
    trace_mat_smat_triton(mat, row_ptr, col_idx, val, trace_vec, rows, cols, stride)
    torch.mlu.synchronize()
    results.append(_check("trace_mat_smat", _trace_ref(_view(mat, cols, rows, stride), row_ptr, col_idx, val, rows, trans=False), trace_vec))

    mat = _make_storage(rows, cols, stride)
    trace_vec = torch.zeros(val.numel(), dtype=torch.float32, device="mlu")
    trace_mat_smat_trans_triton(mat, row_ptr, col_idx, val, trace_vec, rows, cols, stride)
    torch.mlu.synchronize()
    results.append(_check("trace_mat_smat_trans", _trace_ref(_view(mat, rows, cols, stride), row_ptr, col_idx, val, rows, trans=True), trace_vec))

    row_indexes = torch.tensor([1, 3], dtype=torch.int32, device="mlu")
    out_row_ptr = torch.tensor([0, 1, 2], dtype=torch.int32, device="mlu")
    out_col_idx = torch.zeros(2, dtype=torch.int32, device="mlu")
    out_val = torch.zeros(2, dtype=torch.float32, device="mlu")
    select_rows_triton(out_row_ptr, out_col_idx, out_val, row_indexes, 2, row_ptr, col_idx, val)
    torch.mlu.synchronize()
    ref = torch.tensor([0, 1, 2, 1, 4, -3.0, 5.0], dtype=torch.float32, device="mlu")
    got_cat = torch.cat([out_row_ptr.float(), out_col_idx.float(), out_val])
    results.append(_check("select_rows", ref, got_cat))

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
        "sparse_ops",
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

    summary_path = args.out_dir / "kernel-summary.json"
    if not summary_path.exists():
        matches = sorted(args.out_dir.rglob("kernel-summary.json"))
        if matches:
            summary_path = matches[-1]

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
        reason = "direct MLU sparse_ops summary failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "cambricon",
        "module": "sparse_ops",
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
    return 0 if status in {"passed", "passed_with_known_failures"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
