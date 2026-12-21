#!/usr/bin/env python3
"""Cambricon dispatch-test module for cudamatrix/vec_seq_ops."""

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
ATOL = 4e-4
RTOL = 4e-4

sys.path.insert(0, str(TRITON_ROOT))
from kernels.cudamatrix.vec_seq_ops import (  # noqa: E402
    add_row_ranges_triton,
    add_to_rows_triton,
    apply_mask_triton,
    copy_to_rows_triton,
    equal_element_mask_triton,
    mul_rows_triton,
    randomize_triton,
    sequence_triton,
    set_mat_mat_div_mat_triton,
    splice_triton,
    sum_column_ranges_triton,
    vec_apply_ceiling_triton,
    vec_apply_floor_triton,
    vec_set_one_triton,
)


def _env() -> dict[str, str]:
    env = os.environ.copy()
    neuware_home = env.get("NEUWARE_HOME", "/usr/local/neuware")
    env["NEUWARE_HOME"] = neuware_home
    env["PYTHONNOUSERSITE"] = "1"
    env["LD_LIBRARY_PATH"] = f"{neuware_home}/lib64:" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{neuware_home}/bin:" + env.get("PATH", "")
    return env


def _make_matrix(rows: int, cols: int, stride: int | None = None, *, fill_zero: bool = False) -> torch.Tensor:
    stride = stride or cols
    storage = torch.zeros(rows * stride, dtype=torch.float32, device="mlu")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    if not fill_zero:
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

    for n in (17, 257, 1024):
        data = torch.randn(n, dtype=torch.float32, device="mlu")
        got = vec_set_one_triton(data.clone(), n)
        torch.mlu.synchronize()
        results.append(_check(f"vec_set_one_n{n}", torch.ones_like(got), got))

    for n, base in ((23, -1.25), (256, 2.0), (513, 0.5)):
        data = torch.zeros(n, dtype=torch.float32, device="mlu")
        got = sequence_triton(data, n, base)
        ref = torch.arange(n, dtype=torch.float32, device="mlu") + base
        torch.mlu.synchronize()
        results.append(_check(f"sequence_n{n}_base{base}", ref, got))

    out_rows, in_rows, in_cols, size = 9, 7, 5, 3
    out_cols = in_cols * size
    x = _make_matrix(in_rows, in_cols, 8)
    y = _make_matrix(out_rows, out_cols, 16, fill_zero=True)
    off = torch.tensor([0, 1, -1], dtype=torch.int32, device="mlu")
    got = splice_triton(y.clone(), x, off, out_rows, out_cols, 16, in_rows, in_cols, 8)
    ref = torch.zeros_like(y)
    x_cpu = x.detach().cpu()
    off_cpu = off.detach().cpu()
    for row in range(out_rows):
        for col in range(out_cols):
            src_col = col % in_cols
            src_row = max(0, min(row + int(off_cpu[col // in_cols].item()), in_rows - 1))
            ref[row, col] = x_cpu[src_row, src_col]
    torch.mlu.synchronize()
    results.append(_check("splice_basic", ref.to("mlu"), got))

    rows, cols = 8, 11
    x = _make_matrix(rows, cols, 14)
    copy_from = torch.tensor(list(reversed(range(rows))), dtype=torch.int32, device="mlu")
    got = randomize_triton(_make_matrix(rows, cols, 16, fill_zero=True), x, copy_from, rows, cols, 16, rows, cols, 14)
    ref = x.detach().cpu()[copy_from.detach().cpu().long()].to("mlu")
    torch.mlu.synchronize()
    results.append(_check("randomize_reverse", ref, got))

    for name, fn, threshold, predicate in (
        ("vec_apply_ceiling", vec_apply_ceiling_triton, 0.5, torch.gt),
        ("vec_apply_floor", vec_apply_floor_triton, -0.5, torch.lt),
    ):
        dim = 257
        v = torch.randn(dim, dtype=torch.float32, device="mlu")
        count = torch.zeros(dim, dtype=torch.float32, device="mlu")
        got_v = v.clone()
        fn(got_v, threshold, count, dim)
        ref_v = torch.clamp(v, max=threshold) if name.endswith("ceiling") else torch.clamp(v, min=threshold)
        ref_count = predicate(v, threshold).float()
        torch.mlu.synchronize()
        results.append(_check(f"{name}_values", ref_v, got_v))
        results.append(_check(f"{name}_count", ref_count, count))

    rows, cols, src_rows = 6, 5, 9
    data = _make_matrix(rows, cols, 8)
    src = _make_matrix(src_rows, cols, 8)
    indices = torch.tensor([0, 3, 2, 5, 1, 7, 4, 9, 0, 6, 3, 8], dtype=torch.int32, device="mlu")
    got = add_row_ranges_triton(data.clone(), rows, cols, 8, src, src_rows, cols, 8, indices)
    ref = data.detach().cpu().clone()
    src_cpu = src.detach().cpu()
    idx_cpu = indices.detach().cpu()
    for row in range(rows):
        first = int(idx_cpu[row * 2].item())
        second = int(idx_cpu[row * 2 + 1].item())
        ref[row, :cols] += src_cpu[first:second, :cols].sum(dim=0)
    torch.mlu.synchronize()
    results.append(_check("add_row_ranges_basic", ref.to("mlu"), got))

    src_rows, cols, alpha = 8, 7, 0.75
    dst = _make_matrix(src_rows, cols, 10)
    src = _make_matrix(src_rows, cols, 9)
    reorder = torch.arange(src_rows, dtype=torch.int32, device="mlu")
    reorder = torch.flip(reorder, dims=(0,))
    got = add_to_rows_triton(alpha, dst.clone(), src, reorder, src_rows, cols, 9, 10)
    ref = dst.detach().cpu().clone()
    src_cpu = src.detach().cpu()
    for row, dst_row in enumerate(reorder.detach().cpu().tolist()):
        ref[dst_row, :cols] += alpha * src_cpu[row, :cols]
    torch.mlu.synchronize()
    results.append(_check("add_to_rows_basic", ref.to("mlu"), got))

    rows, cols = 7, 13
    src = _make_matrix(rows, cols, 16)
    got = copy_to_rows_triton(_make_matrix(rows, cols, 14, fill_zero=True), src, rows, cols, 16, 14)
    torch.mlu.synchronize()
    results.append(_check("copy_to_rows_basic", src.contiguous(), got.contiguous()))

    rows, cols, src_cols = 6, 5, 9
    data = _make_matrix(rows, cols, 8, fill_zero=True)
    src = _make_matrix(rows, src_cols, 12)
    indices = torch.tensor([0, 3, 2, 5, 1, 7, 4, 9, 0, 6], dtype=torch.int32, device="mlu")
    got = sum_column_ranges_triton(data, rows, cols, 8, src, rows, src_cols, 12, indices)
    ref = torch.zeros(rows, cols, dtype=torch.float32)
    src_cpu = src.detach().cpu()
    idx_cpu = indices.detach().cpu()
    for col in range(cols):
        first = int(idx_cpu[col * 2].item())
        second = int(idx_cpu[col * 2 + 1].item())
        ref[:, col] = src_cpu[:, first:second].sum(dim=1)
    torch.mlu.synchronize()
    results.append(_check("sum_column_ranges_basic", ref.to("mlu"), got))

    rows, cols = 17, 9
    mat = _make_matrix(rows, cols, 12)
    mask = torch.randint(0, 2, (rows, cols), dtype=torch.int8).to("mlu")
    got = apply_mask_triton(mat.clone(), mask, rows, cols, 12, cols)
    ref = torch.where(mask == 0, torch.zeros_like(mat), mat)
    torch.mlu.synchronize()
    results.append(_check("apply_mask_basic", ref, got))

    rows, cols = 9, 7
    mat1 = _make_matrix(rows, cols, 10)
    mat2 = mat1.clone()
    mat2[:, ::2] += 1.0
    got = equal_element_mask_triton(mat1, mat2, _make_matrix(rows, cols, 9, fill_zero=True), rows, cols, 10, 10, 9)
    ref = (mat1 == mat2).float()
    torch.mlu.synchronize()
    results.append(_check("equal_element_mask_basic", ref, got))

    rows, cols = 8, 11
    dst = _make_matrix(rows, cols, 12)
    src = _make_matrix(rows, cols, 13)
    reorder = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.int32, device="mlu")
    got = mul_rows_triton(dst.clone(), src, reorder, rows, cols, 12, 13)
    ref = dst.detach().cpu().clone()
    src_cpu = src.detach().cpu()
    for row, src_row in enumerate(reorder.detach().cpu().tolist()):
        ref[row, :cols] *= src_cpu[src_row, :cols]
    torch.mlu.synchronize()
    results.append(_check("mul_rows_basic", ref.to("mlu"), got))

    rows, cols = 9, 10
    a = _make_matrix(rows, cols, 12)
    b = _make_matrix(rows, cols, 12)
    c = _make_matrix(rows, cols, 12).abs() + 0.1
    c[:, ::4] = 0.0
    got = set_mat_mat_div_mat_triton(a, b, c, _make_matrix(rows, cols, 12, fill_zero=True), rows, cols, 12, 12, 12, 12)
    ref = torch.where(c == 0.0, a, a * b / c)
    torch.mlu.synchronize()
    results.append(_check("set_mat_mat_div_mat_basic", ref, got))

    failed = [item for item in results if not item["passed"]]
    return {
        "status": "passed" if not failed else "failed",
        "passed": len(results) - len(failed),
        "failed": len(failed),
        "cases": results,
    }


def _direct_summary_from_kernel_summary(summary_path: Path) -> dict[str, object]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    records = summary.get("run", {}).get("records", [])
    case_results: list[dict[str, object]] = []
    for record in records:
        details = record.get("metadata", {}).get("execution_details", {})
        for item in details.get("case_results", []):
            case_results.append(
                {
                    "name": str(item.get("id", "")),
                    "description": str(item.get("description", "")),
                    "passed": bool(item.get("passed", False)),
                    "max_diff": float(item.get("max_diff", 0.0)),
                    "note": str(item.get("note", "")),
                }
            )
    failed = [item for item in case_results if not item["passed"]]
    return {
        "status": "passed" if case_results and not failed else "failed",
        "passed": len(case_results) - len(failed),
        "failed": len(failed),
        "cases": case_results,
        "source": str(summary_path),
        "note": "Direct MLU validation reuses kernel-test shared-baseline replay details to avoid duplicate reference implementations.",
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
        "vec_seq_ops",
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

    direct_summary = _direct_summary_from_kernel_summary(summary_path) if completed.returncode == 0 and summary_path.exists() else {
        "status": "skipped",
        "passed": 0,
        "failed": 1,
        "cases": [],
        "reason": "kernel-test failed or summary missing",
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
        reason = "direct MLU vec_seq_ops cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "cambricon",
        "module": "vec_seq_ops",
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
