#!/usr/bin/env python3
"""Hygon dispatch-test module for cudamatrix/copy_ops."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
KERNEL_TEST_SCRIPT = TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-script"
DEFAULT_PYTHON = Path(os.environ.get("KERNEL_TEST_HYGON_PYTHON", sys.executable))
ATOL = 2e-3
RTOL = 2e-3

sys.path.insert(0, str(TRITON_ROOT))
sys.path.insert(0, str(KERNEL_TEST_SCRIPT))
from operators.copy_ops import DEFAULT_CASE_SPECS, make_case_tensors, run_operator  # noqa: E402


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


def _packed_lower_to_full(packed: torch.Tensor, dim: int) -> torch.Tensor:
    out = torch.zeros(dim, dim, dtype=packed.dtype)
    idx = torch.tril_indices(dim, dim, 0)
    out[idx[0], idx[1]] = packed[: idx.shape[1]]
    out[idx[1], idx[0]] = packed[: idx.shape[1]]
    return out


def _upper_packed_indices(dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    rows: list[int] = []
    cols: list[int] = []
    for col in range(dim):
        for row in range(col + 1):
            rows.append(row)
            cols.append(col)
    return torch.tensor(rows, dtype=torch.long), torch.tensor(cols, dtype=torch.long)


def _reference(op: str, params: dict[str, Any], tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    if op == "copy_low_upp":
        dim = int(params["dim"])
        out = tensors["mat"].detach().cpu().clone()
        for i in range(dim):
            for j in range(i + 1, dim):
                out[i, j] = out[j, i]
        return out

    if op == "copy_upp_low":
        dim = int(params["dim"])
        out = tensors["mat"].detach().cpu().clone()
        for i in range(dim):
            for j in range(i):
                out[i, j] = out[j, i]
        return out

    if op == "copy_from_sp":
        dim = int(params["dim"])
        return _packed_lower_to_full(tensors["packed"].detach().cpu(), dim)

    if op == "take_lower":
        dim = int(params["dim"])
        src = tensors["x"].detach().cpu()
        idx = torch.tril_indices(dim, dim, 0)
        return src[idx[0], idx[1]].contiguous()

    if op == "take_upper":
        dim = int(params["dim"])
        src = tensors["x"].detach().cpu()
        idx = _upper_packed_indices(dim)
        return src[idx[0], idx[1]].contiguous()

    if op == "take_mean":
        dim = int(params["dim"])
        src = tensors["x"].detach().cpu()
        idx = _upper_packed_indices(dim)
        return (0.5 * (src[idx[0], idx[1]] + src[idx[1], idx[0]])).contiguous()

    if op == "copy_from_tp":
        dim = int(params["dim"])
        out = torch.zeros(dim, dim, dtype=tensors["B"].dtype)
        idx = torch.tril_indices(dim, dim, 0)
        out[idx[0], idx[1]] = tensors["B"].detach().cpu()[: idx[0].numel()]
        return out

    if op == "copy_from_tp_trans":
        dim = int(params["dim"])
        out = torch.zeros(dim, dim, dtype=tensors["B"].dtype)
        idx = _upper_packed_indices(dim)
        out[idx[0], idx[1]] = tensors["B"].detach().cpu()[: idx[0].numel()]
        return out

    if op == "copy_rows_from_vec":
        rows = int(params["rows"])
        cols = int(params["cols"])
        return tensors["vec"].detach().cpu()[:cols].expand(rows, cols).clone()

    if op == "set_zero_above_diag":
        rows = int(params["rows"])
        cols = int(params["cols"])
        out = tensors["mat"].detach().cpu().clone()
        idx = torch.triu_indices(rows, cols, 1)
        out[idx[0], idx[1]] = 0
        return out

    if op in {"copy_col_from_mat_fd", "copy_col_from_mat_df", "copy_col_from_mat_df_f64"}:
        rows = int(params["rows"])
        col = int(params["col"])
        dtype = torch.float64 if op == "copy_col_from_mat_df_f64" else torch.float32
        return tensors["mat"].detach().cpu()[:rows, col].to(dtype).contiguous()

    if op in {"copy_cols", "add_cols"}:
        rows = int(params["rows"])
        dst_cols = int(params["dst_cols"])
        src = tensors["src"].detach().cpu()
        out = tensors["dst"].detach().cpu().clone()
        reorder = tensors["reorder"].detach().cpu().to(torch.long)
        for c in range(dst_cols):
            src_col = int(reorder[c].item())
            if src_col < 0:
                if op == "copy_cols":
                    out[:rows, c] = 0
                continue
            if op == "copy_cols":
                out[:rows, c] = src[:rows, src_col]
            else:
                out[:rows, c] += src[:rows, src_col]
        return out

    if op in {"copy_rows", "add_rows"}:
        dst_rows = int(params["dst_rows"])
        cols = int(params["cols"])
        src = tensors["src"].detach().cpu()
        out = tensors["dst"].detach().cpu().clone()
        reorder = tensors["reorder"].detach().cpu().to(torch.long)
        alpha = float(params.get("alpha", 1.0))
        for r in range(dst_rows):
            src_row = int(reorder[r].item())
            if src_row < 0:
                if op == "copy_rows":
                    out[r, :cols] = 0
                continue
            if op == "copy_rows":
                out[r, :cols] = src[src_row, :cols]
            else:
                out[r, :cols] += alpha * src[src_row, :cols]
        return out

    raise ValueError(f"Unsupported op: {op}")


def _kwargs_for_case(op: str, params: dict[str, Any], tensors: dict[str, torch.Tensor]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"op": op}
    if op in {"copy_low_upp", "copy_upp_low"}:
        kwargs.update({"mat": tensors["mat"], "dim": int(params["dim"]), "rows": int(params["dim"]), "cols": int(params["dim"]), "stride": int(params.get("stride", params["dim"]))})
    elif op == "copy_from_sp":
        kwargs.update({"packed": tensors["packed"], "y": tensors["y"], "dim": int(params["dim"]), "rows": int(params["dim"]), "cols": int(params["dim"]), "stride": int(params.get("stride", params["dim"]))})
    elif op in {"take_lower", "take_upper", "take_mean"}:
        kwargs.update({"x": tensors["x"], "y": tensors["y"], "dim": int(params["dim"]), "rows": int(params["dim"]), "cols": int(params["dim"]), "stride": int(params.get("stride", params["dim"]))})
    elif op in {"copy_from_tp", "copy_from_tp_trans"}:
        kwargs.update({"A": tensors["A"], "B": tensors["B"], "dim": int(params["dim"]), "rows": int(params["dim"]), "cols": int(params["dim"]), "stride": int(params.get("stride", params["dim"]))})
    elif op == "copy_rows_from_vec":
        kwargs.update({"mat": tensors["mat"], "vec": tensors["vec"], "rows": int(params["rows"]), "cols": int(params["cols"]), "stride": int(params.get("stride", params["cols"]))})
    elif op == "set_zero_above_diag":
        kwargs.update({"mat": tensors["mat"], "rows": int(params["rows"]), "cols": int(params["cols"]), "stride": int(params.get("stride", params["cols"]))})
    elif op in {"copy_col_from_mat_fd", "copy_col_from_mat_df", "copy_col_from_mat_df_f64"}:
        kwargs.update({"mat": tensors["mat"], "v": tensors["v"], "rows": int(params["rows"]), "cols": int(params["cols"]), "stride": int(params.get("stride", params["cols"])), "col": int(params["col"]), "output_dtype": str(params.get("output_dtype", "float32"))})
    elif op in {"copy_cols", "add_cols"}:
        kwargs.update({"src": tensors["src"], "dst": tensors["dst"], "reorder": tensors["reorder"], "rows": int(params["rows"]), "dst_cols": int(params["dst_cols"]), "dst_stride": int(params.get("dst_stride", params["dst_cols"])), "src_stride": int(params.get("src_stride", params["src_cols"])), "alpha": float(params.get("alpha", 1.0))})
    elif op in {"copy_rows", "add_rows"}:
        kwargs.update({"src": tensors["src"], "dst": tensors["dst"], "reorder": tensors["reorder"], "dst_rows": int(params["dst_rows"]), "dst_cols": int(params["cols"]), "cols": int(params["cols"]), "dst_stride": int(params.get("dst_stride", params["cols"])), "src_stride": int(params.get("src_stride", params["cols"])), "alpha": float(params.get("alpha", 1.0))})
    else:
        raise ValueError(f"Unsupported op: {op}")
    return kwargs


def _run_direct_hygon_cases() -> dict[str, object]:
    results: list[dict[str, object]] = []
    for spec in DEFAULT_CASE_SPECS:
        tensors = make_case_tensors(spec)
        ref = _reference(spec.op, dict(spec.params), tensors)
        got = run_operator("triton", **_kwargs_for_case(spec.op, dict(spec.params), tensors))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        results.append(_check(spec.case_id, ref, got, atol=spec.atol, rtol=spec.rtol))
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
        "copy_ops",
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
        reason = "direct Hygon copy_ops cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "copy_ops",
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
