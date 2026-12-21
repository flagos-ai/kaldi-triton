#!/usr/bin/env python3
"""MTT dispatch-test module for cudamatrix/grad_ops."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch_musa  # noqa: F401


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
KERNEL_TEST_SCRIPT = TRITON_ROOT / "tests" / "kernel-test" / "run-kernel-test.py"
KERNEL_TEST_MANIFEST = TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-case" / "kernel-test.yaml"
DEFAULT_PYTHON = Path(sys.executable)
SO_PATH = TRITON_ROOT / "generated" / "cudamatrix" / "triton_grad_ops.so"
ATOL = 2e-4
RTOL = 2e-4


def _env() -> dict[str, str]:
    env = os.environ.copy()
    musa_home = env.get("MUSA_HOME", "")
    env["MUSA_HOME"] = musa_home
    env["MUSA_PATH"] = musa_home
    env["MUSA_LIBDEVICE_PATH"] = f"{musa_home}/mtgpu/bitcode/libdevice.31.bc"
    env["PYTHONNOUSERSITE"] = "1"
    ld_parts = [
        "/opt/musa-sdk/MCCL_2.1.6/mccl/lib",
        "/opt/musa-sdk/muDNN_3.1.6/mudnn/lib",
        "/opt/mkl/lib",
        "/opt/kaldi-envs/envs-test/lib",
        "/opt/kaldi-envs/envs-test/lib/python3.10/site-packages/triton/_C",
        "/opt/kaldi-envs/triton-musa-s5000/lib/python3.10/site-packages/triton/_C",
        f"{musa_home}/lib",
        "/opt/musa-sdk/driver_lib",
    ]
    env["LD_LIBRARY_PATH"] = ":".join(ld_parts) + ":" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{musa_home}/bin:" + env.get("PATH", "")
    env["PYTHONPATH"] = str(TRITON_ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def _make_matrix(rows: int, cols: int, stride: int | None = None, *, fill_zero: bool = False) -> torch.Tensor:
    stride = stride or cols
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.zeros(rows * stride, dtype=torch.float32, device="musa")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    if not fill_zero:
        view.copy_(torch.randn(rows, cols, dtype=torch.float32, device="musa"))
    return view


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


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


def _bind(lib: ctypes.CDLL) -> ctypes.CDLL:
    vp = ctypes.c_void_p
    i = ctypes.c_int
    f = ctypes.c_float
    lib.triton_diff_group_pnorm_f32.argtypes = [
        vp,
        vp,
        vp,
        vp,
        i,
        i,
        i,
        i,
        i,
        i,
        i,
        f,
        vp,
    ]
    lib.triton_diff_normalize_per_row_f32.argtypes = [
        vp,
        vp,
        vp,
        i,
        i,
        i,
        i,
        i,
        f,
        i,
        i,
        vp,
    ]
    lib.triton_diff_group_pnorm_f32.restype = None
    lib.triton_diff_normalize_per_row_f32.restype = None
    return lib


def _load_lib() -> ctypes.CDLL:
    if not SO_PATH.exists():
        raise FileNotFoundError(f"{SO_PATH} does not exist; kernel-test build did not produce the AOT shared library")
    return _bind(ctypes.CDLL(str(SO_PATH)))


def _make_group_pnorm_ov(iv: torch.Tensor, group_size: int, power: float) -> torch.Tensor:
    rows, cols = iv.shape
    y_cols = cols // group_size
    src = iv.detach().cpu().float().view(rows, y_cols, group_size)
    if math.isinf(power):
        out = src.abs().max(dim=2).values
    elif power == 1.0:
        out = src.abs().sum(dim=2)
    elif power == 2.0:
        out = torch.norm(src, p=2, dim=2)
    else:
        out = torch.norm(src, p=power, dim=2)
    return out.to(device="musa", dtype=torch.float32)


def _ref_diff_group_pnorm(iv: torch.Tensor, ov: torch.Tensor, od: torch.Tensor, group_size: int, power: float) -> torch.Tensor:
    rows, cols = iv.shape
    ref = torch.zeros(rows, cols, dtype=torch.float32)
    iv_cpu = iv.detach().cpu().float()
    ov_cpu = ov.detach().cpu().float()
    od_cpu = od.detach().cpu().float()
    for row in range(rows):
        for col in range(cols):
            src_col = col // group_size
            iv_val = float(iv_cpu[row, col].item())
            ov_val = float(ov_cpu[row, src_col].item())
            od_val = float(od_cpu[row, src_col].item())
            sign = 1.0 if iv_val >= 0.0 else -1.0
            abs_iv = abs(iv_val)
            if math.isinf(power):
                ans = 0.0 if ov_val <= 0.0 else sign * (1.0 if abs_iv == ov_val else 0.0)
            elif power == 2.0:
                ans = 0.0 if ov_val <= 0.0 else iv_val / ov_val
            elif power == 1.0:
                ans = 0.0 if iv_val == 0.0 else sign
            elif ov_val <= 0.0:
                ans = 0.0
            else:
                ans = sign * (abs_iv ** (power - 1.0)) * (ov_val ** (1.0 - power))
            ref[row, col] = ans * od_val
    return ref


def _ref_diff_normalize_per_row(
    id_init: torch.Tensor,
    iv: torch.Tensor,
    od: torch.Tensor,
    *,
    target_rms: float,
    add_log_stddev: bool,
    in_place: bool,
) -> torch.Tensor:
    k_sq_floor = 1.3552527156068805425e-20
    k_inv_floor = 8589934592.0
    rows, cols = iv.shape
    ref = id_init.detach().cpu().float().clone()
    iv_cpu = iv.detach().cpu().float()
    od_cpu = od.detach().cpu().float()
    for row in range(rows):
        dot_products = float((iv_cpu[row, :cols] * od_cpu[row, :cols]).sum().item())
        in_norm = float((iv_cpu[row, :cols] ** 2).sum().item())
        if add_log_stddev:
            log_stddev_deriv = float(od_cpu[row, cols].item()) / max(in_norm, cols * k_sq_floor)
        else:
            log_stddev_deriv = 0.0
        inv_d_scaled = 1.0 / (cols * target_rms * target_rms)
        normed = in_norm * inv_d_scaled
        inv_norm = 1.0 / math.sqrt(max(normed, k_sq_floor))
        factor = 0.0 if inv_norm == k_inv_floor else inv_norm
        dot_scaled = dot_products * factor * factor * factor * inv_d_scaled
        for col in range(cols):
            val = float(ref[row, col].item())
            if add_log_stddev:
                val += log_stddev_deriv * float(iv_cpu[row, col].item())
            if in_place:
                val *= factor
            else:
                val += factor * float(od_cpu[row, col].item())
            val -= dot_scaled * float(iv_cpu[row, col].item())
            ref[row, col] = val
    return ref


def _run_direct_musa_cases() -> dict[str, object]:
    if not SO_PATH.exists():
        return {
            "status": "failed",
            "passed": 0,
            "failed": 1,
            "reason": "AOT shared library not present after kernel-test build",
            "shared_library": str(SO_PATH),
        }
    lib = _load_lib()
    results: list[dict[str, object]] = []

    for rows, cols, group_size, power, seed, label in (
        (4, 12, 4, 2.0, 101, "group_pnorm_power2"),
        (4, 12, 4, 1.0, 102, "group_pnorm_power1"),
        (4, 12, 4, float("inf"), 103, "group_pnorm_inf"),
        (32, 64, 8, 3.0, 104, "group_pnorm_general"),
    ):
        torch.manual_seed(seed)
        iv = _make_matrix(rows, cols, cols + 4)
        ov = _make_group_pnorm_ov(iv, group_size, power)
        od = _make_matrix(rows, ov.shape[1], ov.shape[1] + 1)
        got = _make_matrix(rows, cols, cols + 4, fill_zero=True)
        lib.triton_diff_group_pnorm_f32(
            _ptr(got),
            _ptr(iv),
            _ptr(ov),
            _ptr(od),
            rows,
            cols,
            got.stride(0),
            iv.stride(0),
            ov.stride(0),
            od.stride(0),
            group_size,
            ctypes.c_float(power),
            None,
        )
        torch.musa.synchronize()
        ref = _ref_diff_group_pnorm(iv, ov, od, group_size, power)
        results.append(_check(label, ref.to("musa"), got))

    for rows, cols, target_rms, add_log_stddev, in_place, seed, label in (
        (4, 8, 1.0, False, False, 201, "normalize_basic"),
        (8, 16, 0.5, True, False, 202, "normalize_add_log"),
        (4, 8, 1.0, False, True, 203, "normalize_in_place"),
        (33, 33, 1.5, False, False, 204, "normalize_compat"),
    ):
        torch.manual_seed(seed)
        id_init = _make_matrix(rows, cols, cols + 7)
        iv = _make_matrix(rows, cols, cols + 7)
        od_cols = cols + (1 if add_log_stddev else 0)
        od = _make_matrix(rows, od_cols, od_cols + 7)
        if in_place:
            od[:, :cols].copy_(id_init)
        got = _make_matrix(rows, cols, id_init.stride(0), fill_zero=True)
        got.copy_(id_init)
        lib.triton_diff_normalize_per_row_f32(
            _ptr(got),
            _ptr(iv),
            _ptr(od),
            rows,
            cols,
            got.stride(0),
            iv.stride(0),
            od.stride(0),
            ctypes.c_float(target_rms),
            int(add_log_stddev),
            int(in_place),
            None,
        )
        torch.musa.synchronize()
        ref = _ref_diff_normalize_per_row(
            id_init,
            iv,
            od,
            target_rms=target_rms,
            add_log_stddev=add_log_stddev,
            in_place=in_place,
        )
        results.append(_check(label, ref.to("musa"), got))

    failed = [item for item in results if not item["passed"]]
    return {
        "status": "passed" if not failed else "failed",
        "passed": len(results) - len(failed),
        "failed": len(failed),
        "cases": results,
        "shared_library": str(SO_PATH),
        "note": "Direct MUSA validation loads the generated AOT shared library and calls both grad_ops C ABI functions via ctypes.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--python-executable", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args(argv)

    command = [
        str(args.python_executable),
        str(KERNEL_TEST_SCRIPT),
        "--platform",
        "mtt",
        "--manifest",
        str(KERNEL_TEST_MANIFEST),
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

    if completed.returncode == 0:
        direct_summary = _run_direct_musa_cases()
    else:
        direct_summary = {
            "status": "skipped",
            "passed": 0,
            "failed": 1,
            "cases": [],
            "reason": "kernel-test failed",
            "shared_library": str(SO_PATH),
        }
    (args.out_dir / "direct-musa-summary.json").write_text(
        json.dumps(direct_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    kernel_summaries = sorted(args.out_dir.rglob("kernel-summary.json"))
    summary_path = kernel_summaries[-1] if kernel_summaries else args.out_dir / "kernel-summary.json"
    status = "failed"
    passed = 0
    failed = 1
    reason = f"kernel-test exited {completed.returncode}"
    if completed.returncode == 0 and kernel_summaries:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        run = summary.get("run", {})
        totals = run.get("totals", {})
        status = run.get("overall_status", "unknown")
        passed = int(totals.get("passed", 0) or totals.get("passed_count", 0) or 0)
        failed = int(totals.get("failed", 0) or totals.get("failed_count", 0) or 0)
        reason = "kernel-test summary available"
    if status in {"passed", "passed_with_known_failures"} and direct_summary.get("status") != "passed":
        status = "failed"
        failed += int(direct_summary.get("failed", 1) or 1)
        reason = "direct MUSA grad_ops replay failed"

    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "grad_ops",
        "status": status,
        "reason": reason,
        "returncode": completed.returncode,
        "passed": passed,
        "failed": failed,
        "summary": str(summary_path) if summary_path.exists() else "",
        "direct_musa_summary": str(args.out_dir / "direct-musa-summary.json"),
        "direct_musa": direct_summary,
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
