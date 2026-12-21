#!/usr/bin/env python3
"""Hygon dispatch-test module for cudamatrix/grad_ops."""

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


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
GENERATED = TRITON_ROOT / "generated" / "cudamatrix"
DEFAULT_PYTHON = Path(os.environ.get("KERNEL_TEST_HYGON_PYTHON", sys.executable))
ATOL = 1e-4
RTOL = 1e-4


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


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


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


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(GENERATED / "triton_grad_ops.so"), mode=ctypes.RTLD_GLOBAL)
    vp = ctypes.c_void_p
    i32 = ctypes.c_int
    f32 = ctypes.c_float
    lib.triton_diff_group_pnorm_f32.argtypes = [
        vp,
        vp,
        vp,
        vp,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        vp,
    ]
    lib.triton_diff_group_pnorm_f32.restype = None
    lib.triton_diff_normalize_per_row_f32.argtypes = [
        vp,
        vp,
        vp,
        i32,
        i32,
        i32,
        i32,
        i32,
        f32,
        i32,
        i32,
        vp,
    ]
    lib.triton_diff_normalize_per_row_f32.restype = None
    return lib


def _diff_group_pnorm_ref(iv: torch.Tensor, ov: torch.Tensor, od: torch.Tensor, group_size: int, power: float) -> torch.Tensor:
    rows, cols = iv.shape
    num_groups = cols // group_size
    id_ref = torch.zeros_like(iv)
    eps = 1e-30
    inf_threshold = 1e38
    for row in range(rows):
        for col in range(cols):
            src_col = min(col // group_size, num_groups - 1)
            iv_val = float(iv[row, col])
            ov_val = float(ov[row, src_col])
            od_val = float(od[row, src_col])
            if power == 2.0:
                ans = iv_val / ov_val if ov_val > 0.0 else 0.0
            elif power == 1.0:
                ans = 0.0 if iv_val == 0.0 else (1.0 if iv_val >= 0.0 else -1.0)
            elif power > inf_threshold:
                if ov_val > 0.0:
                    ans = (1.0 if iv_val >= 0.0 else -1.0) if abs(iv_val) == ov_val else 0.0
                else:
                    ans = 0.0
            else:
                if ov_val > 0.0:
                    sign = 1.0 if iv_val >= 0.0 else -1.0
                    ans = sign * math.exp((power - 1.0) * math.log(max(abs(iv_val), eps))) * math.exp((1.0 - power) * math.log(max(ov_val, eps)))
                else:
                    ans = 0.0
            id_ref[row, col] = ans * od_val
    return id_ref


def _make_group_pnorm_ov(iv: torch.Tensor, group_size: int, power: float) -> torch.Tensor:
    rows, cols = iv.shape
    num_groups = cols // group_size
    ov = torch.zeros(rows, num_groups, device=iv.device, dtype=iv.dtype)
    if math.isinf(power):
        for group in range(num_groups):
            ov[:, group] = iv[:, group * group_size : (group + 1) * group_size].abs().max(dim=1).values
    elif power == 1.0:
        for group in range(num_groups):
            ov[:, group] = iv[:, group * group_size : (group + 1) * group_size].abs().sum(dim=1)
    else:
        for group in range(num_groups):
            chunk = iv[:, group * group_size : (group + 1) * group_size]
            ov[:, group] = chunk.abs().pow(power).sum(dim=1).pow(1.0 / power)
    return ov


def _diff_normalize_per_row_ref(
    id_in: torch.Tensor,
    iv: torch.Tensor,
    od: torch.Tensor,
    target_rms: float,
    add_log_stddev: bool,
    in_place: bool,
) -> torch.Tensor:
    rows, cols = iv.shape
    id_out = id_in.clone()
    sq_floor = 1.3552527156068805425e-20
    inv_floor = 8589934592.0
    for row in range(rows):
        sq = 0.0
        dot = 0.0
        for col in range(cols):
            sq += float(iv[row, col]) * float(iv[row, col])
            dot += float(iv[row, col]) * float(od[row, col])
        log_stddev_deriv = 0.0
        if add_log_stddev:
            log_stddev_deriv = float(od[row, cols]) / max(sq, cols * sq_floor)
        inv_d_scaled = 1.0 / (cols * target_rms * target_rms)
        normed = sq * inv_d_scaled
        inv_norm = 1.0 / math.sqrt(max(normed, sq_floor))
        if inv_norm == inv_floor:
            inv_norm = 0.0
        dot = dot * inv_norm * inv_norm * inv_norm * inv_d_scaled
        for col in range(cols):
            val = float(id_out[row, col])
            if add_log_stddev:
                val += log_stddev_deriv * float(iv[row, col])
            if in_place:
                val = val * inv_norm
            else:
                val = val + inv_norm * float(od[row, col])
            val -= dot * float(iv[row, col])
            id_out[row, col] = val
    return id_out


def _run_direct_hygon_cases() -> dict[str, object]:
    if not torch.cuda.is_available():
        return {"status": "skipped", "passed": 0, "failed": 1, "cases": [], "reason": "Hygon DTK torch.cuda device not available"}

    lib = _load_lib()
    cases: list[dict[str, object]] = []

    for name, rows, cols, group_size, power, seed in [
        ("gp_power2_small", 4, 12, 4, 2.0, 101),
        ("gp_power1_small", 4, 12, 4, 1.0, 102),
        ("gp_powerinf_small", 4, 12, 4, float("inf"), 103),
        ("gp_power3_mid", 8, 16, 4, 3.0, 104),
        ("gp_power2_large", 32, 64, 8, 2.0, 105),
    ]:
        torch.manual_seed(seed)
        iv = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        ov = _make_group_pnorm_ov(iv, group_size, power)
        od = torch.randn(rows, ov.shape[1], device="cuda", dtype=torch.float32)
        id_out = torch.zeros_like(iv)
        lib.triton_diff_group_pnorm_f32(
            _ptr(id_out),
            _ptr(iv),
            _ptr(ov),
            _ptr(od),
            rows,
            cols,
            id_out.stride(0),
            iv.stride(0),
            ov.stride(0),
            od.stride(0),
            group_size,
            ctypes.c_float(power),
            None,
        )
        torch.cuda.synchronize()
        cases.append(_check(name, _diff_group_pnorm_ref(iv, ov, od, group_size, power), id_out, atol=2e-4, rtol=2e-4))

    torch.manual_seed(106)
    zero_iv = torch.randn(4, 12, device="cuda", dtype=torch.float32)
    zero_iv[1, :] = 0.0
    zero_ov = _make_group_pnorm_ov(zero_iv, 4, 2.0)
    zero_od = torch.randn(4, zero_ov.shape[1], device="cuda", dtype=torch.float32)
    zero_out = torch.zeros_like(zero_iv)
    lib.triton_diff_group_pnorm_f32(
        _ptr(zero_out),
        _ptr(zero_iv),
        _ptr(zero_ov),
        _ptr(zero_od),
        4,
        12,
        zero_out.stride(0),
        zero_iv.stride(0),
        zero_ov.stride(0),
        zero_od.stride(0),
        4,
        ctypes.c_float(2.0),
        None,
    )
    torch.cuda.synchronize()
    cases.append(_check("gp_zero_guard", _diff_group_pnorm_ref(zero_iv, zero_ov, zero_od, 4, 2.0), zero_out, atol=2e-4, rtol=2e-4))

    for name, rows, cols, target_rms, add_log_stddev, in_place, seed in [
        ("nr_basic", 4, 8, 1.0, False, False, 201),
        ("nr_add_log", 8, 16, 0.5, True, False, 202),
        ("nr_in_place", 4, 8, 1.0, False, True, 203),
        ("nr_compat", 33, 33, 1.5, False, False, 204),
        ("nr_large", 8, 32, 1.0, False, False, 205),
    ]:
        torch.manual_seed(seed)
        iv = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        od_cols = cols + (1 if add_log_stddev else 0)
        od = torch.randn(rows, od_cols, device="cuda", dtype=torch.float32)
        id_in = od[:, :cols].clone() if in_place else torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        expected = _diff_normalize_per_row_ref(id_in.clone(), iv, od, target_rms, add_log_stddev, in_place)
        got = id_in.clone()
        lib.triton_diff_normalize_per_row_f32(
            _ptr(got),
            _ptr(iv),
            _ptr(got if in_place else od),
            rows,
            cols,
            got.stride(0),
            iv.stride(0),
            (got if in_place else od).stride(0),
            ctypes.c_float(target_rms),
            int(add_log_stddev),
            int(in_place),
            None,
        )
        torch.cuda.synchronize()
        cases.append(_check(name, expected, got, atol=2e-4, rtol=2e-4))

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
        "hygon",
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
        reason = "direct Hygon grad_ops cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "grad_ops",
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
    (args.out_dir / "dispatch-module-summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if completed.returncode == 0 and status in {"passed", "passed_with_known_failures"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
