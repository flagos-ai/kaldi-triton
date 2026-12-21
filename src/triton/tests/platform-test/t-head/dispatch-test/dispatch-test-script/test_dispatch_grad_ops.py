#!/usr/bin/env python3
"""T-HEAD dispatch-test module for cudamatrix/grad_ops."""

from __future__ import annotations

import argparse
import json
import math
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
from kernels.cudamatrix.grad_ops import (  # noqa: E402
    diff_group_pnorm_triton,
    diff_normalize_per_row_triton,
)


def _env() -> dict[str, str]:
    env = os.environ.copy()
    thead_cuda = env.get("T_HEAD_CUDA_PATH", "/usr/local/PPU_SDK/CUDA_SDK")
    env["CUDA_PATH"] = thead_cuda
    ld_path = f"{thead_cuda}/lib64:{thead_cuda}/lib"
    env["LD_LIBRARY_PATH"] = ld_path + ":" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{thead_cuda}/bin:" + env.get("PATH", "")
    return env


def _check(name: str, ref: torch.Tensor, got: torch.Tensor) -> dict[str, object]:
    ref_cpu = ref.detach().cpu().float()
    got_cpu = got.detach().cpu().float()
    diff = (ref_cpu - got_cpu).abs()
    passed = bool(torch.allclose(ref_cpu, got_cpu, atol=ATOL, rtol=RTOL))
    return {
        "name": name,
        "passed": passed,
        "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
    }


# ---------------------------------------------------------------------------
# diff_group_pnorm cases
# ---------------------------------------------------------------------------

def _diff_group_pnorm_ref(
    iv: torch.Tensor,
    ov: torch.Tensor,
    od: torch.Tensor,
    group_size: int,
    power: float,
) -> torch.Tensor:
    """Python reference for diff_group_pnorm."""
    rows, cols = iv.shape
    num_groups = cols // group_size
    id_ref = torch.zeros_like(iv)

    eps = 1e-30
    INF_THRESHOLD = 1e38

    for r in range(rows):
        for j in range(cols):
            src_j = j // group_size
            safe_src_j = min(src_j, num_groups - 1)

            iv_val = float(iv[r, j])
            ov_val = float(ov[r, safe_src_j])
            od_val = float(od[r, safe_src_j])

            if power == 2.0:
                if ov_val > 0:
                    ans = iv_val / ov_val
                else:
                    ans = 0.0
            elif power == 1.0:
                if iv_val == 0.0:
                    ans = 0.0
                else:
                    ans = 1.0 if iv_val >= 0.0 else -1.0
            elif power > INF_THRESHOLD:
                if ov_val > 0:
                    sgn = 1.0 if iv_val >= 0.0 else -1.0
                    ans = sgn if abs(float(iv_val)) == ov_val else 0.0
                else:
                    ans = 0.0
            else:
                if ov_val > 0:
                    sgn = 1.0 if iv_val >= 0.0 else -1.0
                    a = math.exp((power - 1.0) * math.log(max(abs(iv_val), eps)))
                    b = math.exp((1.0 - power) * math.log(max(ov_val, eps)))
                    ans = sgn * a * b
                else:
                    ans = 0.0

            id_ref[r, j] = ans * od_val

    return id_ref


def _run_diff_group_pnorm_case(
    name: str,
    rows: int,
    cols: int,
    group_size: int,
    power: float,
) -> dict[str, object]:
    iv = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
    num_groups = cols // group_size
    ov = torch.abs(torch.randn(rows, num_groups, device="cuda", dtype=torch.float32))
    od = torch.randn(rows, num_groups, device="cuda", dtype=torch.float32)

    ref = _diff_group_pnorm_ref(iv, ov, od, group_size, power)
    got = diff_group_pnorm_triton(iv, ov, od, group_size, power)
    torch.cuda.synchronize()
    return _check(name, ref, got)


# ---------------------------------------------------------------------------
# diff_normalize_per_row cases
# ---------------------------------------------------------------------------

def _diff_normalize_per_row_ref(
    id_in: torch.Tensor,
    iv: torch.Tensor,
    od: torch.Tensor,
    target_rms: float,
    add_log_stddev: bool,
    in_place: bool,
) -> torch.Tensor:
    """Python reference for diff_normalize_per_row."""
    rows, cols = iv.shape
    id_out = id_in.clone()
    eps = 1e-30
    K_SQ_FLOOR = 1.3552527156068805425e-20
    K_INV_FLOOR = 8589934592.0

    for r in range(rows):
        sq = 0.0
        dot = 0.0
        for c in range(cols):
            sq += float(iv[r, c]) * float(iv[r, c])
            dot += float(iv[r, c]) * float(od[r, c])

        log_stddev_deriv = 0.0
        if add_log_stddev:
            log_stddev_deriv = float(od[r, cols]) / max(sq, cols * K_SQ_FLOOR)

        inv_d_scaled = 1.0 / (cols * target_rms * target_rms)
        normed = sq * inv_d_scaled
        inv_norm = 1.0 / math.sqrt(max(normed, K_SQ_FLOOR))
        if inv_norm == K_INV_FLOOR:
            inv_norm = 0.0

        f = inv_norm
        dot = dot * f * f * f * inv_d_scaled

        for c in range(cols):
            val = float(id_in[r, c])
            if add_log_stddev:
                val += log_stddev_deriv * float(iv[r, c])
            if in_place:
                val = val * f
            else:
                val = val + f * float(od[r, c])
            val = val - dot * float(iv[r, c])
            id_out[r, c] = val

    return id_out


def _run_diff_normalize_per_row_case(
    name: str,
    rows: int,
    cols: int,
    target_rms: float,
    add_log_stddev: bool,
    in_place: bool,
) -> dict[str, object]:
    iv = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
    od_cols = cols + 1 if add_log_stddev else cols
    od = torch.randn(rows, od_cols, device="cuda", dtype=torch.float32)
    id_in = torch.randn(rows, cols, device="cuda", dtype=torch.float32)

    ref = _diff_normalize_per_row_ref(
        id_in.clone(), iv, od, target_rms, add_log_stddev, in_place
    )
    got = diff_normalize_per_row_triton(
        id_in.clone(), iv, od, target_rms, add_log_stddev, in_place
    )
    torch.cuda.synchronize()
    return _check(name, ref, got)


# ---------------------------------------------------------------------------
# Direct T-HEAD validation cases
# ---------------------------------------------------------------------------

def _run_direct_thead_cases() -> dict[str, object]:
    cases = []

    # diff_group_pnorm cases
    cases.append(_run_diff_group_pnorm_case(
        name="gp_small_p2", rows=8, cols=16, group_size=4, power=2.0
    ))
    cases.append(_run_diff_group_pnorm_case(
        name="gp_medium_p1", rows=32, cols=64, group_size=8, power=1.0
    ))
    cases.append(_run_diff_group_pnorm_case(
        name="gp_large_p2", rows=64, cols=128, group_size=16, power=2.0
    ))
    cases.append(_run_diff_group_pnorm_case(
        name="gp_small_pinf", rows=8, cols=16, group_size=4, power=1e40
    ))

    # diff_normalize_per_row cases
    cases.append(_run_diff_normalize_per_row_case(
        name="nr_small", rows=8, cols=256, target_rms=1.0,
        add_log_stddev=False, in_place=False,
    ))
    cases.append(_run_diff_normalize_per_row_case(
        name="nr_large", rows=64, cols=256, target_rms=1.0,
        add_log_stddev=False, in_place=False,
    ))
    cases.append(_run_diff_normalize_per_row_case(
        name="nr_with_log_stddev", rows=8, cols=256, target_rms=1.0,
        add_log_stddev=True, in_place=False,
    ))
    cases.append(_run_diff_normalize_per_row_case(
        name="nr_in_place", rows=8, cols=256, target_rms=1.0,
        add_log_stddev=False, in_place=True,
    ))
    cases.append(_run_diff_normalize_per_row_case(
        name="nr_target_rms_half", rows=8, cols=256, target_rms=0.5,
        add_log_stddev=False, in_place=False,
    ))
    cases.append(_run_diff_normalize_per_row_case(
        name="nr_both_flags", rows=8, cols=256, target_rms=1.0,
        add_log_stddev=True, in_place=True,
    ))

    failed = [item for item in cases if not item["passed"]]
    return {
        "status": "passed" if not failed else "failed",
        "passed": len(cases) - len(failed),
        "failed": len(failed),
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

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
        reason = "direct T-HEAD grad_ops cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "t-head",
        "module": "grad_ops",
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
