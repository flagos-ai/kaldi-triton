#!/usr/bin/env python3
"""Cambricon dispatch-test module for cudafeat/ivector."""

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
ATOL = 1e-3
RTOL = 1e-3

sys.path.insert(0, str(TRITON_ROOT))
from kernels.cudafeat.ivector import (  # noqa: E402
    batched_gemv_reduce,
    get_matrix_sum_double_buffer,
    matmul_nt_t,
    matmul_t_nt,
    matvec_t,
    splice_features,
    square_matrix,
    update_linear_and_quadratic_terms,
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
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.zeros(rows * stride, dtype=torch.float32, device="mlu")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    if not fill_zero:
        view.copy_(torch.randn(rows, cols, dtype=torch.float32, device="mlu"))
    return view


def _make_batched_matrix(batch: int, rows: int, cols: int, stride: int) -> torch.Tensor:
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.zeros(batch * rows * stride, dtype=torch.float32, device="mlu")
    view = torch.as_strided(storage, (batch, rows, cols), (rows * stride, stride, 1))
    view.copy_(torch.randn(batch, rows, cols, dtype=torch.float32, device="mlu"))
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

    for rows, cols, ldf, lds in ((17, 23, 32, 32), (64, 40, 48, 48)):
        feats = _make_matrix(rows, cols, ldf)
        got = _make_matrix(rows, cols, lds, fill_zero=True)
        ref = got.clone()
        ref[:, :cols] = feats[:, :cols] * feats[:, :cols]
        square_matrix(feats, got, rows, cols, ldf, lds)
        torch.mlu.synchronize()
        results.append(_check(f"square_matrix_{rows}x{cols}", ref, got))

    for frames, feat_dim, left, size, ldf, lds in ((41, 13, -2, 5, 16, 80), (20, 8, -1, 3, 8, 24)):
        feats = _make_matrix(frames, feat_dim, ldf)
        got = _make_matrix(frames, feat_dim * size, lds, fill_zero=True)
        ref = got.clone()
        for frame in range(frames):
            for item in range(size):
                src = max(0, min(frames - 1, frame + item + left))
                ref[frame, item * feat_dim:(item + 1) * feat_dim] = feats[src, :feat_dim]
        splice_features(feats, got, frames, feat_dim, left, size, ldf, lds)
        torch.mlu.synchronize()
        results.append(_check(f"splice_features_{frames}x{feat_dim}", ref, got))

    for batch, rows, cols, lda, ldx in ((7, 33, 19, 24, 40), (4, 16, 11, 16, 16)):
        A = _make_batched_matrix(batch, rows, cols, lda)
        X = _make_batched_matrix(batch, 1, rows, ldx).squeeze(1)
        got = torch.zeros(cols, dtype=torch.float32, device="mlu")
        ref = torch.zeros_like(got)
        for b in range(batch):
            ref += (A[b, :rows, :cols] * X[b, :rows].view(rows, 1)).sum(dim=0)
        batched_gemv_reduce(A, X, got, batch, rows, cols, lda, ldx)
        torch.mlu.synchronize()
        results.append(_check(f"batched_gemv_reduce_{batch}x{rows}x{cols}", ref, got, atol=2e-3, rtol=2e-3))

    for M, N, K, lda, ldb, ldc, alpha, beta in (
        (17, 13, 21, 24, 24, 16, 0.7, 0.3),
        (8, 9, 11, 16, 16, 16, 1.2, 0.0),
        # Generic CuMatrix contract shapes captured from
        # nnet-precondition-online-test.  These exercise irregular strides
        # and dimensions below/above the 32x32 AOT tile boundaries.
        (18, 18, 23, 24, 24, 20, 1.0, 0.0),
        (43, 18, 23, 24, 44, 20, 1.0, 0.0),
        (36, 18, 23, 44, 44, 44, 1.0, 0.0),
    ):
        A = _make_matrix(M, K, lda)
        B = _make_matrix(N, K, ldb)
        got = _make_matrix(M, N, ldc)
        ref = got.detach().cpu().clone()
        ref[:, :N] = alpha * (
            A[:, :K].detach().cpu() @ B[:, :K].detach().cpu().transpose(0, 1)
        ) + beta * got[:, :N].detach().cpu()
        matmul_nt_t(A, B, got, M, N, K, lda, ldb, ldc, alpha, beta)
        torch.mlu.synchronize()
        results.append(_check(f"matmul_nt_t_{M}x{N}x{K}", ref, got, atol=5e-3, rtol=5e-3))

    # Shape-specialized grouped dispatch cases (M >= BLOCK_M=128 so the grouped
    # variant fires).  Covers the aishell batched-decode shapes plus the
    # LibriSpeech/chime6 shapes in the MLU tuned table.
    for M, N, K, tag in (
        (6400, 850, 315, "specialized_n850_k315"),
        (6400, 850, 2550, "specialized_n850_k2550"),
        (6400, 3072, 850, "specialized_n3072_k850"),
        (2048, 1536, 256, "libri_prefinal_n1536_k256"),
        (2048, 6024, 256, "libri_output_n6024_k256"),
        (2048, 3816, 256, "chime6_output_n3816_k256"),
        (2048, 160, 3072, "tdnnf_linear_n160_k3072"),
        (2048, 256, 1536, "prefinal_l_n256_k1536"),
        (2048, 256, 2560, "chime6_tdnnf7_n256_k2560"),
        (50, 850, 315, "small_m_generic_fallback"),
    ):
        lda, ldb, ldc = max(M, K), max(N, K), max(M, N)
        A = _make_matrix(M, K, lda)
        B = _make_matrix(N, K, ldb)
        got = _make_matrix(M, N, ldc)
        ref = got.detach().cpu().clone()
        ref[:, :N] = A[:, :K].detach().cpu() @ B[:, :K].detach().cpu().transpose(0, 1)
        matmul_nt_t(A, B, got, M, N, K, lda, ldb, ldc, 1.0, 0.0)
        torch.mlu.synchronize()
        results.append(_check(f"specialized_matmul_{tag}", ref, got, atol=5e-3, rtol=5e-3))

    for M, N, K, lda, ldb, ldc, alpha, beta in ((15, 14, 19, 16, 16, 16, 1.2, 0.25), (7, 8, 10, 8, 8, 8, 0.8, 0.0)):
        A = _make_matrix(K, M, lda)
        B = _make_matrix(K, N, ldb)
        got = _make_matrix(M, N, ldc)
        ref = got.clone()
        ref[:, :N] = alpha * (A[:, :M].transpose(0, 1) @ B[:, :N]) + beta * got[:, :N]
        matmul_t_nt(A, B, got, M, N, K, lda, ldb, ldc, alpha, beta)
        torch.mlu.synchronize()
        results.append(_check(f"matmul_t_nt_{M}x{N}x{K}", ref, got, atol=5e-3, rtol=5e-3))

    for rows, cols, lda, alpha, beta in ((23, 17, 24, 0.8, 0.5), (9, 37, 40, 1.1, 0.0)):
        A = _make_matrix(rows, cols, lda)
        x = torch.randn(rows, dtype=torch.float32, device="mlu")
        got = torch.randn(cols, dtype=torch.float32, device="mlu")
        ref = alpha * (A[:, :cols].transpose(0, 1) @ x[:rows]) + beta * got
        matvec_t(A, x, got, rows, cols, lda, alpha, beta)
        torch.mlu.synchronize()
        results.append(_check(f"matvec_t_{rows}x{cols}", ref, got, atol=2e-3, rtol=2e-3))

    for rows, cols, lda, b, scale in ((29, 31, 40, 1, 0.125), (64, 32, 40, 0, 0.5)):
        A = _make_matrix(rows, cols, lda)
        got = torch.randn(2, dtype=torch.float32, device="mlu")
        ref = got.clone()
        ref[b] += A[:, :cols].sum() * scale
        ref[1 - b] = 0.0
        get_matrix_sum_double_buffer(A, got, b, rows, cols, lda, scale)
        torch.mlu.synchronize()
        results.append(_check(f"get_matrix_sum_double_buffer_{rows}x{cols}", ref, got, atol=2e-3, rtol=2e-3))

    for n, old_num_frames, prior_offset, max_count in ((16, 50.0, 0.7, 100), (32, 20.0, 0.5, 0)):
        cur_tot_weight = torch.tensor([12.0], dtype=torch.float32, device="mlu")
        quadratic = torch.randn(n * (n + 1) // 2, dtype=torch.float32, device="mlu")
        linear = torch.randn(n, dtype=torch.float32, device="mlu")
        ref_quadratic = quadratic.clone()
        ref_linear = linear.clone()
        if max_count == 0:
            prior_scale_change = 1.0
        else:
            new_num_frames = old_num_frames + float(cur_tot_weight.item())
            prior_scale_change = 1.0 + (max(new_num_frames, float(max_count)) - max(old_num_frames, float(max_count))) / float(max_count)
        diag_idx = ((torch.arange(n, device="mlu") + 1) * (torch.arange(n, device="mlu") + 2) // 2) - 1
        ref_quadratic[diag_idx] += prior_scale_change
        ref_linear[0] += prior_offset * prior_scale_change
        update_linear_and_quadratic_terms(n, old_num_frames, prior_offset, cur_tot_weight, max_count, quadratic, linear, BLOCK=1024)
        torch.mlu.synchronize()
        results.append(_check(f"update_linear_quadratic_{n}", torch.cat([ref_quadratic, ref_linear]), torch.cat([quadratic, linear])))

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
        "ivector",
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
        reason = "direct MLU ivector cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "cambricon",
        "module": "ivector",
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
