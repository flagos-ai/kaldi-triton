#!/usr/bin/env python3
"""MTT dispatch-test module for cudafeat/ivector."""

from __future__ import annotations

import argparse
import json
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
ATOL = 2e-3
RTOL = 2e-3
DIRECT_MUSA_SEED = 20260729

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


def _make_matrix(rows: int, cols: int, stride: int, *, fill_zero: bool = False) -> torch.Tensor:
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.zeros(rows * stride, dtype=torch.float32, device="musa")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    if not fill_zero:
        view.copy_(torch.randn(rows, cols, dtype=torch.float32, device="musa"))
    return view


def _make_batched_matrix(batch: int, rows: int, cols: int, stride: int) -> torch.Tensor:
    if stride < cols:
        raise ValueError(f"stride ({stride}) must be >= cols ({cols})")
    storage = torch.zeros(batch * rows * stride, dtype=torch.float32, device="musa")
    view = torch.as_strided(storage, (batch, rows, cols), (rows * stride, stride, 1))
    view.copy_(torch.randn(batch, rows, cols, dtype=torch.float32, device="musa"))
    return view


def _check(name: str, ref: torch.Tensor, got: torch.Tensor, *, atol: float = ATOL, rtol: float = RTOL) -> dict[str, object]:
    ref_cpu = ref.detach().cpu().float()
    got_cpu = got.detach().cpu().float()
    diff = (ref_cpu - got_cpu).abs()
    passed = torch.allclose(ref_cpu, got_cpu, atol=atol, rtol=rtol)
    return {
        "name": name,
        "passed": bool(passed),
        "atol": atol,
        "rtol": rtol,
        "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
    }


def _run_specialized_matmul_cases() -> list[dict[str, object]]:
    """Exercise the shape-specialized grouped dispatch path for matmul_nt_t.

    The base GEMM cases above all use tiny M (< 32), so they fall back to the
    generic 32x32x32 2D-grid kernel.  These cases use M >= BLOCK_M (32 for
    MUSA) with the aishell batched-decode weight structures (N=850/3072,
    K=315/850/2550) so the grouped (L2-swizzled) kernel runs; a small-M case
    and an unmatched (N, K) case verify the generic fallback.

    Mirrors the Hygon dispatch-test specialized cases but goes through the JIT
    Python entry point (matmul_nt_t) rather than the C-ABI .so launcher.
    """
    # GEMM tolerance: FP32 accumulator absolute error grows with K (up to
    # ~6.5e-4 at K=2550), while the relative error stays near round-off
    # (~2e-6).  Use atol=rtol=5e-3, matching the other platform GEMM gates.
    ATOL_GEMM = 5e-3
    RTOL_GEMM = 5e-3
    # (M, N, K, tag) — lda/ldb/ldc set to a small round stride >= the
    # corresponding dimension so the grouped kernel sees real strided layouts.
    # MUSA's tuned BLOCK_M is 32, so M < 32 forces the generic fallback.
    cases_spec = [
        # aishell shapes (N=850/3072, K=315/850/2550)
        (6400, 850, 315, "specialized_n850_k315"),
        (6400, 850, 2550, "specialized_n850_k2550"),
        (6400, 850, 850, "specialized_n850_k850"),
        (6400, 3072, 850, "specialized_n3072_k850"),
        (8832, 850, 2550, "specialized_group_remainder"),
        # LibriSpeech + chime6 shapes (large-N affine + small-N linear)
        # These exercise the _single_tile_extra() table entries for MUSA.
        (2048, 1536, 256, "libri_prefinal_n1536_k256"),
        (2048, 6024, 256, "libri_output_n6024_k256"),
        (2048, 3816, 256, "chime6_output_n3816_k256"),
        (2048, 160, 3072, "tdnnf_linear_n160_k3072"),
        (2048, 256, 1536, "prefinal_l_n256_k1536"),
        (2048, 256, 2560, "chime6_tdnnf7_n256_k2560"),
        # generic fallback cases
        (16, 850, 315, "small_m_generic_fallback"),
        (256, 64, 96, "unmatched_generic"),
    ]
    results: list[dict[str, object]] = []
    for M, N, K, tag in cases_spec:
        lda = max(M, K) + 16
        ldb = max(N, K) + 16
        ldc = max(M, N) + 16
        A = _make_matrix(M, K, lda)
        B = _make_matrix(N, K, ldb)
        got = _make_matrix(M, N, ldc)
        ref = got.clone()
        ref[:, :N] = A[:, :K] @ B[:, :K].transpose(0, 1)
        matmul_nt_t(A, B, got, M, N, K, lda, ldb, ldc, 1.0, 0.0)
        torch.musa.synchronize()
        results.append({**_check(f"specialized_matmul_{tag}", ref, got,
                                atol=ATOL_GEMM, rtol=RTOL_GEMM),
                        "description": f"shape-specialized grouped dispatch M={M} N={N} K={K}",
                        "op": "matmul_nt_t"})
    return results


def _run_direct_musa_cases() -> dict[str, object]:
    # MUSA's mudnn matmul defaults to TF32; the Triton ivector kernels use
    # input_precision="ieee" (full FP32), so the reference must match or the
    # diff is pure TF32-vs-FP32 round-off that grows with K (up to ~0.14 at
    # K=2550, swamping the real kernel accuracy).  Disable TF32 on MUSA.
    torch.backends.mudnn.allow_tf32 = False
    torch.manual_seed(DIRECT_MUSA_SEED)
    torch.musa.manual_seed_all(DIRECT_MUSA_SEED)
    results: list[dict[str, object]] = []

    for rows, cols, ldf, lds in ((17, 23, 32, 32), (64, 40, 48, 48)):
        feats = _make_matrix(rows, cols, ldf)
        got = _make_matrix(rows, cols, lds, fill_zero=True)
        ref = got.clone()
        ref[:, :cols] = feats[:, :cols] * feats[:, :cols]
        square_matrix(feats, got, rows, cols, ldf, lds)
        torch.musa.synchronize()
        results.append(_check(f"square_matrix_{rows}x{cols}", ref, got))

    for frames, feat_dim, left, size, ldf, lds in ((41, 13, -2, 5, 16, 80), (20, 8, -1, 3, 8, 24)):
        feats = _make_matrix(frames, feat_dim, ldf)
        got = _make_matrix(frames, feat_dim * size, lds, fill_zero=True)
        ref = got.clone()
        for frame in range(frames):
            for item in range(size):
                src = max(0, min(frames - 1, frame + item + left))
                ref[frame, item * feat_dim : (item + 1) * feat_dim] = feats[src, :feat_dim]
        splice_features(feats, got, frames, feat_dim, left, size, ldf, lds)
        torch.musa.synchronize()
        results.append(_check(f"splice_features_{frames}x{feat_dim}", ref, got))

    for batch, rows, cols, lda, ldx in ((7, 33, 19, 24, 40), (4, 16, 11, 16, 16)):
        A = _make_batched_matrix(batch, rows, cols, lda)
        X = _make_batched_matrix(batch, 1, rows, ldx).squeeze(1)
        got = torch.zeros(cols, dtype=torch.float32, device="musa")
        ref = torch.zeros_like(got)
        for b in range(batch):
            ref += (A[b, :rows, :cols] * X[b, :rows].view(rows, 1)).sum(dim=0)
        batched_gemv_reduce(A, X, got, batch, rows, cols, lda, ldx)
        torch.musa.synchronize()
        results.append(_check(f"batched_gemv_reduce_{batch}x{rows}x{cols}", ref, got))

    for m, n, k, lda, ldb, ldc, alpha, beta in ((17, 13, 21, 24, 24, 16, 0.7, 0.3), (8, 9, 11, 16, 16, 16, 1.2, 0.0)):
        A = _make_matrix(m, k, lda)
        B = _make_matrix(n, k, ldb)
        got = _make_matrix(m, n, ldc)
        ref = got.clone()
        ref[:, :n] = alpha * (A[:, :k] @ B[:, :k].transpose(0, 1)) + beta * got[:, :n]
        matmul_nt_t(A, B, got, m, n, k, lda, ldb, ldc, alpha, beta)
        torch.musa.synchronize()
        results.append(_check(f"matmul_nt_t_{m}x{n}x{k}", ref, got, atol=2e-2, rtol=2e-2))

    for m, n, k, lda, ldb, ldc, alpha, beta in ((15, 14, 19, 16, 16, 16, 1.2, 0.25), (7, 8, 10, 8, 8, 8, 0.8, 0.0)):
        A = _make_matrix(k, m, lda)
        B = _make_matrix(k, n, ldb)
        got = _make_matrix(m, n, ldc)
        ref = got.clone()
        ref[:, :n] = alpha * (A[:, :m].transpose(0, 1) @ B[:, :n]) + beta * got[:, :n]
        matmul_t_nt(A, B, got, m, n, k, lda, ldb, ldc, alpha, beta)
        torch.musa.synchronize()
        results.append(_check(f"matmul_t_nt_{m}x{n}x{k}", ref, got, atol=2e-2, rtol=2e-2))

    for rows, cols, lda, alpha, beta in ((23, 17, 24, 0.8, 0.5), (9, 37, 40, 1.1, 0.0)):
        A = _make_matrix(rows, cols, lda)
        x = torch.randn(rows, dtype=torch.float32, device="musa")
        got = torch.randn(cols, dtype=torch.float32, device="musa")
        ref = alpha * (A[:, :cols].transpose(0, 1) @ x[:rows]) + beta * got
        matvec_t(A, x, got, rows, cols, lda, alpha, beta)
        torch.musa.synchronize()
        results.append(_check(f"matvec_t_{rows}x{cols}", ref, got, atol=8e-3, rtol=2e-3))

    for rows, cols, lda, b, scale in ((29, 31, 40, 1, 0.125), (64, 32, 40, 0, 0.5)):
        A = _make_matrix(rows, cols, lda)
        got = torch.randn(2, dtype=torch.float32, device="musa")
        ref = got.clone()
        ref[b] += A[:, :cols].sum() * scale
        ref[1 - b] = 0.0
        get_matrix_sum_double_buffer(A, got, b, rows, cols, lda, scale)
        torch.musa.synchronize()
        results.append(_check(f"get_matrix_sum_double_buffer_{rows}x{cols}", ref, got))

    for n, old_num_frames, prior_offset, max_count in ((16, 50.0, 0.7, 100), (32, 20.0, 0.5, 0)):
        cur_tot_weight = torch.tensor([12.0], dtype=torch.float32, device="musa")
        quadratic = torch.randn(n * (n + 1) // 2, dtype=torch.float32, device="musa")
        linear = torch.randn(n, dtype=torch.float32, device="musa")
        ref_quadratic = quadratic.clone()
        ref_linear = linear.clone()
        if max_count == 0:
            prior_scale_change = 1.0
        else:
            new_num_frames = old_num_frames + float(cur_tot_weight.item())
            prior_scale_change = 1.0 + (max(new_num_frames, float(max_count)) - max(old_num_frames, float(max_count))) / float(max_count)
        diag_idx = ((torch.arange(n, device="musa") + 1) * (torch.arange(n, device="musa") + 2) // 2) - 1
        ref_quadratic[diag_idx] += prior_scale_change
        ref_linear[0] += prior_offset * prior_scale_change
        update_linear_and_quadratic_terms(n, old_num_frames, prior_offset, cur_tot_weight, max_count, quadratic, linear, BLOCK=1024)
        torch.musa.synchronize()
        results.append(_check(f"update_linear_quadratic_{n}", torch.cat([ref_quadratic, ref_linear]), torch.cat([quadratic, linear])))

    # Shape-specialized grouped dispatch cases (exercises the musa tuned table).
    for case in _run_specialized_matmul_cases():
        results.append(case)

    failed = [item for item in results if not item["passed"]]
    return {
        "status": "passed" if not failed else "failed",
        "seed": DIRECT_MUSA_SEED,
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
        str(KERNEL_TEST_SCRIPT),
        "--platform",
        "mtt",
        "--manifest",
        str(KERNEL_TEST_MANIFEST),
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

    direct_summary = _run_direct_musa_cases() if completed.returncode == 0 else {
        "status": "skipped",
        "passed": 0,
        "failed": 1,
        "cases": [],
        "reason": "kernel-test failed",
    }
    (args.out_dir / "direct-musa-summary.json").write_text(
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
        reason = "direct MUSA ivector cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "ivector",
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
    return 0 if status in {"passed", "passed_with_known_failures"} and direct_summary["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
