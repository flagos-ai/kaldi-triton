#!/usr/bin/env python3
"""Hygon dispatch-test module for cudafeat/ivector."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
GENERATED = TRITON_ROOT / "generated" / "cudafeat"
DEFAULT_PYTHON = Path(os.environ.get("KERNEL_TEST_HYGON_PYTHON", sys.executable))

sys.path.insert(0, str(TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-script"))
from operators.ivector import DEFAULT_CASE_SPECS, ensure_cuda, make_case_tensors  # noqa: E402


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


def _clone_preserve_layout(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 0:
        return tensor.clone()
    cloned = torch.empty_strided(tensor.size(), tensor.stride(), dtype=tensor.dtype, device=tensor.device)
    cloned.copy_(tensor)
    return cloned


def _clone_inputs(inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: _clone_preserve_layout(value) for name, value in inputs.items()}


def _gptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def _bind(lib: ctypes.CDLL, name: str, argtypes: list[object]) -> None:
    func = getattr(lib, name)
    func.restype = None
    func.argtypes = argtypes


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(GENERATED / "triton_ivector.so"), mode=ctypes.RTLD_GLOBAL)
    vp = ctypes.c_void_p
    i32 = ctypes.c_int
    f32 = ctypes.c_float

    _bind(lib, "triton_square_matrix_f32", [vp, vp, i32, i32, i32, i32, vp])
    _bind(lib, "triton_splice_features_f32", [vp, vp, i32, i32, i32, i32, i32, i32, vp])
    _bind(lib, "triton_batched_gemv_reduce_f32", [vp, vp, vp, i32, i32, i32, i32, i32, vp])
    _bind(lib, "triton_get_matrix_sum_double_buffer_f32", [vp, vp, i32, i32, i32, i32, f32, vp])
    _bind(lib, "triton_update_linear_and_quadratic_terms_f32", [i32, f32, f32, vp, i32, vp, vp, vp])
    _bind(lib, "triton_matmul_nt_t_f32", [vp, vp, vp, i32, i32, i32, i32, i32, i32, f32, f32, vp])
    _bind(lib, "triton_matmul_t_nt_f32", [vp, vp, vp, i32, i32, i32, i32, i32, i32, f32, f32, vp])
    _bind(lib, "triton_matvec_t_f32", [vp, vp, vp, i32, i32, i32, f32, f32, vp])
    return lib


def _run_cabi_case(lib: ctypes.CDLL, spec, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    p = spec.params
    op = spec.op
    if op == "square_matrix":
        lib.triton_square_matrix_f32(
            _gptr(inputs["feats"]),
            _gptr(inputs["feats_sq"]),
            int(p["num_rows"]),
            int(p["num_cols"]),
            int(p["ldf"]),
            int(p["lds"]),
            None,
        )
        torch.cuda.synchronize()
        return inputs["feats_sq"].contiguous()
    if op == "splice_features":
        lib.triton_splice_features_f32(
            _gptr(inputs["feats"]),
            _gptr(inputs["sfeats"]),
            int(p["num_frames"]),
            int(p["feat_dim"]),
            int(p["left"]),
            int(p["size"]),
            int(p["ldf"]),
            int(p["lds"]),
            None,
        )
        torch.cuda.synchronize()
        return inputs["sfeats"].contiguous()
    if op == "batched_gemv_reduce":
        lib.triton_batched_gemv_reduce_f32(
            _gptr(inputs["A"]),
            _gptr(inputs["X"]),
            _gptr(inputs["C"]),
            int(p["rows"]),
            int(p["cols"]),
            int(p["lda"]),
            int(p["ldx"]),
            int(p["batch_size"]),
            None,
        )
        torch.cuda.synchronize()
        return inputs["C"].contiguous()
    if op == "matmul_nt_t":
        lib.triton_matmul_nt_t_f32(
            _gptr(inputs["A"]),
            _gptr(inputs["B"]),
            _gptr(inputs["C"]),
            int(p["M"]),
            int(p["N"]),
            int(p["K"]),
            int(p["lda"]),
            int(p["ldb"]),
            int(p["ldc"]),
            float(p["alpha"]),
            float(p["beta"]),
            None,
        )
        torch.cuda.synchronize()
        return inputs["C"].contiguous()
    if op == "matmul_t_nt":
        lib.triton_matmul_t_nt_f32(
            _gptr(inputs["A"]),
            _gptr(inputs["B"]),
            _gptr(inputs["C"]),
            int(p["M"]),
            int(p["N"]),
            int(p["K"]),
            int(p["lda"]),
            int(p["ldb"]),
            int(p["ldc"]),
            float(p["alpha"]),
            float(p["beta"]),
            None,
        )
        torch.cuda.synchronize()
        return inputs["C"].contiguous()
    if op == "matvec_t":
        lib.triton_matvec_t_f32(
            _gptr(inputs["A"]),
            _gptr(inputs["x"]),
            _gptr(inputs["y"]),
            int(p["rows"]),
            int(p["cols"]),
            int(p["lda"]),
            float(p["alpha"]),
            float(p["beta"]),
            None,
        )
        torch.cuda.synchronize()
        return inputs["y"].contiguous()
    if op == "get_matrix_sum_double_buffer":
        lib.triton_get_matrix_sum_double_buffer_f32(
            _gptr(inputs["A"]),
            _gptr(inputs["retval"]),
            int(p["b"]),
            int(p["num_rows"]),
            int(p["num_cols"]),
            int(p["lda"]),
            float(p["scale"]),
            None,
        )
        torch.cuda.synchronize()
        return inputs["retval"].contiguous()
    if op == "update_linear_and_quadratic_terms":
        lib.triton_update_linear_and_quadratic_terms_f32(
            int(p["n"]),
            float(p["old_num_frames"]),
            float(p["prior_offset"]),
            _gptr(inputs["cur_tot_weight"]),
            int(p["max_count"]),
            _gptr(inputs["quadratic"]),
            _gptr(inputs["linear"]),
            None,
        )
        torch.cuda.synchronize()
        return torch.cat([inputs["quadratic"].contiguous(), inputs["linear"].contiguous()], dim=0)
    raise ValueError(f"Unsupported op: {op}")


def _reference_case(spec, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    p = spec.params
    op = spec.op
    if op == "square_matrix":
        return inputs["feats"][: int(p["num_rows"]), : int(p["num_cols"])].pow(2).contiguous()
    if op == "splice_features":
        num_frames = int(p["num_frames"])
        feat_dim = int(p["feat_dim"])
        left = int(p["left"])
        size = int(p["size"])
        out = torch.empty(num_frames, feat_dim * size, device=inputs["feats"].device, dtype=inputs["feats"].dtype)
        for frame in range(num_frames):
            for index in range(size):
                src = max(0, min(num_frames - 1, frame + index + left))
                start = index * feat_dim
                out[frame, start : start + feat_dim] = inputs["feats"][src, :feat_dim]
        return out.contiguous()
    if op == "batched_gemv_reduce":
        batch_size = int(p["batch_size"])
        rows = int(p["rows"])
        cols = int(p["cols"])
        out = torch.zeros(cols, device=inputs["A"].device, dtype=inputs["A"].dtype)
        for batch in range(batch_size):
            out += inputs["A"][batch, :rows, :cols].transpose(0, 1).matmul(inputs["X"][batch, :rows])
        return out.contiguous()
    if op == "matmul_nt_t":
        m = int(p["M"])
        n = int(p["N"])
        k = int(p["K"])
        alpha = float(p["alpha"])
        beta = float(p["beta"])
        a = inputs["A"][:m, :k]
        b = inputs["B"][:n, :k]
        c = inputs["C"][:m, :n]
        return (alpha * a.matmul(b.transpose(0, 1)) + beta * c).contiguous()
    if op == "matmul_t_nt":
        m = int(p["M"])
        n = int(p["N"])
        k = int(p["K"])
        alpha = float(p["alpha"])
        beta = float(p["beta"])
        a = inputs["A"][:k, :m]
        b = inputs["B"][:k, :n]
        c = inputs["C"][:m, :n]
        return (alpha * a.transpose(0, 1).matmul(b) + beta * c).contiguous()
    if op == "matvec_t":
        rows = int(p["rows"])
        cols = int(p["cols"])
        alpha = float(p["alpha"])
        beta = float(p["beta"])
        a = inputs["A"][:rows, :cols]
        x = inputs["x"][:rows]
        y = inputs["y"][:cols]
        return (alpha * a.transpose(0, 1).matmul(x) + beta * y).contiguous()
    if op == "get_matrix_sum_double_buffer":
        b = int(p["b"])
        num_rows = int(p["num_rows"])
        num_cols = int(p["num_cols"])
        scale = float(p["scale"])
        out = inputs["retval"].clone()
        out[b] += inputs["A"][:num_rows, :num_cols].sum() * scale
        out[1 - b] = 0.0
        return out.contiguous()
    if op == "update_linear_and_quadratic_terms":
        n = int(p["n"])
        old_num_frames = float(p["old_num_frames"])
        prior_offset = float(p["prior_offset"])
        max_count = int(p["max_count"])
        cur_weight = float(inputs["cur_tot_weight"][0].item())
        new_num_frames = old_num_frames + cur_weight
        if max_count == 0:
            prior_scale_change = 1.0
        else:
            max_count_f = float(max_count)
            old_prior_scale = max(old_num_frames, max_count_f) / max_count_f
            new_prior_scale = max(new_num_frames, max_count_f) / max_count_f
            prior_scale_change = 1.0 + (new_prior_scale - old_prior_scale)
        quadratic = inputs["quadratic"].clone()
        linear = inputs["linear"].clone()
        diag_idx = ((torch.arange(n, device=quadratic.device) + 1) * (torch.arange(n, device=quadratic.device) + 2) // 2) - 1
        quadratic[diag_idx] += prior_scale_change
        linear[0] += prior_offset * prior_scale_change
        return torch.cat([quadratic.contiguous(), linear.contiguous()], dim=0)
    raise ValueError(f"Unsupported op: {op}")


def _run_specialized_matmul_cases(lib: ctypes.CDLL) -> list[dict[str, object]]:
    """Exercise the shape-specialized grouped dispatch path for matmul_nt_t.

    The DEFAULT_CASE_SPECS GEMMs all use M=50, which is below the specialized
    BLOCK_M (64/128) and therefore falls back to the generic 32^3 path.  These
    cases use M >= BLOCK_M with the aishell batched-decode weight structures
    (N=850/3072, K=315/850/2550) so the grouped (L2-swizzled) kernel runs; a
    small-M case and an unmatched (N, K) case verify the generic fallback.
    Mirrors the Ascend/NVIDIA dispatch-test specialized cases.
    """
    import torch
    # GEMM tolerance: FP32 accumulator absolute error grows with K (up to
    # ~6.5e-4 at K=2550), while the relative error stays near round-off
    # (~2e-6).  Use atol=rtol=5e-3, matching the other platform GEMM gates.
    ATOL_GEMM = 5e-3
    RTOL_GEMM = 5e-3
    # (M, N, K, lda, ldb, ldc, tag)
    cases_spec = [
        # aishell shapes (N=850/3072, K=315/850/2550)
        (6400, 850, 315, 896, 896, 896, "specialized_n850_k315"),
        (6400, 850, 2550, 2560, 2560, 896, "specialized_n850_k2550"),
        (6400, 850, 850, 896, 896, 896, "specialized_n850_k850"),
        (6400, 3072, 850, 896, 896, 3072, "specialized_n3072_k850"),
        (8832, 850, 2550, 2560, 2560, 2560, "specialized_group_remainder"),
        # LibriSpeech + chime6 shapes (large-N affine + small-N linear)
        # These exercise the _hygon_extra_tuned() table entries.
        (2048, 1536, 256, 2048, 2048, 1536, "libri_prefinal_n1536_k256"),
        (2048, 6024, 256, 2048, 2048, 6024, "libri_output_n6024_k256"),
        (2048, 3816, 256, 2048, 2048, 3816, "chime6_output_n3816_k256"),
        (2048, 160, 3072, 3072, 3072, 160, "tdnnf_linear_n160_k3072"),
        (2048, 256, 1536, 2048, 2048, 256, "prefinal_l_n256_k1536"),
        (2048, 256, 2560, 2560, 2560, 256, "chime6_tdnnf7_n256_k2560"),
        # generic fallback cases
        (50, 850, 315, 320, 320, 850, "small_m_generic_fallback"),
        (256, 64, 96, 96, 96, 64, "unmatched_generic"),
    ]
    results: list[dict[str, object]] = []
    for M, N, K, lda, ldb, ldc, tag in cases_spec:
        A = torch.randn(M, lda, device="cuda", dtype=torch.float32)
        B = torch.randn(N, ldb, device="cuda", dtype=torch.float32)
        C = torch.zeros(M, ldc, device="cuda", dtype=torch.float32)
        ref = A[:, :K].matmul(B[:, :K].transpose(0, 1))
        lib.triton_matmul_nt_t_f32(
            _gptr(A), _gptr(B), _gptr(C),
            int(M), int(N), int(K),
            int(lda), int(ldb), int(ldc),
            1.0, 1.0, None,
        )
        torch.cuda.synchronize()
        actual = C[:, :N].contiguous()
        expected_cpu = ref.detach().cpu().float()
        actual_cpu = actual.detach().cpu().float()
        diff = (expected_cpu - actual_cpu).abs()
        passed = torch.allclose(expected_cpu, actual_cpu, atol=ATOL_GEMM, rtol=RTOL_GEMM)
        results.append({
            "id": f"specialized_matmul_{tag}",
            "op": "matmul_nt_t",
            "description": f"shape-specialized grouped dispatch M={M} N={N} K={K}",
            "passed": bool(passed),
            "atol": ATOL_GEMM,
            "rtol": RTOL_GEMM,
            "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
            "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
        })
    return results


def _run_direct_hygon_cases() -> dict[str, object]:
    ensure_cuda()
    lib = _load_lib()
    cases: list[dict[str, object]] = []
    failed = 0
    for spec in DEFAULT_CASE_SPECS:
        base_inputs = make_case_tensors(spec)
        reference_inputs = _clone_inputs(base_inputs)
        dispatch_inputs = _clone_inputs(base_inputs)
        expected = _reference_case(spec, reference_inputs)
        actual = _run_cabi_case(lib, spec, dispatch_inputs)
        expected_cpu = expected.detach().cpu().float()
        actual_cpu = actual.detach().cpu().float()
        diff = (expected_cpu - actual_cpu).abs()
        passed = torch.allclose(expected_cpu, actual_cpu, atol=spec.atol, rtol=spec.rtol)
        if not passed:
            failed += 1
        cases.append(
            {
                "id": spec.case_id,
                "op": spec.op,
                "description": spec.description,
                "passed": bool(passed),
                "atol": spec.atol,
                "rtol": spec.rtol,
                "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
                "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
            }
        )
    # Shape-specialized grouped dispatch cases (exercises the hip tuned table).
    specialized = _run_specialized_matmul_cases(lib)
    for case in specialized:
        cases.append(case)
        if not case["passed"]:
            failed += 1
    return {
        "status": "passed" if failed == 0 else "failed",
        "passed": len(cases) - failed,
        "failed": failed,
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

    direct_summary = _run_direct_hygon_cases() if completed.returncode == 0 else {
        "status": "skipped",
        "passed": 0,
        "failed": 1,
        "cases": [],
        "reason": "kernel-test failed",
    }
    direct_summary_path = args.out_dir / "direct-hygon-summary.json"
    direct_summary_path.write_text(json.dumps(direct_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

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
        reason = "direct Hygon C-ABI ivector cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "ivector",
        "status": status,
        "reason": reason,
        "returncode": completed.returncode,
        "passed": passed,
        "failed": failed,
        "summary": str(summary_path) if summary_path.exists() else "",
        "direct_hygon_summary": str(direct_summary_path),
        "direct_hygon": direct_summary,
        "command": " ".join(command),
        "stdout": str(args.out_dir / "stdout.log"),
        "stderr": str(args.out_dir / "stderr.log"),
    }
    (args.out_dir / "dispatch-module-summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[hygon dispatch-test] module=ivector status={status} out={args.out_dir}")
    return 0 if status in {"passed", "passed_with_known_failures"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
