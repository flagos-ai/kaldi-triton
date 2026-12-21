#!/usr/bin/env python3
"""T-HEAD dispatch-test module for cudafeat/ivector.

Three layers are covered:

1. kernel-test (`--platform t-head --module ivector`): generic 32^3 GEMM
   shapes against the CUDA baseline replay.
2. delegated direct AOT cases: the NVIDIA platform script runs the whole
   C ABI of this machine's `generated/cudafeat/triton_ivector.so`, which on
   T-HEAD includes the shape-specialized grouped matmul_nt_t variants.
3. T-HEAD direct specialized cases (this file): the (N, K)-gated grouped
   dispatch is re-exercised from the T-HEAD script itself, so the coverage
   does not silently disappear if the delegation is ever rerouted, and the
   PPU record names its own cases.  Two guards keep the coverage honest:
   the delegated output must still report a shape-specialized matmul case,
   and the generated AOT launcher must actually carry the grouped variant.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
DEFAULT_PYTHON = Path(sys.executable)
NVIDIA_DIRECT_SCRIPT = (
    TRITON_ROOT
    / "tests"
    / "platform-test"
    / "nvidia"
    / "dispatch-test"
    / "dispatch-test-script"
    / "test_dispatch_ivector.py"
)
IVECTOR_SO = TRITON_ROOT / "generated" / "cudafeat" / "triton_ivector.so"

# GEMM gate for the shape-specialized shapes.  The FP32 dot accumulator
# rounds per BLOCK_K block, so the absolute error grows with K and reaches
# ~6.6e-4 at K=2550 on ZW810E while the relative error stays near round-off
# (~2e-6).  Same atol=rtol=5e-3 gate the ascend/hygon/mtt dispatch-tests use.
SPECIALIZED_GEMM_ATOL = 5e-3
SPECIALIZED_GEMM_RTOL = 5e-3

# (M, N, K, tag) — PPU tuned geometry is BLOCK_M=128, so the first four hit
# the grouped variant (aishell batched-decode weight structures), 8832 keeps
# the GROUP_M=8 swizzle tail (ceil(8832/128)=69, 69 % 8 = 5), 130 is the
# mask edge, and the last two must fall back to the generic 32^3 path.
# The LibriSpeech/chime6 shapes exercise the _single_tile_extra() PPU table
# entries (same 128x128 w8 s3 geometry, distinct (N, K) weight structures).
SPECIALIZED_MATMUL_CASES = (
    # aishell shapes (N=850/3072, K=315/850/2550)
    (9472, 850, 315, "specialized_n850_k315"),
    (6400, 850, 2550, "specialized_n850_k2550"),
    (6400, 850, 850, "specialized_n850_k850"),
    (6400, 3072, 850, "specialized_n3072_k850"),
    (8832, 850, 2550, "specialized_group_remainder"),
    # LibriSpeech + chime6 shapes (large-N affine + small-N linear)
    (2048, 1536, 256, "libri_prefinal_n1536_k256"),
    (2048, 6024, 256, "libri_output_n6024_k256"),
    (2048, 3816, 256, "chime6_output_n3816_k256"),
    (2048, 160, 3072, "tdnnf_linear_n160_k3072"),
    (2048, 256, 1536, "prefinal_l_n256_k1536"),
    (2048, 256, 2560, "chime6_tdnnf7_n256_k2560"),
    # generic fallback cases
    (130, 850, 315, "specialized_mask_edge_m130"),
    (50, 850, 315, "small_m_generic_fallback"),
    (6400, 850, 777, "unmatched_nk_generic_fallback"),
)


def _env() -> dict[str, str]:
    env = os.environ.copy()
    thead_cuda = env.get("T_HEAD_CUDA_PATH", "/usr/local/PPU_SDK/CUDA_SDK")
    env["CUDA_HOME"] = thead_cuda
    env["CUDA_PATH"] = thead_cuda
    if "PPU_SDK" not in env:
        env["PPU_SDK"] = str(Path(thead_cuda).parent)
    ld_path = f"{thead_cuda}/lib64:{thead_cuda}/lib"
    env["LD_LIBRARY_PATH"] = ld_path + ":" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{thead_cuda}/bin:" + env.get("PATH", "")
    return env


def _parse_direct_counts(stdout: str, returncode: int) -> tuple[int, int, str]:
    match = re.search(r"Results:\s+(\d+)/(\d+)\s+passed,\s+(\d+)/(\d+)\s+failed", stdout)
    if match:
        return int(match.group(1)), int(match.group(3)), "direct AOT summary available"
    if returncode == 0:
        return 1, 0, "direct AOT script exited successfully"
    return 0, 1, f"direct AOT script exited {returncode}"


def _kernel_summary(out_dir: Path, completed: subprocess.CompletedProcess[str]) -> tuple[str, int, int, str, Path]:
    summaries = sorted(out_dir.rglob("kernel-summary.json"))
    summary_path = summaries[-1] if summaries else out_dir / "kernel-summary.json"
    status = "failed"
    passed = 0
    failed = 1
    reason = f"kernel-test exited {completed.returncode}"
    if completed.returncode == 0 and summaries:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        run = summary.get("run", {})
        totals = run.get("totals", {})
        status = run.get("overall_status", "unknown")
        passed = int(totals.get("passed", 0) or totals.get("case_passed", 0) or (1 if status == "passed" else 0))
        failed = int(totals.get("failed", 0) or totals.get("case_failed", 0) or 0)
        reason = "kernel-test summary available"
    return status, passed, failed, reason, summary_path


def _specialized_case_result(tag: str, passed: bool, *, reason: str = "",
                             max_diff: float = 0.0) -> dict[str, object]:
    item: dict[str, object] = {
        "id": f"t_head_matmul_nt_t_{tag}",
        "op": "matmul_nt_t",
        "description": f"T-HEAD direct AOT grouped matmul_nt_t ({tag})",
        "passed": bool(passed),
        "atol": SPECIALIZED_GEMM_ATOL,
        "rtol": SPECIALIZED_GEMM_RTOL,
        "max_diff": float(max_diff),
    }
    if reason:
        item["reason"] = reason
    return item


def _run_specialized_matmul_cases() -> list[dict[str, object]]:
    """Call the T-HEAD AOT C ABI directly for the shape-specialized shapes.

    Mirrors the ascend/hygon/mtt dispatch-tests so the T-HEAD record names
    its own cases instead of borrowing the NVIDIA ones.  The (N, K)-gated
    grouped variant lives inside `triton_ivector.so` (see
    aot/t-head/compile_ivector.py + launcher_matmul_variants), so both a
    hit and a fallback are exercised through the exact dispatch signature.
    """
    if not IVECTOR_SO.exists():
        return [_specialized_case_result(
            "so_missing", False,
            reason=f"{IVECTOR_SO} not found; run the kernel-test/compile step first")]
    try:
        import ctypes

        import torch
    except Exception as exc:
        return [_specialized_case_result("runtime_import", False, reason=str(exc))]
    try:
        # A device context must exist before the launcher's cuInit() /
        # cuModuleLoadData() run, otherwise the driver reports error 201.
        torch.zeros(1, device="cuda")
        lib = ctypes.CDLL(str(IVECTOR_SO))
        fn = lib.triton_matmul_nt_t_f32
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 6 + [
            ctypes.c_float, ctypes.c_float, ctypes.c_void_p]
    except Exception as exc:
        return [_specialized_case_result("so_load", False, reason=str(exc))]

    results: list[dict[str, object]] = []
    for M, N, K, tag in SPECIALIZED_MATMUL_CASES:
        torch.manual_seed(42)
        A = torch.randn(M, K, device="cuda", dtype=torch.float32)
        B = torch.randn(N, K, device="cuda", dtype=torch.float32)
        C = torch.zeros(M, N, device="cuda", dtype=torch.float32)
        try:
            fn(A.data_ptr(), B.data_ptr(), C.data_ptr(), int(M), int(N), int(K),
               int(A.stride(0)), int(B.stride(0)), int(C.stride(0)),
               1.0, 0.0, None)
            torch.cuda.synchronize()
        except Exception as exc:
            results.append(_specialized_case_result(
                tag, False, reason=f"launch failed: {exc}"))
            continue
        # CPU fp32 reference, as in every other platform's GEMM gate: the
        # device-side torch matmul is itself less accurate than the kernel
        # here, so gating against it would report false failures.
        expected = A.cpu() @ B.cpu().t()
        actual = C.cpu()
        diff = (expected - actual).abs()
        passed = bool(torch.allclose(expected, actual,
                                     atol=SPECIALIZED_GEMM_ATOL,
                                     rtol=SPECIALIZED_GEMM_RTOL))
        results.append(_specialized_case_result(
            tag, passed,
            max_diff=float(diff.max().item()) if diff.numel() else 0.0))
    return results


def _delegated_specialized_coverage(stdout: str) -> dict[str, object]:
    """Guard against silent loss of the delegated specialized coverage.

    Case names may drift, so any `specialized_*` / `grouped_*` matmul line
    in the delegated run counts as coverage.
    """
    found = re.findall(r"(PASS|FAIL)\s+matmul_nt_t\(((?:specialized|grouped)_[^)]+)\)",
                       stdout)
    tags = [tag for _, tag in found]
    return {
        "covered": bool(found),
        "cases": tags,
        "reason": (
            "delegated direct run reports shape-specialized matmul cases"
            if found else
            "delegated direct run no longer reports any shape-specialized matmul case"
        ),
    }


def _aot_variant_present() -> dict[str, object]:
    """The artifact must actually carry the grouped variant.

    Without this check the numeric cases above would silently re-test the
    generic path when the AOT product is stale or was regenerated without
    the variant block (e.g. an old `generated/cudafeat/triton_ivector.cc`).
    """
    cc_path = IVECTOR_SO.with_suffix(".cc")
    if not cc_path.exists():
        return {"present": False,
                "reason": f"{cc_path} not found; run the AOT compile step first"}
    text = cc_path.read_text(encoding="utf-8", errors="ignore")
    if not re.search(r"triton_matmul_nt_t_f32_v\d+_", text):
        return {"present": False,
                "reason": "generated launcher carries no shape-specialized variant"}
    if not IVECTOR_SO.exists():
        return {"present": False,
                "reason": f"{IVECTOR_SO} not found; run the AOT compile step first"}
    if IVECTOR_SO.stat().st_mtime < cc_path.stat().st_mtime:
        return {"present": False,
                "reason": "generated .so is older than .cc (stale artifact)"}
    return {"present": True,
            "reason": "generated launcher carries the grouped variant"}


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
        "ivector",
        "--out-dir",
        str(args.out_dir),
        "--python-executable",
        str(args.python_executable),
    ]
    if args.force_rebuild:
        command.append("--force-rebuild")

    env = _env()
    completed = subprocess.run(command, cwd=REPO_ROOT, env=env, text=True, capture_output=True, check=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "stdout.log").write_text(completed.stdout, encoding="utf-8")
    (args.out_dir / "stderr.log").write_text(completed.stderr, encoding="utf-8")
    print(completed.stdout, end="")
    print(completed.stderr, end="", file=sys.stderr)

    direct_completed = subprocess.run(
        [str(args.python_executable), str(NVIDIA_DIRECT_SCRIPT)],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    direct_stdout = args.out_dir / "direct-aot-stdout.log"
    direct_stderr = args.out_dir / "direct-aot-stderr.log"
    direct_stdout.write_text(direct_completed.stdout, encoding="utf-8")
    direct_stderr.write_text(direct_completed.stderr, encoding="utf-8")
    print(direct_completed.stdout, end="")
    print(direct_completed.stderr, end="", file=sys.stderr)

    direct_passed, direct_failed, direct_reason = _parse_direct_counts(
        direct_completed.stdout,
        direct_completed.returncode,
    )
    direct_summary = {
        "status": "passed" if direct_completed.returncode == 0 and direct_failed == 0 else "failed",
        "passed": direct_passed,
        "failed": direct_failed,
        "reason": direct_reason,
        "returncode": direct_completed.returncode,
        "stdout": str(direct_stdout),
        "stderr": str(direct_stderr),
    }
    direct_path = args.out_dir / "direct-thead-summary.json"
    direct_path.write_text(json.dumps(direct_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    coverage = _delegated_specialized_coverage(direct_completed.stdout)
    aot_variant = _aot_variant_present()
    specialized_cases = _run_specialized_matmul_cases()
    specialized_failed = sum(1 for case in specialized_cases if not case["passed"])
    specialized_summary = {
        "status": "passed" if specialized_failed == 0 else "failed",
        "passed": len(specialized_cases) - specialized_failed,
        "failed": specialized_failed,
        "aot_variant": aot_variant,
        "cases": specialized_cases,
    }
    specialized_path = args.out_dir / "specialized-matmul-summary.json"
    specialized_path.write_text(
        json.dumps(specialized_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("\n=== T-HEAD direct shape-specialized matmul_nt_t cases ===")
    for case in specialized_cases:
        verdict = "PASS" if case["passed"] else "FAIL"
        extra = f"  ({case['reason']})" if case.get("reason") else \
            f"  max_diff={case['max_diff']:.3e}"
        print(f"  {verdict}  {case['id']}{extra}")
    print(f"  AOT artifact: {'variant present' if aot_variant['present'] else 'VARIANT MISSING'}"
          f"  ({aot_variant['reason']})")
    print(f"  delegated specialized coverage: "
          f"{'yes' if coverage['covered'] else 'MISSING'} "
          f"({len(coverage['cases'])} cases)")
    print(f"  Results: {specialized_summary['passed']}/"
          f"{len(specialized_cases)} passed, {specialized_failed} failed\n")

    status, passed, failed, reason, summary_path = _kernel_summary(args.out_dir, completed)
    if status in {"passed", "passed_with_known_failures"} and direct_summary["status"] != "passed":
        status = "failed"
        reason = "direct T-HEAD ivector AOT cases failed"
        failed += int(direct_summary.get("failed", 1))
    if status in {"passed", "passed_with_known_failures"} and not coverage["covered"]:
        status = "failed"
        reason = ("delegated direct AOT run did not exercise the shape-specialized "
                  "matmul_nt_t cases")
        failed += 1
    if status in {"passed", "passed_with_known_failures"} and not aot_variant["present"]:
        status = "failed"
        reason = f"T-HEAD AOT artifact lacks the grouped matmul variant: {aot_variant['reason']}"
        failed += 1
    if status in {"passed", "passed_with_known_failures"} and specialized_failed:
        status = "failed"
        reason = "T-HEAD direct shape-specialized matmul_nt_t cases failed"
        failed += specialized_failed

    result = {
        "schema_version": "1.0",
        "platform": "t-head",
        "module": "ivector",
        "status": status,
        "reason": reason,
        "returncode": completed.returncode,
        "passed": passed,
        "failed": failed,
        "summary": str(summary_path) if summary_path.exists() else "",
        "direct_thead_summary": str(direct_path),
        "direct_thead": direct_summary,
        "specialized_matmul_summary": str(specialized_path),
        "specialized_matmul": specialized_summary,
        "delegated_specialized_coverage": coverage,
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
