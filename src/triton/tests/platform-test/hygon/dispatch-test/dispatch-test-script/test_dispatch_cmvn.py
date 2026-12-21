#!/usr/bin/env python3
"""Hygon dispatch-test module for cudafeat/cmvn."""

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
ATOL = 1e-4
RTOL = 1e-3
CMVN_APPLY_ATOL = 0.1
# Keep every direct-dispatch input reproducible.  CMVN computes a sliding
# variance from prefix sums in fp32; allowing torch's global RNG state to
# advance between test runs made the numerical stress cases intermittently
# fail (and made the failure impossible to reproduce from the report).
DIRECT_CASE_SEED = 20261124

PASS = 0
FAIL = 0
FAILURES: list[str] = []


def _seed_direct_case(seed: int) -> None:
    """Reset both the host and accelerator generators for one case."""
    torch.manual_seed(seed)
    # ``manual_seed`` currently covers CUDA-like devices as well, but make the
    # contract explicit for the Hygon backend and future PyTorch versions.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def _gptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(GENERATED / "triton_cmvn.so"), mode=ctypes.RTLD_GLOBAL)
    vp = ctypes.c_void_p
    i32 = ctypes.c_int

    lib.triton_compute_cmvn_stats_f32.restype = None
    lib.triton_compute_cmvn_stats_f32.argtypes = [vp, vp, i32, i32, i32, i32, vp]

    lib.triton_apply_cmvn_f32.restype = None
    lib.triton_apply_cmvn_f32.argtypes = [
        vp, vp, vp, vp, vp,
        i32,
        i32, i32,
        i32, i32,
        i32, i32, i32, i32, i32, vp,
    ]

    lib.triton_apply_cmvn_batched_f32.restype = None
    lib.triton_apply_cmvn_batched_f32.argtypes = [
        vp, vp, vp,
        i32,
        i32, i32, i32,
        i32, i32, i32,
        i32, i32, i32, vp,
    ]
    return lib


def _check(name: str, ref: torch.Tensor, got: torch.Tensor, *, atol: float = ATOL, rtol: float = RTOL) -> None:
    global PASS, FAIL
    ref_cpu = ref.detach().cpu().float()
    got_cpu = got.detach().cpu().float()
    diff = (ref_cpu - got_cpu).abs()
    passed = torch.allclose(ref_cpu, got_cpu, atol=atol, rtol=rtol)
    if passed:
        PASS += 1
        print(f"  PASS  {name}")
        return
    FAIL += 1
    msg = f"max_diff={diff.max().item():.4e} mean_diff={diff.mean().item():.4e}"
    FAILURES.append(f"{name}: {msg}")
    print(f"  FAIL  {name}: {msg}")


def _ref_compute_cmvn_stats(data: torch.Tensor) -> torch.Tensor:
    cumsum = data.cumsum(0)
    cumsum2 = (data ** 2).cumsum(0)
    stats = torch.zeros(data.shape[0], data.shape[1] * 2, device=data.device, dtype=data.dtype)
    stats[:, 0::2] = cumsum
    stats[:, 1::2] = cumsum2
    return stats


def _ref_apply_cmvn(data: torch.Tensor, stats: torch.Tensor, cmvn_window: int) -> torch.Tensor:
    num_frames, feat_dim = data.shape
    out = torch.empty_like(data)
    for frame in range(num_frames):
        win = float(min(frame + 1, cmvn_window))
        sum_v = stats[frame, 0::2].clone()
        sum2_v = stats[frame, 1::2].clone()
        if frame >= cmvn_window:
            origin = frame - cmvn_window
            sum_v -= stats[origin, 0::2]
            sum2_v -= stats[origin, 1::2]
        mean = sum_v / win
        var = (sum2_v / win - mean * mean).clamp(min=1e-20)
        out[frame] = (data[frame] - mean) / var.sqrt()
    return out


def _test_compute_cmvn_stats(lib: ctypes.CDLL) -> None:
    print("\n[triton_compute_cmvn_stats_f32]")
    for case_index, (num_frames, feat_dim, tag) in enumerate([
        (8, 4, "tiny"),
        (64, 40, "typical"),
        (200, 80, "long"),
        (1, 40, "single_frame"),
        (600, 40, "full_window"),
        (50, 39, "non_pow2_feat"),
    ]):
        _seed_direct_case(DIRECT_CASE_SEED + 100 + case_index)
        data = torch.randn(num_frames, feat_dim, device="cuda")
        stats = torch.zeros(num_frames, feat_dim * 2, device="cuda")
        lib.triton_compute_cmvn_stats_f32(
            _gptr(data), _gptr(stats),
            num_frames, feat_dim,
            data.stride(0), stats.stride(0),
            None,
        )
        torch.cuda.synchronize()
        _check(f"compute_cmvn_stats({num_frames}x{feat_dim}) [{tag}]", _ref_compute_cmvn_stats(data), stats)


def _test_apply_cmvn(lib: ctypes.CDLL) -> None:
    print("\n[triton_apply_cmvn_f32]")
    for case_index, (num_frames, feat_dim, cmvn_window, tag) in enumerate([
        (20, 40, 600, "short_utt"),
        (700, 40, 600, "window_wrap"),
        (64, 40, 10, "small_window"),
        (1, 40, 600, "single_frame"),
        (200, 80, 150, "large"),
        (64, 39, 600, "non_pow2_feat"),
    ]):
        _seed_direct_case(DIRECT_CASE_SEED + 200 + case_index)
        data = torch.randn(num_frames, feat_dim, device="cuda")
        stats = _ref_compute_cmvn_stats(data)
        feat_out = torch.empty_like(data)
        lib.triton_apply_cmvn_f32(
            _gptr(data), _gptr(stats), _gptr(data), _gptr(data),
            _gptr(feat_out),
            cmvn_window,
            num_frames, feat_dim,
            0, 0,
            data.stride(0), stats.stride(0),
            0, 0, feat_out.stride(0),
            None,
        )
        torch.cuda.synchronize()
        _check(
            f"apply_cmvn({num_frames}x{feat_dim}, win={cmvn_window}) [{tag}]",
            _ref_apply_cmvn(data, stats, cmvn_window),
            feat_out,
            atol=CMVN_APPLY_ATOL,
        )


def _test_full_nonbatched_pipeline(lib: ctypes.CDLL) -> None:
    print("\n[compute_cmvn_stats + apply_cmvn]")
    for case_index, (num_frames, feat_dim, cmvn_window, tag) in enumerate([
        (64, 40, 600, "typical"),
        (700, 40, 600, "window_wrap"),
        (64, 39, 10, "non_pow2_small_win"),
    ]):
        _seed_direct_case(DIRECT_CASE_SEED + 300 + case_index)
        data = torch.randn(num_frames, feat_dim, device="cuda")
        stats = torch.zeros(num_frames, feat_dim * 2, device="cuda")
        feat_out = torch.empty_like(data)
        lib.triton_compute_cmvn_stats_f32(
            _gptr(data), _gptr(stats),
            num_frames, feat_dim,
            data.stride(0), stats.stride(0),
            None,
        )
        lib.triton_apply_cmvn_f32(
            _gptr(data), _gptr(stats), _gptr(data), _gptr(data),
            _gptr(feat_out),
            cmvn_window,
            num_frames, feat_dim,
            0, 0,
            data.stride(0), stats.stride(0),
            0, 0, feat_out.stride(0),
            None,
        )
        torch.cuda.synchronize()
        ref_stats = _ref_compute_cmvn_stats(data)
        ref_out = _ref_apply_cmvn(data, ref_stats, cmvn_window)
        _check(
            f"full_pipeline({num_frames}x{feat_dim}, win={cmvn_window}) [{tag}]",
            ref_out,
            feat_out,
            atol=CMVN_APPLY_ATOL,
        )


def _test_apply_cmvn_batched(lib: ctypes.CDLL) -> None:
    print("\n[triton_apply_cmvn_batched_f32]")
    for case_index, (num_lanes, num_frames, feat_dim, cmvn_window, tag) in enumerate([
        (1, 64, 40, 600, "single_lane"),
        (4, 50, 40, 600, "multi_lane_short"),
        (4, 700, 40, 600, "multi_lane_wrap"),
        (8, 64, 40, 600, "8_lanes"),
        (4, 64, 39, 600, "non_pow2_feat"),
    ]):
        ldi = feat_dim
        lds = feat_dim * 2
        ldo = feat_dim
        batch_stride_i = num_frames * ldi
        batch_stride_s = num_frames * lds
        batch_stride_o = num_frames * ldo

        _seed_direct_case(DIRECT_CASE_SEED + 400 + case_index)
        in_flat = torch.randn(num_lanes * batch_stride_i, device="cuda")
        stats_flat = torch.zeros(num_lanes * batch_stride_s, device="cuda")
        out_flat = torch.empty(num_lanes * batch_stride_o, device="cuda")

        for lane in range(num_lanes):
            i_base = lane * batch_stride_i
            s_base = lane * batch_stride_s
            lib.triton_compute_cmvn_stats_f32(
                _gptr(in_flat[i_base:]), _gptr(stats_flat[s_base:]),
                num_frames, feat_dim, ldi, lds, None,
            )

        lib.triton_apply_cmvn_batched_f32(
            _gptr(in_flat), _gptr(stats_flat), _gptr(out_flat),
            cmvn_window,
            num_lanes, num_frames, feat_dim,
            ldi, lds, ldo,
            batch_stride_i, batch_stride_s, batch_stride_o,
            None,
        )
        torch.cuda.synchronize()

        ref_flat = torch.empty_like(out_flat)
        for lane in range(num_lanes):
            i_base = lane * batch_stride_i
            s_base = lane * batch_stride_s
            o_base = lane * batch_stride_o
            data_lane = in_flat[i_base : i_base + num_frames * ldi].view(num_frames, ldi)
            stats_lane = stats_flat[s_base : s_base + num_frames * lds].view(num_frames, lds)
            ref_flat[o_base : o_base + num_frames * ldo] = _ref_apply_cmvn(data_lane, stats_lane, cmvn_window).view(-1)

        _check(
            f"apply_cmvn_batched(lanes={num_lanes}, T={num_frames}, F={feat_dim}, win={cmvn_window}) [{tag}]",
            ref_flat,
            out_flat,
            atol=CMVN_APPLY_ATOL,
        )


def _run_direct_hygon_cases() -> dict[str, object]:
    global PASS, FAIL, FAILURES
    PASS = 0
    FAIL = 0
    FAILURES = []
    if not torch.cuda.is_available():
        return {
            "status": "skipped",
            "passed": 0,
            "failed": 1,
            "cases": [],
            "failures": ["Hygon DTK torch.cuda device not available"],
        }
    lib = _load_lib()
    _test_compute_cmvn_stats(lib)
    _test_apply_cmvn(lib)
    _test_full_nonbatched_pipeline(lib)
    _test_apply_cmvn_batched(lib)
    return {
        "status": "passed" if FAIL == 0 else "failed",
        "seed": DIRECT_CASE_SEED,
        "passed": PASS,
        "failed": FAIL,
        "cases": PASS + FAIL,
        "failures": FAILURES,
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
        "cmvn",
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

    direct_summary = _run_direct_hygon_cases()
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
        reason = "direct Hygon CMVN cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "cmvn",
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
