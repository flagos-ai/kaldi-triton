#!/usr/bin/env python3
"""Hygon dispatch-test module for cudafeat/batched_cmvn."""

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
ATOL = 1e-3
RTOL = 1e-4

PASS = 0
FAIL = 0
FAILURES: list[str] = []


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
    lib = ctypes.CDLL(str(GENERATED / "triton_batched_cmvn.so"), mode=ctypes.RTLD_GLOBAL)
    vp = ctypes.c_void_p
    i32 = ctypes.c_int

    lib.triton_batched_compute_cmvn_stats_f32.restype = None
    lib.triton_batched_compute_cmvn_stats_f32.argtypes = [
        vp, vp, i32, i32, vp, i32, i32, i32, i32, i32, i32, i32, vp,
    ]

    lib.triton_batched_apply_cmvn_f32.restype = None
    lib.triton_batched_apply_cmvn_f32.argtypes = [
        vp, vp, i32, i32, vp, i32, vp, i32, i32, i32, i32, i32, i32, i32, i32, vp,
    ]
    return lib


def _make_lanes(configs: list[dict[str, int]]) -> torch.Tensor:
    flat: list[int] = []
    for cfg in configs:
        flat.extend(
            [
                int(cfg.get("channel", 0)),
                int(cfg.get("num_chunk_samples", 0)),
                int(cfg.get("current_sample", 0)),
                int(cfg.get("num_chunk_frames", 0)),
                int(cfg.get("current_frame", 0)),
                int(cfg.get("last", 0)),
                int(cfg.get("first", 0)),
            ]
        )
    return torch.tensor(flat, dtype=torch.int32, device="cuda")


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


def _ref_compute_stats(data: torch.Tensor, lane_cfg: dict[str, int], feat_dim: int, chunk_size: int, scf: int, num_fragments: int, existing: torch.Tensor | None = None) -> torch.Tensor:
    stats = torch.zeros(feat_dim * num_fragments * 2, dtype=torch.float32) if existing is None else existing.clone().float()
    start_frame = int(lane_cfg.get("current_frame", 0))
    num_chunk_frames = int(lane_cfg.get("num_chunk_frames", chunk_size))
    for feat in range(feat_dim):
        running = 0.0
        running_sq = 0.0
        if start_frame > 0:
            prev_abs = start_frame - 1
            prev_frag = (prev_abs // scf) % num_fragments
            prev_sidx = feat * num_fragments + prev_frag
            running = float(stats[prev_sidx * 2])
            running_sq = float(stats[prev_sidx * 2 + 1])
        for frame in range(chunk_size):
            is_valid = frame < num_chunk_frames
            val = float(data[frame, feat]) if is_valid else 0.0
            running += val
            running_sq += val * val
            is_boundary = frame % scf == scf - 1
            is_last = frame == num_chunk_frames - 1
            if is_valid and (is_boundary or is_last):
                in_frag = frame % scf + 1
                not_in_frag = scf - in_frag
                write_sum = running + (val * not_in_frag if is_last and not is_boundary else 0.0)
                write_sum_sq = running_sq + (val * val * not_in_frag if is_last and not is_boundary else 0.0)
                abs_frame = start_frame + frame
                frag_col = (abs_frame // scf) % num_fragments
                sidx = feat * num_fragments + frag_col
                stats[sidx * 2] = write_sum
                stats[sidx * 2 + 1] = write_sum_sq
    return stats


def _ref_apply(data: torch.Tensor, stats: torch.Tensor, lane_cfg: dict[str, int], feat_dim: int, chunk_size: int, scf: int, cmvn_window: int, num_fragments: int) -> torch.Tensor:
    out = torch.zeros(chunk_size, feat_dim, dtype=torch.float32)
    current_frame = int(lane_cfg.get("current_frame", 0))
    num_chunk_frames = int(lane_cfg.get("num_chunk_frames", chunk_size))
    for frame in range(chunk_size):
        if frame >= num_chunk_frames:
            break
        abs_frame = current_frame + frame
        frag_col = (abs_frame // scf) % num_fragments
        old_frag_col = ((abs_frame - cmvn_window) // scf) % num_fragments
        window_length = float(min(abs_frame + 1, cmvn_window))
        for feat in range(feat_dim):
            sidx = feat * num_fragments + frag_col
            old_sidx = feat * num_fragments + old_frag_col
            sum_x = float(stats[sidx * 2])
            sum_sq = float(stats[sidx * 2 + 1])
            if abs_frame >= cmvn_window:
                sum_x -= float(stats[old_sidx * 2])
                sum_sq -= float(stats[old_sidx * 2 + 1])
            mean = sum_x / window_length
            var = max(sum_sq / window_length - mean * mean, 1e-20)
            out[frame, feat] = (float(data[frame, feat]) - mean) / (var ** 0.5)
    return out


def _test_compute_stats(lib: ctypes.CDLL) -> None:
    print("\n[triton_batched_compute_cmvn_stats_f32]")
    for feat_dim, chunk_size, scf, cmn_window, num_lanes, active_frames, tag in [
        (8, 16, 4, 8, 1, 16, "single_lane"),
        (6, 12, 3, 9, 3, 12, "multi_lane"),
        (4, 20, 4, 16, 1, 13, "partial_chunk"),
        (40, 64, 8, 48, 2, 64, "large_chunk"),
    ]:
        num_fragments = (chunk_size + cmn_window) // scf
        num_channels = num_lanes
        ldi = feat_dim
        stridei = chunk_size * ldi
        lds = feat_dim * num_fragments * 2
        in_data = torch.randn(num_lanes, chunk_size, feat_dim, device="cuda")
        stats = torch.zeros(num_channels * lds, device="cuda")
        lane_cfgs = [
            {"channel": lane, "num_chunk_frames": active_frames, "current_frame": 0}
            for lane in range(num_lanes)
        ]
        lanes = _make_lanes(lane_cfgs)
        lib.triton_batched_compute_cmvn_stats_f32(
            _gptr(lanes), _gptr(in_data.reshape(-1).contiguous()), ldi, stridei,
            _gptr(stats), lds, feat_dim, chunk_size, scf, cmn_window, num_fragments, num_lanes, None,
        )
        torch.cuda.synchronize()
        for lane, cfg in enumerate(lane_cfgs):
            ref = _ref_compute_stats(in_data[lane].detach().cpu(), cfg, feat_dim, chunk_size, scf, num_fragments)
            got = stats[lane * lds : (lane + 1) * lds]
            _check(f"compute_stats[{tag}] lane={lane}", ref, got)


def _test_apply_cmvn(lib: ctypes.CDLL) -> None:
    print("\n[triton_batched_apply_cmvn_f32]")
    for feat_dim, chunk_size, scf, cmvn_window, num_lanes, active_frames, tag in [
        (8, 16, 4, 8, 1, 16, "basic"),
        (6, 12, 3, 9, 3, 12, "multi_lane"),
        (8, 32, 4, 8, 1, 32, "window_subtract"),
        (4, 20, 4, 16, 1, 13, "partial_chunk"),
        (80, 16, 4, 8, 2, 16, "large_feat"),
    ]:
        num_fragments = (chunk_size + cmvn_window) // scf
        num_channels = num_lanes
        ldi = feat_dim
        ldo = feat_dim
        stridei = chunk_size * ldi
        strideo = chunk_size * ldo
        lds = feat_dim * num_fragments * 2
        in_data = torch.randn(num_lanes, chunk_size, feat_dim, device="cuda")
        stats = torch.zeros(num_channels * lds, device="cuda")
        out = torch.zeros(num_lanes, chunk_size, feat_dim, device="cuda")
        lane_cfgs = [
            {"channel": lane, "num_chunk_frames": active_frames, "current_frame": 0}
            for lane in range(num_lanes)
        ]
        for lane, cfg in enumerate(lane_cfgs):
            stats[lane * lds : (lane + 1) * lds] = _ref_compute_stats(
                in_data[lane].detach().cpu(), cfg, feat_dim, chunk_size, scf, num_fragments
            ).to("cuda")
        lanes = _make_lanes(lane_cfgs)
        lib.triton_batched_apply_cmvn_f32(
            _gptr(lanes), _gptr(in_data.reshape(-1).contiguous()), ldi, stridei,
            _gptr(stats), lds, _gptr(out.reshape(-1)), ldo, strideo,
            cmvn_window, feat_dim, chunk_size, scf, num_fragments, num_lanes, None,
        )
        torch.cuda.synchronize()
        for lane, cfg in enumerate(lane_cfgs):
            ref = _ref_apply(
                in_data[lane].detach().cpu(),
                stats[lane * lds : (lane + 1) * lds].detach().cpu(),
                cfg,
                feat_dim,
                chunk_size,
                scf,
                cmvn_window,
                num_fragments,
            )
            _check(f"apply_cmvn[{tag}] lane={lane}", ref[:active_frames], out[lane, :active_frames], atol=5e-3, rtol=1e-3)


def _test_e2e(lib: ctypes.CDLL) -> None:
    print("\n[batched compute_stats + apply_cmvn]")
    feat_dim = 16
    chunk_size = 32
    scf = 4
    cmvn_window = 16
    num_lanes = 3
    num_fragments = (chunk_size + cmvn_window) // scf
    ldi = feat_dim
    ldo = feat_dim
    stridei = chunk_size * ldi
    strideo = chunk_size * ldo
    lds = feat_dim * num_fragments * 2
    in_data = torch.randn(num_lanes, chunk_size, feat_dim, device="cuda")
    stats = torch.zeros(num_lanes * lds, device="cuda")
    out = torch.zeros(num_lanes, chunk_size, feat_dim, device="cuda")
    lane_cfgs = [{"channel": lane, "num_chunk_frames": chunk_size, "current_frame": 0} for lane in range(num_lanes)]
    lanes = _make_lanes(lane_cfgs)
    lib.triton_batched_compute_cmvn_stats_f32(
        _gptr(lanes), _gptr(in_data.reshape(-1).contiguous()), ldi, stridei,
        _gptr(stats), lds, feat_dim, chunk_size, scf, cmvn_window, num_fragments, num_lanes, None,
    )
    lib.triton_batched_apply_cmvn_f32(
        _gptr(lanes), _gptr(in_data.reshape(-1).contiguous()), ldi, stridei,
        _gptr(stats), lds, _gptr(out.reshape(-1)), ldo, strideo,
        cmvn_window, feat_dim, chunk_size, scf, num_fragments, num_lanes, None,
    )
    torch.cuda.synchronize()
    for lane, cfg in enumerate(lane_cfgs):
        ref_stats = _ref_compute_stats(in_data[lane].detach().cpu(), cfg, feat_dim, chunk_size, scf, num_fragments)
        ref = _ref_apply(in_data[lane].detach().cpu(), ref_stats, cfg, feat_dim, chunk_size, scf, cmvn_window, num_fragments)
        _check(f"e2e lane={lane}", ref, out[lane], atol=5e-3, rtol=1e-3)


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
    torch.manual_seed(20260527)
    lib = _load_lib()
    _test_compute_stats(lib)
    _test_apply_cmvn(lib)
    _test_e2e(lib)
    return {
        "status": "passed" if FAIL == 0 else "failed",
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
        "batched_cmvn",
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
        reason = "direct Hygon batched_cmvn cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "batched_cmvn",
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
