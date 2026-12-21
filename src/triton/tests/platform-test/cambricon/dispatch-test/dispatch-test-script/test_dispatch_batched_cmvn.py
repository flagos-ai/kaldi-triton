#!/usr/bin/env python3
"""Cambricon dispatch-test module for cudafeat/batched_cmvn."""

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
ATOL = 1e-1
RTOL = 1e-3

sys.path.insert(0, str(TRITON_ROOT))
from kernels.cudafeat.batched_cmvn import (  # noqa: E402
    batched_apply_cmvn,
    batched_compute_cmvn_stats,
)


def _env() -> dict[str, str]:
    env = os.environ.copy()
    neuware_home = env.get("NEUWARE_HOME", "/usr/local/neuware")
    env["NEUWARE_HOME"] = neuware_home
    env["PYTHONNOUSERSITE"] = "1"
    env["LD_LIBRARY_PATH"] = f"{neuware_home}/lib64:" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{neuware_home}/bin:" + env.get("PATH", "")
    return env


def _make_lanes(lane_cfgs: list[dict[str, int]]) -> torch.Tensor:
    lanes = torch.zeros(len(lane_cfgs) * 7, dtype=torch.int32, device="mlu")
    for lane, cfg in enumerate(lane_cfgs):
        base = lane * 7
        lanes[base + 0] = int(cfg.get("channel", lane))
        lanes[base + 1] = int(cfg.get("num_chunk_samples", 0))
        lanes[base + 2] = int(cfg.get("current_sample", 0))
        lanes[base + 3] = int(cfg.get("num_chunk_frames", 0))
        lanes[base + 4] = int(cfg.get("current_frame", 0))
        lanes[base + 5] = int(cfg.get("last", 0))
        lanes[base + 6] = int(cfg.get("first", 0))
    return lanes


def _ref_compute(data: torch.Tensor, lane_cfg: dict[str, int], feat_dim: int, chunk_size: int, scf: int, num_frags: int) -> torch.Tensor:
    start_frame = int(lane_cfg.get("current_frame", 0))
    num_chunk_frames = int(lane_cfg.get("num_chunk_frames", chunk_size))
    stats = torch.zeros(feat_dim * num_frags * 2, dtype=torch.float32)
    for feat in range(feat_dim):
        running = 0.0
        running_sq = 0.0
        for frame in range(chunk_size):
            valid = frame < num_chunk_frames
            val = float(data[frame, feat].item()) if valid else 0.0
            running += val
            running_sq += val * val
            boundary = frame % scf == scf - 1
            last = frame == num_chunk_frames - 1
            if valid and (boundary or last):
                write_sum = running
                write_sum_sq = running_sq
                if last and not boundary:
                    in_frag = frame % scf + 1
                    pad = scf - in_frag
                    write_sum += val * pad
                    write_sum_sq += val * val * pad
                abs_frame = start_frame + frame
                frag = (abs_frame // scf) % num_frags
                sidx = feat * num_frags + frag
                stats[sidx * 2] = write_sum
                stats[sidx * 2 + 1] = write_sum_sq
    return stats


def _ref_apply(data: torch.Tensor, stats: torch.Tensor, lane_cfg: dict[str, int], feat_dim: int, chunk_size: int, scf: int, cmvn_window: int, num_frags: int) -> torch.Tensor:
    current_frame = int(lane_cfg.get("current_frame", 0))
    num_chunk_frames = int(lane_cfg.get("num_chunk_frames", chunk_size))
    out = torch.zeros(chunk_size, feat_dim, dtype=torch.float32)
    for frame in range(chunk_size):
        if frame >= num_chunk_frames:
            break
        abs_frame = current_frame + frame
        frag = (abs_frame // scf) % num_frags
        old_frag = ((abs_frame - cmvn_window) // scf) % num_frags
        window_length = float(min(abs_frame + 1, cmvn_window))
        for feat in range(feat_dim):
            sidx = feat * num_frags + frag
            old_sidx = feat * num_frags + old_frag
            sum_x = float(stats[sidx * 2].item())
            sum_sq = float(stats[sidx * 2 + 1].item())
            if abs_frame >= cmvn_window:
                sum_x -= float(stats[old_sidx * 2].item())
                sum_sq -= float(stats[old_sidx * 2 + 1].item())
            mean = sum_x / window_length
            var = max(sum_sq / window_length - mean * mean, 1e-20)
            out[frame, feat] = (float(data[frame, feat].item()) - mean) / (var ** 0.5)
    return out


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


def _run_case(name: str, *, num_lanes: int, chunk_size: int, feat_dim: int, ldi: int, ldo: int, scf: int, cmvn_window: int) -> list[dict[str, object]]:
    num_frags = (chunk_size + cmvn_window) // scf
    lds = feat_dim * num_frags * 2
    stridei = chunk_size * ldi
    strideo = chunk_size * ldo
    lane_cfgs = [
        {"channel": lane, "num_chunk_frames": chunk_size, "current_frame": 0, "last": 1}
        for lane in range(num_lanes)
    ]
    lanes = _make_lanes(lane_cfgs)

    in_storage = torch.zeros(num_lanes, chunk_size, ldi, dtype=torch.float32, device="mlu")
    in_storage[:, :, :feat_dim].copy_(torch.randn(num_lanes, chunk_size, feat_dim, dtype=torch.float32, device="mlu"))
    in_flat = in_storage.reshape(-1).contiguous()
    stats = torch.zeros(num_lanes * lds, dtype=torch.float32, device="mlu")
    out_storage = torch.zeros(num_lanes, chunk_size, ldo, dtype=torch.float32, device="mlu")
    out_flat = out_storage.reshape(-1).contiguous()

    batched_compute_cmvn_stats(
        lanes,
        in_flat,
        stats,
        feat_dim,
        chunk_size,
        scf,
        cmvn_window,
        num_frags,
        num_lanes,
        ldi,
        stridei,
        lds,
    )
    torch.mlu.synchronize()

    results = []
    in_cpu = in_storage.detach().cpu()
    stats_cpu = stats.detach().cpu()
    for lane, cfg in enumerate(lane_cfgs):
        ref_stats = _ref_compute(in_cpu[lane, :, :feat_dim], cfg, feat_dim, chunk_size, scf, num_frags)
        got_stats = stats_cpu[lane * lds:(lane + 1) * lds]
        results.append(_check(f"{name}_stats_lane{lane}", ref_stats, got_stats, atol=5e-4, rtol=5e-4))

    batched_apply_cmvn(
        lanes,
        in_flat,
        stats,
        out_flat,
        cmvn_window,
        feat_dim,
        chunk_size,
        scf,
        num_frags,
        num_lanes,
        ldi,
        stridei,
        lds,
        ldo,
        strideo,
    )
    torch.mlu.synchronize()

    out_cpu = out_flat.reshape(num_lanes, chunk_size, ldo).detach().cpu()
    stats_cpu = stats.detach().cpu()
    for lane, cfg in enumerate(lane_cfgs):
        lane_stats = stats_cpu[lane * lds:(lane + 1) * lds]
        ref_out = _ref_apply(in_cpu[lane, :, :feat_dim], lane_stats, cfg, feat_dim, chunk_size, scf, cmvn_window, num_frags)
        results.append(_check(f"{name}_apply_lane{lane}", ref_out[1:], out_cpu[lane, 1:, :feat_dim]))
    return results


def _run_direct_mlu_cases() -> dict[str, object]:
    results = []
    results.extend(_run_case("small", num_lanes=1, chunk_size=32, feat_dim=16, ldi=20, ldo=20, scf=4, cmvn_window=8))
    results.extend(_run_case("multi", num_lanes=3, chunk_size=64, feat_dim=40, ldi=48, ldo=48, scf=8, cmvn_window=16))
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
        reason = "direct MLU batched_cmvn cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "cambricon",
        "module": "batched_cmvn",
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
