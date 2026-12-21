#!/usr/bin/env python3
"""Hygon dispatch-test module for cudafeat/spectral."""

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
DEFAULT_PYTHON = Path(os.environ.get("KERNEL_TEST_HYGON_PYTHON", sys.executable))
ATOL = 5e-4
RTOL = 5e-4
DIRECT_CASE_SEED = 0

sys.path.insert(0, str(TRITON_ROOT))
from kernels.cudafeat.spectral import (  # noqa: E402
    apply_lifter_and_floor_energy,
    dot_log,
    extract_window,
    mel_banks_compute,
    power_spectrum,
    process_window_kernel,
)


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


def _make_matrix(rows: int, cols: int, stride: int) -> torch.Tensor:
    storage = torch.empty(rows * stride, dtype=torch.float32, device="cuda")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(torch.randn(rows, cols, dtype=torch.float32, device="cuda"))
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
        "atol": atol,
        "rtol": rtol,
    }


def _process_window_reference(
    windows: torch.Tensor,
    tmp_windows: torch.Tensor,
    windowing: torch.Tensor,
    *,
    frame_length: int,
    dither: float,
    energy_floor: float,
    preemph_coeff: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_windows = windows.detach().cpu().clone()
    tmp_cpu = tmp_windows.detach().cpu()
    windowing_cpu = windowing.detach().cpu()
    out_log = torch.empty(out_windows.shape[0], dtype=torch.float32)
    log_floor = math.log(energy_floor)
    for frame in range(out_windows.shape[0]):
        row = out_windows[frame, :frame_length].clone()
        if dither != 0.0:
            row = row + dither * tmp_cpu[frame, :frame_length]
        row = row - row.mean()
        energy = torch.dot(row, row).item()
        out_log[frame] = max(math.log(max(energy, energy_floor)), log_floor)
        if preemph_coeff != 0.0:
            prev = row.clone()
            row[1:] = row[1:] - preemph_coeff * prev[:-1]
        row = row * windowing_cpu[:frame_length]
        out_windows[frame, :frame_length] = row
    return out_windows, out_log


def _run_direct_hygon_cases() -> dict[str, object]:
    torch.manual_seed(DIRECT_CASE_SEED)
    results: list[dict[str, object]] = []

    for num_frames, num_cols, ldf in ((8, 13, 16), (17, 40, 48)):
        features = _make_matrix(num_frames, num_cols, ldf)
        ref = features.clone()
        lifter = torch.rand(num_cols, dtype=torch.float32, device="cuda") + 0.5
        log_energy = torch.rand(num_frames, dtype=torch.float32, device="cuda") + 0.1
        ref[:, :num_cols] *= lifter
        ref[:, 0] = torch.maximum(log_energy, torch.tensor(math.log(1e-6), dtype=torch.float32, device="cuda"))
        apply_lifter_and_floor_energy(features, lifter, log_energy, num_cols, 22.0, True, 1e-6, ldf)
        torch.cuda.synchronize()
        results.append(_check(f"apply_lifter_energy_{num_frames}x{num_cols}", ref, features))

    for rows, row_length, ldi, ldo in ((8, 256, 258, 129), (7, 160, 162, 81)):
        fft = torch.randn(rows, ldi, dtype=torch.float32, device="cuda")
        got = torch.zeros(rows, ldo, dtype=torch.float32, device="cuda")
        ref = torch.zeros_like(got)
        half = row_length // 2
        ref[:, 0] = fft[:, 0] * fft[:, 0]
        ref[:, half] = fft[:, row_length] * fft[:, row_length]
        real = fft[:, 2:row_length:2]
        imag = fft[:, 3:row_length:2]
        ref[:, 1:half] = real * real + imag * imag
        power_spectrum(fft, got, row_length, ldi, ldo, True)
        torch.cuda.synchronize()
        results.append(_check(f"power_spectrum_{rows}x{row_length}", ref, got))

    for num_frames, num_bins, ldf, ldm, bin_size in ((6, 5, 32, 8, 7), (9, 11, 48, 16, 5)):
        feats = torch.rand(num_frames, ldf, dtype=torch.float32, device="cuda") + 0.1
        mels = torch.zeros(num_frames, ldm, dtype=torch.float32, device="cuda")
        offsets = torch.arange(num_bins, dtype=torch.int32, device="cuda")
        sizes = torch.full((num_bins,), bin_size, dtype=torch.int32, device="cuda")
        vec_offsets = torch.arange(num_bins, dtype=torch.int32, device="cuda") * bin_size
        vecs = torch.rand(num_bins * bin_size, dtype=torch.float32, device="cuda")
        ref = torch.zeros_like(mels)
        for b in range(num_bins):
            off = int(offsets[b].item())
            size = int(sizes[b].item())
            start = int(vec_offsets[b].item())
            vals = feats[:, off : off + size] * vecs[start : start + size].view(1, size)
            ref[:, b] = torch.log(torch.maximum(vals.sum(dim=1), torch.tensor(1e-6, dtype=torch.float32, device="cuda")))
        mel_banks_compute(feats, mels, offsets, sizes, vecs, vec_offsets, num_frames, num_bins, 1e-6, ldf, ldm, True)
        torch.cuda.synchronize()
        results.append(_check(f"mel_banks_compute_{num_frames}x{num_bins}", ref[:, :num_bins], mels[:, :num_bins]))

    for num_frames, frame_length, ldt, ldw in ((4, 80, 96, 96), (9, 160, 192, 192)):
        windows = _make_matrix(num_frames, frame_length, ldw)
        tmp = torch.randn(num_frames, ldt, dtype=torch.float32, device="cuda") * 0.01
        windowing = torch.hann_window(frame_length, periodic=False, device="cuda", dtype=torch.float32)
        log_energy = torch.zeros(num_frames, dtype=torch.float32, device="cuda")
        ref_windows, ref_log = _process_window_reference(
            windows,
            tmp,
            windowing,
            frame_length=frame_length,
            dither=0.0,
            energy_floor=1e-6,
            preemph_coeff=0.0,
        )
        process_window_kernel[(num_frames,)](
            windows,
            tmp,
            windowing,
            log_energy,
            num_frames,
            frame_length,
            0.0,
            1e-6,
            True,
            0.0,
            True,
            True,
            ldt,
            ldw,
            BLOCK=256,
        )
        torch.cuda.synchronize()
        results.append(_check(f"process_window_values_{num_frames}x{frame_length}", ref_windows, windows, atol=1e-3, rtol=1e-3))
        results.append(_check(f"process_window_log_{num_frames}x{frame_length}", ref_log, log_energy, atol=3e-2, rtol=3e-2))

    for num_frames, frame_shift, frame_length, padded in ((5, 16, 32, 64), (7, 20, 40, 64)):
        wave_dim = 512
        wave = torch.randn(wave_dim, dtype=torch.float32, device="cuda")
        windows = torch.zeros(num_frames, padded, dtype=torch.float32, device="cuda")
        ref = torch.zeros_like(windows)
        for f in range(num_frames):
            start = f * frame_shift
            ref[f, :frame_length] = wave[start : start + frame_length]
        extract_window(wave, windows, frame_shift, frame_length, padded, frame_length, True, 0, padded)
        torch.cuda.synchronize()
        results.append(_check(f"extract_window_{num_frames}x{frame_length}", ref, windows))

    for num_frames, frame_length, lds in ((8, 80, 96), (17, 160, 192)):
        signal = _make_matrix(num_frames, frame_length, lds)
        got = torch.zeros(num_frames, dtype=torch.float32, device="cuda")
        ref = torch.log((signal[:, :frame_length] ** 2).sum(dim=1))
        dot_log(signal, got, num_frames, frame_length, lds)
        torch.cuda.synchronize()
        results.append(_check(f"dot_log_{num_frames}x{frame_length}", ref, got, atol=1e-3, rtol=1e-3))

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
        "hygon",
        "--manifest",
        str(TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-case" / "kernel-test.yaml"),
        "--module",
        "spectral",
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
        reason = "direct Hygon spectral cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "hygon",
        "module": "spectral",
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
