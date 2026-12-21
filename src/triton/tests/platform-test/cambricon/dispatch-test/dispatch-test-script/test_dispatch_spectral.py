#!/usr/bin/env python3
"""Cambricon dispatch-test module for cudafeat/spectral."""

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
ATOL = 2e-4
RTOL = 2e-4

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
    neuware_home = env.get("NEUWARE_HOME", "/usr/local/neuware")
    env["NEUWARE_HOME"] = neuware_home
    env["PYTHONNOUSERSITE"] = "1"
    env["LD_LIBRARY_PATH"] = f"{neuware_home}/lib64:" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{neuware_home}/bin:" + env.get("PATH", "")
    return env


def _make_matrix(rows: int, cols: int, stride: int) -> torch.Tensor:
    storage = torch.empty(rows * stride, dtype=torch.float32, device="mlu")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(torch.randn(rows, cols, dtype=torch.float32, device="mlu"))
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

    for num_frames, num_cols, ldf in ((8, 13, 16), (17, 40, 48)):
        features = _make_matrix(num_frames, num_cols, ldf)
        ref = features.clone()
        lifter = torch.rand(num_cols, dtype=torch.float32, device="mlu") + 0.5
        log_energy = torch.rand(num_frames, dtype=torch.float32, device="mlu") + 0.1
        ref[:, :num_cols] *= lifter
        ref[:, 0] = torch.maximum(log_energy, torch.log(torch.tensor(1e-6, dtype=torch.float32, device="mlu")))
        apply_lifter_and_floor_energy(features, lifter, log_energy, num_cols, 22.0, True, 1e-6, ldf)
        torch.mlu.synchronize()
        results.append(_check(f"apply_lifter_energy_{num_frames}x{num_cols}", ref, features))

    for rows, row_length, ldi, ldo in ((8, 256, 258, 129), (7, 160, 162, 81)):
        fft = torch.randn(rows, ldi, dtype=torch.float32, device="mlu")
        got = torch.zeros(rows, ldo, dtype=torch.float32, device="mlu")
        ref = torch.zeros_like(got)
        half = row_length // 2
        ref[:, 0] = fft[:, 0] * fft[:, 0]
        ref[:, half] = fft[:, row_length] * fft[:, row_length]
        real = fft[:, 2:row_length:2]
        imag = fft[:, 3:row_length:2]
        ref[:, 1:half] = real * real + imag * imag
        power_spectrum(fft, got, row_length, ldi, ldo, True)
        torch.mlu.synchronize()
        results.append(_check(f"power_spectrum_{rows}x{row_length}", ref, got))

    for num_frames, num_bins, ldf, ldm, bin_size in ((6, 5, 32, 8, 7), (9, 11, 48, 16, 5)):
        feats = torch.rand(num_frames, ldf, dtype=torch.float32, device="mlu") + 0.1
        mels = torch.zeros(num_frames, ldm, dtype=torch.float32, device="mlu")
        offsets = torch.arange(num_bins, dtype=torch.int32, device="mlu")
        sizes = torch.full((num_bins,), bin_size, dtype=torch.int32, device="mlu")
        vec_offsets = torch.arange(num_bins, dtype=torch.int32, device="mlu") * bin_size
        vecs = torch.rand(num_bins * bin_size, dtype=torch.float32, device="mlu")
        ref = torch.zeros_like(mels)
        for b in range(num_bins):
            off = int(offsets[b].item())
            size = int(sizes[b].item())
            start = int(vec_offsets[b].item())
            vals = feats[:, off:off + size] * vecs[start:start + size].view(1, size)
            ref[:, b] = torch.log(torch.maximum(vals.sum(dim=1), torch.tensor(1e-6, dtype=torch.float32, device="mlu")))
        mel_banks_compute(feats, mels, offsets, sizes, vecs, vec_offsets, num_frames, num_bins, 1e-6, ldf, ldm, True)
        torch.mlu.synchronize()
        results.append(_check(f"mel_banks_compute_{num_frames}x{num_bins}", ref[:, :num_bins], mels[:, :num_bins], atol=5e-4, rtol=5e-4))

    for num_frames, frame_length, ldt, ldw in ((4, 80, 96, 96), (9, 160, 192, 192)):
        windows = _make_matrix(num_frames, frame_length, ldw)
        ref_windows = windows.clone()
        tmp = torch.zeros(num_frames, ldt, dtype=torch.float32, device="mlu")
        windowing = torch.hann_window(frame_length, periodic=False, device="mlu", dtype=torch.float32)
        log_energy = torch.zeros(num_frames, dtype=torch.float32, device="mlu")
        ref_log = torch.log(torch.maximum((ref_windows[:, :frame_length] ** 2).sum(dim=1), torch.tensor(1e-6, dtype=torch.float32, device="mlu")))
        ref_windows[:, :frame_length] *= windowing
        process_window_kernel[(num_frames,)](
            windows, tmp, windowing, log_energy,
            num_frames, frame_length, 0.0, 1e-6, False, 0.0, True, True, ldt, ldw,
            BLOCK=256,
        )
        torch.mlu.synchronize()
        results.append(_check(f"process_window_values_{num_frames}x{frame_length}", ref_windows, windows, atol=5e-4, rtol=5e-4))
        results.append(_check(f"process_window_log_{num_frames}x{frame_length}", ref_log, log_energy, atol=5e-4, rtol=5e-4))

    for num_frames, frame_shift, frame_length, padded in ((5, 16, 32, 64), (7, 20, 40, 64)):
        wave_dim = 512
        wave = torch.randn(wave_dim, dtype=torch.float32, device="mlu")
        windows = torch.zeros(num_frames, padded, dtype=torch.float32, device="mlu")
        ref = torch.zeros_like(windows)
        for f in range(num_frames):
            start = f * frame_shift
            ref[f, :frame_length] = wave[start:start + frame_length]
        extract_window(wave, windows, frame_shift, frame_length, padded, frame_length, True, 0, padded)
        torch.mlu.synchronize()
        results.append(_check(f"extract_window_{num_frames}x{frame_length}", ref, windows))

    for num_frames, frame_length, lds in ((8, 80, 96), (17, 160, 192)):
        signal = _make_matrix(num_frames, frame_length, lds)
        got = torch.zeros(num_frames, dtype=torch.float32, device="mlu")
        ref = torch.log((signal[:, :frame_length] ** 2).sum(dim=1))
        dot_log(signal, got, num_frames, frame_length, lds)
        torch.mlu.synchronize()
        results.append(_check(f"dot_log_{num_frames}x{frame_length}", ref, got, atol=5e-4, rtol=5e-4))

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
        reason = "direct MLU spectral cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "cambricon",
        "module": "spectral",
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
