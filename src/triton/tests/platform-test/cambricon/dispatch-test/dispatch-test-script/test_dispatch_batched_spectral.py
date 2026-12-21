#!/usr/bin/env python3
"""Cambricon dispatch-test module for cudafeat/batched_spectral."""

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

sys.path.insert(0, str(TRITON_ROOT))
from kernels.cudafeat.batched_spectral import (  # noqa: E402
    batched_apply_lifter_and_floor_energy,
    batched_dot_log,
    batched_extract_window,
    batched_mel_banks_compute,
    batched_power_spectrum,
    batched_process_window,
    batched_update_stash,
)


def _env() -> dict[str, str]:
    env = os.environ.copy()
    neuware_home = env.get("NEUWARE_HOME", "/usr/local/neuware")
    env["NEUWARE_HOME"] = neuware_home
    env["PYTHONNOUSERSITE"] = "1"
    env["LD_LIBRARY_PATH"] = f"{neuware_home}/lib64:" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{neuware_home}/bin:" + env.get("PATH", "")
    return env


def _make_lanes(num_lanes: int, num_chunk_samples: int, num_chunk_frames: int) -> torch.Tensor:
    lanes = torch.zeros(num_lanes * 7, dtype=torch.int32, device="mlu")
    for lane in range(num_lanes):
        base = lane * 7
        lanes[base + 0] = lane
        lanes[base + 1] = num_chunk_samples
        lanes[base + 2] = 0
        lanes[base + 3] = num_chunk_frames
        lanes[base + 4] = 0
        lanes[base + 5] = 1
        lanes[base + 6] = 1
    return lanes


def _case(name: str, fn) -> dict[str, object]:
    try:
        fn()
        torch.mlu.synchronize()
        return {"name": name, "passed": True}
    except Exception as exc:  # noqa: BLE001 - test summary should preserve failure text.
        return {"name": name, "passed": False, "error": str(exc)}


def _run_direct_mlu_cases() -> dict[str, object]:
    results: list[dict[str, object]] = []

    def power() -> None:
        row_length = 64
        ldi = row_length + 2
        ldo = row_length // 2 + 1
        x = torch.randn(3, ldi, dtype=torch.float32, device="mlu")
        y = torch.zeros(3, ldo, dtype=torch.float32, device="mlu")
        batched_power_spectrum(x, y, row_length, ldi, ldo, use_power=True)

    def update_stash() -> None:
        lanes = _make_lanes(2, 96, 2)
        wave = torch.randn(2, 128, dtype=torch.float32, device="mlu")
        stash = torch.zeros(2, 32, dtype=torch.float32, device="mlu")
        batched_update_stash(lanes, 2, wave, 128, stash, 32, 32)

    def dot_log() -> None:
        frames = torch.randn(6, 80, dtype=torch.float32, device="mlu")
        energy = torch.zeros(2, 3, dtype=torch.float32, device="mlu")
        batched_dot_log(frames, energy, 3, 2, 80, 80, 3)

    def apply_lifter() -> None:
        lanes = _make_lanes(2, 160, 3)
        features = torch.randn(6, 13, dtype=torch.float32, device="mlu")
        lifter = torch.ones(13, dtype=torch.float32, device="mlu")
        energy = torch.ones(2, 3, dtype=torch.float32, device="mlu")
        batched_apply_lifter_and_floor_energy(
            lanes, 2, 3, features, lifter, energy, 13,
            cepstral_lifter=22.0, energy_floor=1e-5, ldl=3, ldf=13, use_energy=True,
        )

    def mel_banks() -> None:
        lanes = _make_lanes(2, 160, 3)
        feats = torch.rand(6, 16, dtype=torch.float32, device="mlu")
        mels = torch.zeros(6, 2, dtype=torch.float32, device="mlu")
        offsets = torch.tensor([0, 8], dtype=torch.int32, device="mlu")
        sizes = torch.tensor([8, 8], dtype=torch.int32, device="mlu")
        vecs = torch.rand(16, dtype=torch.float32, device="mlu")
        vec_offsets = torch.tensor([0, 8], dtype=torch.int32, device="mlu")
        batched_mel_banks_compute(lanes, 2, 3, feats, mels, offsets, sizes, vecs, vec_offsets, 2, 1e-5, 16, 2, True)

    def process_window() -> None:
        lanes = _make_lanes(2, 160, 2)
        frame_length = 64
        windows = torch.randn(4, frame_length, dtype=torch.float32, device="mlu")
        tmp = torch.randn(4, frame_length, dtype=torch.float32, device="mlu")
        windowing = torch.hann_window(frame_length, dtype=torch.float32, device="mlu")
        energy = torch.zeros(2, 2, dtype=torch.float32, device="mlu")
        batched_process_window(
            lanes, 2, 2, windows, tmp, windowing, energy,
            frame_length=frame_length, dither=0.0, energy_floor=1e-5,
            preemph_coeff=0.97, remove_dc_offset=True, need_raw_log_energy=True,
            lde=2, ldt=frame_length, ldw=frame_length,
        )

    def extract_window() -> None:
        lanes = _make_lanes(2, 320, 2)
        wave = torch.randn(2, 512, dtype=torch.float32, device="mlu")
        windows = torch.zeros(4, 128, dtype=torch.float32, device="mlu")
        stash = torch.zeros(2, 64, dtype=torch.float32, device="mlu")
        batched_extract_window(lanes, 2, 2, 80, 128, 128, 128, True, wave, 512, windows, 128, stash, 64, 64)

    for name, fn in (
        ("power_spectrum", power),
        ("update_stash", update_stash),
        ("dot_log", dot_log),
        ("apply_lifter", apply_lifter),
        ("mel_banks", mel_banks),
        ("process_window", process_window),
        ("extract_window", extract_window),
    ):
        results.append(_case(name, fn))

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
        "batched_spectral",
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
        reason = "direct MLU batched_spectral cases failed"
        failed += int(direct_summary.get("failed", 1))

    result = {
        "schema_version": "1.0",
        "platform": "cambricon",
        "module": "batched_spectral",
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
