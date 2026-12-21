#!/usr/bin/env python3
"""Dispatch-test case for cudadecoder/cuda_decoder on Ascend NPU."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch_npu  # noqa: F401


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
KERNEL_TEST_SCRIPT_ROOT = TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-script"
KERNEL_TEST = TRITON_ROOT / "tests" / "kernel-test" / "run-kernel-test.py"
KERNEL_TEST_MANIFEST = TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-case" / "kernel-test.yaml"
CUDA_BASELINE = TRITON_ROOT / "tests" / "kernel-test" / "cuda-baseline" / "cuda_decoder_cuda"
RESULT_ROOT = TRITON_ROOT / "tests" / "platform-test" / "ascend" / "dispatch-test" / "dispatch-test-result"
PRIMARY_SO = TRITON_ROOT / "generated" / "cudadecoder" / "triton_cuda_decoder.so"
AOT_MANIFEST = TRITON_ROOT / "generated" / "cudadecoder" / "triton_cuda_decoder_npu_rt.json"

EXPECTED_SYMBOLS = {
    "triton_decoder_init_hashmap",
    "triton_decoder_initialize_initial_lane",
    "triton_decoder_init_decoding_on_device",
    "triton_decoder_load_channels_state_in_lanes",
    "triton_decoder_save_channels_state_from_lanes",
    "triton_decoder_compute_lane_offsets",
    "triton_decoder_concatenate_lanes_data",
    "triton_decoder_get_best_cost_step1",
    "triton_decoder_get_best_cost_step2",
    "triton_decoder_get_best_cost_step3",
    "triton_decoder_compute_costs_histogram",
    "triton_decoder_update_beam_using_histogram",
    "triton_decoder_reset_for_frame_and_estimate_cutoff",
    "triton_decoder_post_expand",
    "triton_decoder_post_contract_and_preprocess",
    "triton_decoder_nonemitting_preprocess_and_contract",
    "triton_decoder_expand_arcs",
    "triton_decoder_fill_hashmap_with_main_q",
    "triton_decoder_emitting_preprocess_step1",
    "triton_decoder_emitting_preprocess_step2",
    "triton_decoder_emitting_preprocess_step3",
    "triton_decoder_emitting_preprocess_step4",
    "triton_decoder_clear_hashmap",
}


def _prepend(env: dict[str, str], key: str, values: list[str]) -> None:
    existing = [item for item in env.get(key, "").split(":") if item]
    merged: list[str] = []
    seen: set[str] = set()
    for item in values + existing:
        if item in seen:
            continue
        seen.add(item)
        merged.append(item)
    env[key] = ":".join(merged)


def _env() -> dict[str, str]:
    env = os.environ.copy()
    cann_root = Path("/usr/local/Ascend/cann-8.5.0")
    env["ASCEND_HOME_PATH"] = str(cann_root)
    env["ASCEND_TOOLKIT_HOME"] = str(cann_root)
    env["ASCEND_OPP_PATH"] = str(cann_root / "opp")
    env["TRITON_ASCEND_ARCH"] = env.get("TRITON_ASCEND_ARCH", "Ascend910B3")
    env["PYTHONNOUSERSITE"] = "1"
    env["KALDI_NPU_ROOT"] = str(REPO_ROOT / "src")
    _prepend(
        env,
        "PATH",
        [
            str(cann_root / "aarch64-linux" / "bin"),
            str(cann_root / "bin"),
            str(cann_root / "tools" / "bishengir" / "bin"),
        ],
    )
    _prepend(
        env,
        "LD_LIBRARY_PATH",
        [
            str(cann_root / "lib64"),
            str(cann_root / "lib64" / "plugin" / "opskernel"),
            str(cann_root / "lib64" / "plugin" / "nnengine"),
            "/usr/local/Ascend/driver/lib64",
            "/usr/local/Ascend/driver/lib64/common",
            "/usr/local/Ascend/driver/lib64/driver",
        ],
    )
    _prepend(env, "PYTHONPATH", [str(KERNEL_TEST_SCRIPT_ROOT), str(TRITON_ROOT)])
    return env


def _run_kernel_test(out_dir: Path, python_executable: Path, force_rebuild: bool) -> tuple[subprocess.CompletedProcess[str], Path | None]:
    command = [
        str(python_executable),
        str(KERNEL_TEST),
        "--platform",
        "ascend",
        "--manifest",
        str(KERNEL_TEST_MANIFEST),
        "--module",
        "cuda_decoder",
        "--out-dir",
        str(out_dir / "kernel-test"),
        "--python-executable",
        str(python_executable),
    ]
    if force_rebuild:
        command.append("--force-rebuild")
    completed = subprocess.run(command, cwd=REPO_ROOT, env=_env(), text=True, capture_output=True, check=False)
    (out_dir / "kernel-test-stdout.log").write_text(completed.stdout, encoding="utf-8")
    (out_dir / "kernel-test-stderr.log").write_text(completed.stderr, encoding="utf-8")
    print(completed.stdout, end="")
    print(completed.stderr, end="", file=sys.stderr)
    summaries = sorted((out_dir / "kernel-test").rglob("kernel-summary.json"))
    return completed, summaries[-1] if summaries else None


def _run_direct_npu_replay() -> dict[str, object]:
    if str(KERNEL_TEST_SCRIPT_ROOT) not in sys.path:
        sys.path.insert(0, str(KERNEL_TEST_SCRIPT_ROOT))
    from baseline_compare.cuda_decoder import replay_triton_against_baseline  # noqa: E402
    from operators import cuda_decoder as cuda_decoder_ops  # noqa: E402

    # AOT coverage is validated by compile_npu_rt.py (3-layer npu_rt). The direct replay
    # should exercise shared kernels where the Ascend backend supports them.
    return replay_triton_against_baseline(CUDA_BASELINE, backend="triton", runtime_device="npu") | {
        "reference_fallback_ops": sorted(cuda_decoder_ops._REFERENCE_FALLBACK_OPS_BY_DEVICE.get("npu", ())),
    }


def _check_artifacts(out_dir: Path) -> dict[str, object]:
    checks: list[dict[str, object]] = []
    manifest_payload = {}
    if AOT_MANIFEST.exists():
        manifest_payload = json.loads(AOT_MANIFEST.read_text(encoding="utf-8"))
    kernels = manifest_payload.get("kernels", {}) if isinstance(manifest_payload, dict) else {}
    checks.append({"name": "aot_manifest_exists", "passed": AOT_MANIFEST.exists(), "detail": str(AOT_MANIFEST)})
    checks.append({"name": "aot_kernel_count_29", "passed": len(kernels) == 29, "detail": f"count={len(kernels)}"})
    checks.append({"name": "primary_so_exists", "passed": PRIMARY_SO.exists(), "detail": str(PRIMARY_SO)})

    exported: set[str] = set()
    if PRIMARY_SO.exists():
        nm = subprocess.run(["nm", "-D", "--defined-only", str(PRIMARY_SO)], text=True, capture_output=True, check=False)
        (out_dir / "triton_cuda_decoder_nm.txt").write_text(nm.stdout + nm.stderr, encoding="utf-8")
        for line in nm.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 3:
                exported.add(parts[-1])
    missing = sorted(EXPECTED_SYMBOLS - exported)
    checks.append({"name": "primary_symbols", "passed": not missing, "detail": {"missing": missing, "count": len(exported & EXPECTED_SYMBOLS)}})
    return {
        "status": "passed" if all(item["passed"] for item in checks) else "failed",
        "checks": checks,
        "expected_symbol_count": len(EXPECTED_SYMBOLS),
    }


def _kernel_totals(summary_path: Path | None) -> tuple[str, int, int]:
    if summary_path is None or not summary_path.exists():
        return "missing", 0, 1
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    run = summary.get("run", {})
    totals = run.get("totals", {})
    status = str(run.get("overall_status", "unknown"))
    passed = int(totals.get("passed", 0) or totals.get("case_passed", 0) or (1 if status == "passed" else 0))
    failed = int(totals.get("failed", 0) or totals.get("case_failed", 0) or 0)
    return status, passed, failed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--python-executable", type=Path, default=Path(sys.executable))
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args(argv)

    if torch.npu.device_count() == 0:
        print("ERROR: NPU not available.")
        return 1

    out_dir = args.out_dir or (RESULT_ROOT / f"cuda_decoder-{datetime.now().strftime('%Y%m%dT%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)

    kernel_completed, kernel_summary_path = _run_kernel_test(out_dir, args.python_executable, args.force_rebuild)
    kernel_status, kernel_passed, kernel_failed = _kernel_totals(kernel_summary_path)

    if kernel_completed.returncode == 0:
        direct_summary = _run_direct_npu_replay()
    else:
        direct_summary = {
            "status": "skipped",
            "passed_count": 0,
            "failed_count": 1,
            "case_count": 0,
            "reason": "kernel-test failed",
        }
    direct_path = out_dir / "direct-npu-summary.json"
    direct_path.write_text(json.dumps(direct_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    artifact_summary = _check_artifacts(out_dir)
    artifact_path = out_dir / "artifact-summary.json"
    artifact_path.write_text(json.dumps(artifact_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    direct_failed = 0 if direct_summary.get("status") == "passed" else int(direct_summary.get("failed_count", 1))
    artifact_failed = 0 if artifact_summary["status"] == "passed" else 1
    passed = kernel_passed + int(direct_summary.get("passed_count", 0)) + sum(1 for item in artifact_summary["checks"] if item["passed"])
    failed = kernel_failed + direct_failed + artifact_failed
    status = "passed" if kernel_completed.returncode == 0 and failed == 0 else "failed"

    result = {
        "schema_version": "1.0",
        "platform": "ascend",
        "module": "cuda_decoder",
        "status": status,
        "kernel_test": {
            "returncode": kernel_completed.returncode,
            "status": kernel_status,
            "passed": kernel_passed,
            "failed": kernel_failed,
            "summary": str(kernel_summary_path) if kernel_summary_path else "",
        },
        "direct_npu": direct_summary,
        "direct_npu_summary": str(direct_path),
        "artifact_summary": str(artifact_path),
        "stdout": str(out_dir / "kernel-test-stdout.log"),
        "stderr": str(out_dir / "kernel-test-stderr.log"),
    }
    (out_dir / "dispatch-module-summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\nResults: {passed}/{passed + failed} passed, {failed} failed")
    print(f"dispatch_summary={out_dir / 'dispatch-module-summary.json'}")
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
