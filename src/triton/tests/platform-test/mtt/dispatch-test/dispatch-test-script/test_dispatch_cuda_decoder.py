#!/usr/bin/env python3
"""MTT dispatch-test module for cudadecoder/cuda_decoder."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
KERNEL_TEST_SCRIPT = TRITON_ROOT / "tests" / "kernel-test" / "run-kernel-test.py"
KERNEL_TEST_MANIFEST = TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-case" / "kernel-test.yaml"
DEFAULT_PYTHON = Path(sys.executable)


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


def _run_abi_smoke(out_dir: Path, env: dict[str, str], python_executable: Path) -> dict[str, object]:
    artifact = TRITON_ROOT / "generated" / "cudadecoder" / "triton_cuda_decoder.so"
    if not artifact.exists():
        return {"status": "skipped", "reason": "generated cuda_decoder shared library not present", "artifact": str(artifact)}

    smoke_script = out_dir / "cuda_decoder_abi_smoke.py"
    smoke_script.write_text(
        f"""
import ctypes

mu = ctypes.CDLL("libmusa.so")
MUdevice = ctypes.c_int
MUcontext = ctypes.c_void_p
device = MUdevice()
context = MUcontext()
for fn in (mu.muInit,):
    fn.argtypes = [ctypes.c_uint]
    fn.restype = ctypes.c_int
mu.muDeviceGet.argtypes = [ctypes.POINTER(MUdevice), ctypes.c_int]
mu.muDeviceGet.restype = ctypes.c_int
mu.muDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(MUcontext), MUdevice]
mu.muDevicePrimaryCtxRetain.restype = ctypes.c_int
mu.muCtxSetCurrent.argtypes = [MUcontext]
mu.muCtxSetCurrent.restype = ctypes.c_int
mu.muDevicePrimaryCtxRelease.argtypes = [MUdevice]
mu.muDevicePrimaryCtxRelease.restype = ctypes.c_int

def check(code, what):
    if code != 0:
        raise RuntimeError(f"{{what}} failed: {{code}}")

check(mu.muInit(0), "muInit")
check(mu.muDeviceGet(ctypes.byref(device), 0), "muDeviceGet")
check(mu.muDevicePrimaryCtxRetain(ctypes.byref(context), device), "muDevicePrimaryCtxRetain")
check(mu.muCtxSetCurrent(context), "muCtxSetCurrent")

lib = ctypes.CDLL({str(artifact)!r})
for name in (
    "triton_decoder_init_hashmap_init",
    "triton_decoder_initialize_initial_lane_init",
    "triton_decoder_clear_hashmap_init",
):
    fn = getattr(lib, name)
    fn.argtypes = []
    fn.restype = None
    fn()
check(mu.muDevicePrimaryCtxRelease(device), "muDevicePrimaryCtxRelease")
print("cuda_decoder ABI init smoke passed")
""",
        encoding="utf-8",
    )
    proc = subprocess.run([str(python_executable), str(smoke_script)], capture_output=True, text=True, env=env)
    return {
        "status": "passed" if proc.returncode == 0 else "failed",
        "artifact": str(artifact),
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "case_count": 3,
        "passed_count": 3 if proc.returncode == 0 else 0,
        "failed_count": 0 if proc.returncode == 0 else 1,
    }


def _dependency_scan(out_dir: Path) -> dict[str, object]:
    artifact = TRITON_ROOT / "generated" / "cudadecoder" / "triton_cuda_decoder.so"
    if not artifact.exists():
        return {"status": "skipped", "reason": "artifact missing", "artifact": str(artifact)}

    ldd = subprocess.run(["ldd", str(artifact)], capture_output=True, text=True, check=False)
    strings = subprocess.run(["strings", str(artifact)], capture_output=True, text=True, check=False)
    (out_dir / "ldd-triton_cuda_decoder.txt").write_text(ldd.stdout + ldd.stderr, encoding="utf-8")
    (out_dir / "strings-vendor-scan.txt").write_text(strings.stdout, encoding="utf-8", errors="ignore")
    haystack = (ldd.stdout + "\n" + strings.stdout).lower()
    forbidden = [needle for needle in ("libcuda", "libcudart", "libcublas", "libcusolver", "libcusparse") if needle in haystack]
    has_musa = "libmusa" in haystack or "musa" in haystack
    status = "passed" if ldd.returncode == 0 and has_musa and not forbidden else "failed"
    return {
        "status": status,
        "artifact": str(artifact),
        "ldd_path": str(out_dir / "ldd-triton_cuda_decoder.txt"),
        "strings_scan_path": str(out_dir / "strings-vendor-scan.txt"),
        "ldd_returncode": ldd.returncode,
        "has_musa_runtime": has_musa,
        "forbidden_vendor_refs": forbidden,
        "dependency_verdict": "clean-mtt-runtime" if status == "passed" else "needs-review",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--python-executable", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--profile-on", action="store_true")
    parser.add_argument("--profile-tool", default=None)
    args = parser.parse_args(argv)

    command = [
        str(args.python_executable),
        str(KERNEL_TEST_SCRIPT),
        "--platform",
        "mtt",
        "--manifest",
        str(KERNEL_TEST_MANIFEST),
        "--module",
        "cuda_decoder",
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

    if completed.returncode == 0:
        abi_smoke = _run_abi_smoke(args.out_dir, env, args.python_executable)
        dependency = _dependency_scan(args.out_dir)
    else:
        abi_smoke = {"status": "skipped", "reason": "kernel-test failed", "passed_count": 0, "failed_count": 1}
        dependency = {"status": "skipped", "reason": "kernel-test failed", "dependency_verdict": "unavailable"}

    (args.out_dir / "direct-musa-summary.json").write_text(
        json.dumps({"abi_smoke": abi_smoke, "dependency": dependency}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    kernel_summaries = sorted(args.out_dir.rglob("kernel-summary.json"))
    summary_path = kernel_summaries[-1] if kernel_summaries else args.out_dir / "kernel-summary.json"
    status = "failed"
    passed = 0
    failed = 1
    reason = f"kernel-test exited {completed.returncode}"
    if completed.returncode == 0 and kernel_summaries:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        run = summary.get("run", {})
        totals = run.get("totals", {})
        status = run.get("overall_status", "unknown")
        passed = int(totals.get("passed", 0) or totals.get("passed_count", 0) or 0)
        failed = int(totals.get("failed", 0) or totals.get("failed_count", 0) or 0)
        reason = "kernel-test summary available"
    if status in {"passed", "passed_with_known_failures"} and (
        abi_smoke.get("status") != "passed" or dependency.get("status") != "passed"
    ):
        status = "failed"
        failed += int(abi_smoke.get("failed_count", 1) or 1)
        reason = "direct MTT cuda_decoder ABI/dependency smoke failed"

    profile = {
        "requested": bool(args.profile_on),
        "tool": args.profile_tool or "",
        "status": "unsupported" if args.profile_on else "not-requested",
        "reason": "MTT command-line kernel profiler wrapper is not registered; dependency scan recorded instead.",
    }
    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "cuda_decoder",
        "status": status,
        "reason": reason,
        "returncode": completed.returncode,
        "passed": passed,
        "failed": failed,
        "summary": str(summary_path) if summary_path.exists() else "",
        "direct_musa_summary": str(args.out_dir / "direct-musa-summary.json"),
        "direct_musa": {"abi_smoke": abi_smoke, "dependency": dependency},
        "profile": profile,
        "command": " ".join(command),
    }
    (args.out_dir / "dispatch-module-summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if status in {"passed", "passed_with_known_failures"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
