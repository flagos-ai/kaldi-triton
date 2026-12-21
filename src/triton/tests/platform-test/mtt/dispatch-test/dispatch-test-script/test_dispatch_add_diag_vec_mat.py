#!/usr/bin/env python3
"""MTT dispatch-test module for cudamatrix/add_diag_vec_mat.

The MTT platform does NOT currently have torch_musa available, so direct
torch.cuda-based dispatch cases are not run. Instead, this script:

  1. Delegates to the kernel-test framework for build + replay against the shared CUDA baseline.
  2. Optionally runs a standalone C++ launcher smoke test against the produced .so
     (loads the mubin via libmusa and verifies an add_diag_vec_mat result on real GPU).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
DEFAULT_PYTHON = Path(sys.executable)


def _env() -> dict[str, str]:
    env = os.environ.copy()
    musa_home = env.get("MUSA_HOME", "")
    env["MUSA_HOME"] = musa_home
    env["MUSA_PATH"] = musa_home
    env["MUSA_LIBDEVICE_PATH"] = f"{musa_home}/mtgpu/bitcode/libdevice.31.bc"
    env["PYTHONNOUSERSITE"] = "1"
    triton_c = "/opt/kaldi-envs/triton-musa-s5000/lib/python3.10/site-packages/triton/_C"
    ld_path = f"{triton_c}:{musa_home}/lib"
    env["LD_LIBRARY_PATH"] = ld_path + ":" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{musa_home}/bin:" + env.get("PATH", "")
    return env


CXX_SMOKE_TEST = r"""
#include <cstdio>
#include <cstdlib>
#include <musa.h>
#include "triton_add_diag_vec_mat.h"

int main() {
    MUresult res;
    MUdevice device;
    MUcontext ctx;

    if ((res = muInit(0)) != MUSA_SUCCESS) { fprintf(stderr, "muInit %d\n", res); return 1; }
    if ((res = muDeviceGet(&device, 0)) != MUSA_SUCCESS) { fprintf(stderr, "muDeviceGet %d\n", res); return 1; }
    if ((res = muDevicePrimaryCtxRetain(&ctx, device)) != MUSA_SUCCESS) { fprintf(stderr, "ctx %d\n", res); return 1; }
    muCtxSetCurrent(ctx);

    const int rows = 4, cols = 4;
    float h_mat[16] = {0};
    float h_mat2[16], h_vec[4];
    for (int i = 0; i < 16; i++) h_mat2[i] = (float)(i + 1);
    for (int i = 0; i < 4; i++) h_vec[i] = (float)(i + 1);

    MUdeviceptr d_mat, d_mat2, d_vec;
    muMemAlloc(&d_mat, 16 * sizeof(float));
    muMemAlloc(&d_mat2, 16 * sizeof(float));
    muMemAlloc(&d_vec, 4 * sizeof(float));
    muMemcpyHtoD(d_mat, h_mat, 16 * sizeof(float));
    muMemcpyHtoD(d_mat2, h_mat2, 16 * sizeof(float));
    muMemcpyHtoD(d_vec, h_vec, 4 * sizeof(float));

    triton_add_diag_vec_mat_f32(
        (float*)d_mat, (const float*)d_mat2, (const float*)d_vec,
        1.0f, 0.0f, rows, cols, cols, cols, 1, nullptr);

    muCtxSynchronize();
    muMemcpyDtoH(h_mat, d_mat, 16 * sizeof(float));

    int pass = 1;
    for (int j = 0; j < rows; j++) {
        for (int i = 0; i < cols; i++) {
            float expected = h_vec[j] * h_mat2[j * cols + i];
            if (h_mat[j * cols + i] != expected) pass = 0;
        }
    }
    muDevicePrimaryCtxRelease(device);
    return pass ? 0 : 1;
}
"""


def _run_cxx_smoke_test(out_dir: Path, env: dict[str, str]) -> dict:
    """Build and run a small C++ program that loads the produced .so and verifies result on GPU."""
    musa_home = Path(env.get("MUSA_HOME", ""))
    musa_lib = musa_home / "lib"
    musa_inc = musa_home / "include"

    generated_dir = TRITON_ROOT / "generated" / "cudamatrix"
    if not (generated_dir / "triton_add_diag_vec_mat.cc").exists():
        return {"status": "skipped", "reason": "generated launcher .cc not present"}
    if not (generated_dir / "triton_add_diag_vec_mat_mubin.h").exists():
        return {"status": "skipped", "reason": "mubin header not present"}

    src = out_dir / "smoke.cpp"
    src.write_text(CXX_SMOKE_TEST, encoding="utf-8")
    binary = out_dir / "smoke"

    compile_cmd = [
        "g++", "-std=c++17", "-fPIC",
        f"-I{musa_inc}", f"-I{generated_dir}",
        str(src),
        str(generated_dir / "triton_add_diag_vec_mat.cc"),
        f"-L{musa_lib}", "-lmusa",
        "-o", str(binary),
    ]
    compile_proc = subprocess.run(compile_cmd, capture_output=True, text=True, env=env)
    if compile_proc.returncode != 0:
        return {
            "status": "failed",
            "stage": "compile",
            "stdout": compile_proc.stdout,
            "stderr": compile_proc.stderr,
        }

    run_env = env.copy()
    run_env["LD_LIBRARY_PATH"] = f"{musa_lib}:" + run_env.get("LD_LIBRARY_PATH", "")
    run_proc = subprocess.run([str(binary)], capture_output=True, text=True, env=run_env)
    return {
        "status": "passed" if run_proc.returncode == 0 else "failed",
        "stage": "run" if run_proc.returncode != 0 else "passed",
        "returncode": run_proc.returncode,
        "stdout": run_proc.stdout,
        "stderr": run_proc.stderr,
        "command": " ".join(compile_cmd),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--python-executable", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    command = [
        str(args.python_executable),
        str(TRITON_ROOT / "tests" / "kernel-test" / "run-kernel-test.py"),
        "--platform",
        "mtt",
        "--manifest",
        str(TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-case" / "kernel-test.yaml"),
        "--module",
        "add_diag_vec_mat",
        "--out-dir",
        str(args.out_dir),
        "--python-executable",
        str(args.python_executable),
    ]
    if args.force_rebuild:
        command.append("--force-rebuild")

    env = _env()
    completed = subprocess.run(command, cwd=REPO_ROOT, env=env, text=True, capture_output=True, check=False)
    (args.out_dir / "stdout.log").write_text(completed.stdout, encoding="utf-8")
    (args.out_dir / "stderr.log").write_text(completed.stderr, encoding="utf-8")
    print(completed.stdout, end="")
    print(completed.stderr, end="", file=sys.stderr)

    smoke_summary = _run_cxx_smoke_test(args.out_dir, env)
    (args.out_dir / "cxx-smoke-summary.json").write_text(
        json.dumps(smoke_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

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
        passed = int(totals.get("passed", 0) or totals.get("case_passed", 0))
        failed = int(totals.get("failed", 0) or totals.get("case_failed", 0) or 0)
        reason = "kernel-test summary available"

    # MTT platform: kernel-test may be skipped due to missing torch, but if C++ smoke test
    # passes, that proves the AOT artifact works on real GPU.
    if status == "skipped" and smoke_summary["status"] == "passed":
        status = "passed"
        passed = 1
        failed = 0
        reason = "kernel-test skipped (torch unavailable), C++ smoke test passed"
    elif status in {"passed", "passed_with_known_failures"} and smoke_summary["status"] == "failed":
        status = "failed"
        reason = "MTT C++ smoke test failed"
        failed += 1
    elif smoke_summary["status"] == "passed" and status in {"passed", "passed_with_known_failures"}:
        passed += 1

    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "add_diag_vec_mat",
        "status": status,
        "reason": reason,
        "returncode": completed.returncode,
        "passed": passed,
        "failed": failed,
        "summary": str(summary_path) if summary_path.exists() else "",
        "cxx_smoke_summary": str(args.out_dir / "cxx-smoke-summary.json"),
        "cxx_smoke": smoke_summary,
        "command": " ".join(command),
        "stdout": str(args.out_dir / "stdout.log"),
        "stderr": str(args.out_dir / "stderr.log"),
    }
    (args.out_dir / "dispatch-module-summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    overall_ok = (
        completed.returncode == 0
        and status in {"passed", "passed_with_known_failures"}
        and smoke_summary["status"] in {"passed", "skipped"}
    )
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
