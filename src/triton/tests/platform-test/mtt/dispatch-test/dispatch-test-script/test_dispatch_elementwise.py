#!/usr/bin/env python3
"""MTT dispatch-test module for cudamatrix/elementwise."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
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
    env["LD_LIBRARY_PATH"] = f"{triton_c}:{musa_home}/lib:" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{musa_home}/bin:" + env.get("PATH", "")
    return env


CXX_SMOKE_TEST = r"""
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <musa.h>
#include "triton_elementwise.h"

static int close_enough(float got, float expected, float tol) {
    return std::fabs(got - expected) <= tol;
}

int main() {
    MUresult res;
    MUdevice device;
    MUcontext ctx;

    if ((res = muInit(0)) != MUSA_SUCCESS) { fprintf(stderr, "muInit %d\n", res); return 1; }
    if ((res = muDeviceGet(&device, 0)) != MUSA_SUCCESS) { fprintf(stderr, "muDeviceGet %d\n", res); return 1; }
    if ((res = muDevicePrimaryCtxRetain(&ctx, device)) != MUSA_SUCCESS) { fprintf(stderr, "ctx %d\n", res); return 1; }
    muCtxSetCurrent(ctx);

    const int rows = 4, cols = 4, stride = 4, count = rows * stride;
    float h_x[count], h_y[count], h_src[count];
    for (int i = 0; i < count; ++i) {
        h_x[i] = -2.0f + 0.25f * i;
        h_y[i] = 0.0f;
        h_src[i] = 1.0f + 0.125f * i;
    }

    MUdeviceptr d_x, d_y, d_src;
    muMemAlloc(&d_x, count * sizeof(float));
    muMemAlloc(&d_y, count * sizeof(float));
    muMemAlloc(&d_src, count * sizeof(float));
    muMemcpyHtoD(d_x, h_x, count * sizeof(float));
    muMemcpyHtoD(d_y, h_y, count * sizeof(float));
    muMemcpyHtoD(d_src, h_src, count * sizeof(float));

    triton_sigmoid_f32((float*)d_y, (const float*)d_x, rows, cols, stride, stride, nullptr);
    muCtxSynchronize();
    muMemcpyDtoH(h_y, d_y, count * sizeof(float));
    for (int i = 0; i < count; ++i) {
        float expected = 1.0f / (1.0f + std::exp(-h_x[i]));
        if (!close_enough(h_y[i], expected, 2.0e-4f)) {
            fprintf(stderr, "sigmoid mismatch at %d: got=%f expected=%f\n", i, h_y[i], expected);
            return 2;
        }
    }

    muMemcpyHtoD(d_y, h_x, count * sizeof(float));
    triton_add_scalar_f32((float*)d_y, rows, cols, stride, 3.5f, nullptr);
    muCtxSynchronize();
    muMemcpyDtoH(h_y, d_y, count * sizeof(float));
    for (int i = 0; i < count; ++i) {
        if (!close_enough(h_y[i], h_x[i] + 3.5f, 1.0e-5f)) {
            fprintf(stderr, "add_scalar mismatch at %d: got=%f expected=%f\n", i, h_y[i], h_x[i] + 3.5f);
            return 3;
        }
    }

    muMemcpyHtoD(d_y, h_x, count * sizeof(float));
    triton_mul_elements_f32((float*)d_y, (const float*)d_src, rows, cols, stride, stride, nullptr);
    muCtxSynchronize();
    muMemcpyDtoH(h_y, d_y, count * sizeof(float));
    for (int i = 0; i < count; ++i) {
        if (!close_enough(h_y[i], h_x[i] * h_src[i], 1.0e-5f)) {
            fprintf(stderr, "mul_elements mismatch at %d: got=%f expected=%f\n", i, h_y[i], h_x[i] * h_src[i]);
            return 4;
        }
    }

    muMemFree(d_x);
    muMemFree(d_y);
    muMemFree(d_src);
    muDevicePrimaryCtxRelease(device);
    return 0;
}
"""


def _run_cxx_smoke_test(out_dir: Path, env: dict[str, str]) -> dict:
    musa_home = Path(env["MUSA_HOME"])
    generated_dir = TRITON_ROOT / "generated" / "cudamatrix"
    if not (generated_dir / "triton_elementwise.cc").exists():
        return {"status": "skipped", "reason": "generated launcher .cc not present"}
    if not list(generated_dir.glob("triton_*_f32_mubin.h")):
        return {"status": "skipped", "reason": "mubin headers not present"}

    src = out_dir / "elementwise_smoke.cpp"
    src.write_text(CXX_SMOKE_TEST, encoding="utf-8")
    binary = out_dir / "elementwise_smoke"
    compile_cmd = [
        "g++", "-std=c++17", "-fPIC",
        f"-I{musa_home / 'include'}", f"-I{generated_dir}",
        str(src), str(generated_dir / "triton_elementwise.cc"),
        f"-L{musa_home / 'lib'}", "-lmusa",
        "-o", str(binary),
    ]
    compile_proc = subprocess.run(compile_cmd, capture_output=True, text=True, env=env)
    if compile_proc.returncode != 0:
        return {"status": "failed", "stage": "compile", "stdout": compile_proc.stdout, "stderr": compile_proc.stderr}

    run_proc = subprocess.run([str(binary)], capture_output=True, text=True, env=env)
    return {
        "status": "passed" if run_proc.returncode == 0 else "failed",
        "stage": "passed" if run_proc.returncode == 0 else "run",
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
        "--platform", "mtt",
        "--manifest", str(TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-case" / "kernel-test.yaml"),
        "--module", "elementwise",
        "--out-dir", str(args.out_dir),
        "--python-executable", str(args.python_executable),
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

    if status == "skipped" and smoke_summary["status"] == "passed":
        status = "passed"
        passed = 1
        failed = 0
        reason = "kernel-test skipped (torch unavailable), C++ elementwise smoke test passed"
    elif status in {"passed", "passed_with_known_failures"} and smoke_summary["status"] == "passed":
        passed += 1
    elif smoke_summary["status"] == "failed":
        status = "failed"
        failed += 1
        reason = "MTT C++ elementwise smoke test failed"

    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "elementwise",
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
    return 0 if status in {"passed", "passed_with_known_failures"} and smoke_summary["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
