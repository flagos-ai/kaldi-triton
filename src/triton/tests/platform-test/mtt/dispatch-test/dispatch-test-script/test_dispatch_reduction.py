#!/usr/bin/env python3
"""MTT dispatch-test module for cudamatrix/reduction."""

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
#include <limits>
#include <musa.h>
#include "triton_reduction.h"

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

    const int rows = 3, cols = 4, stride = 4;
    const int count = rows * stride;
    float h_mat[count] = {
        1.0f, 2.0f, 3.0f, 4.0f,
        5.0f, 6.0f, 7.0f, 8.0f,
        -1.0f, 0.5f, 2.5f, 4.5f,
    };
    float h_out_rows[rows] = {0.0f, 1.0f, -2.0f};
    float h_out_cols[cols] = {0.5f, -1.0f, 2.0f, 4.0f};
    float h_vec[8] = {1.0f, -3.0f, 2.5f, 4.0f, -2.0f, 8.0f, 0.0f, 1.5f};

    MUdeviceptr d_mat, d_rows, d_cols, d_vec, d_scalar;
    muMemAlloc(&d_mat, count * sizeof(float));
    muMemAlloc(&d_rows, rows * sizeof(float));
    muMemAlloc(&d_cols, cols * sizeof(float));
    muMemAlloc(&d_vec, 8 * sizeof(float));
    muMemAlloc(&d_scalar, sizeof(float));

    muMemcpyHtoD(d_mat, h_mat, count * sizeof(float));
    triton_sum_mat_cols_f32((float*)d_rows, (const float*)d_mat, rows, cols, stride, nullptr);
    muCtxSynchronize();
    muMemcpyDtoH(h_out_rows, d_rows, rows * sizeof(float));
    const float expected_sum_rows[rows] = {10.0f, 26.0f, 6.5f};
    for (int i = 0; i < rows; ++i) {
        if (!close_enough(h_out_rows[i], expected_sum_rows[i], 1.0e-5f)) {
            fprintf(stderr, "sum_mat_cols mismatch at %d: got=%f expected=%f\n", i, h_out_rows[i], expected_sum_rows[i]);
            return 2;
        }
    }

    muMemcpyHtoD(d_cols, h_out_cols, cols * sizeof(float));
    triton_add_row_sum_mat_f32((float*)d_cols, (const float*)d_mat, 0.5f, 0.25f, rows, cols, stride, nullptr);
    muCtxSynchronize();
    muMemcpyDtoH(h_out_cols, d_cols, cols * sizeof(float));
    const float expected_cols[cols] = {
        0.5f * (1.0f + 5.0f - 1.0f) + 0.25f * 0.5f,
        0.5f * (2.0f + 6.0f + 0.5f) + 0.25f * -1.0f,
        0.5f * (3.0f + 7.0f + 2.5f) + 0.25f * 2.0f,
        0.5f * (4.0f + 8.0f + 4.5f) + 0.25f * 4.0f,
    };
    for (int i = 0; i < cols; ++i) {
        if (!close_enough(h_out_cols[i], expected_cols[i], 1.0e-5f)) {
            fprintf(stderr, "add_row_sum_mat mismatch at %d: got=%f expected=%f\n", i, h_out_cols[i], expected_cols[i]);
            return 3;
        }
    }

    const float init_scalar = 0.0f;
    muMemcpyHtoD(d_vec, h_vec, 8 * sizeof(float));
    muMemcpyHtoD(d_scalar, &init_scalar, sizeof(float));
    triton_vec_sum_f32((float*)d_scalar, (const float*)d_vec, 8, nullptr);
    muCtxSynchronize();
    float got_scalar = 0.0f;
    muMemcpyDtoH(&got_scalar, d_scalar, sizeof(float));
    const float expected_scalar = 12.0f;
    if (!close_enough(got_scalar, expected_scalar, 1.0e-5f)) {
        fprintf(stderr, "vec_sum mismatch: got=%f expected=%f\n", got_scalar, expected_scalar);
        return 4;
    }

    const float init_min = std::numeric_limits<float>::infinity();
    muMemcpyHtoD(d_scalar, &init_min, sizeof(float));
    triton_vec_min_f32((float*)d_scalar, (const float*)d_vec, 8, nullptr);
    muCtxSynchronize();
    muMemcpyDtoH(&got_scalar, d_scalar, sizeof(float));
    if (!close_enough(got_scalar, -3.0f, 1.0e-5f)) {
        fprintf(stderr, "vec_min mismatch: got=%f expected=-3.0\n", got_scalar);
        return 5;
    }

    const float init_max = -std::numeric_limits<float>::infinity();
    muMemcpyHtoD(d_scalar, &init_max, sizeof(float));
    triton_vec_max_f32((float*)d_scalar, (const float*)d_vec, 8, nullptr);
    muCtxSynchronize();
    muMemcpyDtoH(&got_scalar, d_scalar, sizeof(float));
    if (!close_enough(got_scalar, 8.0f, 1.0e-5f)) {
        fprintf(stderr, "vec_max mismatch: got=%f expected=8.0\n", got_scalar);
        return 6;
    }

    muMemFree(d_mat);
    muMemFree(d_rows);
    muMemFree(d_cols);
    muMemFree(d_vec);
    muMemFree(d_scalar);
    muDevicePrimaryCtxRelease(device);
    return 0;
}
"""


def _run_cxx_smoke_test(out_dir: Path, env: dict[str, str]) -> dict:
    musa_home = Path(env["MUSA_HOME"])
    generated_dir = TRITON_ROOT / "generated" / "cudamatrix"
    if not (generated_dir / "triton_reduction.cc").exists():
        return {"status": "skipped", "reason": "generated launcher .cc not present"}
    if not list(generated_dir.glob("triton_*mat_cols*_mubin.h")):
        return {"status": "skipped", "reason": "reduction mubin headers not present"}

    src = out_dir / "reduction_smoke.cpp"
    src.write_text(CXX_SMOKE_TEST, encoding="utf-8")
    binary = out_dir / "reduction_smoke"
    compile_cmd = [
        "g++", "-std=c++17", "-fPIC",
        f"-I{musa_home / 'include'}", f"-I{generated_dir}",
        str(src), str(generated_dir / "triton_reduction.cc"),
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
        "--module", "reduction",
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
        reason = "kernel-test skipped, C++ reduction smoke test passed"
    elif status in {"passed", "passed_with_known_failures"} and smoke_summary["status"] == "passed":
        passed += 1
    elif smoke_summary["status"] == "failed":
        status = "failed"
        failed += 1
        reason = "MTT C++ reduction smoke test failed"

    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "reduction",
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
