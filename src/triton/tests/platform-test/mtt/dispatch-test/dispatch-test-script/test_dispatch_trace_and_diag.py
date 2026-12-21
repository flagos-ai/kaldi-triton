#!/usr/bin/env python3
"""MTT dispatch-test module for cudamatrix/trace_and_diag."""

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
    return env


CXX_SMOKE_TEST = r"""
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <musa.h>
#include "triton_trace_diag.h"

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

    const int rows = 3;
    const int cols = 4;
    const int stride = 4;
    const int packed_dim = 4;
    const int packed_size = packed_dim * (packed_dim + 1) / 2;
    float h_a[rows * stride] = {
        1.0f, 2.0f, 3.0f, 4.0f,
        5.0f, 6.0f, 7.0f, 8.0f,
        9.0f, 1.0f, 2.0f, 3.0f,
    };
    float h_b_trans[rows * stride] = {
        0.5f, 1.0f, 1.5f, 2.0f,
        2.5f, 3.0f, 3.5f, 4.0f,
        4.5f, 5.0f, 5.5f, 6.0f,
    };
    float h_b_mat[cols * rows] = {
        0.5f, 2.5f, 4.5f,
        1.0f, 3.0f, 5.0f,
        1.5f, 3.5f, 5.5f,
        2.0f, 4.0f, 6.0f,
    };
    float h_v[rows] = {0.1f, -0.2f, 0.3f};
    float h_packed[packed_size] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f};
    float h_trace = 0.0f;
    float h_out_v[rows] = {0.0f};
    float h_diag[rows * stride] = {0.0f};
    float h_diag_copy[packed_dim] = {0.0f};

    MUdeviceptr d_trace, d_a, d_b_trans, d_b_mat, d_v, d_diag, d_packed, d_diag_copy;
    muMemAlloc(&d_trace, sizeof(float));
    muMemAlloc(&d_a, rows * stride * sizeof(float));
    muMemAlloc(&d_b_trans, rows * stride * sizeof(float));
    muMemAlloc(&d_b_mat, cols * rows * sizeof(float));
    muMemAlloc(&d_v, rows * sizeof(float));
    muMemAlloc(&d_diag, rows * stride * sizeof(float));
    muMemAlloc(&d_packed, packed_size * sizeof(float));
    muMemAlloc(&d_diag_copy, packed_dim * sizeof(float));

    muMemcpyHtoD(d_a, h_a, rows * stride * sizeof(float));
    muMemcpyHtoD(d_b_trans, h_b_trans, rows * stride * sizeof(float));
    muMemcpyHtoD(d_b_mat, h_b_mat, cols * rows * sizeof(float));
    muMemcpyHtoD(d_v, h_v, rows * sizeof(float));
    muMemcpyHtoD(d_diag, h_a, rows * stride * sizeof(float));
    muMemcpyHtoD(d_packed, h_packed, packed_size * sizeof(float));

    triton_trace_mat_mat_trans_f32((float*)d_trace, (const float*)d_a, (const float*)d_b_trans, rows, cols, stride, stride, nullptr);
    muCtxSynchronize();
    muMemcpyDtoH(&h_trace, d_trace, sizeof(float));
    float expected_trace = 0.0f;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) expected_trace += h_a[r * stride + c] * h_b_trans[r * stride + c];
    }
    if (!close_enough(h_trace, expected_trace, 5.0e-1f)) {
        fprintf(stderr, "trace_mat_mat_trans mismatch: got=%f expected=%f\n", h_trace, expected_trace);
        return 2;
    }

    triton_add_diag_mat_mat_MNT_f32((float*)d_v, (const float*)d_a, (const float*)d_b_trans, 0.5f, 2.0f, rows, cols, stride, stride, nullptr);
    muCtxSynchronize();
    muMemcpyDtoH(h_out_v, d_v, rows * sizeof(float));
    for (int r = 0; r < rows; ++r) {
        float acc = 0.0f;
        for (int c = 0; c < cols; ++c) acc += h_a[r * stride + c] * h_b_trans[r * stride + c];
        float expected = 0.5f * acc + 2.0f * h_v[r];
        if (!close_enough(h_out_v[r], expected, 5.0e-1f)) {
            fprintf(stderr, "add_diag_mat_mat_MNT mismatch at %d: got=%f expected=%f\n", r, h_out_v[r], expected);
            return 4;
        }
    }

    triton_set_diag_f32((float*)d_diag, -3.0f, rows, cols, stride, nullptr);
    muCtxSynchronize();
    muMemcpyDtoH(h_diag, d_diag, rows * stride * sizeof(float));
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            float expected = (r == c) ? -3.0f : h_a[r * stride + c];
            if (!close_enough(h_diag[r * stride + c], expected, 1.0e-5f)) {
                fprintf(stderr, "set_diag mismatch at %d,%d: got=%f expected=%f\n", r, c, h_diag[r * stride + c], expected);
                return 5;
            }
        }
    }

    triton_add_diag_packed_f32((float*)d_packed, 2.0f, packed_dim, nullptr);
    muCtxSynchronize();
    muMemcpyDtoH(h_packed, d_packed, packed_size * sizeof(float));
    const int diag_idx[packed_dim] = {0, 2, 5, 9};
    for (int i = 0; i < packed_dim; ++i) {
        float expected = (float)(diag_idx[i] + 1) + 2.0f;
        if (!close_enough(h_packed[diag_idx[i]], expected, 1.0e-5f)) {
            fprintf(stderr, "add_diag_packed mismatch at %d: got=%f expected=%f\n", diag_idx[i], h_packed[diag_idx[i]], expected);
            return 6;
        }
    }

    triton_vec_copy_diag_from_packed_f32((float*)d_diag_copy, (const float*)d_packed, packed_dim, nullptr);
    muCtxSynchronize();
    muMemcpyDtoH(h_diag_copy, d_diag_copy, packed_dim * sizeof(float));
    for (int i = 0; i < packed_dim; ++i) {
        float expected = h_packed[diag_idx[i]];
        if (!close_enough(h_diag_copy[i], expected, 1.0e-5f)) {
            fprintf(stderr, "vec_copy_diag_from_packed mismatch at %d: got=%f expected=%f\n", i, h_diag_copy[i], expected);
            return 7;
        }
    }

    muMemFree(d_trace);
    muMemFree(d_a);
    muMemFree(d_b_trans);
    muMemFree(d_b_mat);
    muMemFree(d_v);
    muMemFree(d_diag);
    muMemFree(d_packed);
    muMemFree(d_diag_copy);
    muDevicePrimaryCtxRelease(device);
    return 0;
}
"""


def _run_cxx_smoke_test(out_dir: Path, env: dict[str, str]) -> dict:
    musa_home = Path(env["MUSA_HOME"])
    generated_dir = TRITON_ROOT / "generated" / "cudamatrix"
    if not (generated_dir / "triton_trace_diag.cc").exists():
        return {"status": "skipped", "reason": "generated launcher .cc not present"}
    if not list(generated_dir.glob("triton_*trace*_mubin.h")):
        return {"status": "skipped", "reason": "trace_and_diag mubin headers not present"}

    src = out_dir / "trace_and_diag_smoke.cpp"
    src.write_text(CXX_SMOKE_TEST, encoding="utf-8")
    binary = out_dir / "trace_and_diag_smoke"
    compile_cmd = [
        "g++", "-std=c++17", "-fPIC",
        f"-I{musa_home / 'include'}", f"-I{generated_dir}",
        str(src), str(generated_dir / "triton_trace_diag.cc"),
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
        "--module", "trace_diag",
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
        reason = "kernel-test skipped, C++ trace_and_diag smoke test passed"
    elif status in {"passed", "passed_with_known_failures"} and smoke_summary["status"] == "passed":
        passed += 1
    elif smoke_summary["status"] == "failed":
        status = "failed"
        failed += 1
        reason = "MTT C++ trace_and_diag smoke test failed"

    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "trace_and_diag",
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
