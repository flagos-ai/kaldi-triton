#!/usr/bin/env python3
"""MTT dispatch-test module for cudamatrix/softmax_norm."""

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
#include "triton_softmax.h"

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

    const int rows = 2, cols = 3, stride = 3;
    const int count = rows * stride;
    float h_inp[count] = {1.0f, 2.0f, 3.0f, 0.0f, -1.0f, 1.0f};
    float h_diff[count] = {0.1f, -0.2f, 0.5f, -0.4f, 0.3f, 0.2f};
    float h_out[count] = {0.0f};
    float h_log[count] = {0.0f};
    float h_back[count] = {0.0f};
    float h_norm[rows * (cols + 1)] = {0.0f};

    const float exp0 = std::exp(1.0f) + std::exp(2.0f) + std::exp(3.0f);
    const float exp1 = std::exp(0.0f) + std::exp(-1.0f) + std::exp(1.0f);
    const float softmax_ref[count] = {
        std::exp(1.0f) / exp0, std::exp(2.0f) / exp0, std::exp(3.0f) / exp0,
        std::exp(0.0f) / exp1, std::exp(-1.0f) / exp1, std::exp(1.0f) / exp1,
    };
    const float log_ref[count] = {
        std::log(softmax_ref[0]), std::log(softmax_ref[1]), std::log(softmax_ref[2]),
        std::log(softmax_ref[3]), std::log(softmax_ref[4]), std::log(softmax_ref[5]),
    };

    MUdeviceptr d_inp, d_diff, d_out, d_log, d_back, d_norm;
    muMemAlloc(&d_inp, count * sizeof(float));
    muMemAlloc(&d_diff, count * sizeof(float));
    muMemAlloc(&d_out, count * sizeof(float));
    muMemAlloc(&d_log, count * sizeof(float));
    muMemAlloc(&d_back, count * sizeof(float));
    muMemAlloc(&d_norm, rows * (cols + 1) * sizeof(float));
    muMemcpyHtoD(d_inp, h_inp, count * sizeof(float));
    muMemcpyHtoD(d_diff, h_diff, count * sizeof(float));

    triton_softmax_f32((float*)d_out, (const float*)d_inp, rows, cols, stride, stride, nullptr);
    muCtxSynchronize();
    muMemcpyDtoH(h_out, d_out, count * sizeof(float));
    for (int i = 0; i < count; ++i) {
        if (!close_enough(h_out[i], softmax_ref[i], 2.0e-4f)) {
            fprintf(stderr, "softmax mismatch at %d: got=%f expected=%f\n", i, h_out[i], softmax_ref[i]);
            return 2;
        }
    }

    triton_log_softmax_f32((float*)d_log, (const float*)d_inp, rows, cols, stride, stride, nullptr);
    muCtxSynchronize();
    muMemcpyDtoH(h_log, d_log, count * sizeof(float));
    for (int i = 0; i < count; ++i) {
        if (!close_enough(h_log[i], log_ref[i], 3.0e-4f)) {
            fprintf(stderr, "log_softmax mismatch at %d: got=%f expected=%f\n", i, h_log[i], log_ref[i]);
            return 3;
        }
    }

    triton_diff_softmax_f32((float*)d_back, (const float*)d_out, (const float*)d_diff,
                            rows, cols, stride, stride, stride, nullptr);
    muCtxSynchronize();
    muMemcpyDtoH(h_back, d_back, count * sizeof(float));
    for (int r = 0; r < rows; ++r) {
        float dot = 0.0f;
        for (int c = 0; c < cols; ++c) {
            int idx = r * stride + c;
            dot += softmax_ref[idx] * h_diff[idx];
        }
        for (int c = 0; c < cols; ++c) {
            int idx = r * stride + c;
            float expected = softmax_ref[idx] * (h_diff[idx] - dot);
            if (!close_enough(h_back[idx], expected, 3.0e-4f)) {
                fprintf(stderr, "diff_softmax mismatch at %d: got=%f expected=%f\n", idx, h_back[idx], expected);
                return 4;
            }
        }
    }

    triton_diff_log_softmax_f32((float*)d_back, (const float*)d_log, (const float*)d_diff,
                                rows, cols, stride, stride, stride, nullptr);
    muCtxSynchronize();
    muMemcpyDtoH(h_back, d_back, count * sizeof(float));
    for (int r = 0; r < rows; ++r) {
        float sum_deriv = 0.0f;
        for (int c = 0; c < cols; ++c) sum_deriv += h_diff[r * stride + c];
        for (int c = 0; c < cols; ++c) {
            int idx = r * stride + c;
            float expected = h_diff[idx] - softmax_ref[idx] * sum_deriv;
            if (!close_enough(h_back[idx], expected, 3.0e-4f)) {
                fprintf(stderr, "diff_log_softmax mismatch at %d: got=%f expected=%f\n", idx, h_back[idx], expected);
                return 5;
            }
        }
    }

    triton_normalize_per_row_f32((float*)d_norm, (const float*)d_inp,
                                 rows, cols, stride, cols + 1, 1.0f, 1, nullptr);
    muCtxSynchronize();
    muMemcpyDtoH(h_norm, d_norm, rows * (cols + 1) * sizeof(float));
    for (int r = 0; r < rows; ++r) {
        float sq_sum = 0.0f;
        for (int c = 0; c < cols; ++c) {
            float value = h_inp[r * stride + c];
            sq_sum += value * value;
        }
        float norm = sq_sum / cols;
        if (norm < std::ldexp(1.0f, -66)) norm = std::ldexp(1.0f, -66);
        float scale = std::pow(norm, -0.5f);
        for (int c = 0; c < cols; ++c) {
            int idx = r * (cols + 1) + c;
            float expected = h_inp[r * stride + c] * scale;
            if (!close_enough(h_norm[idx], expected, 5.0e-4f)) {
                fprintf(stderr, "normalize mismatch at row=%d col=%d: got=%f expected=%f\n", r, c, h_norm[idx], expected);
                return 6;
            }
        }
        float expected_log = std::log(1.0f / scale);
        if (!close_enough(h_norm[r * (cols + 1) + cols], expected_log, 5.0e-4f)) {
            fprintf(stderr, "normalize logstd mismatch at row=%d: got=%f expected=%f\n", r, h_norm[r * (cols + 1) + cols], expected_log);
            return 7;
        }
    }

    muMemFree(d_inp);
    muMemFree(d_diff);
    muMemFree(d_out);
    muMemFree(d_log);
    muMemFree(d_back);
    muMemFree(d_norm);
    muDevicePrimaryCtxRelease(device);
    return 0;
}
"""


def _run_cxx_smoke_test(out_dir: Path, env: dict[str, str]) -> dict:
    musa_home = Path(env["MUSA_HOME"])
    generated_dir = TRITON_ROOT / "generated" / "cudamatrix"
    if not (generated_dir / "triton_softmax.cc").exists():
        return {"status": "skipped", "reason": "generated launcher .cc not present"}
    if not list(generated_dir.glob("triton_*softmax*_mubin.h")):
        return {"status": "skipped", "reason": "softmax mubin headers not present"}

    src = out_dir / "softmax_norm_smoke.cpp"
    src.write_text(CXX_SMOKE_TEST, encoding="utf-8")
    binary = out_dir / "softmax_norm_smoke"
    compile_cmd = [
        "g++", "-std=c++17", "-fPIC",
        f"-I{musa_home / 'include'}", f"-I{generated_dir}",
        str(src), str(generated_dir / "triton_softmax.cc"),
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
        "--module", "softmax_norm",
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
        reason = "kernel-test skipped, C++ softmax_norm smoke test passed"
    elif status in {"passed", "passed_with_known_failures"} and smoke_summary["status"] == "passed":
        passed += 1
    elif smoke_summary["status"] == "failed":
        status = "failed"
        failed += 1
        reason = "MTT C++ softmax_norm smoke test failed"

    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "softmax_norm",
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
