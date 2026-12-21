#!/usr/bin/env python3
"""MTT dispatch-test module for cudamatrix/training_ops."""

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


CXX_SMOKE_TEST = r"""
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <musa.h>
#include "triton_training_ops.h"

static bool close_enough(float got, float expected, float tol) {
    return std::fabs(got - expected) <= tol;
}

static void reference_set_bias_params(
    float* v,
    const float* a,
    float param_1,
    float param_2,
    float param_3,
    int* flag,
    int dim) {
    *flag = 0;
    for (int i = 0; i < dim; ++i) {
        const float ratio = a[i] / param_3;
        if (ratio < 0.0f || ratio >= 1.01f) {
            *flag += 1;
            continue;
        }
        if (ratio < param_1) {
            const float factor = ratio > 0.0f ? std::fmin(param_1 / ratio, param_2) : param_2;
            v[i] /= factor;
        } else if (ratio > param_1) {
            const float factor = std::fmin(ratio / param_1, param_2);
            v[i] *= factor;
        }
    }
}

static void reference_regularize_l1(
    float* wei,
    float* grad,
    float l1,
    float lr,
    int rows,
    int cols,
    int stride,
    int grad_stride) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            float* w = wei + r * stride + c;
            float* g = grad + r * grad_stride + c;
            if (*w == 0.0f) {
                continue;
            }
            const float l1_signed = *w > 0.0f ? l1 : -l1;
            const float before = *w;
            const float after = *w - lr * (*g) - l1_signed;
            if ((after > 0.0f) != (before > 0.0f)) {
                *w = 0.0f;
                *g = 0.0f;
            } else {
                *w = *w - l1_signed;
            }
        }
    }
}

static void reference_find_row_max_id(
    const float* mat,
    float* vec_val,
    int32_t* vec_id,
    int rows,
    int cols,
    int stride) {
    for (int r = 0; r < rows; ++r) {
        float cur = mat[r * stride];
        int32_t idx = 0;
        for (int c = 1; c < cols; ++c) {
            const float value = mat[r * stride + c];
            if (value > cur) {
                cur = value;
                idx = c;
            }
        }
        if (vec_val != nullptr) {
            vec_val[r] = cur;
        }
        vec_id[r] = idx;
    }
}

int main() {
    MUresult res;
    MUdevice device;
    MUcontext ctx;

    if ((res = muInit(0)) != MUSA_SUCCESS) { fprintf(stderr, "muInit %d\n", res); return 1; }
    if ((res = muDeviceGet(&device, 0)) != MUSA_SUCCESS) { fprintf(stderr, "muDeviceGet %d\n", res); return 1; }
    if ((res = muDevicePrimaryCtxRetain(&ctx, device)) != MUSA_SUCCESS) { fprintf(stderr, "ctx %d\n", res); return 1; }
    muCtxSetCurrent(ctx);

    {
        const int dim = 8;
        const float param_1 = 0.05f;
        const float param_2 = 2.0f;
        const float param_3 = 1000.0f;
        float h_v[dim] = {0.6f, -0.4f, 1.0f, -1.2f, 0.3f, -0.8f, 1.5f, -0.5f};
        float h_a[dim] = {20.0f, 100.0f, 60.0f, 10.0f, 55.0f, 30.0f, 1200.0f, -3.0f};
        float expected_v[dim];
        for (int i = 0; i < dim; ++i) expected_v[i] = h_v[i];
        int expected_flag = 0;
        reference_set_bias_params(expected_v, h_a, param_1, param_2, param_3, &expected_flag, dim);

        int h_flag = 0;
        MUdeviceptr d_v, d_a, d_flag;
        muMemAlloc(&d_v, sizeof(h_v));
        muMemAlloc(&d_a, sizeof(h_a));
        muMemAlloc(&d_flag, sizeof(int));
        muMemcpyHtoD(d_v, h_v, sizeof(h_v));
        muMemcpyHtoD(d_a, h_a, sizeof(h_a));
        muMemcpyHtoD(d_flag, &h_flag, sizeof(int));
        triton_set_bias_params_f32((float*)d_v, (const float*)d_a, param_1, param_2, param_3, (int*)d_flag, dim, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(h_v, d_v, sizeof(h_v));
        muMemcpyDtoH(&h_flag, d_flag, sizeof(int));
        for (int i = 0; i < dim; ++i) {
            if (!close_enough(h_v[i], expected_v[i], 1.0e-5f)) {
                fprintf(stderr, "set_bias_params mismatch at %d: got=%f expected=%f\n", i, h_v[i], expected_v[i]);
                return 2;
            }
        }
        if (h_flag == 0 || expected_flag == 0) {
            fprintf(stderr, "set_bias_params flag mismatch: got=%d expected_nonzero=%d\n", h_flag, expected_flag);
            return 3;
        }
        muMemFree(d_v);
        muMemFree(d_a);
        muMemFree(d_flag);
    }

    {
        const int rows = 3;
        const int cols = 4;
        const int stride = 4;
        const int grad_stride = 4;
        const float l1 = 0.01f;
        const float lr = 0.001f;
        float h_wei[rows * stride] = {
            0.2f, -0.3f, 0.0f, 0.4f,
            -0.5f, 0.6f, -0.7f, 0.8f,
            0.005f, -0.005f, 0.3f, -0.2f,
        };
        float h_grad[rows * grad_stride] = {
            0.1f, -0.2f, 0.3f, -0.4f,
            0.5f, -0.6f, 0.7f, -0.8f,
            100.0f, 100.0f, 0.0f, 0.2f,
        };
        float expected_wei[rows * stride];
        float expected_grad[rows * grad_stride];
        for (int i = 0; i < rows * stride; ++i) expected_wei[i] = h_wei[i];
        for (int i = 0; i < rows * grad_stride; ++i) expected_grad[i] = h_grad[i];
        reference_regularize_l1(expected_wei, expected_grad, l1, lr, rows, cols, stride, grad_stride);

        MUdeviceptr d_wei, d_grad;
        muMemAlloc(&d_wei, sizeof(h_wei));
        muMemAlloc(&d_grad, sizeof(h_grad));
        muMemcpyHtoD(d_wei, h_wei, sizeof(h_wei));
        muMemcpyHtoD(d_grad, h_grad, sizeof(h_grad));
        triton_regularize_l1_f32((float*)d_wei, (float*)d_grad, l1, lr, rows, cols, stride, grad_stride, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(h_wei, d_wei, sizeof(h_wei));
        muMemcpyDtoH(h_grad, d_grad, sizeof(h_grad));
        for (int i = 0; i < rows * stride; ++i) {
            if (!close_enough(h_wei[i], expected_wei[i], 1.0e-5f)) {
                fprintf(stderr, "regularize_l1 wei mismatch at %d: got=%f expected=%f\n", i, h_wei[i], expected_wei[i]);
                return 4;
            }
        }
        for (int i = 0; i < rows * grad_stride; ++i) {
            if (!close_enough(h_grad[i], expected_grad[i], 1.0e-5f)) {
                fprintf(stderr, "regularize_l1 grad mismatch at %d: got=%f expected=%f\n", i, h_grad[i], expected_grad[i]);
                return 5;
            }
        }
        muMemFree(d_wei);
        muMemFree(d_grad);
    }

    {
        const int rows = 4;
        const int cols = 6;
        const int stride = 8;
        float h_mat[rows * stride] = {
            1.0f, 8.0f, 3.0f, 7.0f, 5.0f, 6.0f, 0.0f, 0.0f,
            4.0f, 2.0f, 9.0f, 1.0f, 0.0f, -1.0f, 0.0f, 0.0f,
            5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 0.0f, 0.0f,
            -3.0f, -2.0f, -1.0f, -4.0f, -5.0f, -6.0f, 0.0f, 0.0f,
        };
        float expected_val[rows];
        int32_t expected_id[rows];
        reference_find_row_max_id(h_mat, expected_val, expected_id, rows, cols, stride);
        float h_val[rows] = {0.0f};
        int32_t h_id[rows] = {0, 0, 0, 0};

        MUdeviceptr d_mat, d_val, d_id;
        muMemAlloc(&d_mat, sizeof(h_mat));
        muMemAlloc(&d_val, sizeof(h_val));
        muMemAlloc(&d_id, sizeof(h_id));
        muMemcpyHtoD(d_mat, h_mat, sizeof(h_mat));
        triton_find_row_max_id_f32((const float*)d_mat, (float*)d_val, (int32_t*)d_id, rows, cols, stride, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(h_val, d_val, sizeof(h_val));
        muMemcpyDtoH(h_id, d_id, sizeof(h_id));
        for (int i = 0; i < rows; ++i) {
            if (!close_enough(h_val[i], expected_val[i], 1.0e-5f)) {
                fprintf(stderr, "find_row_max val mismatch at %d: got=%f expected=%f\n", i, h_val[i], expected_val[i]);
                return 6;
            }
            if (h_id[i] != expected_id[i]) {
                fprintf(stderr, "find_row_max id mismatch at %d: got=%d expected=%d\n", i, (int)h_id[i], (int)expected_id[i]);
                return 7;
            }
        }
        muMemFree(d_mat);
        muMemFree(d_val);
        muMemFree(d_id);
    }

    muDevicePrimaryCtxRelease(device);
    return 0;
}
"""


def _run_cxx_smoke_test(out_dir: Path, env: dict[str, str]) -> dict[str, object]:
    musa_home = Path(env["MUSA_HOME"])
    generated_dir = TRITON_ROOT / "generated" / "cudamatrix"
    if not (generated_dir / "triton_training_ops.cc").exists():
        return {"status": "skipped", "reason": "generated launcher .cc not present"}
    if not list(generated_dir.glob("triton_*training_ops*")):
        return {"status": "skipped", "reason": "training_ops generated files not present"}

    src = out_dir / "training_ops_smoke.cpp"
    src.write_text(CXX_SMOKE_TEST, encoding="utf-8")
    binary = out_dir / "training_ops_smoke"
    compile_cmd = [
        "g++", "-std=c++17", "-fPIC",
        f"-I{musa_home / 'include'}", f"-I{generated_dir}",
        str(src), str(generated_dir / "triton_training_ops.cc"),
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

    command = [
        str(args.python_executable),
        str(KERNEL_TEST_SCRIPT),
        "--platform",
        "mtt",
        "--manifest",
        str(KERNEL_TEST_MANIFEST),
        "--module",
        "training_ops",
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
        direct_summary = _run_cxx_smoke_test(args.out_dir, env)
    else:
        direct_summary = {
            "status": "skipped",
            "passed_count": 0,
            "failed_count": 1,
            "case_count": 0,
            "reason": "kernel-test failed",
        }
    (args.out_dir / "direct-musa-summary.json").write_text(
        json.dumps(direct_summary, ensure_ascii=False, indent=2) + "\n",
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
    if status in {"passed", "passed_with_known_failures"} and direct_summary.get("status") != "passed":
        status = "failed"
        failed += int(direct_summary.get("failed_count", 1) or 1)
        reason = "direct MUSA training_ops replay failed"

    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "training_ops",
        "status": status,
        "reason": reason,
        "returncode": completed.returncode,
        "passed": passed,
        "failed": failed,
        "summary": str(summary_path) if summary_path.exists() else "",
        "direct_musa_summary": str(args.out_dir / "direct-musa-summary.json"),
        "direct_musa": direct_summary,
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
