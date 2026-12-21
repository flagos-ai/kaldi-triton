#!/usr/bin/env python3
"""MTT dispatch-test module for cudamatrix/activation_diff."""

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
#include "triton_activation_diff.h"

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

    {
        const int rows = 2, cols = 3, stride = 3;
        float h_y[rows * stride] = {0.25f, 0.50f, 0.75f, 0.10f, 0.90f, 0.30f};
        float h_e[rows * stride] = {1.0f, -2.0f, 0.5f, 4.0f, -1.0f, 3.0f};
        float h_out[rows * stride] = {0.0f};
        MUdeviceptr d_y, d_e, d_out;
        muMemAlloc(&d_y, sizeof(h_y));
        muMemAlloc(&d_e, sizeof(h_e));
        muMemAlloc(&d_out, sizeof(h_out));
        muMemcpyHtoD(d_y, h_y, sizeof(h_y));
        muMemcpyHtoD(d_e, h_e, sizeof(h_e));

        triton_diff_sigmoid_f32((float*)d_out, (const float*)d_e, (const float*)d_y,
                                rows, cols, stride, stride, stride, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(h_out, d_out, sizeof(h_out));
        for (int i = 0; i < rows * stride; ++i) {
            float expected = h_e[i] * h_y[i] * (1.0f - h_y[i]);
            if (!close_enough(h_out[i], expected, 1.0e-5f)) {
                fprintf(stderr, "diff_sigmoid mismatch at %d: got=%f expected=%f\n", i, h_out[i], expected);
                return 2;
            }
        }

        triton_diff_tanh_f32((float*)d_out, (const float*)d_e, (const float*)d_y,
                             rows, cols, stride, stride, stride, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(h_out, d_out, sizeof(h_out));
        for (int i = 0; i < rows * stride; ++i) {
            float expected = h_e[i] * (1.0f - h_y[i] * h_y[i]);
            if (!close_enough(h_out[i], expected, 1.0e-5f)) {
                fprintf(stderr, "diff_tanh mismatch at %d: got=%f expected=%f\n", i, h_out[i], expected);
                return 3;
            }
        }

        muMemFree(d_y);
        muMemFree(d_e);
        muMemFree(d_out);
    }

    {
        const int rows = 2, cols = 4, stride = 4;
        float h_x[rows * stride] = {-2.0f, -1.0f, 0.5f, 2.0f, -4.0f, 3.0f, -0.25f, 1.5f};
        float h_a[cols] = {1.0f, 1.5f, 2.0f, 0.5f};
        float h_b[cols] = {0.1f, 0.2f, 0.3f, 0.4f};
        float h_y[rows * stride] = {0.0f};
        float h_e[rows * stride] = {1.0f, -2.0f, 3.0f, 4.0f, -1.0f, 2.0f, -3.0f, 5.0f};
        float h_diff[rows * stride] = {0.0f};
        MUdeviceptr d_x, d_a, d_b, d_y, d_e, d_diff;
        muMemAlloc(&d_x, sizeof(h_x));
        muMemAlloc(&d_a, sizeof(h_a));
        muMemAlloc(&d_b, sizeof(h_b));
        muMemAlloc(&d_y, sizeof(h_y));
        muMemAlloc(&d_e, sizeof(h_e));
        muMemAlloc(&d_diff, sizeof(h_diff));
        muMemcpyHtoD(d_x, h_x, sizeof(h_x));
        muMemcpyHtoD(d_a, h_a, sizeof(h_a));
        muMemcpyHtoD(d_b, h_b, sizeof(h_b));
        muMemcpyHtoD(d_e, h_e, sizeof(h_e));

        triton_parametric_relu_f32((float*)d_y, (const float*)d_x, (const float*)d_a, (const float*)d_b,
                                   rows, cols, stride, stride, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(h_y, d_y, sizeof(h_y));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int idx = r * stride + c;
                float expected = h_x[idx] >= 0.0f ? h_a[c] * h_x[idx] : h_b[c] * h_x[idx];
                if (!close_enough(h_y[idx], expected, 1.0e-5f)) {
                    fprintf(stderr, "parametric_relu mismatch at %d: got=%f expected=%f\n", idx, h_y[idx], expected);
                    return 4;
                }
            }
        }

        triton_diff_parametric_relu_f32((float*)d_diff, (const float*)d_e, (const float*)d_y,
                                        (const float*)d_a, (const float*)d_b,
                                        rows, cols, stride, stride, stride, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(h_diff, d_diff, sizeof(h_diff));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int idx = r * stride + c;
                float scale = h_y[idx] >= 0.0f ? h_a[c] : h_b[c];
                float expected = h_e[idx] * scale;
                if (!close_enough(h_diff[idx], expected, 1.0e-5f)) {
                    fprintf(stderr, "diff_parametric_relu mismatch at %d: got=%f expected=%f\n", idx, h_diff[idx], expected);
                    return 5;
                }
            }
        }

        muMemFree(d_x);
        muMemFree(d_a);
        muMemFree(d_b);
        muMemFree(d_y);
        muMemFree(d_e);
        muMemFree(d_diff);
    }

    {
        const int rows = 2, cols = 4, stride = 4, group_size = 2;
        float h_x[rows * stride] = {1.0f, 2.0f, 3.0f, 4.0f, 2.0f, 1.0f, 0.5f, 0.5f};
        float h_group[rows * (cols / group_size)] = {0.0f};
        float h_deriv[rows * stride] = {0.0f};
        MUdeviceptr d_x, d_group, d_deriv;
        muMemAlloc(&d_x, sizeof(h_x));
        muMemAlloc(&d_group, sizeof(h_group));
        muMemAlloc(&d_deriv, sizeof(h_deriv));
        muMemcpyHtoD(d_x, h_x, sizeof(h_x));

        triton_group_pnorm_f32((float*)d_group, (const float*)d_x, rows, cols, group_size, 2.0f, stride, cols / group_size, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(h_group, d_group, sizeof(h_group));
        const float pnorm_ref[rows * (cols / group_size)] = {
            std::sqrt(1.0f * 1.0f + 2.0f * 2.0f),
            std::sqrt(3.0f * 3.0f + 4.0f * 4.0f),
            std::sqrt(2.0f * 2.0f + 1.0f * 1.0f),
            std::sqrt(0.5f * 0.5f + 0.5f * 0.5f),
        };
        for (int i = 0; i < rows * (cols / group_size); ++i) {
            if (!close_enough(h_group[i], pnorm_ref[i], 1.0e-4f)) {
                fprintf(stderr, "group_pnorm mismatch at %d: got=%f expected=%f\n", i, h_group[i], pnorm_ref[i]);
                return 6;
            }
        }

        triton_group_max_f32((float*)d_group, (const float*)d_x, rows, cols, group_size, stride, cols / group_size, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(h_group, d_group, sizeof(h_group));
        const float max_ref[rows * (cols / group_size)] = {2.0f, 4.0f, 2.0f, 0.5f};
        for (int i = 0; i < rows * (cols / group_size); ++i) {
            if (!close_enough(h_group[i], max_ref[i], 1.0e-5f)) {
                fprintf(stderr, "group_max mismatch at %d: got=%f expected=%f\n", i, h_group[i], max_ref[i]);
                return 7;
            }
        }

        triton_calc_group_max_deriv_f32((float*)d_deriv, (const float*)d_x, (const float*)d_group,
                                        rows, cols, group_size, stride, cols / group_size, stride, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(h_deriv, d_deriv, sizeof(h_deriv));
        const float deriv_ref[rows * stride] = {0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f};
        for (int i = 0; i < rows * stride; ++i) {
            if (!close_enough(h_deriv[i], deriv_ref[i], 1.0e-5f)) {
                fprintf(stderr, "group_max_deriv mismatch at %d: got=%f expected=%f\n", i, h_deriv[i], deriv_ref[i]);
                return 8;
            }
        }

        muMemFree(d_x);
        muMemFree(d_group);
        muMemFree(d_deriv);
    }

    {
        const int rows = 2, cols = 3, stride = 3;
        float h_mat[rows * stride] = {0.2f, 0.5f, 0.3f, 0.1f, 0.2f, 0.7f};
        int h_tgt[rows] = {1, 2};
        float h_log[rows] = {0.0f};
        MUdeviceptr d_mat, d_tgt, d_log;
        muMemAlloc(&d_mat, sizeof(h_mat));
        muMemAlloc(&d_tgt, sizeof(h_tgt));
        muMemAlloc(&d_log, sizeof(h_log));
        muMemcpyHtoD(d_mat, h_mat, sizeof(h_mat));
        muMemcpyHtoD(d_tgt, h_tgt, sizeof(h_tgt));

        triton_diff_xent_f32((float*)d_log, (float*)d_mat, (const int32_t*)d_tgt,
                             rows, cols, stride, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(h_log, d_log, sizeof(h_log));
        muMemcpyDtoH(h_mat, d_mat, sizeof(h_mat));
        const float log_ref[rows] = {std::log(0.5f), std::log(0.7f)};
        const float mat_ref[rows * stride] = {0.2f, -0.5f, 0.3f, 0.1f, 0.2f, -0.3f};
        for (int i = 0; i < rows; ++i) {
            if (!close_enough(h_log[i], log_ref[i], 1.0e-5f)) {
                fprintf(stderr, "diff_xent log mismatch at %d: got=%f expected=%f\n", i, h_log[i], log_ref[i]);
                return 9;
            }
        }
        for (int i = 0; i < rows * stride; ++i) {
            if (!close_enough(h_mat[i], mat_ref[i], 1.0e-5f)) {
                fprintf(stderr, "diff_xent mat mismatch at %d: got=%f expected=%f\n", i, h_mat[i], mat_ref[i]);
                return 10;
            }
        }

        muMemFree(d_mat);
        muMemFree(d_tgt);
        muMemFree(d_log);
    }

    muDevicePrimaryCtxRelease(device);
    return 0;
}
"""


def _run_cxx_smoke_test(out_dir: Path, env: dict[str, str]) -> dict:
    musa_home = Path(env["MUSA_HOME"])
    generated_dir = TRITON_ROOT / "generated" / "cudamatrix"
    if not (generated_dir / "triton_activation_diff.cc").exists():
        return {"status": "skipped", "reason": "generated launcher .cc not present"}
    if not list(generated_dir.glob("triton_*activation*_mubin.h")) and not list(generated_dir.glob("triton_diff_*_mubin.h")):
        return {"status": "skipped", "reason": "activation_diff mubin headers not present"}

    src = out_dir / "activation_diff_smoke.cpp"
    src.write_text(CXX_SMOKE_TEST, encoding="utf-8")
    binary = out_dir / "activation_diff_smoke"
    compile_cmd = [
        "g++", "-std=c++17", "-fPIC",
        f"-I{musa_home / 'include'}", f"-I{generated_dir}",
        str(src), str(generated_dir / "triton_activation_diff.cc"),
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
        "--module", "activation_diff",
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
        reason = "kernel-test skipped, C++ activation_diff smoke test passed"
    elif status in {"passed", "passed_with_known_failures"} and smoke_summary["status"] == "passed":
        passed += 1
    elif smoke_summary["status"] == "failed":
        status = "failed"
        failed += 1
        reason = "MTT C++ activation_diff smoke test failed"

    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "activation_diff",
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
