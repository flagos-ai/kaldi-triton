#!/usr/bin/env python3
"""MTT dispatch-test module for cudamatrix/fused_ops."""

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
    musa_home = env.get("MUSA_HOME") or env.get("MUSA_PATH") or "/usr/local/musa"
    env["MUSA_HOME"] = musa_home
    env["MUSA_PATH"] = musa_home
    env["MUSA_LIBDEVICE_PATH"] = f"{musa_home}/mtgpu/bitcode/libdevice.31.bc"
    env["PYTHONNOUSERSITE"] = "1"
    ld_parts = [f"{musa_home}/lib", env.get("KALDI_MTT_LD_LIBRARY_PATH"), env.get("LD_LIBRARY_PATH")]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, ld_parts))
    env["PATH"] = f"{musa_home}/bin:" + env.get("PATH", "")
    env["PYTHONPATH"] = str(TRITON_ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


CXX_SMOKE_TEST = r"""
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <musa.h>
#include <vector>

#include "triton_fused_ops.h"

static int close_enough(float got, float expected, float tol) {
    return std::fabs(got - expected) <= tol;
}

static int check_vec(const char* name, const std::vector<float>& got, const std::vector<float>& expected) {
    if (got.size() != expected.size()) {
        std::fprintf(stderr, "%s size mismatch: got=%zu expected=%zu\n", name, got.size(), expected.size());
        return 1;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (!close_enough(got[i], expected[i], 1.0e-3f)) {
            std::fprintf(stderr, "%s mismatch at %zu: got=%f expected=%f\n", name, i, got[i], expected[i]);
            return 1;
        }
    }
    return 0;
}

static MUdeviceptr copy_to_device(const std::vector<float>& values) {
    MUdeviceptr ptr;
    muMemAlloc(&ptr, values.size() * sizeof(float));
    muMemcpyHtoD(ptr, values.data(), values.size() * sizeof(float));
    return ptr;
}

static std::vector<float> copy_from_device(MUdeviceptr ptr, size_t count) {
    std::vector<float> values(count, 0.0f);
    muMemcpyDtoH(values.data(), ptr, count * sizeof(float));
    return values;
}

int main() {
    MUresult res;
    MUdevice device;
    MUcontext ctx;

    if ((res = muInit(0)) != MUSA_SUCCESS) { std::fprintf(stderr, "muInit %d\n", res); return 1; }
    if ((res = muDeviceGet(&device, 0)) != MUSA_SUCCESS) { std::fprintf(stderr, "muDeviceGet %d\n", res); return 1; }
    if ((res = muDevicePrimaryCtxRetain(&ctx, device)) != MUSA_SUCCESS) { std::fprintf(stderr, "ctx %d\n", res); return 1; }
    muCtxSetCurrent(ctx);

    // triton_matmul_bias_relu_f32: C = relu(A[M,K] @ B[N,K]^T + bias).
    {
        const int M = 3, N = 2, K = 2;
        std::vector<float> A = {  // [M,K] dense
            1.0f, 2.0f,
            3.0f, 4.0f,
            5.0f, 6.0f,
        };
        std::vector<float> B = {  // [N,K] dense
            1.0f, 0.5f,
            -1.0f, 2.0f,
        };
        std::vector<float> bias = { 0.25f, -0.5f };
        std::vector<float> expected = {
            std::max(1.0f * 1.0f + 2.0f * 0.5f + 0.25f, 0.0f),
            std::max(1.0f * -1.0f + 2.0f * 2.0f - 0.5f, 0.0f),
            std::max(3.0f * 1.0f + 4.0f * 0.5f + 0.25f, 0.0f),
            std::max(3.0f * -1.0f + 4.0f * 2.0f - 0.5f, 0.0f),
            std::max(5.0f * 1.0f + 6.0f * 0.5f + 0.25f, 0.0f),
            std::max(5.0f * -1.0f + 6.0f * 2.0f - 0.5f, 0.0f),
        };
        MUdeviceptr d_A = copy_to_device(A);
        MUdeviceptr d_B = copy_to_device(B);
        MUdeviceptr d_bias = copy_to_device(bias);
        MUdeviceptr d_C = copy_to_device(std::vector<float>(M * N, 0.0f));
        triton_matmul_bias_relu_f32((const float*)d_A, (const float*)d_B, (const float*)d_bias,
                                    (float*)d_C, M, N, K, K, K, N, 1, nullptr);
        muCtxSynchronize();
        int failed = check_vec("matmul_bias_relu", copy_from_device(d_C, M * N), expected);
        muMemFree(d_A); muMemFree(d_B); muMemFree(d_bias); muMemFree(d_C);
        if (failed) return 2;
    }

    // triton_scale_bias_f32: Y[r,c] = X[r,c] * scale[c] + bias[c].
    {
        const int rows = 2, cols = 3, stride = 4;
        std::vector<float> X = {
            1.0f, 2.0f, 3.0f, 0.0f,
            4.0f, 5.0f, 6.0f, 0.0f,
        };
        std::vector<float> scale = { 2.0f, 0.5f, 1.0f };
        std::vector<float> bias = { 1.0f, -1.0f, 0.5f };
        std::vector<float> expected = {
            3.0f, 0.0f, 3.5f, 0.0f,
            9.0f, 1.5f, 6.5f, 0.0f,
        };
        MUdeviceptr d_X = copy_to_device(X);
        MUdeviceptr d_scale = copy_to_device(scale);
        MUdeviceptr d_bias = copy_to_device(bias);
        MUdeviceptr d_Y = copy_to_device(std::vector<float>(rows * stride, 0.0f));
        triton_scale_bias_f32((const float*)d_X, (const float*)d_scale, (const float*)d_bias,
                              (float*)d_Y, rows, cols, stride, stride, 1, nullptr);
        muCtxSynchronize();
        int failed = check_vec("scale_bias", copy_from_device(d_Y, rows * stride), expected);
        muMemFree(d_X); muMemFree(d_scale); muMemFree(d_bias); muMemFree(d_Y);
        if (failed) return 3;
    }

    // triton_residual_add_relu_f32: Y = relu(X + residual).
    {
        const int rows = 2, cols = 3, stride = 3;
        std::vector<float> X = { 1.0f, -2.0f, 3.0f, 4.0f, -5.0f, 6.0f };
        std::vector<float> R = { 0.5f, 2.0f, -3.0f, -4.0f, 5.0f, -6.0f };
        std::vector<float> expected = { 1.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        MUdeviceptr d_X = copy_to_device(X);
        MUdeviceptr d_R = copy_to_device(R);
        MUdeviceptr d_Y = copy_to_device(std::vector<float>(rows * stride, 0.0f));
        triton_residual_add_relu_f32((const float*)d_X, (const float*)d_R, (float*)d_Y,
                                     rows, cols, stride, stride, stride, nullptr);
        muCtxSynchronize();
        int failed = check_vec("residual_add_relu", copy_from_device(d_Y, rows * stride), expected);
        muMemFree(d_X); muMemFree(d_R); muMemFree(d_Y);
        if (failed) return 4;
    }

    // triton_reorder_matmul_f32: C = A[order] @ B^T (order with clamped -1? no:
    // order is a plain gather of source rows).
    {
        const int M = 2, N = 2, K = 2;
        std::vector<float> A = {
            1.0f, 2.0f,
            3.0f, 4.0f,
            5.0f, 6.0f,
        };
        std::vector<int> order = { 2, 0 };  // rows: A[2], A[0]
        std::vector<float> B = {
            1.0f, 1.0f,
            0.0f, 2.0f,
        };
        std::vector<float> expected = {
            5.0f * 1.0f + 6.0f * 1.0f, 5.0f * 0.0f + 6.0f * 2.0f,
            1.0f * 1.0f + 2.0f * 1.0f, 1.0f * 0.0f + 2.0f * 2.0f,
        };
        MUdeviceptr d_A = copy_to_device(A);
        MUdeviceptr d_order = copy_to_device(std::vector<float>(order.size(), 0.0f));
        muMemcpyHtoD(d_order, order.data(), order.size() * sizeof(int));
        MUdeviceptr d_B = copy_to_device(B);
        MUdeviceptr d_C = copy_to_device(std::vector<float>(M * N, 0.0f));
        triton_reorder_matmul_f32((const float*)d_A, (const int*)d_order, (const float*)d_B,
                                  (float*)d_C, M, N, K, K, 1, K, N, nullptr);
        muCtxSynchronize();
        int failed = check_vec("reorder_matmul", copy_from_device(d_C, M * N), expected);
        muMemFree(d_A); muMemFree(d_order); muMemFree(d_B); muMemFree(d_C);
        if (failed) return 5;
    }

    muDevicePrimaryCtxRelease(device);
    return 0;
}
"""


def _run_cxx_smoke_test(out_dir: Path, env: dict[str, str]) -> dict[str, object]:
    musa_home = Path(env["MUSA_HOME"])
    generated_dir = TRITON_ROOT / "generated" / "cudamatrix"
    if not (generated_dir / "triton_fused_ops.cc").exists():
        return {"status": "skipped", "reason": "generated launcher .cc not present"}
    if not list(generated_dir.glob("triton_*fused*_mubin.h")) and not list(
        generated_dir.glob("triton_matmul_bias_relu_f32_mubin.h")
    ):
        return {"status": "skipped", "reason": "fused_ops mubin headers not present"}

    src = out_dir / "fused_ops_smoke.cpp"
    src.write_text(CXX_SMOKE_TEST, encoding="utf-8")
    binary = out_dir / "fused_ops_smoke"
    compile_cmd = [
        "g++",
        "-std=c++17",
        "-fPIC",
        f"-I{musa_home / 'include'}",
        f"-I{generated_dir}",
        str(src),
        str(generated_dir / "triton_fused_ops.cc"),
        f"-L{musa_home / 'lib'}",
        "-lmusa",
        "-o",
        str(binary),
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
        "fused_ops",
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
        passed = int(totals.get("passed", 0) or totals.get("passed_count", 0) or totals.get("case_passed", 0) or 0)
        failed = int(totals.get("failed", 0) or totals.get("failed_count", 0) or totals.get("case_failed", 0) or 0)
        reason = "kernel-test summary available"
    if status in {"passed", "passed_with_known_failures"} and direct_summary.get("status") != "passed":
        status = "failed"
        failed += int(direct_summary.get("failed_count", 1) or 1)
        reason = "direct MUSA fused_ops smoke failed"

    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "fused_ops",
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
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[mtt dispatch-test fused_ops] output={args.out_dir}")
    return 0 if status in {"passed", "passed_with_known_failures"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
