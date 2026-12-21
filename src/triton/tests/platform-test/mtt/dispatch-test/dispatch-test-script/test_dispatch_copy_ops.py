#!/usr/bin/env python3
"""MTT dispatch-test module for cudamatrix/copy_ops."""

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
#include "triton_copy_ops.h"

static int close_enough(float got, float expected, float tol) {
    return std::fabs(got - expected) <= tol;
}

static int close_enough64(double got, double expected, double tol) {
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
        const int rows = 4;
        const int stride = 4;
        float h_mat[rows * stride] = {
            1.0f, 0.0f, 0.0f, 0.0f,
            2.0f, 3.0f, 0.0f, 0.0f,
            4.0f, 5.0f, 6.0f, 0.0f,
            7.0f, 8.0f, 9.0f, 10.0f,
        };
        float expected[rows * stride] = {
            1.0f, 2.0f, 4.0f, 7.0f,
            2.0f, 3.0f, 5.0f, 8.0f,
            4.0f, 5.0f, 6.0f, 9.0f,
            7.0f, 8.0f, 9.0f, 10.0f,
        };
        MUdeviceptr d_mat;
        muMemAlloc(&d_mat, sizeof(h_mat));
        muMemcpyHtoD(d_mat, h_mat, sizeof(h_mat));
        triton_copy_low_upp_f32((float*)d_mat, rows, stride, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(h_mat, d_mat, sizeof(h_mat));
        for (int i = 0; i < rows * stride; ++i) {
            if (!close_enough(h_mat[i], expected[i], 1.0e-5f)) {
                fprintf(stderr, "copy_low_upp mismatch at %d: got=%f expected=%f\n", i, h_mat[i], expected[i]);
                return 2;
            }
        }
        muMemFree(d_mat);
    }

    {
        const int rows = 3;
        const int cols = 3;
        const int stride = 3;
        const int packed = rows * (rows + 1) / 2;
        float h_src[packed] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
        float h_dst[rows * stride] = {0.0f};
        float expected[rows * stride] = {
            1.0f, 2.0f, 4.0f,
            2.0f, 3.0f, 5.0f,
            4.0f, 5.0f, 6.0f,
        };
        MUdeviceptr d_src, d_dst;
        muMemAlloc(&d_src, sizeof(h_src));
        muMemAlloc(&d_dst, sizeof(h_dst));
        muMemcpyHtoD(d_src, h_src, sizeof(h_src));
        muMemcpyHtoD(d_dst, h_dst, sizeof(h_dst));
        triton_copy_from_sp_f32((const float*)d_src, (float*)d_dst, rows, cols, stride, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(h_dst, d_dst, sizeof(h_dst));
        for (int i = 0; i < rows * stride; ++i) {
            if (!close_enough(h_dst[i], expected[i], 1.0e-5f)) {
                fprintf(stderr, "copy_from_sp mismatch at %d: got=%f expected=%f\n", i, h_dst[i], expected[i]);
                return 3;
            }
        }
        muMemFree(d_src);
        muMemFree(d_dst);
    }

    {
        const int rows = 4;
        const int cols = 3;
        const int stride = 4;
        const int col = 2;
        float h_mat[rows * stride] = {
            1.0f, 2.0f, 3.5f, 0.0f,
            4.0f, 5.0f, 6.5f, 0.0f,
            7.0f, 8.0f, 9.5f, 0.0f,
            10.0f, 11.0f, 12.5f, 0.0f,
        };
        double h_vec[rows] = {0.0, 0.0, 0.0, 0.0};
        double expected[rows] = {3.5, 6.5, 9.5, 12.5};
        MUdeviceptr d_mat, d_vec;
        muMemAlloc(&d_mat, sizeof(h_mat));
        muMemAlloc(&d_vec, sizeof(h_vec));
        muMemcpyHtoD(d_mat, h_mat, sizeof(h_mat));
        triton_copy_col_from_mat_df_f64((double*)d_vec, (const float*)d_mat, col, stride, rows, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(h_vec, d_vec, sizeof(h_vec));
        for (int i = 0; i < rows; ++i) {
            if (!close_enough64(h_vec[i], expected[i], 1.0e-9)) {
                fprintf(stderr, "copy_col_from_mat_df_f64 mismatch at %d: got=%f expected=%f\n", i, h_vec[i], expected[i]);
                return 4;
            }
        }
        muMemFree(d_mat);
        muMemFree(d_vec);
    }

    {
        const int rows = 2;
        const int src_cols = 4;
        const int dst_cols = 3;
        const int src_stride = 4;
        const int dst_stride = 3;
        float h_src[rows * src_stride] = {
            10.0f, 11.0f, 12.0f, 13.0f,
            20.0f, 21.0f, 22.0f, 23.0f,
        };
        float h_dst[rows * dst_stride] = {0.0f};
        int32_t h_reorder[dst_cols] = {2, 0, 3};
        float expected[rows * dst_stride] = {
            12.0f, 10.0f, 13.0f,
            22.0f, 20.0f, 23.0f,
        };
        MUdeviceptr d_src, d_dst, d_reorder;
        muMemAlloc(&d_src, sizeof(h_src));
        muMemAlloc(&d_dst, sizeof(h_dst));
        muMemAlloc(&d_reorder, sizeof(h_reorder));
        muMemcpyHtoD(d_src, h_src, sizeof(h_src));
        muMemcpyHtoD(d_reorder, h_reorder, sizeof(h_reorder));
        triton_copy_cols_f32((float*)d_dst, (const float*)d_src, (const int32_t*)d_reorder, rows, dst_cols, dst_stride, src_stride, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(h_dst, d_dst, sizeof(h_dst));
        for (int i = 0; i < rows * dst_stride; ++i) {
            if (!close_enough(h_dst[i], expected[i], 1.0e-5f)) {
                fprintf(stderr, "copy_cols mismatch at %d: got=%f expected=%f\n", i, h_dst[i], expected[i]);
                return 5;
            }
        }
        muMemFree(d_src);
        muMemFree(d_dst);
        muMemFree(d_reorder);
    }

    muDevicePrimaryCtxRelease(device);
    return 0;
}
"""


def _run_cxx_smoke_test(out_dir: Path, env: dict[str, str]) -> dict[str, object]:
    musa_home = Path(env["MUSA_HOME"])
    generated_dir = TRITON_ROOT / "generated" / "cudamatrix"
    if not (generated_dir / "triton_copy_ops.cc").exists():
        return {"status": "skipped", "reason": "generated launcher .cc not present"}
    if not list(generated_dir.glob("triton_copy_*_mubin.h")):
        return {"status": "skipped", "reason": "copy_ops mubin headers not present"}

    src = out_dir / "copy_ops_smoke.cpp"
    src.write_text(CXX_SMOKE_TEST, encoding="utf-8")
    binary = out_dir / "copy_ops_smoke"
    compile_cmd = [
        "g++", "-std=c++17", "-fPIC",
        f"-I{musa_home / 'include'}", f"-I{generated_dir}",
        str(src), str(generated_dir / "triton_copy_ops.cc"),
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
        "copy_ops",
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
    if completed.returncode == 0:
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
        reason = "direct MUSA copy_ops replay failed"

    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "copy_ops",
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
