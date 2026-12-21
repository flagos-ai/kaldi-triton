#!/usr/bin/env python3
"""MTT dispatch-test module for cudamatrix/reduction_ext."""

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
#include <limits>
#include <musa.h>
#include "triton_reduction_ext.h"

static int close_enough(float got, float expected, float tol) {
  float diff = std::fabs(got - expected);
  return diff <= tol + tol * std::fabs(expected);
}

static void check_mu(MUresult res, const char* what) {
  if (res != MUSA_SUCCESS) {
    const char* msg = nullptr;
    muGetErrorString(res, &msg);
    std::fprintf(stderr, "%s failed: %d %s\n", what, (int)res, msg ? msg : "unknown");
    std::exit(1);
  }
}

static float norm_accum(const float* values, int count, float power, bool raw_vec) {
  if (power == 0.0f) {
    float total = 0.0f;
    for (int i = 0; i < count; ++i) total += values[i] != 0.0f ? 1.0f : 0.0f;
    return total;
  }
  if (power == 1.0f) {
    float total = 0.0f;
    for (int i = 0; i < count; ++i) total += std::fabs(values[i]);
    return total;
  }
  if (power == 2.0f) {
    float total = 0.0f;
    for (int i = 0; i < count; ++i) total += values[i] * values[i];
    return raw_vec ? total : std::sqrt(total);
  }
  if (std::isinf(power)) {
    float total = 0.0f;
    for (int i = 0; i < count; ++i) total = std::fmax(total, std::fabs(values[i]));
    return total;
  }
  float total = 0.0f;
  for (int i = 0; i < count; ++i) total += std::pow(std::fabs(values[i]), power);
  return raw_vec ? total : std::pow(total, 1.0f / power);
}

static int check_vector(const char* name, const float* got, const float* expected, int count, float tol) {
  for (int i = 0; i < count; ++i) {
    if (!close_enough(got[i], expected[i], tol)) {
      std::fprintf(stderr, "%s mismatch at %d: got=%f expected=%f\n", name, i, got[i], expected[i]);
      return 0;
    }
  }
  return 1;
}

static void expected_mat_cols(const float* mat, int rows, int cols, int stride, float power, float* out) {
  float temp[16];
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) temp[c] = mat[r * stride + c];
    out[r] = norm_accum(temp, cols, power, false);
  }
}

static void expected_mat_rows(const float* mat, int rows, int cols, int stride, float power, float* out) {
  float temp[16];
  for (int c = 0; c < cols; ++c) {
    for (int r = 0; r < rows; ++r) temp[r] = mat[r * stride + c];
    out[c] = norm_accum(temp, rows, power, false);
  }
}

static void expected_group(const float* x, int rows, int y_cols, int src_stride,
                           int group_size, float power, int y_stride, float* out) {
  float temp[16];
  for (int r = 0; r < rows; ++r) {
    for (int g = 0; g < y_cols; ++g) {
      for (int k = 0; k < group_size; ++k) {
        temp[k] = x[r * src_stride + g * group_size + k];
      }
      out[r * y_stride + g] = norm_accum(temp, group_size, power, false);
    }
  }
}

int main() {
  MUdevice device;
  MUcontext ctx;
  check_mu(muInit(0), "muInit");
  check_mu(muDeviceGet(&device, 0), "muDeviceGet");
  check_mu(muDevicePrimaryCtxRetain(&ctx, device), "muDevicePrimaryCtxRetain");
  check_mu(muCtxSetCurrent(ctx), "muCtxSetCurrent");

  const float powers[5] = {0.0f, 1.0f, 2.0f, std::numeric_limits<float>::infinity(), 3.0f};
  const float tol = 2.0e-3f;

  const int rows = 3, cols = 4, stride = 5;
  const int mat_count = rows * stride;
  float h_mat[mat_count] = {
      1.0f, 0.0f, -2.0f, 3.0f, 99.0f,
      4.0f, -5.0f, 0.0f, 6.0f, 99.0f,
      -1.5f, 2.5f, -3.5f, 0.0f, 99.0f,
  };
  MUdeviceptr d_mat, d_rows, d_cols, d_scalar;
  check_mu(muMemAlloc(&d_mat, mat_count * sizeof(float)), "muMemAlloc d_mat");
  check_mu(muMemAlloc(&d_rows, rows * sizeof(float)), "muMemAlloc d_rows");
  check_mu(muMemAlloc(&d_cols, cols * sizeof(float)), "muMemAlloc d_cols");
  check_mu(muMemAlloc(&d_scalar, sizeof(float)), "muMemAlloc d_scalar");
  check_mu(muMemcpyHtoD(d_mat, h_mat, mat_count * sizeof(float)), "muMemcpyHtoD d_mat");

  float zero = 0.0f;
  check_mu(muMemcpyHtoD(d_scalar, &zero, sizeof(float)), "zero scalar");
  triton_frobenius_norm_f32((float*)d_scalar, (const float*)d_mat, rows, cols, stride, nullptr);
  check_mu(muCtxSynchronize(), "frobenius synchronize");
  float got_scalar = 0.0f;
  check_mu(muMemcpyDtoH(&got_scalar, d_scalar, sizeof(float)), "frobenius copy");
  float expected_frob = 0.0f;
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) expected_frob += h_mat[r * stride + c] * h_mat[r * stride + c];
  }
  if (!close_enough(got_scalar, expected_frob, tol)) {
    std::fprintf(stderr, "frobenius mismatch: got=%f expected=%f\n", got_scalar, expected_frob);
    return 2;
  }

  for (float power : powers) {
    float expected_rows[rows] = {0.0f, 0.0f, 0.0f};
    float got_rows[rows] = {0.0f, 0.0f, 0.0f};
    expected_mat_cols(h_mat, rows, cols, stride, power, expected_rows);
    triton_transform_reduce_mat_cols_f32((float*)d_rows, (const float*)d_mat, rows, cols, stride, power, nullptr);
    check_mu(muCtxSynchronize(), "mat cols synchronize");
    check_mu(muMemcpyDtoH(got_rows, d_rows, rows * sizeof(float)), "mat cols copy");
    if (!check_vector("transform_reduce_mat_cols", got_rows, expected_rows, rows, tol)) return 3;

    float expected_cols[cols] = {0.0f, 0.0f, 0.0f, 0.0f};
    float got_cols[cols] = {0.0f, 0.0f, 0.0f, 0.0f};
    expected_mat_rows(h_mat, rows, cols, stride, power, expected_cols);
    triton_transform_reduce_mat_rows_f32((float*)d_cols, (const float*)d_mat, rows, cols, stride, power, nullptr);
    check_mu(muCtxSynchronize(), "mat rows synchronize");
    check_mu(muMemcpyDtoH(got_cols, d_cols, cols * sizeof(float)), "mat rows copy");
    if (!check_vector("transform_reduce_mat_rows", got_cols, expected_cols, cols, tol)) return 4;
  }

  const int group_rows = 2, y_cols = 3, group_size = 2, src_stride = 8, y_stride = 4;
  float h_x[group_rows * src_stride] = {
      1.0f, -2.0f, 0.0f, 4.0f, -3.0f, 1.5f, 99.0f, 99.0f,
      0.0f, 5.0f, -6.0f, 7.0f, 8.0f, -9.0f, 99.0f, 99.0f,
  };
  MUdeviceptr d_x, d_y;
  check_mu(muMemAlloc(&d_x, group_rows * src_stride * sizeof(float)), "muMemAlloc d_x");
  check_mu(muMemAlloc(&d_y, group_rows * y_stride * sizeof(float)), "muMemAlloc d_y");
  check_mu(muMemcpyHtoD(d_x, h_x, group_rows * src_stride * sizeof(float)), "muMemcpyHtoD d_x");
  for (float power : powers) {
    float expected_y[group_rows * y_stride] = {0.0f};
    float got_y[group_rows * y_stride] = {0.0f};
    expected_group(h_x, group_rows, y_cols, src_stride, group_size, power, y_stride, expected_y);
    check_mu(muMemcpyHtoD(d_y, got_y, group_rows * y_stride * sizeof(float)), "zero d_y");
    triton_group_transform_reduce_f32(
        (float*)d_y, (const float*)d_x, group_rows, y_cols, src_stride, y_stride, group_size, power, nullptr);
    check_mu(muCtxSynchronize(), "group synchronize");
    check_mu(muMemcpyDtoH(got_y, d_y, group_rows * y_stride * sizeof(float)), "group copy");
    if (!check_vector("group_transform_reduce", got_y, expected_y, group_rows * y_stride, tol)) return 5;
  }

  const int dim = 8;
  float h_vec[dim] = {1.0f, -3.0f, 0.0f, 4.0f, -2.0f, 8.0f, 0.5f, -1.5f};
  MUdeviceptr d_vec;
  check_mu(muMemAlloc(&d_vec, dim * sizeof(float)), "muMemAlloc d_vec");
  check_mu(muMemcpyHtoD(d_vec, h_vec, dim * sizeof(float)), "muMemcpyHtoD d_vec");
  for (float power : powers) {
    zero = 0.0f;
    check_mu(muMemcpyHtoD(d_scalar, &zero, sizeof(float)), "zero vec result");
    triton_vec_transform_reduce_f32((float*)d_scalar, (const float*)d_vec, dim, power, nullptr);
    check_mu(muCtxSynchronize(), "vec synchronize");
    check_mu(muMemcpyDtoH(&got_scalar, d_scalar, sizeof(float)), "vec copy");
    float expected = norm_accum(h_vec, dim, power, true);
    if (!close_enough(got_scalar, expected, tol)) {
      std::fprintf(stderr, "vec_transform_reduce mismatch: got=%f expected=%f power=%f\n",
                   got_scalar, expected, power);
      return 6;
    }
  }

  check_mu(muMemFree(d_mat), "muMemFree d_mat");
  check_mu(muMemFree(d_rows), "muMemFree d_rows");
  check_mu(muMemFree(d_cols), "muMemFree d_cols");
  check_mu(muMemFree(d_scalar), "muMemFree d_scalar");
  check_mu(muMemFree(d_x), "muMemFree d_x");
  check_mu(muMemFree(d_y), "muMemFree d_y");
  check_mu(muMemFree(d_vec), "muMemFree d_vec");
  check_mu(muDevicePrimaryCtxRelease(device), "muDevicePrimaryCtxRelease");
  return 0;
}
"""


def _run_cxx_smoke_test(out_dir: Path, env: dict[str, str]) -> dict:
    musa_home = Path(env["MUSA_HOME"])
    generated_dir = TRITON_ROOT / "generated" / "cudamatrix"
    if not (generated_dir / "triton_reduction_ext.cc").exists():
        return {"status": "skipped", "reason": "generated launcher .cc not present"}
    if not (generated_dir / "triton_frobenius_norm_f32_mubin.h").exists():
        return {"status": "skipped", "reason": "reduction_ext mubin headers not present"}

    src = out_dir / "reduction_ext_smoke.cpp"
    src.write_text(CXX_SMOKE_TEST, encoding="utf-8")
    binary = out_dir / "reduction_ext_smoke"
    compile_cmd = [
        "g++",
        "-std=c++17",
        "-fPIC",
        f"-I{musa_home / 'include'}",
        f"-I{generated_dir}",
        str(src),
        str(generated_dir / "triton_reduction_ext.cc"),
        f"-L{musa_home / 'lib'}",
        f"-Wl,-rpath,{musa_home / 'lib'}",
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

    args.out_dir.mkdir(parents=True, exist_ok=True)
    command = [
        str(args.python_executable),
        str(TRITON_ROOT / "tests" / "kernel-test" / "run-kernel-test.py"),
        "--platform",
        "mtt",
        "--manifest",
        str(TRITON_ROOT / "tests" / "kernel-test" / "kernel-test-case" / "kernel-test.yaml"),
        "--module",
        "reduction_ext",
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

    if status in {"passed", "passed_with_known_failures"} and smoke_summary["status"] == "passed":
        passed += 1
    elif smoke_summary["status"] == "failed":
        status = "failed"
        failed += 1
        reason = "MTT C++ reduction_ext smoke test failed"
    elif smoke_summary["status"] == "skipped":
        status = "failed"
        failed += 1
        reason = f"MTT C++ reduction_ext smoke test skipped: {smoke_summary.get('reason', '')}"

    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "reduction_ext",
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
