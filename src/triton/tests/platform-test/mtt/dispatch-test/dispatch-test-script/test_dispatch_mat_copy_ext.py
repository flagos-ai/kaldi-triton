#!/usr/bin/env python3
"""MTT dispatch-test module for cudamatrix/mat_copy_ext."""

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
#include <musa.h>
#include <vector>

#include "triton_mat_copy_ext.h"

static int close_enough(float got, float expected, float tol) {
    return std::fabs(got - expected) <= tol;
}

static int check_vec(const char* name, const std::vector<float>& got, const std::vector<float>& expected) {
    if (got.size() != expected.size()) {
        std::fprintf(stderr, "%s size mismatch: got=%zu expected=%zu\n", name, got.size(), expected.size());
        return 1;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (!close_enough(got[i], expected[i], 1.0e-4f)) {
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

    {
        std::vector<float> src = {
            1.0f, 2.0f, 3.0f, 99.0f,
            4.0f, 5.0f, 6.0f, 99.0f,
        };
        std::vector<float> dst(10, 0.0f);
        std::vector<float> expected = {
            1.0f, 2.0f, 3.0f, 0.0f, 0.0f,
            4.0f, 5.0f, 6.0f, 0.0f, 0.0f,
        };
        MUdeviceptr d_src = copy_to_device(src);
        MUdeviceptr d_dst = copy_to_device(dst);
        triton_copy_from_mat_f32((float*)d_dst, (const float*)d_src, 2, 3, 5, 4, nullptr);
        muCtxSynchronize();
        int failed = check_vec("copy_from_mat", copy_from_device(d_dst, dst.size()), expected);
        muMemFree(d_src);
        muMemFree(d_dst);
        if (failed) return 2;
    }

    {
        std::vector<float> src = {
            1.0f, 2.0f, 3.0f, 99.0f,
            4.0f, 5.0f, 6.0f, 99.0f,
        };
        std::vector<float> dst(12, 0.0f);
        std::vector<float> expected = {
            1.0f, 4.0f, 0.0f, 0.0f,
            2.0f, 5.0f, 0.0f, 0.0f,
            3.0f, 6.0f, 0.0f, 0.0f,
        };
        MUdeviceptr d_src = copy_to_device(src);
        MUdeviceptr d_dst = copy_to_device(dst);
        triton_copy_from_mat_trans_f32((float*)d_dst, (const float*)d_src, 2, 3, 4, 4, nullptr);
        muCtxSynchronize();
        int failed = check_vec("copy_from_mat_trans", copy_from_device(d_dst, dst.size()), expected);
        muMemFree(d_src);
        muMemFree(d_dst);
        if (failed) return 3;
    }

    {
        std::vector<float> dst = {
            10.0f, 20.0f, 30.0f, 0.0f,
            40.0f, 50.0f, 60.0f, 0.0f,
        };
        std::vector<float> src = {
            1.0f, 4.0f, 0.0f,
            2.0f, 5.0f, 0.0f,
            3.0f, 6.0f, 0.0f,
        };
        std::vector<float> expected = {
            10.5f, 21.0f, 31.5f, 0.0f,
            42.0f, 52.5f, 63.0f, 0.0f,
        };
        MUdeviceptr d_src = copy_to_device(src);
        MUdeviceptr d_dst = copy_to_device(dst);
        triton_add_mat_trans_f32((float*)d_dst, (const float*)d_src, 2, 3, 4, 3, 0.5f, nullptr);
        muCtxSynchronize();
        int failed = check_vec("add_mat_trans", copy_from_device(d_dst, dst.size()), expected);
        muMemFree(d_src);
        muMemFree(d_dst);
        if (failed) return 4;
    }

    {
        std::vector<float> dst = {1.0f, 2.0f, 3.0f, 4.0f};
        std::vector<float> src = {
            1.0f, 2.0f, 3.0f, 4.0f,
            5.0f, 6.0f, 7.0f, 8.0f,
            9.0f, 10.0f, 11.0f, 12.0f,
            13.0f, 14.0f, 15.0f, 16.0f,
        };
        std::vector<float> expected = {25.0f, 30.0f, 43.0f, 48.0f};
        MUdeviceptr d_src = copy_to_device(src);
        MUdeviceptr d_dst = copy_to_device(dst);
        triton_add_mat_blocks_f32((float*)d_dst, (const float*)d_src, 2, 2, 2, 4, 2, 2, 1.0f, nullptr);
        muCtxSynchronize();
        int failed = check_vec("add_mat_blocks", copy_from_device(d_dst, dst.size()), expected);
        muMemFree(d_src);
        muMemFree(d_dst);
        if (failed) return 5;
    }

    {
        std::vector<float> dst = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
        std::vector<float> src = {
            1.0f, 4.0f,
            2.0f, 5.0f,
            3.0f, 6.0f,
        };
        std::vector<float> expected = {2.0f, 4.0f, 6.0f, 8.0f, 10.0f, 12.0f};
        MUdeviceptr d_src = copy_to_device(src);
        MUdeviceptr d_dst = copy_to_device(dst);
        triton_add_mat_blocks_trans_f32((float*)d_dst, (const float*)d_src, 2, 3, 3, 2, 1, 1, 1.0f, nullptr);
        muCtxSynchronize();
        int failed = check_vec("add_mat_blocks_trans", copy_from_device(d_dst, dst.size()), expected);
        muMemFree(d_src);
        muMemFree(d_dst);
        if (failed) return 6;
    }

    {
        std::vector<float> dst(12, 1.0f);
        std::vector<float> src = {
            1.0f, 2.0f, 3.0f,
            4.0f, 5.0f, 6.0f,
        };
        std::vector<float> expected = {
            2.25f, 3.5f, 4.75f, 2.25f,
            6.0f, 7.25f, 8.5f, 6.0f,
            2.25f, 3.5f, 4.75f, 2.25f,
        };
        MUdeviceptr d_src = copy_to_device(src);
        MUdeviceptr d_dst = copy_to_device(dst);
        triton_add_mat_repeated_f32((float*)d_dst, (const float*)d_src, 3, 4, 4, 2, 3, 3, 1.25f, nullptr);
        muCtxSynchronize();
        int failed = check_vec("add_mat_repeated", copy_from_device(d_dst, dst.size()), expected);
        muMemFree(d_src);
        muMemFree(d_dst);
        if (failed) return 7;
    }

    {
        std::vector<float> src = {
            1.0f, 2.0f, 3.0f,
            4.0f, 5.0f, 6.0f,
            7.0f, 8.0f, 9.0f,
        };
        std::vector<float> dst(15, 0.0f);
        std::vector<float> expected = {
            1.0f, 2.0f, 3.0f,
            1.0f, 2.0f, 3.0f,
            4.0f, 5.0f, 6.0f,
            7.0f, 8.0f, 9.0f,
            7.0f, 8.0f, 9.0f,
        };
        MUdeviceptr d_src = copy_to_device(src);
        MUdeviceptr d_dst = copy_to_device(dst);
        triton_mat_copy_range_clamped_f32((float*)d_dst, (const float*)d_src, -1, 4, 3, 3, 3, 0, 2, nullptr);
        muCtxSynchronize();
        int failed = check_vec("mat_copy_range_clamped", copy_from_device(d_dst, dst.size()), expected);
        muMemFree(d_src);
        muMemFree(d_dst);
        if (failed) return 8;
    }

    {
        std::vector<float> C = {1.0f, 2.0f, 3.0f, 4.0f};
        std::vector<float> A = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
        std::vector<float> B = {7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
        std::vector<float> expected = {58.5f, 65.0f, 140.5f, 156.0f};
        MUdeviceptr d_C = copy_to_device(C);
        MUdeviceptr d_A = copy_to_device(A);
        MUdeviceptr d_B = copy_to_device(B);
        triton_add_mat_blockmat_f32((float*)d_C, (const float*)d_A, (const float*)d_B, 2, 2, 2, 3, 1, 3, 2, 2, 1.0f, 0.5f, nullptr);
        muCtxSynchronize();
        int failed = check_vec("add_mat_blockmat", copy_from_device(d_C, C.size()), expected);
        muMemFree(d_C);
        muMemFree(d_A);
        muMemFree(d_B);
        if (failed) return 9;
    }

    {
        std::vector<float> C = {1.0f, 2.0f, 3.0f, 4.0f};
        std::vector<float> A = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
        std::vector<float> B = {7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
        std::vector<float> expected = {50.5f, 69.0f, 123.5f, 169.0f};
        MUdeviceptr d_C = copy_to_device(C);
        MUdeviceptr d_A = copy_to_device(A);
        MUdeviceptr d_B = copy_to_device(B);
        triton_add_mat_blockmat_trans_f32((float*)d_C, (const float*)d_A, (const float*)d_B, 2, 2, 2, 3, 1, 2, 3, 3, 1.0f, 0.5f, nullptr);
        muCtxSynchronize();
        int failed = check_vec("add_mat_blockmat_trans", copy_from_device(d_C, C.size()), expected);
        muMemFree(d_C);
        muMemFree(d_A);
        muMemFree(d_B);
        if (failed) return 10;
    }

    {
        std::vector<float> B = {1.0f, 2.0f, 3.0f, 4.0f};
        std::vector<float> C = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
        std::vector<float> D = {7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
        std::vector<float> expected = {58.5f, 65.0f, 140.5f, 156.0f};
        MUdeviceptr d_B = copy_to_device(B);
        MUdeviceptr d_C = copy_to_device(C);
        MUdeviceptr d_D = copy_to_device(D);
        triton_block_add_mat_mat_f32((float*)d_B, (const float*)d_C, (const float*)d_D, 2, 2, 2, 3, 1, 2, 1, 3, 1.0f, 0.5f, nullptr);
        muCtxSynchronize();
        int failed = check_vec("block_add_mat_mat", copy_from_device(d_B, B.size()), expected);
        muMemFree(d_B);
        muMemFree(d_C);
        muMemFree(d_D);
        if (failed) return 11;
    }

    muDevicePrimaryCtxRelease(device);
    return 0;
}
"""


def _run_cxx_smoke_test(out_dir: Path, env: dict[str, str]) -> dict[str, object]:
    musa_home = Path(env["MUSA_HOME"])
    generated_dir = TRITON_ROOT / "generated" / "cudamatrix"
    if not (generated_dir / "triton_mat_copy_ext.cc").exists():
        return {"status": "skipped", "reason": "generated launcher .cc not present"}
    if not list(generated_dir.glob("triton_*mat*_mubin.h")):
        return {"status": "skipped", "reason": "mat_copy_ext mubin headers not present"}

    src = out_dir / "mat_copy_ext_smoke.cpp"
    src.write_text(CXX_SMOKE_TEST, encoding="utf-8")
    binary = out_dir / "mat_copy_ext_smoke"
    compile_cmd = [
        "g++",
        "-std=c++17",
        "-fPIC",
        f"-I{musa_home / 'include'}",
        f"-I{generated_dir}",
        str(src),
        str(generated_dir / "triton_mat_copy_ext.cc"),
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
        "mat_copy_ext",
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
        reason = "direct MUSA mat_copy_ext smoke failed"

    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "mat_copy_ext",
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
    return 0 if status in {"passed", "passed_with_known_failures"} and direct_summary.get("status") == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
