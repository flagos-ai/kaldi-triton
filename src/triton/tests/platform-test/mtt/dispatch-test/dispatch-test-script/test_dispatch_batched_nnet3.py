#!/usr/bin/env python3
"""MTT dispatch-test module for cudadecoder/batched_nnet3."""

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
#include <stdint.h>
#include <vector>

#include <musa.h>

#include "triton_batched_nnet3.h"

static bool close_enough(float got, float expected, float atol) {
    const float rtol = 1.0e-5f;
    return std::fabs(got - expected) <= (atol + rtol * std::fabs(expected));
}

static void check_mu(MUresult result, const char* what, int code) {
    if (result != MUSA_SUCCESS) {
        std::fprintf(stderr, "%s failed: %d\n", what, static_cast<int>(result));
        std::exit(code);
    }
}

static MUdeviceptr alloc_copy(const void* src, size_t bytes, const char* label, int code) {
    MUdeviceptr ptr;
    check_mu(muMemAlloc(&ptr, bytes), label, code);
    check_mu(muMemcpyHtoD(ptr, src, bytes), label, code + 100);
    return ptr;
}

static bool expect_array(const char* label, const std::vector<float>& got, const std::vector<float>& expected, float atol) {
    if (got.size() != expected.size()) {
        std::fprintf(stderr, "%s size mismatch: got=%zu expected=%zu\n", label, got.size(), expected.size());
        return false;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (!close_enough(got[i], expected[i], atol)) {
            std::fprintf(stderr, "%s mismatch at %zu: got=%f expected=%f\n", label, i, got[i], expected[i]);
            return false;
        }
    }
    return true;
}

static std::vector<float> copy_device(MUdeviceptr ptr, size_t count, const char* label, int code) {
    std::vector<float> out(count, 0.0f);
    check_mu(muMemcpyDtoH(out.data(), ptr, count * sizeof(float)), label, code);
    return out;
}

static void set_frame(
    std::vector<float>& data,
    int batch,
    int frame,
    int max_frames,
    int input_dim,
    const std::vector<float>& values) {
    for (int dim = 0; dim < input_dim; ++dim) {
        data[(batch * max_frames + frame) * input_dim + dim] = values[dim];
    }
}

static std::vector<float> context_frame(
    const std::vector<float>& contexts,
    int channel,
    int frame,
    int total_context,
    int input_dim) {
    std::vector<float> out(input_dim, 0.0f);
    const int base = channel * total_context * input_dim + frame * input_dim;
    for (int dim = 0; dim < input_dim; ++dim) {
        out[dim] = contexts[base + dim];
    }
    return out;
}

int main() {
    MUdevice device;
    MUcontext ctx;
    check_mu(muInit(0), "muInit", 1);
    check_mu(muDeviceGet(&device, 0), "muDeviceGet", 2);
    check_mu(muDevicePrimaryCtxRetain(&ctx, device), "muDevicePrimaryCtxRetain", 3);
    check_mu(muCtxSetCurrent(ctx), "muCtxSetCurrent", 4);

    int failures = 0;

    {
        const int batch_size = 2;
        const int input_dim = 4;
        const int ivector_dim = 3;
        const int total_left = 2;
        const int total_context = 5;
        const int max_frames = 6;
        const int context_channel_stride = total_context * input_dim;
        const int frame_stride = input_dim;
        const int batch_stride = max_frames * input_dim;

        std::vector<float> contexts(2 * total_context * input_dim, 0.0f);
        for (int channel = 0; channel < 2; ++channel) {
            for (int frame = 0; frame < total_context; ++frame) {
                for (int dim = 0; dim < input_dim; ++dim) {
                    contexts[channel * context_channel_stride + frame * input_dim + dim] =
                        100.0f * channel + 10.0f * frame + static_cast<float>(dim);
                }
            }
        }
        std::vector<float> features0 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        std::vector<float> features1 = {201, 202, 203, 204, 205, 206, 207, 208};
        std::vector<float> ivec0 = {0.1f, 0.2f, 0.3f};
        std::vector<float> ivec1 = {1.1f, 1.2f, 1.3f};
        std::vector<float> out(batch_size * max_frames * input_dim, 0.0f);
        std::vector<float> out_ivectors(batch_size * ivector_dim, 0.0f);

        MUdeviceptr d_contexts = alloc_copy(contexts.data(), contexts.size() * sizeof(float), "build contexts", 10);
        MUdeviceptr d_features0 = alloc_copy(features0.data(), features0.size() * sizeof(float), "build features0", 11);
        MUdeviceptr d_features1 = alloc_copy(features1.data(), features1.size() * sizeof(float), "build features1", 12);
        MUdeviceptr d_ivec0 = alloc_copy(ivec0.data(), ivec0.size() * sizeof(float), "build ivec0", 13);
        MUdeviceptr d_ivec1 = alloc_copy(ivec1.data(), ivec1.size() * sizeof(float), "build ivec1", 14);
        MUdeviceptr d_out = alloc_copy(out.data(), out.size() * sizeof(float), "build out", 15);
        MUdeviceptr d_out_ivectors = alloc_copy(out_ivectors.data(), out_ivectors.size() * sizeof(float), "build out ivec", 16);
        std::vector<int64_t> assign = {
            0, 0, 3, static_cast<int64_t>(d_features0), static_cast<int64_t>(d_ivec0), 0,
            1, 2, 2, static_cast<int64_t>(d_features1), static_cast<int64_t>(d_ivec1), 0,
        };
        MUdeviceptr d_assign = alloc_copy(assign.data(), assign.size() * sizeof(int64_t), "build assign", 17);

        triton_build_batch_with_context_f32(
            reinterpret_cast<const int64_t*>(d_assign),
            reinterpret_cast<const float*>(d_contexts),
            reinterpret_cast<float*>(d_out),
            reinterpret_cast<float*>(d_out_ivectors),
            batch_size,
            input_dim,
            ivector_dim,
            total_left,
            context_channel_stride,
            frame_stride,
            batch_stride,
            frame_stride,
            frame_stride,
            ivector_dim,
            nullptr);
        check_mu(muCtxSynchronize(), "build sync", 18);

        std::vector<float> expected_out(batch_size * max_frames * input_dim, 0.0f);
        set_frame(expected_out, 0, 0, max_frames, input_dim, {1, 2, 3, 4});
        set_frame(expected_out, 0, 1, max_frames, input_dim, {1, 2, 3, 4});
        set_frame(expected_out, 0, 2, max_frames, input_dim, {1, 2, 3, 4});
        set_frame(expected_out, 0, 3, max_frames, input_dim, {5, 6, 7, 8});
        set_frame(expected_out, 0, 4, max_frames, input_dim, {9, 10, 11, 12});
        set_frame(expected_out, 1, 0, max_frames, input_dim, context_frame(contexts, 1, 0, total_context, input_dim));
        set_frame(expected_out, 1, 1, max_frames, input_dim, context_frame(contexts, 1, 1, total_context, input_dim));
        set_frame(expected_out, 1, 2, max_frames, input_dim, {201, 202, 203, 204});
        set_frame(expected_out, 1, 3, max_frames, input_dim, {205, 206, 207, 208});
        std::vector<float> expected_ivectors = {0.1f, 0.2f, 0.3f, 1.1f, 1.2f, 1.3f};

        failures += expect_array("build_batch_with_context", copy_device(d_out, out.size(), "build copy", 19), expected_out, 1.0e-5f) ? 0 : 1;
        failures += expect_array("build_batch_with_context/ivectors", copy_device(d_out_ivectors, out_ivectors.size(), "build ivec copy", 20), expected_ivectors, 1.0e-5f) ? 0 : 1;

        muMemFree(d_contexts);
        muMemFree(d_features0);
        muMemFree(d_features1);
        muMemFree(d_ivec0);
        muMemFree(d_ivec1);
        muMemFree(d_out);
        muMemFree(d_out_ivectors);
        muMemFree(d_assign);
    }

    {
        const int batch_size = 1;
        const int input_dim = 4;
        const int ivector_dim = 2;
        const int total_right = 2;
        const int total_context = 4;
        const int max_frames = 5;
        const int context_channel_stride = total_context * input_dim;
        const int frame_stride = input_dim;
        const int batch_stride = max_frames * input_dim;

        std::vector<float> contexts = {
            10, 11, 12, 13,
            20, 21, 22, 23,
            30, 31, 32, 33,
            40, 41, 42, 43,
        };
        std::vector<float> ivec = {3.0f, 4.0f};
        std::vector<float> out(batch_size * max_frames * input_dim, 0.0f);
        std::vector<float> out_ivectors(batch_size * ivector_dim, 0.0f);
        std::vector<int64_t> assign = {0, 2, 0, 0, 0, 0};

        MUdeviceptr d_contexts = alloc_copy(contexts.data(), contexts.size() * sizeof(float), "flush contexts", 30);
        MUdeviceptr d_ivec = alloc_copy(ivec.data(), ivec.size() * sizeof(float), "flush ivec", 31);
        assign[4] = static_cast<int64_t>(d_ivec);
        MUdeviceptr d_assign = alloc_copy(assign.data(), assign.size() * sizeof(int64_t), "flush assign", 32);
        MUdeviceptr d_out = alloc_copy(out.data(), out.size() * sizeof(float), "flush out", 33);
        MUdeviceptr d_out_ivectors = alloc_copy(out_ivectors.data(), out_ivectors.size() * sizeof(float), "flush out ivec", 34);

        triton_build_batch_with_context_context_flush_f32(
            reinterpret_cast<const int64_t*>(d_assign),
            reinterpret_cast<const float*>(d_contexts),
            reinterpret_cast<float*>(d_out),
            reinterpret_cast<float*>(d_out_ivectors),
            batch_size,
            input_dim,
            ivector_dim,
            total_right,
            context_channel_stride,
            frame_stride,
            batch_stride,
            frame_stride,
            ivector_dim,
            nullptr);
        check_mu(muCtxSynchronize(), "flush sync", 35);

        std::vector<float> expected_out(batch_size * max_frames * input_dim, 0.0f);
        set_frame(expected_out, 0, 0, max_frames, input_dim, {10, 11, 12, 13});
        set_frame(expected_out, 0, 1, max_frames, input_dim, {20, 21, 22, 23});
        set_frame(expected_out, 0, 2, max_frames, input_dim, {20, 21, 22, 23});
        set_frame(expected_out, 0, 3, max_frames, input_dim, {20, 21, 22, 23});
        failures += expect_array("context_flush", copy_device(d_out, out.size(), "flush copy", 36), expected_out, 1.0e-5f) ? 0 : 1;
        failures += expect_array("context_flush/ivectors", copy_device(d_out_ivectors, out_ivectors.size(), "flush ivec copy", 37), ivec, 1.0e-5f) ? 0 : 1;

        muMemFree(d_contexts);
        muMemFree(d_ivec);
        muMemFree(d_assign);
        muMemFree(d_out);
        muMemFree(d_out_ivectors);
    }

    {
        const int batch_size = 2;
        const int input_dim = 4;
        const int total_left = 2;
        const int total_right = 2;
        const int total_context = 4;
        const int max_frames = 6;
        const int context_channel_stride = total_context * input_dim;
        const int frame_stride = input_dim;
        const int batch_stride = max_frames * input_dim;

        std::vector<float> batch(batch_size * max_frames * input_dim, 0.0f);
        for (int slot = 0; slot < batch_size; ++slot) {
            for (int frame = 0; frame < max_frames; ++frame) {
                for (int dim = 0; dim < input_dim; ++dim) {
                    batch[(slot * max_frames + frame) * input_dim + dim] =
                        100.0f * slot + 10.0f * frame + static_cast<float>(dim);
                }
            }
        }
        std::vector<float> contexts(batch_size * total_context * input_dim, 0.0f);
        std::vector<int64_t> assign = {
            0, 0, 3, 0, 0, 0,
            1, 2, 2, 0, 0, 0,
        };

        MUdeviceptr d_assign = alloc_copy(assign.data(), assign.size() * sizeof(int64_t), "save assign", 50);
        MUdeviceptr d_contexts = alloc_copy(contexts.data(), contexts.size() * sizeof(float), "save contexts", 51);
        MUdeviceptr d_batch = alloc_copy(batch.data(), batch.size() * sizeof(float), "save batch", 52);

        triton_save_context_from_batch_f32(
            reinterpret_cast<const int64_t*>(d_assign),
            reinterpret_cast<float*>(d_contexts),
            reinterpret_cast<const float*>(d_batch),
            batch_size,
            input_dim,
            total_left,
            total_right,
            total_context,
            context_channel_stride,
            frame_stride,
            batch_stride,
            frame_stride,
            nullptr);
        check_mu(muCtxSynchronize(), "save sync", 53);

        std::vector<float> expected(batch_size * total_context * input_dim, 0.0f);
        for (int frame = 0; frame < total_context; ++frame) {
            for (int dim = 0; dim < input_dim; ++dim) {
                expected[0 * context_channel_stride + frame * input_dim + dim] =
                    batch[(0 * max_frames + frame + 1) * input_dim + dim];
                expected[1 * context_channel_stride + frame * input_dim + dim] =
                    batch[(1 * max_frames + frame) * input_dim + dim];
            }
        }
        failures += expect_array("save_context_from_batch", copy_device(d_contexts, contexts.size(), "save copy", 54), expected, 1.0e-5f) ? 0 : 1;

        muMemFree(d_assign);
        muMemFree(d_contexts);
        muMemFree(d_batch);
    }

    muDevicePrimaryCtxRelease(device);
    return failures == 0 ? 0 : 100 + failures;
}
"""


def _run_cxx_smoke_test(out_dir: Path, env: dict[str, str]) -> dict[str, object]:
    musa_home = Path(env["MUSA_HOME"])
    generated_dir = TRITON_ROOT / "generated" / "cudadecoder"
    required = [
        generated_dir / "triton_batched_nnet3.cc",
        generated_dir / "triton_batched_nnet3.h",
        generated_dir / "triton_build_batch_with_context_f32_mubin.h",
        generated_dir / "triton_build_batch_with_context_context_flush_f32_mubin.h",
        generated_dir / "triton_save_context_from_batch_f32_mubin.h",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        return {"status": "skipped", "reason": "generated batched_nnet3 files not present", "missing": missing}

    src = out_dir / "batched_nnet3_smoke.cpp"
    src.write_text(CXX_SMOKE_TEST, encoding="utf-8")
    binary = out_dir / "batched_nnet3_smoke"
    compile_cmd = [
        "g++",
        "-std=c++17",
        "-fPIC",
        f"-I{musa_home / 'include'}",
        f"-I{generated_dir}",
        str(src),
        str(generated_dir / "triton_batched_nnet3.cc"),
        f"-L{musa_home / 'lib'}",
        f"-Wl,-rpath,{musa_home / 'lib'}",
        "-lmusa",
        "-lm",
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
        "passed_count": 3 if run_proc.returncode == 0 else 0,
        "failed_count": 0 if run_proc.returncode == 0 else 1,
        "case_count": 3,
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
        "batched_nnet3",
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
        reason = "direct MUSA batched_nnet3 C ABI smoke failed"

    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "batched_nnet3",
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
