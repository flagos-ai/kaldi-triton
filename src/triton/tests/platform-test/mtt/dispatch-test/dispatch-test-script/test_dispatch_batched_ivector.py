#!/usr/bin/env python3
"""MTT dispatch-test module for cudafeat/batched_ivector."""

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

#include "triton_batched_ivector.h"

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

static void fill_lane(std::vector<int32_t>& lanes, int lane, int channel, int chunk_frames, int current_frame, int last) {
    const int base = lane * 7;
    lanes[base + 0] = channel;
    lanes[base + 1] = 0;
    lanes[base + 2] = 0;
    lanes[base + 3] = chunk_frames;
    lanes[base + 4] = current_frame;
    lanes[base + 5] = last;
    lanes[base + 6] = 0;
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

int main() {
    MUdevice device;
    MUcontext ctx;
    check_mu(muInit(0), "muInit", 1);
    check_mu(muDeviceGet(&device, 0), "muDeviceGet", 2);
    check_mu(muDevicePrimaryCtxRetain(&ctx, device), "muDevicePrimaryCtxRetain", 3);
    check_mu(muCtxSetCurrent(ctx), "muCtxSetCurrent", 4);

    int failures = 0;

    {
        const int chunk_frames = 2, num_cols = 3, num_lanes = 1, ldf = 3, stride = 6;
        std::vector<float> feats = {1.0f, 2.0f, -3.0f, 4.0f, -5.0f, 6.0f};
        std::vector<float> out(6, 0.0f);
        std::vector<float> expected = {1.0f, 4.0f, 9.0f, 16.0f, 25.0f, 36.0f};
        MUdeviceptr d_feats = alloc_copy(feats.data(), feats.size() * sizeof(float), "square feats", 10);
        MUdeviceptr d_out = alloc_copy(out.data(), out.size() * sizeof(float), "square out", 11);
        triton_batched_square_matrix_f32((const float*)d_feats, ldf, stride, (float*)d_out, ldf, stride, chunk_frames, num_cols, num_lanes, nullptr);
        check_mu(muCtxSynchronize(), "square sync", 12);
        failures += expect_array("square_matrix", copy_device(d_out, out.size(), "square copy", 13), expected, 1.0e-5f) ? 0 : 1;
        muMemFree(d_feats); muMemFree(d_out);
    }

    {
        const int chunk_size = 4, num_gauss = 3, right = 1, num_lanes = 1, ldp = 3, stridep = 12;
        std::vector<int32_t> lanes(7, 0);
        fill_lane(lanes, 0, 0, chunk_size, 0, 0);
        std::vector<float> post = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        std::vector<float> expected = {0, 0, 0, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        MUdeviceptr d_lanes = alloc_copy(lanes.data(), lanes.size() * sizeof(int32_t), "zero lanes", 20);
        MUdeviceptr d_post = alloc_copy(post.data(), post.size() * sizeof(float), "zero post", 21);
        triton_batched_zero_invalid_posteriors_f32((const int32_t*)d_lanes, (float*)d_post, ldp, stridep, chunk_size, num_gauss, right, num_lanes, nullptr);
        check_mu(muCtxSynchronize(), "zero sync", 22);
        failures += expect_array("zero_invalid_posteriors", copy_device(d_post, post.size(), "zero copy", 23), expected, 1.0e-5f) ? 0 : 1;
        muMemFree(d_lanes); muMemFree(d_post);
    }

    {
        const int chunk_size = 2, feat_dim = 3, num_lanes = 1, ldi = 3, ldst = 3, ldo = 3;
        std::vector<int32_t> lanes(7, 0);
        fill_lane(lanes, 0, 0, chunk_size, 0, 1);
        std::vector<float> feats = {1, 2, 3, 4, 5, 6};
        std::vector<float> stash = {0, 0, 0};
        std::vector<float> out(6, 0.0f);
        MUdeviceptr d_lanes = alloc_copy(lanes.data(), lanes.size() * sizeof(int32_t), "splice lanes", 30);
        MUdeviceptr d_feats = alloc_copy(feats.data(), feats.size() * sizeof(float), "splice feats", 31);
        MUdeviceptr d_stash = alloc_copy(stash.data(), stash.size() * sizeof(float), "splice stash", 32);
        MUdeviceptr d_out = alloc_copy(out.data(), out.size() * sizeof(float), "splice out", 33);
        triton_batched_splice_features_f32((const int32_t*)d_lanes, (const float*)d_feats, ldi, 6, (const float*)d_stash, ldst, 3, (float*)d_out, ldo, 6, chunk_size, feat_dim, 0, 0, num_lanes, nullptr);
        check_mu(muCtxSynchronize(), "splice sync", 34);
        failures += expect_array("splice_features", copy_device(d_out, out.size(), "splice copy", 35), feats, 1.0e-5f) ? 0 : 1;
        muMemFree(d_lanes); muMemFree(d_feats); muMemFree(d_stash); muMemFree(d_out);
    }

    {
        const int chunk_size = 1, feat_dim = 2, num_lanes = 1, ssize = 2, ldf = 2, lds = 2;
        std::vector<int32_t> lanes(7, 0);
        fill_lane(lanes, 0, 0, chunk_size, 0, 1);
        std::vector<float> feats = {1, 2};
        std::vector<float> stash = {5, 6, 7, 8};
        std::vector<float> expected = {7, 8, 1, 2};
        MUdeviceptr d_lanes = alloc_copy(lanes.data(), lanes.size() * sizeof(int32_t), "stash lanes", 40);
        MUdeviceptr d_feats = alloc_copy(feats.data(), feats.size() * sizeof(float), "stash feats", 41);
        MUdeviceptr d_stash = alloc_copy(stash.data(), stash.size() * sizeof(float), "stash", 42);
        // The shift kernel reads from an immutable snapshot of the stash
        // (arg 2, stash layout/strides); ldf/stridef are ABI-only.
        MUdeviceptr d_stash_snap = alloc_copy(stash.data(), stash.size() * sizeof(float), "stash snapshot", 45);
        triton_batched_shift_feats_f32((const int32_t*)d_lanes, (const float*)d_stash_snap, ldf, 2, (float*)d_stash, ssize, lds, 4, chunk_size, feat_dim, num_lanes, nullptr);
        triton_batched_stash_feats_f32((const int32_t*)d_lanes, (const float*)d_feats, ldf, 2, (float*)d_stash, ssize, lds, 4, chunk_size, feat_dim, num_lanes, nullptr);
        check_mu(muCtxSynchronize(), "stash sync", 43);
        failures += expect_array("shift_and_stash_feats", copy_device(d_stash, stash.size(), "stash copy", 44), expected, 1.0e-5f) ? 0 : 1;
        muMemFree(d_lanes); muMemFree(d_feats); muMemFree(d_stash); muMemFree(d_stash_snap);
    }

    {
        const int num_lanes = 1, ivector_dim = 3, ldq = 3, strideq = 9, stridel = 3;
        std::vector<int32_t> lanes(7, 0);
        fill_lane(lanes, 0, 0, 4, 0, 1);
        std::vector<float> quadratic(9, 0.0f);
        std::vector<float> linear(3, 0.0f);
        std::vector<float> expected_q = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        std::vector<float> expected_l = {0.5f, 0.0f, 0.0f};
        MUdeviceptr d_lanes = alloc_copy(lanes.data(), lanes.size() * sizeof(int32_t), "ulq lanes", 50);
        MUdeviceptr d_q = alloc_copy(quadratic.data(), quadratic.size() * sizeof(float), "ulq q", 51);
        MUdeviceptr d_l = alloc_copy(linear.data(), linear.size() * sizeof(float), "ulq l", 52);
        triton_batched_update_linear_quadratic_f32((const int32_t*)d_lanes, (float*)d_q, ldq, strideq, (float*)d_l, stridel, ivector_dim, 0.5f, 1.0f, 0, num_lanes, nullptr);
        check_mu(muCtxSynchronize(), "ulq sync", 53);
        failures += expect_array("update_linear_quadratic/q", copy_device(d_q, quadratic.size(), "ulq q copy", 54), expected_q, 1.0e-5f) ? 0 : 1;
        failures += expect_array("update_linear_quadratic/l", copy_device(d_l, linear.size(), "ulq l copy", 55), expected_l, 1.0e-5f) ? 0 : 1;
        muMemFree(d_lanes); muMemFree(d_q); muMemFree(d_l);
    }

    {
        const int num_lanes = 1, num_gauss = 1, feat_dim = 2, ivector_dim = 3, lds = 3, ldx = 2, stridex = 2, stridel = 3;
        std::vector<float> sigma = {1, 2, 3, 4, 5, 6};
        std::vector<float> X = {0.5f, 2.0f};
        std::vector<float> linear(3, 0.0f);
        std::vector<float> expected = {8.5f, 11.0f, 13.5f};
        MUdeviceptr d_sigma = alloc_copy(sigma.data(), sigma.size() * sizeof(float), "clt sigma", 60);
        MUdeviceptr d_X = alloc_copy(X.data(), X.size() * sizeof(float), "clt X", 61);
        MUdeviceptr d_linear = alloc_copy(linear.data(), linear.size() * sizeof(float), "clt linear", 62);
        triton_batched_compute_linear_term_f32((const float*)d_sigma, lds, (const float*)d_X, ldx, stridex, (float*)d_linear, stridel, num_gauss, feat_dim, ivector_dim, num_lanes, nullptr);
        check_mu(muCtxSynchronize(), "clt sync", 63);
        failures += expect_array("compute_linear_term", copy_device(d_linear, linear.size(), "clt copy", 64), expected, 1.0e-5f) ? 0 : 1;
        muMemFree(d_sigma); muMemFree(d_X); muMemFree(d_linear);
    }

    {
        const int n = 3, lda = 3, num_lanes = 1;
        std::vector<int32_t> lanes(7, 0);
        fill_lane(lanes, 0, 0, 0, 0, 1);
        std::vector<float> packed = {1, 2, 3, 4, 5, 6};
        std::vector<float> dense(9, 0.0f);
        std::vector<float> expected = {1, 2, 4, 2, 3, 5, 4, 5, 6};
        MUdeviceptr d_lanes = alloc_copy(lanes.data(), lanes.size() * sizeof(int32_t), "sp lanes", 70);
        MUdeviceptr d_packed = alloc_copy(packed.data(), packed.size() * sizeof(float), "sp packed", 71);
        MUdeviceptr d_dense = alloc_copy(dense.data(), dense.size() * sizeof(float), "sp dense", 72);
        triton_batched_convert_sp_to_dense_f32((const int32_t*)d_lanes, (const float*)d_packed, 6, (float*)d_dense, lda, 9, n, num_lanes, nullptr);
        check_mu(muCtxSynchronize(), "sp sync", 73);
        failures += expect_array("convert_sp_to_dense", copy_device(d_dense, dense.size(), "sp copy", 74), expected, 1.0e-5f) ? 0 : 1;
        muMemFree(d_lanes); muMemFree(d_packed); muMemFree(d_dense);
    }

    {
        const int chunk_size = 2, num_gauss = 3, ldp = 3, num_lanes = 1;
        std::vector<int32_t> lanes(7, 0);
        fill_lane(lanes, 0, 0, 0, 0, 1);
        std::vector<float> post = {1, 2, 3, 4, 5, 6};
        std::vector<float> gamma(3, 0.0f);
        std::vector<float> expected = {2.5f, 3.5f, 4.5f};
        MUdeviceptr d_lanes = alloc_copy(lanes.data(), lanes.size() * sizeof(int32_t), "sum lanes", 80);
        MUdeviceptr d_post = alloc_copy(post.data(), post.size() * sizeof(float), "sum post", 81);
        MUdeviceptr d_gamma = alloc_copy(gamma.data(), gamma.size() * sizeof(float), "sum gamma", 82);
        triton_batched_sum_posteriors_f32((const int32_t*)d_lanes, (const float*)d_post, ldp, 6, (float*)d_gamma, 3, chunk_size, num_gauss, 0.5f, num_lanes, nullptr);
        check_mu(muCtxSynchronize(), "sum sync", 83);
        failures += expect_array("sum_posteriors", copy_device(d_gamma, gamma.size(), "sum copy", 84), expected, 1.0e-5f) ? 0 : 1;
        muMemFree(d_lanes); muMemFree(d_post); muMemFree(d_gamma);
    }

    {
        const int num_gauss = 3, feat_dim = 2, num_lanes = 1, strideg = 3, ldx = 2, stridex = 6;
        std::vector<int32_t> lanes(7, 0);
        fill_lane(lanes, 0, 0, 0, 0, 1);
        std::vector<float> gamma = {1, 2, 3};
        std::vector<float> X = {1, 2, 3, 4, 5, 6};
        std::vector<float> zeros_gamma(3, 0.0f);
        std::vector<float> zeros_X(6, 0.0f);
        MUdeviceptr d_lanes = alloc_copy(lanes.data(), lanes.size() * sizeof(int32_t), "init lanes", 90);
        MUdeviceptr d_gamma = alloc_copy(gamma.data(), gamma.size() * sizeof(float), "init gamma", 91);
        MUdeviceptr d_X = alloc_copy(X.data(), X.size() * sizeof(float), "init X", 92);
        triton_batched_initialize_channels_f32((const int32_t*)d_lanes, (float*)d_gamma, strideg, (float*)d_X, ldx, stridex, num_gauss, feat_dim, num_lanes, nullptr);
        check_mu(muCtxSynchronize(), "init sync", 93);
        failures += expect_array("initialize_channels/gamma", copy_device(d_gamma, gamma.size(), "init gamma copy", 94), zeros_gamma, 1.0e-5f) ? 0 : 1;
        failures += expect_array("initialize_channels/X", copy_device(d_X, X.size(), "init X copy", 95), zeros_X, 1.0e-5f) ? 0 : 1;
        muMemFree(d_lanes); muMemFree(d_gamma); muMemFree(d_X);
    }

    {
        const int num_gauss = 3, feat_dim = 2, num_lanes = 1, strideg = 3, ldx = 2, stridex = 6, lds = 2, strides = 6;
        std::vector<int32_t> lanes(7, 0);
        fill_lane(lanes, 0, 0, 0, 0, 1);
        std::vector<float> gamma = {1, 2, 3};
        std::vector<float> gamma_stash = {10, 20, 30};
        std::vector<float> X = {1, 2, 3, 4, 5, 6};
        std::vector<float> X_stash = {10, 20, 30, 40, 50, 60};
        std::vector<float> expected_gamma = {11, 22, 33};
        std::vector<float> expected_X = {11, 22, 33, 44, 55, 66};
        MUdeviceptr d_lanes = alloc_copy(lanes.data(), lanes.size() * sizeof(int32_t), "apply lanes", 100);
        MUdeviceptr d_gamma = alloc_copy(gamma.data(), gamma.size() * sizeof(float), "apply gamma", 101);
        MUdeviceptr d_gamma_stash = alloc_copy(gamma_stash.data(), gamma_stash.size() * sizeof(float), "apply gamma stash", 102);
        MUdeviceptr d_X = alloc_copy(X.data(), X.size() * sizeof(float), "apply X", 103);
        MUdeviceptr d_X_stash = alloc_copy(X_stash.data(), X_stash.size() * sizeof(float), "apply X stash", 104);
        triton_batched_apply_and_update_stash_f32((const int32_t*)d_lanes, (float*)d_gamma, (float*)d_gamma_stash, strideg, (float*)d_X, ldx, stridex, (float*)d_X_stash, lds, strides, num_gauss, feat_dim, num_lanes, nullptr);
        check_mu(muCtxSynchronize(), "apply sync", 105);
        failures += expect_array("apply_and_update_stash/gamma", copy_device(d_gamma, gamma.size(), "apply gamma copy", 106), expected_gamma, 1.0e-5f) ? 0 : 1;
        failures += expect_array("apply_and_update_stash/gamma_stash", copy_device(d_gamma_stash, gamma_stash.size(), "apply gamma stash copy", 107), expected_gamma, 1.0e-5f) ? 0 : 1;
        failures += expect_array("apply_and_update_stash/X", copy_device(d_X, X.size(), "apply X copy", 108), expected_X, 1.0e-5f) ? 0 : 1;
        failures += expect_array("apply_and_update_stash/X_stash", copy_device(d_X_stash, X_stash.size(), "apply X stash copy", 109), expected_X, 1.0e-5f) ? 0 : 1;
        muMemFree(d_lanes); muMemFree(d_gamma); muMemFree(d_gamma_stash); muMemFree(d_X); muMemFree(d_X_stash);
    }

    check_mu(muDevicePrimaryCtxRelease(device), "ctx release", 120);
    return failures == 0 ? 0 : 121;
}
"""


KERNEL_HEADERS = [
    "triton_batched_square_matrix_f32_mubin.h",
    "triton_batched_zero_invalid_posteriors_f32_mubin.h",
    "triton_batched_splice_features_f32_mubin.h",
    "triton_batched_shift_feats_f32_mubin.h",
    "triton_batched_stash_feats_f32_mubin.h",
    "triton_batched_update_linear_quadratic_f32_mubin.h",
    "triton_batched_compute_linear_term_f32_mubin.h",
    "triton_batched_convert_sp_to_dense_f32_mubin.h",
    "triton_batched_sum_posteriors_f32_mubin.h",
    "triton_batched_initialize_channels_f32_mubin.h",
    "triton_batched_apply_and_update_stash_f32_mubin.h",
]


def _run_cxx_smoke_test(out_dir: Path, env: dict[str, str]) -> dict[str, object]:
    musa_home = Path(env["MUSA_HOME"])
    generated_dir = TRITON_ROOT / "generated" / "cudafeat"
    missing = [
        name
        for name in ["triton_batched_ivector.cc", "triton_batched_ivector.h", *KERNEL_HEADERS]
        if not (generated_dir / name).exists()
    ]
    if missing:
        return {"status": "skipped", "reason": "generated batched_ivector artifacts missing", "missing": missing}

    src = out_dir / "batched_ivector_smoke.cpp"
    src.write_text(CXX_SMOKE_TEST, encoding="utf-8")
    binary = out_dir / "batched_ivector_smoke"
    compile_cmd = [
        "g++", "-std=c++17", "-fPIC",
        f"-I{musa_home / 'include'}", f"-I{generated_dir}",
        str(src), str(generated_dir / "triton_batched_ivector.cc"),
        f"-L{musa_home / 'lib'}", "-lmusa", "-lm",
        "-o", str(binary),
    ]
    compile_proc = subprocess.run(compile_cmd, capture_output=True, text=True, env=env)
    if compile_proc.returncode != 0:
        return {
            "status": "failed",
            "stage": "compile",
            "stdout": compile_proc.stdout,
            "stderr": compile_proc.stderr,
            "command": " ".join(compile_cmd),
        }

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
        str(KERNEL_TEST_SCRIPT),
        "--platform", "mtt",
        "--manifest", str(KERNEL_TEST_MANIFEST),
        "--module", "batched_ivector",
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
        passed = int(totals.get("passed", 0) or totals.get("case_passed", 0) or (1 if status == "passed" else 0))
        failed = int(totals.get("failed", 0) or totals.get("case_failed", 0) or 0)
        reason = "kernel-test summary available"
    if status in {"passed", "passed_with_known_failures"} and smoke_summary.get("status") != "passed":
        status = "failed"
        failed += 1
        reason = "direct MUSA Driver AOT smoke failed"

    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "batched_ivector",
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
    return 0 if completed.returncode == 0 and status in {"passed", "passed_with_known_failures"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
