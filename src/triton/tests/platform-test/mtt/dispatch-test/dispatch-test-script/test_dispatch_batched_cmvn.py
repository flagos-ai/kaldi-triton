#!/usr/bin/env python3
"""MTT dispatch-test module for cudafeat/batched_cmvn."""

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
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdint.h>
#include <vector>

#include <musa.h>

#include "triton_batched_cmvn.h"

static bool close_enough(float got, float expected, float atol) {
    const float rtol = 1.0e-5f;
    return std::fabs(got - expected) <= (atol + rtol * std::fabs(expected));
}

static void fill_lane(std::vector<int32_t>& lanes, int lane, int channel, int chunk_frames, int current_frame) {
    const int base = lane * 7;
    lanes[base + 0] = channel;
    lanes[base + 1] = 0;
    lanes[base + 2] = 0;
    lanes[base + 3] = chunk_frames;
    lanes[base + 4] = current_frame;
    lanes[base + 5] = 0;
    lanes[base + 6] = 0;
}

static void reference_compute_one(
    const float* data,
    int ldi,
    float* stats,
    int lds,
    int feat_dim,
    int chunk_size,
    int scf,
    int num_fragments,
    int chunk_frames,
    int current_frame) {
    for (int feat = 0; feat < feat_dim; ++feat) {
        float running = 0.0f;
        float running_sq = 0.0f;
        if (current_frame > 0) {
            const int prev_abs = current_frame - 1;
            const int prev_frag = (prev_abs / scf) % num_fragments;
            const int prev_sidx = feat * num_fragments + prev_frag;
            running = stats[prev_sidx * 2];
            running_sq = stats[prev_sidx * 2 + 1];
        }
        for (int f = 0; f < chunk_size; ++f) {
            const bool valid = f < chunk_frames;
            const float val = valid ? data[f * ldi + feat] : 0.0f;
            running += val;
            running_sq += val * val;
            const bool boundary = (f % scf) == (scf - 1);
            const bool last = f == (chunk_frames - 1);
            if (valid && (boundary || last)) {
                float write_sum = running;
                float write_sum_sq = running_sq;
                if (last && !boundary) {
                    const int in_frag = f % scf + 1;
                    const int pad = scf - in_frag;
                    write_sum += val * pad;
                    write_sum_sq += val * val * pad;
                }
                const int abs_frame = current_frame + f;
                const int frag = (abs_frame / scf) % num_fragments;
                const int sidx = feat * num_fragments + frag;
                stats[sidx * 2] = write_sum;
                stats[sidx * 2 + 1] = write_sum_sq;
            }
        }
    }
}

static void reference_apply_one(
    const float* data,
    int ldi,
    const float* stats,
    int lds,
    float* out,
    int ldo,
    int feat_dim,
    int chunk_size,
    int scf,
    int cmvn_window,
    int num_fragments,
    int chunk_frames,
    int current_frame) {
    for (int f = 0; f < chunk_size; ++f) {
        if (f >= chunk_frames) {
            break;
        }
        const int frame = current_frame + f;
        const int frag = (frame / scf) % num_fragments;
        const float window = static_cast<float>(std::min(frame + 1, cmvn_window));
        for (int feat = 0; feat < feat_dim; ++feat) {
            const int sidx = feat * num_fragments + frag;
            float sum = stats[sidx * 2];
            float sum_sq = stats[sidx * 2 + 1];
            if (frame >= cmvn_window) {
                const int old_frag = ((frame - cmvn_window) / scf) % num_fragments;
                const int old_sidx = feat * num_fragments + old_frag;
                sum -= stats[old_sidx * 2];
                sum_sq -= stats[old_sidx * 2 + 1];
            }
            const float mean = sum / window;
            float var = sum_sq / window - mean * mean;
            if (var < 1.0e-20f) var = 1.0e-20f;
            out[f * ldo + feat] = (data[f * ldi + feat] - mean) / std::sqrt(var);
        }
    }
}

static void check_mu(MUresult result, const char* what, int code) {
    if (result != MUSA_SUCCESS) {
        std::fprintf(stderr, "%s failed: %d\n", what, static_cast<int>(result));
        std::exit(code);
    }
}

int main() {
    MUdevice device;
    MUcontext ctx;
    check_mu(muInit(0), "muInit", 1);
    check_mu(muDeviceGet(&device, 0), "muDeviceGet", 2);
    check_mu(muDevicePrimaryCtxRetain(&ctx, device), "muDevicePrimaryCtxRetain", 3);
    check_mu(muCtxSetCurrent(ctx), "muCtxSetCurrent", 4);

    const int num_lanes = 2;
    const int num_channels = 2;
    const int chunk_size = 8;
    const int feat_dim = 4;
    const int ldi = 5;
    const int ldo = 5;
    const int scf = 2;
    const int cmvn_window = 4;
    const int num_fragments = (chunk_size + cmvn_window) / scf;
    const int stridei = chunk_size * ldi;
    const int strideo = chunk_size * ldo;
    const int lds = feat_dim * num_fragments * 2;

    std::vector<int32_t> lanes(num_lanes * 7, 0);
    fill_lane(lanes, 0, 0, chunk_size, 0);
    fill_lane(lanes, 1, 1, 6, 0);

    std::vector<float> input(num_lanes * stridei, 0.0f);
    for (int lane = 0; lane < num_lanes; ++lane) {
        for (int frame = 0; frame < chunk_size; ++frame) {
            for (int feat = 0; feat < feat_dim; ++feat) {
                input[lane * stridei + frame * ldi + feat] =
                    0.25f * static_cast<float>((lane + 1) * (frame + 1)) +
                    0.125f * static_cast<float>(feat + 1);
            }
        }
    }

    std::vector<float> expected_stats(num_channels * lds, 0.0f);
    for (int lane = 0; lane < num_lanes; ++lane) {
        const int channel = lanes[lane * 7 + 0];
        const int chunk_frames = lanes[lane * 7 + 3];
        const int current_frame = lanes[lane * 7 + 4];
        reference_compute_one(
            input.data() + lane * stridei,
            ldi,
            expected_stats.data() + channel * lds,
            lds,
            feat_dim,
            chunk_size,
            scf,
            num_fragments,
            chunk_frames,
            current_frame);
    }

    std::vector<float> expected_out(num_lanes * strideo, 0.0f);
    for (int lane = 0; lane < num_lanes; ++lane) {
        const int channel = lanes[lane * 7 + 0];
        const int chunk_frames = lanes[lane * 7 + 3];
        const int current_frame = lanes[lane * 7 + 4];
        reference_apply_one(
            input.data() + lane * stridei,
            ldi,
            expected_stats.data() + channel * lds,
            lds,
            expected_out.data() + lane * strideo,
            ldo,
            feat_dim,
            chunk_size,
            scf,
            cmvn_window,
            num_fragments,
            chunk_frames,
            current_frame);
    }

    std::vector<float> got_stats(num_channels * lds, 0.0f);
    std::vector<float> got_out(num_lanes * strideo, 0.0f);

    MUdeviceptr d_lanes, d_input, d_stats, d_out;
    check_mu(muMemAlloc(&d_lanes, lanes.size() * sizeof(int32_t)), "muMemAlloc lanes", 5);
    check_mu(muMemAlloc(&d_input, input.size() * sizeof(float)), "muMemAlloc input", 6);
    check_mu(muMemAlloc(&d_stats, got_stats.size() * sizeof(float)), "muMemAlloc stats", 7);
    check_mu(muMemAlloc(&d_out, got_out.size() * sizeof(float)), "muMemAlloc out", 8);
    check_mu(muMemcpyHtoD(d_lanes, lanes.data(), lanes.size() * sizeof(int32_t)), "muMemcpyHtoD lanes", 9);
    check_mu(muMemcpyHtoD(d_input, input.data(), input.size() * sizeof(float)), "muMemcpyHtoD input", 10);
    check_mu(muMemsetD8(d_stats, 0, got_stats.size() * sizeof(float)), "muMemsetD8 stats", 11);
    check_mu(muMemsetD8(d_out, 0, got_out.size() * sizeof(float)), "muMemsetD8 out", 12);

    triton_batched_compute_cmvn_stats_f32(
        reinterpret_cast<const int32_t*>(d_lanes),
        reinterpret_cast<const float*>(d_input),
        ldi,
        stridei,
        reinterpret_cast<float*>(d_stats),
        lds,
        feat_dim,
        chunk_size,
        scf,
        cmvn_window,
        num_fragments,
        num_lanes,
        nullptr);
    check_mu(muCtxSynchronize(), "compute synchronize", 13);
    check_mu(muMemcpyDtoH(got_stats.data(), d_stats, got_stats.size() * sizeof(float)), "muMemcpyDtoH stats", 14);

    for (size_t i = 0; i < got_stats.size(); ++i) {
        if (!close_enough(got_stats[i], expected_stats[i], 1.0e-4f)) {
            std::fprintf(stderr, "batched stats mismatch at %zu: got=%f expected=%f\n", i, got_stats[i], expected_stats[i]);
            return 20;
        }
    }

    triton_batched_apply_cmvn_f32(
        reinterpret_cast<const int32_t*>(d_lanes),
        reinterpret_cast<const float*>(d_input),
        ldi,
        stridei,
        reinterpret_cast<const float*>(d_stats),
        lds,
        reinterpret_cast<float*>(d_out),
        ldo,
        strideo,
        cmvn_window,
        feat_dim,
        chunk_size,
        scf,
        num_fragments,
        num_lanes,
        nullptr);
    check_mu(muCtxSynchronize(), "apply synchronize", 15);
    check_mu(muMemcpyDtoH(got_out.data(), d_out, got_out.size() * sizeof(float)), "muMemcpyDtoH out", 16);

    for (int lane = 0; lane < num_lanes; ++lane) {
        const int chunk_frames = lanes[lane * 7 + 3];
        for (int frame = 0; frame < chunk_size; ++frame) {
            for (int feat = 0; feat < feat_dim; ++feat) {
                const int offset = lane * strideo + frame * ldo + feat;
                const float tol = frame < chunk_frames ? 2.0e-3f : 1.0e-6f;
                if (!close_enough(got_out[offset], expected_out[offset], tol)) {
                    std::fprintf(stderr, "batched apply mismatch lane=%d frame=%d feat=%d: got=%f expected=%f\n",
                                 lane, frame, feat, got_out[offset], expected_out[offset]);
                    return 21;
                }
            }
        }
    }

    muMemFree(d_lanes);
    muMemFree(d_input);
    muMemFree(d_stats);
    muMemFree(d_out);
    muDevicePrimaryCtxRelease(device);
    return 0;
}
"""


def _run_cxx_smoke_test(out_dir: Path, env: dict[str, str]) -> dict[str, object]:
    musa_home = Path(env["MUSA_HOME"])
    generated_dir = TRITON_ROOT / "generated" / "cudafeat"
    if not (generated_dir / "triton_batched_cmvn.cc").exists():
        return {"status": "skipped", "reason": "generated launcher .cc not present"}
    if len(list(generated_dir.glob("triton_batched_*cmvn*_mubin.h"))) < 2:
        return {"status": "skipped", "reason": "batched_cmvn mubin headers not present"}

    src = out_dir / "batched_cmvn_smoke.cpp"
    src.write_text(CXX_SMOKE_TEST, encoding="utf-8")
    binary = out_dir / "batched_cmvn_smoke"
    compile_cmd = [
        "g++",
        "-std=c++17",
        "-fPIC",
        f"-I{musa_home / 'include'}",
        f"-I{generated_dir}",
        str(src),
        str(generated_dir / "triton_batched_cmvn.cc"),
        f"-L{musa_home / 'lib'}",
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
        "passed_count": 1 if run_proc.returncode == 0 else 0,
        "failed_count": 0 if run_proc.returncode == 0 else 1,
        "case_count": 1,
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
        "batched_cmvn",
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
        reason = "direct MUSA batched_cmvn replay failed"

    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "batched_cmvn",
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
