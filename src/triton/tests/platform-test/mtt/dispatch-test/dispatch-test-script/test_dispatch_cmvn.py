#!/usr/bin/env python3
"""MTT dispatch-test module for cudafeat/cmvn."""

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
#include <vector>

#include <musa.h>

#include "triton_cmvn.h"

static bool close_enough(float got, float expected, float tol) {
    return std::fabs(got - expected) <= tol;
}

static void fill_prefix_stats(const float* data, float* stats, int frames, int feat_dim, int ldd, int lds) {
    for (int feat = 0; feat < feat_dim; ++feat) {
        float sum = 0.0f;
        float sum2 = 0.0f;
        for (int frame = 0; frame < frames; ++frame) {
            const float value = data[frame * ldd + feat];
            sum += value;
            sum2 += value * value;
            stats[frame * lds + feat * 2] = sum;
            stats[frame * lds + feat * 2 + 1] = sum2;
        }
    }
}

static void reference_apply(
    const float* feat_in,
    const float* stats,
    float* feat_out,
    int frames,
    int feat_dim,
    int ldi,
    int lds,
    int ldo,
    int cmvn_window) {
    for (int frame = 0; frame < frames; ++frame) {
        const float window = static_cast<float>(std::min(frame + 1, cmvn_window));
        for (int feat = 0; feat < feat_dim; ++feat) {
            float sum = stats[frame * lds + feat * 2];
            float sum2 = stats[frame * lds + feat * 2 + 1];
            if (frame >= cmvn_window) {
                const int old = frame - cmvn_window;
                sum -= stats[old * lds + feat * 2];
                sum2 -= stats[old * lds + feat * 2 + 1];
            }
            const float mean = sum / window;
            float var = sum2 / window - mean * mean;
            if (var < 1.0e-20f) var = 1.0e-20f;
            feat_out[frame * ldo + feat] = (feat_in[frame * ldi + feat] - mean) / std::sqrt(var);
        }
    }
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
        const int frames = 5;
        const int feat_dim = 3;
        const int ldd = 4;
        const int lds = 8;
        const float h_data[frames * ldd] = {
            1.0f, 2.0f, 3.0f, 0.0f,
            4.0f, 5.0f, 6.0f, 0.0f,
            7.0f, 8.0f, 9.0f, 0.0f,
            2.0f, 4.0f, 6.0f, 0.0f,
            3.0f, 6.0f, 9.0f, 0.0f,
        };
        float expected[frames * lds] = {0.0f};
        fill_prefix_stats(h_data, expected, frames, feat_dim, ldd, lds);
        float got[frames * lds] = {0.0f};

        MUdeviceptr d_data, d_stats;
        muMemAlloc(&d_data, sizeof(h_data));
        muMemAlloc(&d_stats, sizeof(got));
        muMemcpyHtoD(d_data, h_data, sizeof(h_data));
        muMemsetD8(d_stats, 0, sizeof(got));
        triton_compute_cmvn_stats_f32((const float*)d_data, (float*)d_stats, frames, feat_dim, ldd, lds, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(got, d_stats, sizeof(got));
        for (int i = 0; i < frames * lds; ++i) {
            if (!close_enough(got[i], expected[i], 1.0e-5f)) {
                std::fprintf(stderr, "compute_cmvn_stats mismatch at %d: got=%f expected=%f\n", i, got[i], expected[i]);
                return 2;
            }
        }
        muMemFree(d_data);
        muMemFree(d_stats);
    }

    {
        const int frames = 6;
        const int feat_dim = 4;
        const int ldi = 6;
        const int lds = 10;
        const int ldo = 6;
        const int cmvn_window = 3;
        const float h_feat_in[frames * ldi] = {
            1.0f,  2.0f,  0.5f,  4.0f, 0.0f, 0.0f,
            1.5f,  2.5f,  1.0f,  3.5f, 0.0f, 0.0f,
            2.0f,  3.0f,  1.5f,  3.0f, 0.0f, 0.0f,
            4.0f,  1.0f,  2.0f,  2.0f, 0.0f, 0.0f,
            3.0f,  0.5f,  2.5f,  1.0f, 0.0f, 0.0f,
            2.5f, -1.0f,  1.0f,  0.5f, 0.0f, 0.0f,
        };
        float h_stats[frames * lds] = {0.0f};
        fill_prefix_stats(h_feat_in, h_stats, frames, feat_dim, ldi, lds);
        float expected[frames * ldo] = {0.0f};
        float got[frames * ldo] = {0.0f};
        reference_apply(h_feat_in, h_stats, expected, frames, feat_dim, ldi, lds, ldo, cmvn_window);

        MUdeviceptr d_feat_in, d_stats, d_out;
        muMemAlloc(&d_feat_in, sizeof(h_feat_in));
        muMemAlloc(&d_stats, sizeof(h_stats));
        muMemAlloc(&d_out, sizeof(got));
        muMemcpyHtoD(d_feat_in, h_feat_in, sizeof(h_feat_in));
        muMemcpyHtoD(d_stats, h_stats, sizeof(h_stats));
        muMemsetD8(d_out, 0, sizeof(got));
        triton_apply_cmvn_f32(
            (const float*)d_feat_in, (const float*)d_stats, (const float*)d_feat_in, (const float*)d_feat_in,
            (float*)d_out, cmvn_window, frames, feat_dim, 0, 0, ldi, lds, 0, 0, ldo, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(got, d_out, sizeof(got));
        for (int i = 0; i < frames * feat_dim; ++i) {
            if (!close_enough(got[(i / feat_dim) * ldo + (i % feat_dim)], expected[(i / feat_dim) * ldo + (i % feat_dim)], 2.0e-4f)) {
                std::fprintf(stderr, "apply_cmvn mismatch at %d: got=%f expected=%f\n",
                             i,
                             got[(i / feat_dim) * ldo + (i % feat_dim)],
                             expected[(i / feat_dim) * ldo + (i % feat_dim)]);
                return 3;
            }
        }
        muMemFree(d_feat_in);
        muMemFree(d_stats);
        muMemFree(d_out);
    }

    {
        const int lanes = 2;
        const int frames = 4;
        const int feat_dim = 3;
        const int ldi = feat_dim;
        const int lds = feat_dim * 2;
        const int ldo = feat_dim;
        const int cmvn_window = 2;
        const int batch_stride_i = frames * ldi;
        const int batch_stride_s = frames * lds;
        const int batch_stride_o = frames * ldo;
        const float h_in[lanes * batch_stride_i] = {
            1.0f, 2.0f, 3.0f,
            2.0f, 3.0f, 4.0f,
            3.0f, 4.0f, 5.0f,
            4.0f, 5.0f, 6.0f,
            6.0f, 4.0f, 2.0f,
            5.0f, 3.0f, 1.0f,
            4.0f, 2.0f, 0.5f,
            3.0f, 1.0f, 0.0f,
        };
        float h_stats[lanes * batch_stride_s] = {0.0f};
        float expected[lanes * batch_stride_o] = {0.0f};
        float got[lanes * batch_stride_o] = {0.0f};
        for (int lane = 0; lane < lanes; ++lane) {
            fill_prefix_stats(h_in + lane * batch_stride_i, h_stats + lane * batch_stride_s, frames, feat_dim, ldi, lds);
            reference_apply(
                h_in + lane * batch_stride_i,
                h_stats + lane * batch_stride_s,
                expected + lane * batch_stride_o,
                frames,
                feat_dim,
                ldi,
                lds,
                ldo,
                cmvn_window);
        }

        MUdeviceptr d_in, d_stats, d_out;
        muMemAlloc(&d_in, sizeof(h_in));
        muMemAlloc(&d_stats, sizeof(h_stats));
        muMemAlloc(&d_out, sizeof(got));
        muMemcpyHtoD(d_in, h_in, sizeof(h_in));
        muMemcpyHtoD(d_stats, h_stats, sizeof(h_stats));
        muMemsetD8(d_out, 0, sizeof(got));
        triton_apply_cmvn_batched_f32(
            (const float*)d_in, (const float*)d_stats, (float*)d_out,
            cmvn_window, lanes, frames, feat_dim, ldi, lds, ldo,
            batch_stride_i, batch_stride_s, batch_stride_o, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(got, d_out, sizeof(got));
        for (int i = 0; i < lanes * batch_stride_o; ++i) {
            if (!close_enough(got[i], expected[i], 2.0e-4f)) {
                std::fprintf(stderr, "apply_cmvn_batched mismatch at %d: got=%f expected=%f\n", i, got[i], expected[i]);
                return 4;
            }
        }
        muMemFree(d_in);
        muMemFree(d_stats);
        muMemFree(d_out);
    }

    muDevicePrimaryCtxRelease(device);
    return 0;
}
"""


def _run_cxx_smoke_test(out_dir: Path, env: dict[str, str]) -> dict[str, object]:
    musa_home = Path(env["MUSA_HOME"])
    generated_dir = TRITON_ROOT / "generated" / "cudafeat"
    if not (generated_dir / "triton_cmvn.cc").exists():
        return {"status": "skipped", "reason": "generated launcher .cc not present"}
    if len(list(generated_dir.glob("triton_*cmvn*_mubin.h"))) < 3:
        return {"status": "skipped", "reason": "cmvn mubin headers not present"}

    src = out_dir / "cmvn_smoke.cpp"
    src.write_text(CXX_SMOKE_TEST, encoding="utf-8")
    binary = out_dir / "cmvn_smoke"
    compile_cmd = [
        "g++",
        "-std=c++17",
        "-fPIC",
        f"-I{musa_home / 'include'}",
        f"-I{generated_dir}",
        str(src),
        str(generated_dir / "triton_cmvn.cc"),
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
        "cmvn",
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
        reason = "direct MUSA cmvn replay failed"

    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "cmvn",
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
