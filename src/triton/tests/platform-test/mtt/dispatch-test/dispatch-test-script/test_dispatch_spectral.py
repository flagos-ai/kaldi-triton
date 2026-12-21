#!/usr/bin/env python3
"""MTT dispatch-test module for cudafeat/spectral."""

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
#include <cstring>
#include <musa.h>
#include "triton_spectral.h"

static bool close_enough(float got, float expected, float tol) {
    return std::fabs(got - expected) <= tol;
}

static void check(bool cond, const char* msg, int code) {
    if (!cond) {
        std::fprintf(stderr, "%s\n", msg);
        std::exit(code);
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
        const int num_frames = 2, num_cols = 4, ldf = 4;
        float h_features[num_frames * ldf] = {
            0.25f, 1.0f, 2.0f, 3.0f,
            5.0f, 4.0f, 3.0f, 2.0f,
        };
        const float h_lifter[num_cols] = {1.0f, 2.0f, 3.0f, 4.0f};
        const float h_log_energy[num_frames] = {-20.0f, 0.5f};
        float expected[num_frames * ldf];
        std::memcpy(expected, h_features, sizeof(expected));
        for (int r = 0; r < num_frames; ++r) {
            for (int c = 0; c < num_cols; ++c) expected[r * ldf + c] *= h_lifter[c];
            float log_floor = std::log(1.0e-6f);
            expected[r * ldf] = h_log_energy[r] > log_floor ? h_log_energy[r] : log_floor;
        }
        MUdeviceptr d_features, d_lifter, d_log_energy;
        muMemAlloc(&d_features, sizeof(h_features));
        muMemAlloc(&d_lifter, sizeof(h_lifter));
        muMemAlloc(&d_log_energy, sizeof(h_log_energy));
        muMemcpyHtoD(d_features, h_features, sizeof(h_features));
        muMemcpyHtoD(d_lifter, h_lifter, sizeof(h_lifter));
        muMemcpyHtoD(d_log_energy, h_log_energy, sizeof(h_log_energy));
        triton_apply_lifter_and_floor_energy_f32((float*)d_features, (const float*)d_lifter, (const float*)d_log_energy, num_frames, num_cols, 22.0f, 1.0e-6f, ldf, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(h_features, d_features, sizeof(h_features));
        for (int i = 0; i < num_frames * ldf; ++i) {
            if (!close_enough(h_features[i], expected[i], 1.0e-5f)) {
                std::fprintf(stderr, "apply_lifter mismatch at %d: got=%f expected=%f\n", i, h_features[i], expected[i]);
                return 2;
            }
        }
        muMemFree(d_features); muMemFree(d_lifter); muMemFree(d_log_energy);
    }

    {
        const int num_rows = 2, row_length = 8, ldi = 10, ldo = 5;
        float h_in[num_rows * ldi] = {
            1.0f, 0.0f, 2.0f, 1.0f, 3.0f, 2.0f, 4.0f, 3.0f, 5.0f, 0.0f,
            2.0f, 0.0f, 1.0f, 2.0f, 0.5f, 1.5f, 3.0f, 4.0f, 1.0f, 0.0f,
        };
        float expected[num_rows * ldo] = {0.0f};
        for (int r = 0; r < num_rows; ++r) {
            const float* row = h_in + r * ldi;
            expected[r * ldo] = row[0] * row[0];
            expected[r * ldo + 4] = row[row_length] * row[row_length];
            for (int c = 1; c < row_length / 2; ++c) {
                float real = row[2 * c];
                float imag = row[2 * c + 1];
                expected[r * ldo + c] = real * real + imag * imag;
            }
        }
        float h_out[num_rows * ldo] = {0.0f};
        MUdeviceptr d_in, d_out;
        muMemAlloc(&d_in, sizeof(h_in));
        muMemAlloc(&d_out, sizeof(h_out));
        muMemcpyHtoD(d_in, h_in, sizeof(h_in));
        muMemcpyHtoD(d_out, h_out, sizeof(h_out));
        triton_power_spectrum_f32((float*)d_in, (float*)d_out, num_rows, row_length, ldi, ldo, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(h_out, d_out, sizeof(h_out));
        for (int i = 0; i < num_rows * ldo; ++i) {
            if (!close_enough(h_out[i], expected[i], 1.0e-5f)) {
                std::fprintf(stderr, "power_spectrum mismatch at %d: got=%f expected=%f\n", i, h_out[i], expected[i]);
                return 3;
            }
        }
        muMemFree(d_in); muMemFree(d_out);
    }

    {
        const int num_frames = 2, num_bins = 2, ldf = 4, ldm = 2;
        const int offsets[2] = {0, 1};
        const int sizes[2] = {2, 2};
        const int vec_offsets[2] = {0, 2};
        const float vecs[4] = {0.5f, 1.0f, 1.5f, 0.25f};
        float h_feats[num_frames * ldf] = {
            1.0f, 2.0f, 3.0f, 4.0f,
            2.0f, 1.0f, 0.5f, 0.25f,
        };
        float expected[num_frames * ldm];
        for (int f = 0; f < num_frames; ++f) {
            float acc0 = h_feats[f * ldf + 0] * vecs[0] + h_feats[f * ldf + 1] * vecs[1];
            float acc1 = h_feats[f * ldf + 1] * vecs[2] + h_feats[f * ldf + 2] * vecs[3];
            expected[f * ldm + 0] = std::log(acc0 > 1.0e-6f ? acc0 : 1.0e-6f);
            expected[f * ldm + 1] = std::log(acc1 > 1.0e-6f ? acc1 : 1.0e-6f);
        }
        float h_mels[num_frames * ldm] = {0.0f};
        MUdeviceptr d_feats, d_mels, d_offsets, d_sizes, d_vecs, d_vec_offsets;
        muMemAlloc(&d_feats, sizeof(h_feats));
        muMemAlloc(&d_mels, sizeof(h_mels));
        muMemAlloc(&d_offsets, sizeof(offsets));
        muMemAlloc(&d_sizes, sizeof(sizes));
        muMemAlloc(&d_vecs, sizeof(vecs));
        muMemAlloc(&d_vec_offsets, sizeof(vec_offsets));
        muMemcpyHtoD(d_feats, h_feats, sizeof(h_feats));
        muMemcpyHtoD(d_mels, h_mels, sizeof(h_mels));
        muMemcpyHtoD(d_offsets, offsets, sizeof(offsets));
        muMemcpyHtoD(d_sizes, sizes, sizeof(sizes));
        muMemcpyHtoD(d_vecs, vecs, sizeof(vecs));
        muMemcpyHtoD(d_vec_offsets, vec_offsets, sizeof(vec_offsets));
        triton_mel_banks_compute_f32((const float*)d_feats, (float*)d_mels, (const int*)d_offsets, (const int*)d_sizes, (const float*)d_vecs, (const int*)d_vec_offsets, num_frames, num_bins, 1.0e-6f, ldf, ldm, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(h_mels, d_mels, sizeof(h_mels));
        for (int i = 0; i < num_frames * ldm; ++i) {
            if (!close_enough(h_mels[i], expected[i], 1.0e-5f)) {
                std::fprintf(stderr, "mel_banks mismatch at %d: got=%f expected=%f\n", i, h_mels[i], expected[i]);
                return 4;
            }
        }
        muMemFree(d_feats); muMemFree(d_mels); muMemFree(d_offsets); muMemFree(d_sizes); muMemFree(d_vecs); muMemFree(d_vec_offsets);
    }

    {
        const int num_frames = 2, frame_shift = 2, frame_length = 4, padded = 6, window_size = 4, wave_dim = 8, wlda = 6;
        float h_wave[wave_dim] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f};
        float expected[num_frames * wlda] = {
            0.0f, 1.0f, 2.0f, 3.0f, 0.0f, 0.0f,
            2.0f, 3.0f, 4.0f, 5.0f, 0.0f, 0.0f,
        };
        float h_windows[num_frames * wlda] = {0.0f};
        MUdeviceptr d_wave, d_windows;
        muMemAlloc(&d_wave, sizeof(h_wave));
        muMemAlloc(&d_windows, sizeof(h_windows));
        muMemcpyHtoD(d_wave, h_wave, sizeof(h_wave));
        muMemcpyHtoD(d_windows, h_windows, sizeof(h_windows));
        triton_extract_window_f32((const float*)d_wave, (float*)d_windows, num_frames, frame_shift, frame_length, padded, window_size, 0, wave_dim, wlda, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(h_windows, d_windows, sizeof(h_windows));
        for (int i = 0; i < num_frames * wlda; ++i) {
            if (!close_enough(h_windows[i], expected[i], 1.0e-5f)) {
                std::fprintf(stderr, "extract_window mismatch at %d: got=%f expected=%f\n", i, h_windows[i], expected[i]);
                return 5;
            }
        }
        muMemFree(d_wave); muMemFree(d_windows);
    }

    {
        const int num_frames = 2, frame_length = 4, lds = 4;
        float h_signal[num_frames * lds] = {
            1.0f, 2.0f, 2.0f, 1.0f,
            3.0f, 4.0f, 0.0f, 0.0f,
        };
        float expected[num_frames] = {
            std::log(10.0f),
            std::log(25.0f),
        };
        float h_log[num_frames] = {0.0f};
        MUdeviceptr d_signal, d_log;
        muMemAlloc(&d_signal, sizeof(h_signal));
        muMemAlloc(&d_log, sizeof(h_log));
        muMemcpyHtoD(d_signal, h_signal, sizeof(h_signal));
        muMemcpyHtoD(d_log, h_log, sizeof(h_log));
        triton_dot_log_f32((float*)d_signal, (float*)d_log, num_frames, frame_length, lds, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(h_log, d_log, sizeof(h_log));
        for (int i = 0; i < num_frames; ++i) {
            if (!close_enough(h_log[i], expected[i], 1.0e-5f)) {
                std::fprintf(stderr, "dot_log mismatch at %d: got=%f expected=%f\n", i, h_log[i], expected[i]);
                return 6;
            }
        }
        muMemFree(d_signal); muMemFree(d_log);
    }

    muDevicePrimaryCtxRelease(device);
    return 0;
}
"""


def _run_cxx_smoke_test(out_dir: Path, env: dict[str, str]) -> dict[str, object]:
    musa_home = Path(env["MUSA_HOME"])
    generated_dir = TRITON_ROOT / "generated" / "cudafeat"
    if not (generated_dir / "triton_spectral.cc").exists():
        return {"status": "skipped", "reason": "generated launcher .cc not present"}
    if len(list(generated_dir.glob("triton_*_f32_mubin.h"))) < 6:
        return {"status": "skipped", "reason": "spectral mubin headers not present"}

    src = out_dir / "spectral_smoke.cpp"
    src.write_text(CXX_SMOKE_TEST, encoding="utf-8")
    binary = out_dir / "spectral_smoke"
    compile_cmd = [
        "g++", "-std=c++17", "-fPIC",
        f"-I{musa_home / 'include'}", f"-I{generated_dir}",
        str(src), str(generated_dir / "triton_spectral.cc"),
        f"-L{musa_home / 'lib'}", "-lmusa", "-lm",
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
        str(KERNEL_TEST_SCRIPT),
        "--platform", "mtt",
        "--manifest", str(KERNEL_TEST_MANIFEST),
        "--module", "spectral",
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
        reason = "kernel-test skipped, C++ spectral smoke test passed"
    elif status in {"passed", "passed_with_known_failures"} and smoke_summary["status"] == "passed":
        passed += 1
    elif smoke_summary["status"] == "failed":
        status = "failed"
        failed += 1
        reason = "MTT C++ spectral smoke test failed"

    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "spectral",
        "status": status,
        "reason": reason,
        "returncode": completed.returncode,
        "passed": passed,
        "failed": failed,
        "summary": str(summary_path) if summary_path.exists() else "",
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
