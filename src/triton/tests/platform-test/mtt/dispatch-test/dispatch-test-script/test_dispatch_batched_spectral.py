#!/usr/bin/env python3
"""MTT dispatch-test module for cudafeat/batched_spectral."""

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
#include <cstring>
#include <stdint.h>
#include <vector>

#include <musa.h>

#include "triton_batched_spectral.h"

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

static void fill_lane(std::vector<int32_t>& lanes, int lane, int channel, int samples, int frames) {
    const int base = lane * 7;
    lanes[base + 0] = channel;
    lanes[base + 1] = samples;
    lanes[base + 2] = 0;
    lanes[base + 3] = frames;
    lanes[base + 4] = 0;
    lanes[base + 5] = 1;
    lanes[base + 6] = 1;
}

static MUdeviceptr alloc_copy(const void* src, size_t bytes, const char* label, int code) {
    MUdeviceptr ptr;
    check_mu(muMemAlloc(&ptr, bytes), label, code);
    check_mu(muMemcpyHtoD(ptr, src, bytes), label, code + 100);
    return ptr;
}

int main() {
    MUdevice device;
    MUcontext ctx;
    check_mu(muInit(0), "muInit", 1);
    check_mu(muDeviceGet(&device, 0), "muDeviceGet", 2);
    check_mu(muDevicePrimaryCtxRetain(&ctx, device), "muDevicePrimaryCtxRetain", 3);
    check_mu(muCtxSetCurrent(ctx), "muCtxSetCurrent", 4);

    {
        const int total_rows = 2, row_length = 8, ldi = 10, ldo = 5;
        float h_in[total_rows * ldi] = {
            1.0f, 0.0f, 2.0f, 1.0f, 3.0f, 2.0f, 4.0f, 3.0f, 5.0f, 0.0f,
            2.0f, 0.0f, 1.0f, 2.0f, 0.5f, 1.5f, 3.0f, 4.0f, 1.0f, 0.0f,
        };
        float expected[total_rows * ldo] = {0.0f};
        for (int r = 0; r < total_rows; ++r) {
            const float* row = h_in + r * ldi;
            expected[r * ldo] = row[0] * row[0];
            expected[r * ldo + 4] = row[row_length] * row[row_length];
            for (int c = 1; c < row_length / 2; ++c) {
                expected[r * ldo + c] = row[2 * c] * row[2 * c] + row[2 * c + 1] * row[2 * c + 1];
            }
        }
        float h_out[total_rows * ldo] = {0.0f};
        MUdeviceptr d_in = alloc_copy(h_in, sizeof(h_in), "power in", 10);
        MUdeviceptr d_out = alloc_copy(h_out, sizeof(h_out), "power out", 11);
        triton_batched_power_spectrum_f32((float*)d_in, (float*)d_out, total_rows, row_length, ldi, ldo, true, nullptr);
        check_mu(muCtxSynchronize(), "power sync", 12);
        check_mu(muMemcpyDtoH(h_out, d_out, sizeof(h_out)), "power copy", 13);
        for (int i = 0; i < total_rows * ldo; ++i) {
            if (!close_enough(h_out[i], expected[i], 1.0e-5f)) {
                std::fprintf(stderr, "power_spectrum mismatch at %d: got=%f expected=%f\n", i, h_out[i], expected[i]);
                return 14;
            }
        }
        muMemFree(d_in); muMemFree(d_out);
    }

    {
        std::vector<int32_t> lanes(7, 0);
        fill_lane(lanes, 0, 0, 5, 0);
        const int num_lanes = 1, ldw = 5, num_stash = 3, lds = 3;
        float h_wave[ldw] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
        float h_stash[lds] = {9.0f, 9.0f, 9.0f};
        const float expected[lds] = {3.0f, 4.0f, 5.0f};
        MUdeviceptr d_lanes = alloc_copy(lanes.data(), lanes.size() * sizeof(int32_t), "stash lanes", 20);
        MUdeviceptr d_wave = alloc_copy(h_wave, sizeof(h_wave), "stash wave", 21);
        MUdeviceptr d_stash = alloc_copy(h_stash, sizeof(h_stash), "stash", 22);
        triton_batched_update_stash_f32((const int32_t*)d_lanes, num_lanes, (const float*)d_wave, ldw, (float*)d_stash, num_stash, lds, nullptr);
        check_mu(muCtxSynchronize(), "stash sync", 23);
        check_mu(muMemcpyDtoH(h_stash, d_stash, sizeof(h_stash)), "stash copy", 24);
        for (int i = 0; i < lds; ++i) {
            if (!close_enough(h_stash[i], expected[i], 1.0e-5f)) return 25;
        }
        muMemFree(d_lanes); muMemFree(d_wave); muMemFree(d_stash);
    }

    {
        const int max_chunk_frames = 2, num_lanes = 1, frame_length = 4, lds = 4, lde = 2;
        float h_signal[max_chunk_frames * lds] = {1.0f, 2.0f, 2.0f, 1.0f, 3.0f, 4.0f, 0.0f, 0.0f};
        float h_log[lde] = {0.0f, 0.0f};
        const float expected[lde] = {std::log(10.0f), std::log(25.0f)};
        MUdeviceptr d_signal = alloc_copy(h_signal, sizeof(h_signal), "dot signal", 30);
        MUdeviceptr d_log = alloc_copy(h_log, sizeof(h_log), "dot log", 31);
        triton_batched_dot_log_f32((float*)d_signal, (float*)d_log, max_chunk_frames, num_lanes, frame_length, lds, lde, nullptr);
        check_mu(muCtxSynchronize(), "dot sync", 32);
        check_mu(muMemcpyDtoH(h_log, d_log, sizeof(h_log)), "dot copy", 33);
        for (int i = 0; i < lde; ++i) {
            if (!close_enough(h_log[i], expected[i], 1.0e-5f)) return 34;
        }
        muMemFree(d_signal); muMemFree(d_log);
    }

    {
        std::vector<int32_t> lanes(7, 0);
        fill_lane(lanes, 0, 0, 0, 2);
        const int num_lanes = 1, max_chunk_frames = 2, num_cols = 4, ldf = 4, ldl = 2;
        float h_features[max_chunk_frames * ldf] = {
            0.25f, 1.0f, 2.0f, 3.0f,
            5.0f, 4.0f, 3.0f, 2.0f,
        };
        const float h_lifter[num_cols] = {1.0f, 2.0f, 3.0f, 4.0f};
        const float h_log_energy[ldl] = {-20.0f, 0.5f};
        float expected[max_chunk_frames * ldf];
        std::memcpy(expected, h_features, sizeof(expected));
        for (int r = 0; r < max_chunk_frames; ++r) {
            for (int c = 0; c < num_cols; ++c) expected[r * ldf + c] *= h_lifter[c];
            expected[r * ldf] = std::max(h_log_energy[r], std::log(1.0e-6f));
        }
        MUdeviceptr d_lanes = alloc_copy(lanes.data(), lanes.size() * sizeof(int32_t), "lifter lanes", 40);
        MUdeviceptr d_features = alloc_copy(h_features, sizeof(h_features), "lifter features", 41);
        MUdeviceptr d_lifter = alloc_copy(h_lifter, sizeof(h_lifter), "lifter coeffs", 42);
        MUdeviceptr d_log = alloc_copy(h_log_energy, sizeof(h_log_energy), "lifter log", 43);
        triton_batched_apply_lifter_and_floor_energy_f32((const int32_t*)d_lanes, num_lanes, max_chunk_frames, num_cols, 22.0f, 1.0e-6f, (float*)d_log, ldl, (const float*)d_lifter, (float*)d_features, ldf, true, nullptr);
        check_mu(muCtxSynchronize(), "lifter sync", 44);
        check_mu(muMemcpyDtoH(h_features, d_features, sizeof(h_features)), "lifter copy", 45);
        for (int i = 0; i < max_chunk_frames * ldf; ++i) {
            if (!close_enough(h_features[i], expected[i], 1.0e-5f)) return 46;
        }
        muMemFree(d_lanes); muMemFree(d_features); muMemFree(d_lifter); muMemFree(d_log);
    }

    {
        std::vector<int32_t> lanes(7, 0);
        fill_lane(lanes, 0, 0, 0, 2);
        const int num_lanes = 1, max_chunk_frames = 2, num_bins = 2, ldf = 4, ldm = 2;
        float h_feats[max_chunk_frames * ldf] = {1.0f, 2.0f, 3.0f, 4.0f, 2.0f, 1.0f, 0.5f, 0.25f};
        float h_mels[max_chunk_frames * ldm] = {0.0f};
        const int offsets[num_bins] = {0, 1};
        const int sizes[num_bins] = {2, 2};
        const int vec_offsets[num_bins] = {0, 2};
        const float vecs[4] = {0.5f, 1.0f, 1.5f, 0.25f};
        float expected[max_chunk_frames * ldm];
        for (int f = 0; f < max_chunk_frames; ++f) {
            float acc0 = h_feats[f * ldf] * vecs[0] + h_feats[f * ldf + 1] * vecs[1];
            float acc1 = h_feats[f * ldf + 1] * vecs[2] + h_feats[f * ldf + 2] * vecs[3];
            expected[f * ldm] = std::log(std::max(acc0, 1.0e-6f));
            expected[f * ldm + 1] = std::log(std::max(acc1, 1.0e-6f));
        }
        MUdeviceptr d_lanes = alloc_copy(lanes.data(), lanes.size() * sizeof(int32_t), "mel lanes", 50);
        MUdeviceptr d_feats = alloc_copy(h_feats, sizeof(h_feats), "mel feats", 51);
        MUdeviceptr d_mels = alloc_copy(h_mels, sizeof(h_mels), "mel mels", 52);
        MUdeviceptr d_offsets = alloc_copy(offsets, sizeof(offsets), "mel offsets", 53);
        MUdeviceptr d_sizes = alloc_copy(sizes, sizeof(sizes), "mel sizes", 54);
        MUdeviceptr d_vecs = alloc_copy(vecs, sizeof(vecs), "mel vecs", 55);
        MUdeviceptr d_vec_offsets = alloc_copy(vec_offsets, sizeof(vec_offsets), "mel vec offsets", 56);
        triton_batched_mel_banks_compute_f32((const int32_t*)d_lanes, num_lanes, max_chunk_frames, (const float*)d_feats, (float*)d_mels, (const int*)d_offsets, (const int*)d_sizes, (const float*)d_vecs, (const int*)d_vec_offsets, num_bins, 1.0e-6f, ldf, ldm, true, nullptr);
        check_mu(muCtxSynchronize(), "mel sync", 57);
        check_mu(muMemcpyDtoH(h_mels, d_mels, sizeof(h_mels)), "mel copy", 58);
        for (int i = 0; i < max_chunk_frames * ldm; ++i) {
            if (!close_enough(h_mels[i], expected[i], 1.0e-5f)) return 59;
        }
        muMemFree(d_lanes); muMemFree(d_feats); muMemFree(d_mels); muMemFree(d_offsets); muMemFree(d_sizes); muMemFree(d_vecs); muMemFree(d_vec_offsets);
    }

    {
        std::vector<int32_t> lanes(7, 0);
        fill_lane(lanes, 0, 0, 0, 2);
        const int num_lanes = 1, max_chunk_frames = 2, frame_length = 64, lde = 2, ldt = 66, ldw = 64;
        float h_windows[max_chunk_frames * ldw] = {0.0f};
        float h_tmp[max_chunk_frames * ldt] = {0.0f};
        float h_windowing[frame_length] = {0.0f};
        float h_log[lde] = {0.0f, 0.0f};
        float expected[lde] = {0.0f, 0.0f};
        for (int c = 0; c < frame_length; ++c) {
            h_windowing[c] = 1.0f;
        }
        for (int f = 0; f < max_chunk_frames; ++f) {
            for (int c = 0; c < frame_length; ++c) {
                h_windows[f * ldw + c] = 0.01f * static_cast<float>((f + 1) * (c + 1));
            }
        }
        // CUDA semantics: raw log energy is the dot product after DC-offset
        // removal, before pre-emphasis/windowing. Computed analytically from
        // the same deterministic inputs; the previous hardcoded literals
        // (3.1119139f / 4.4982080f) captured the pre-edbe9444f masked-lane
        // bug that inflated the energy by (BLOCK - frame_length) * dc^2.
        for (int f = 0; f < max_chunk_frames; ++f) {
            float dc = 0.0f;
            for (int c = 0; c < frame_length; ++c) dc += h_windows[f * ldw + c];
            dc /= static_cast<float>(frame_length);
            float wdot = 0.0f;
            for (int c = 0; c < frame_length; ++c) {
                const float d = h_windows[f * ldw + c] - dc;
                wdot += d * d;
            }
            expected[f] = std::log(std::max(wdot, 1.0e-6f));
        }
        MUdeviceptr d_lanes = alloc_copy(lanes.data(), lanes.size() * sizeof(int32_t), "process lanes", 60);
        MUdeviceptr d_windows = alloc_copy(h_windows, sizeof(h_windows), "process windows", 61);
        MUdeviceptr d_tmp = alloc_copy(h_tmp, sizeof(h_tmp), "process tmp", 62);
        MUdeviceptr d_windowing = alloc_copy(h_windowing, sizeof(h_windowing), "process windowing", 63);
        MUdeviceptr d_log = alloc_copy(h_log, sizeof(h_log), "process log", 64);
        triton_batched_process_window_f32((const int32_t*)d_lanes, num_lanes, max_chunk_frames, frame_length, 0.0f, 1.0e-6f, 0.97f, (float*)d_log, lde, (const float*)d_windowing, (float*)d_tmp, ldt, (float*)d_windows, ldw, true, true, true, false, true, nullptr);
        check_mu(muCtxSynchronize(), "process sync", 65);
        check_mu(muMemcpyDtoH(h_log, d_log, sizeof(h_log)), "process copy", 66);
        for (int i = 0; i < lde; ++i) {
            if (!close_enough(h_log[i], expected[i], 1.0e-4f)) {
                std::fprintf(stderr, "process_window log mismatch at %d: got=%f expected=%f\n", i, h_log[i], expected[i]);
                return 67;
            }
        }
        muMemFree(d_lanes); muMemFree(d_windows); muMemFree(d_tmp); muMemFree(d_windowing); muMemFree(d_log);
    }

    {
        std::vector<int32_t> lanes(7, 0);
        fill_lane(lanes, 0, 0, 8, 2);
        const int num_lanes = 1, max_chunk_frames = 2, frame_shift = 2, frame_length = 4, padded = 6, window_size = 4, ldw = 8, wlda = 6, ssize = 4, lds = 4;
        float h_wave[ldw] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f};
        float h_windows[max_chunk_frames * wlda] = {0.0f};
        float h_stash[lds] = {0.0f};
        const float expected[max_chunk_frames * wlda] = {0.0f, 1.0f, 2.0f, 3.0f, 0.0f, 0.0f, 2.0f, 3.0f, 4.0f, 5.0f, 0.0f, 0.0f};
        MUdeviceptr d_lanes = alloc_copy(lanes.data(), lanes.size() * sizeof(int32_t), "extract lanes", 70);
        MUdeviceptr d_wave = alloc_copy(h_wave, sizeof(h_wave), "extract wave", 71);
        MUdeviceptr d_windows = alloc_copy(h_windows, sizeof(h_windows), "extract windows", 72);
        MUdeviceptr d_stash = alloc_copy(h_stash, sizeof(h_stash), "extract stash", 73);
        triton_batched_extract_window_f32((const int32_t*)d_lanes, num_lanes, max_chunk_frames, frame_shift, frame_length, padded, window_size, (const float*)d_wave, ldw, (float*)d_windows, wlda, (float*)d_stash, ssize, lds, true, nullptr);
        check_mu(muCtxSynchronize(), "extract sync", 74);
        check_mu(muMemcpyDtoH(h_windows, d_windows, sizeof(h_windows)), "extract copy", 75);
        for (int i = 0; i < max_chunk_frames * wlda; ++i) {
            if (!close_enough(h_windows[i], expected[i], 1.0e-5f)) return 76;
        }
        muMemFree(d_lanes); muMemFree(d_wave); muMemFree(d_windows); muMemFree(d_stash);
    }

    check_mu(muDevicePrimaryCtxRelease(device), "ctx release", 80);
    return 0;
}
"""


def _run_cxx_smoke_test(out_dir: Path, env: dict[str, str]) -> dict[str, object]:
    musa_home = Path(env["MUSA_HOME"])
    generated_dir = TRITON_ROOT / "generated" / "cudafeat"
    if not (generated_dir / "triton_batched_spectral.cc").exists():
        return {"status": "skipped", "reason": "generated launcher .cc not present"}
    if len(list(generated_dir.glob("triton_batched_*_mubin.h"))) < 40:
        return {"status": "skipped", "reason": "batched_spectral mubin headers not present"}

    src = out_dir / "batched_spectral_smoke.cpp"
    src.write_text(CXX_SMOKE_TEST, encoding="utf-8")
    binary = out_dir / "batched_spectral_smoke"
    compile_cmd = [
        "g++", "-std=c++17", "-fPIC",
        f"-I{musa_home / 'include'}", f"-I{generated_dir}",
        str(src), str(generated_dir / "triton_batched_spectral.cc"),
        f"-L{musa_home / 'lib'}", "-lmusa", "-lm",
        "-o", str(binary),
    ]
    compile_proc = subprocess.run(compile_cmd, capture_output=True, text=True, env=env)
    if compile_proc.returncode != 0:
        return {"status": "failed", "stage": "compile", "stdout": compile_proc.stdout, "stderr": compile_proc.stderr, "command": " ".join(compile_cmd)}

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
        "--module", "batched_spectral",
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
        reason = "kernel-test skipped, C++ batched_spectral smoke test passed"
    elif status in {"passed", "passed_with_known_failures"} and smoke_summary["status"] == "passed":
        passed += 1
    elif smoke_summary["status"] == "failed":
        status = "failed"
        failed += 1
        reason = "MTT C++ batched_spectral smoke test failed"

    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "batched_spectral",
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
