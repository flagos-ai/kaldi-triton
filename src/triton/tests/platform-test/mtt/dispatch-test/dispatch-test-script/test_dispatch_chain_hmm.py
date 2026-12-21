#!/usr/bin/env python3
"""MTT dispatch-test module for chain/chain_hmm."""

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
#include "triton_chain_hmm.h"

static bool close_enough(float got, float expected, float tol) {
    return std::fabs(got - expected) <= tol;
}

static void make_hmm(
    int num_hmm_states,
    int num_pdf,
    int* first,
    int* second,
    int* hmm_state,
    int* pdf_id,
    float* trans_prob) {
    int cursor = 0;
    for (int h = 0; h < num_hmm_states; ++h) {
        first[h] = cursor;
        const int cand_state[3] = {
            h,
            h + 1 < num_hmm_states ? h + 1 : h,
            h > 0 ? h - 1 : h,
        };
        const float cand_prob[3] = {0.55f, 0.35f, 0.10f};
        for (int t = 0; t < 3; ++t) {
            hmm_state[cursor] = cand_state[t];
            pdf_id[cursor] = (h + t) % num_pdf;
            trans_prob[cursor] = cand_prob[t];
            ++cursor;
        }
        second[h] = cursor;
    }
}

static void ref_chain_hmm_forward(
    const int* bt_first,
    const int* bt_second,
    const int* trans_hmm_state,
    const int* trans_pdf_id,
    const float* trans_prob,
    int num_sequences,
    int num_hmm_states,
    const float* probs,
    int prob_stride,
    const float* prev_alpha,
    float* this_alpha) {
    for (int h = 0; h < num_hmm_states; ++h) {
        for (int s = 0; s < num_sequences; ++s) {
            float acc = 0.0f;
            for (int t = bt_first[h]; t < bt_second[h]; ++t) {
                const int prev_h = trans_hmm_state[t];
                const int pdf = trans_pdf_id[t];
                acc += prev_alpha[prev_h * num_sequences + s] * trans_prob[t] * probs[pdf * prob_stride + s];
            }
            const float scale = prev_alpha[num_hmm_states * num_sequences + s];
            this_alpha[h * num_sequences + s] = acc / scale;
        }
    }
}

static void ref_chain_hmm_backward(
    const int* ft_first,
    const int* ft_second,
    const int* trans_hmm_state,
    const int* trans_pdf_id,
    const float* trans_prob,
    int num_sequences,
    int num_hmm_states,
    const float* probs,
    int prob_stride,
    const float* this_alpha,
    const float* next_beta,
    float* this_beta,
    float* log_prob_deriv,
    int log_prob_deriv_stride) {
    for (int h = 0; h < num_hmm_states; ++h) {
        for (int s = 0; s < num_sequences; ++s) {
            float total = 0.0f;
            const float scale = this_alpha[num_hmm_states * num_sequences + s];
            const float occupation = this_alpha[h * num_sequences + s] / scale;
            for (int t = ft_first[h]; t < ft_second[h]; ++t) {
                const int next_h = trans_hmm_state[t];
                const int pdf = trans_pdf_id[t];
                const float variable = trans_prob[t] * next_beta[next_h * num_sequences + s] * probs[pdf * prob_stride + s];
                total += variable;
                log_prob_deriv[pdf * log_prob_deriv_stride + s] += variable * occupation;
            }
            this_beta[h * num_sequences + s] = total / scale;
        }
    }
}

static void ref_penalize(
    const float* in_data,
    int rows,
    int cols,
    int in_stride,
    float limit,
    float scale,
    float* out_deriv,
    int out_stride) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const float value = in_data[r * in_stride + c];
            if (value > limit) {
                out_deriv[r * out_stride + c] -= scale * (value - limit);
            } else if (value < -limit) {
                out_deriv[r * out_stride + c] -= scale * (value + limit);
            }
        }
    }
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
        const int num_sequences = 4;
        const int num_hmm_states = 8;
        const int num_pdf = 5;
        const int prob_stride = 8;
        const int num_trans = num_hmm_states * 3;
        int h_first[num_hmm_states];
        int h_second[num_hmm_states];
        int h_hmm_state[num_trans];
        int h_pdf_id[num_trans];
        float h_trans_prob[num_trans];
        make_hmm(num_hmm_states, num_pdf, h_first, h_second, h_hmm_state, h_pdf_id, h_trans_prob);

        float h_probs[num_pdf * prob_stride];
        float h_prev_alpha[(num_hmm_states + 1) * num_sequences];
        float h_this_alpha[num_hmm_states * num_sequences] = {0.0f};
        float ref_this_alpha[num_hmm_states * num_sequences] = {0.0f};
        for (int i = 0; i < num_pdf * prob_stride; ++i) h_probs[i] = 0.25f + 0.03f * (float)(i + 1);
        for (int i = 0; i < num_hmm_states * num_sequences; ++i) h_prev_alpha[i] = 0.4f + 0.02f * (float)(i + 1);
        for (int s = 0; s < num_sequences; ++s) h_prev_alpha[num_hmm_states * num_sequences + s] = 1.0f + 0.1f * (float)(s + 1);

        ref_chain_hmm_forward(
            h_first, h_second, h_hmm_state, h_pdf_id, h_trans_prob,
            num_sequences, num_hmm_states, h_probs, prob_stride, h_prev_alpha, ref_this_alpha);

        MUdeviceptr d_first, d_second, d_hmm_state, d_pdf_id, d_trans_prob, d_probs, d_prev_alpha, d_this_alpha;
        muMemAlloc(&d_first, sizeof(h_first));
        muMemAlloc(&d_second, sizeof(h_second));
        muMemAlloc(&d_hmm_state, sizeof(h_hmm_state));
        muMemAlloc(&d_pdf_id, sizeof(h_pdf_id));
        muMemAlloc(&d_trans_prob, sizeof(h_trans_prob));
        muMemAlloc(&d_probs, sizeof(h_probs));
        muMemAlloc(&d_prev_alpha, sizeof(h_prev_alpha));
        muMemAlloc(&d_this_alpha, sizeof(h_this_alpha));
        muMemcpyHtoD(d_first, h_first, sizeof(h_first));
        muMemcpyHtoD(d_second, h_second, sizeof(h_second));
        muMemcpyHtoD(d_hmm_state, h_hmm_state, sizeof(h_hmm_state));
        muMemcpyHtoD(d_pdf_id, h_pdf_id, sizeof(h_pdf_id));
        muMemcpyHtoD(d_trans_prob, h_trans_prob, sizeof(h_trans_prob));
        muMemcpyHtoD(d_probs, h_probs, sizeof(h_probs));
        muMemcpyHtoD(d_prev_alpha, h_prev_alpha, sizeof(h_prev_alpha));
        muMemsetD8(d_this_alpha, 0, sizeof(h_this_alpha));

        triton_chain_hmm_forward_f32(
            (const int*)d_first, (const int*)d_second,
            (const int*)d_hmm_state, (const int*)d_pdf_id, (const float*)d_trans_prob,
            num_sequences, num_hmm_states,
            (const float*)d_probs, prob_stride,
            (const float*)d_prev_alpha, (float*)d_this_alpha, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(h_this_alpha, d_this_alpha, sizeof(h_this_alpha));
        for (int i = 0; i < num_hmm_states * num_sequences; ++i) {
            if (!close_enough(h_this_alpha[i], ref_this_alpha[i], 2.0e-4f)) {
                fprintf(stderr, "chain_hmm_forward mismatch at %d: got=%f expected=%f\n", i, h_this_alpha[i], ref_this_alpha[i]);
                return 2;
            }
        }
        muMemFree(d_first);
        muMemFree(d_second);
        muMemFree(d_hmm_state);
        muMemFree(d_pdf_id);
        muMemFree(d_trans_prob);
        muMemFree(d_probs);
        muMemFree(d_prev_alpha);
        muMemFree(d_this_alpha);
    }

    {
        const int num_sequences = 9;
        const int num_hmm_states = 16;
        const int num_pdf = 6;
        const int prob_stride = 12;
        const int deriv_stride = 14;
        const int num_trans = num_hmm_states * 3;
        int h_first[num_hmm_states];
        int h_second[num_hmm_states];
        int h_hmm_state[num_trans];
        int h_pdf_id[num_trans];
        float h_trans_prob[num_trans];
        make_hmm(num_hmm_states, num_pdf, h_first, h_second, h_hmm_state, h_pdf_id, h_trans_prob);

        float h_probs[num_pdf * prob_stride];
        float h_this_alpha[(num_hmm_states + 1) * num_sequences];
        float h_next_beta[num_hmm_states * num_sequences];
        float h_this_beta[num_hmm_states * num_sequences] = {0.0f};
        float h_log_prob_deriv[num_pdf * deriv_stride];
        float ref_this_beta[num_hmm_states * num_sequences] = {0.0f};
        float ref_log_prob_deriv[num_pdf * deriv_stride];
        for (int i = 0; i < num_pdf * prob_stride; ++i) h_probs[i] = 0.15f + 0.01f * (float)(i + 1);
        for (int i = 0; i < num_hmm_states * num_sequences; ++i) {
            h_this_alpha[i] = 0.5f + 0.02f * (float)(i + 1);
            h_next_beta[i] = 0.3f + 0.015f * (float)(i + 1);
        }
        for (int s = 0; s < num_sequences; ++s) h_this_alpha[num_hmm_states * num_sequences + s] = 1.2f + 0.05f * (float)(s + 1);
        for (int i = 0; i < num_pdf * deriv_stride; ++i) {
            h_log_prob_deriv[i] = (i % deriv_stride) < num_sequences ? 0.1f * (float)((i % 7) - 3) : 0.0f;
            ref_log_prob_deriv[i] = h_log_prob_deriv[i];
        }

        ref_chain_hmm_backward(
            h_first, h_second, h_hmm_state, h_pdf_id, h_trans_prob,
            num_sequences, num_hmm_states, h_probs, prob_stride,
            h_this_alpha, h_next_beta, ref_this_beta, ref_log_prob_deriv, deriv_stride);

        MUdeviceptr d_first, d_second, d_hmm_state, d_pdf_id, d_trans_prob, d_probs, d_this_alpha, d_next_beta, d_this_beta, d_log_prob_deriv;
        muMemAlloc(&d_first, sizeof(h_first));
        muMemAlloc(&d_second, sizeof(h_second));
        muMemAlloc(&d_hmm_state, sizeof(h_hmm_state));
        muMemAlloc(&d_pdf_id, sizeof(h_pdf_id));
        muMemAlloc(&d_trans_prob, sizeof(h_trans_prob));
        muMemAlloc(&d_probs, sizeof(h_probs));
        muMemAlloc(&d_this_alpha, sizeof(h_this_alpha));
        muMemAlloc(&d_next_beta, sizeof(h_next_beta));
        muMemAlloc(&d_this_beta, sizeof(h_this_beta));
        muMemAlloc(&d_log_prob_deriv, sizeof(h_log_prob_deriv));
        muMemcpyHtoD(d_first, h_first, sizeof(h_first));
        muMemcpyHtoD(d_second, h_second, sizeof(h_second));
        muMemcpyHtoD(d_hmm_state, h_hmm_state, sizeof(h_hmm_state));
        muMemcpyHtoD(d_pdf_id, h_pdf_id, sizeof(h_pdf_id));
        muMemcpyHtoD(d_trans_prob, h_trans_prob, sizeof(h_trans_prob));
        muMemcpyHtoD(d_probs, h_probs, sizeof(h_probs));
        muMemcpyHtoD(d_this_alpha, h_this_alpha, sizeof(h_this_alpha));
        muMemcpyHtoD(d_next_beta, h_next_beta, sizeof(h_next_beta));
        muMemsetD8(d_this_beta, 0, sizeof(h_this_beta));
        muMemcpyHtoD(d_log_prob_deriv, h_log_prob_deriv, sizeof(h_log_prob_deriv));

        triton_chain_hmm_backward_f32(
            (const int*)d_first, (const int*)d_second,
            (const int*)d_hmm_state, (const int*)d_pdf_id, (const float*)d_trans_prob,
            num_sequences, num_hmm_states,
            (const float*)d_probs, prob_stride,
            (const float*)d_this_alpha, (const float*)d_next_beta,
            (float*)d_this_beta, (float*)d_log_prob_deriv, deriv_stride, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(h_this_beta, d_this_beta, sizeof(h_this_beta));
        muMemcpyDtoH(h_log_prob_deriv, d_log_prob_deriv, sizeof(h_log_prob_deriv));
        for (int i = 0; i < num_hmm_states * num_sequences; ++i) {
            if (!close_enough(h_this_beta[i], ref_this_beta[i], 2.5e-4f)) {
                fprintf(stderr, "chain_hmm_backward beta mismatch at %d: got=%f expected=%f\n", i, h_this_beta[i], ref_this_beta[i]);
                return 3;
            }
        }
        for (int i = 0; i < num_pdf * deriv_stride; ++i) {
            if (!close_enough(h_log_prob_deriv[i], ref_log_prob_deriv[i], 3.0e-4f)) {
                fprintf(stderr, "chain_hmm_backward deriv mismatch at %d: got=%f expected=%f\n", i, h_log_prob_deriv[i], ref_log_prob_deriv[i]);
                return 4;
            }
        }
        muMemFree(d_first);
        muMemFree(d_second);
        muMemFree(d_hmm_state);
        muMemFree(d_pdf_id);
        muMemFree(d_trans_prob);
        muMemFree(d_probs);
        muMemFree(d_this_alpha);
        muMemFree(d_next_beta);
        muMemFree(d_this_beta);
        muMemFree(d_log_prob_deriv);
    }

    {
        const int rows = 8;
        const int cols = 16;
        const int in_stride = 20;
        const int out_stride = 20;
        const float limit = 1.5f;
        const float scale = 0.2f;
        float h_in[rows * in_stride];
        float h_out[rows * out_stride];
        float ref_out[rows * out_stride];
        for (int i = 0; i < rows * in_stride; ++i) h_in[i] = -2.0f + 0.1f * (float)(i % 41);
        for (int i = 0; i < rows * out_stride; ++i) {
            h_out[i] = 0.05f * (float)((i % 9) - 4);
            ref_out[i] = h_out[i];
        }
        ref_penalize(h_in, rows, cols, in_stride, limit, scale, ref_out, out_stride);

        MUdeviceptr d_in, d_out;
        muMemAlloc(&d_in, sizeof(h_in));
        muMemAlloc(&d_out, sizeof(h_out));
        muMemcpyHtoD(d_in, h_in, sizeof(h_in));
        muMemcpyHtoD(d_out, h_out, sizeof(h_out));
        triton_penalize_out_of_range_f32((const float*)d_in, rows, cols, in_stride, limit, scale, (float*)d_out, out_stride, nullptr);
        muCtxSynchronize();
        muMemcpyDtoH(h_out, d_out, sizeof(h_out));
        for (int i = 0; i < rows * out_stride; ++i) {
            if ((i % out_stride) >= cols) {
                continue;
            }
            if (!close_enough(h_out[i], ref_out[i], 1.0e-5f)) {
                fprintf(stderr, "penalize_out_of_range mismatch at %d: got=%f expected=%f\n", i, h_out[i], ref_out[i]);
                return 5;
            }
        }
        muMemFree(d_in);
        muMemFree(d_out);
    }

    muDevicePrimaryCtxRelease(device);
    return 0;
}
"""


def _run_cxx_smoke_test(out_dir: Path, env: dict[str, str]) -> dict[str, object]:
    musa_home = Path(env["MUSA_HOME"])
    generated_dir = TRITON_ROOT / "generated" / "chain"
    if not (generated_dir / "triton_chain_hmm.cc").exists():
        return {"status": "skipped", "reason": "generated launcher .cc not present"}
    if not list(generated_dir.glob("triton_*chain_hmm*_mubin.h")):
        return {"status": "skipped", "reason": "chain_hmm mubin headers not present"}

    src = out_dir / "chain_hmm_smoke.cpp"
    src.write_text(CXX_SMOKE_TEST, encoding="utf-8")
    binary = out_dir / "chain_hmm_smoke"
    compile_cmd = [
        "g++", "-std=c++17", "-fPIC",
        f"-I{musa_home / 'include'}", f"-I{generated_dir}",
        str(src), str(generated_dir / "triton_chain_hmm.cc"),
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
        "chain_hmm",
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
        reason = "direct MUSA chain_hmm replay failed"

    result = {
        "schema_version": "1.0",
        "platform": "mtt",
        "module": "chain_hmm",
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
