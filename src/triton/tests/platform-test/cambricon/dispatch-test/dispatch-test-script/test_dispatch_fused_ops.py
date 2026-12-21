#!/usr/bin/env python3
"""Cambricon dispatch-test module for cudamatrix/fused_ops.

Validates the fused inference kernels end to end on MLU:
1. direct torch_mlu replay of the shared JIT kernels
   (kernels/cudamatrix/fused_ops.py) against CPU references;
2. a native C ABI smoke test compiled against the generated
   triton_fused_ops.so AOT artifact, proving the dispatch-layer contract
   (triton_fused_ops.h entry points) works on the device.

fused_ops has no shared kernel-test yaml cases yet (it is an accel-only
module consumed by the cu-matrix.cc HAVE_TRITON_FUSED_OPS dispatch), so
this module reports the direct replay and C ABI results directly.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch_mlu  # noqa: F401


REPO_ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = REPO_ROOT / "src" / "triton"
DEFAULT_PYTHON = Path(os.environ.get("KALDI_AUDIT_PYTHON_EXECUTABLE", sys.executable))

sys.path.insert(0, str(TRITON_ROOT))
from kernels.cudamatrix.fused_ops import (  # noqa: E402
    matmul_bias_relu_kernel_f32,
    reorder_matmul_kernel_f32,
    residual_add_relu_kernel_f32,
    scale_bias_kernel_f32,
)

GENERATED_DIR = TRITON_ROOT / "generated" / "cudamatrix"
ATOL_ELEMENTWISE = 1e-4
ATOL_MATMUL = 1e-2


def _env() -> dict[str, str]:
    env = os.environ.copy()
    neuware_home = env.get("NEUWARE_HOME", "/usr/local/neuware")
    env["NEUWARE_HOME"] = neuware_home
    env["PYTHONNOUSERSITE"] = "1"
    env["LD_LIBRARY_PATH"] = f"{neuware_home}/lib64:" + env.get("LD_LIBRARY_PATH", "")
    env["PATH"] = f"{neuware_home}/bin:" + env.get("PATH", "")
    return env


def _matrix(rows: int, cols: int, stride: int, *, seed: int, scale: float = 1.0) -> torch.Tensor:
    torch.manual_seed(seed)
    storage = torch.empty(rows * stride, dtype=torch.float32, device="mlu")
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(torch.randn(rows, cols, dtype=torch.float32, device="mlu") * scale)
    return view


def _dense(t: torch.Tensor) -> torch.Tensor:
    return t.detach().cpu().float().contiguous()


def _check(name: str, ref: torch.Tensor, got: torch.Tensor, *, atol: float) -> dict[str, object]:
    ref_cpu = ref.detach().cpu().float()
    got_cpu = got.detach().cpu().float()
    diff = (ref_cpu - got_cpu).abs()
    passed = torch.allclose(ref_cpu, got_cpu, atol=atol, rtol=1e-3)
    return {
        "name": name,
        "passed": bool(passed),
        "max_diff": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_diff": float(diff.mean().item()) if diff.numel() else 0.0,
    }


def _run_matmul_bias_relu(results: list[dict[str, object]]) -> None:
    for m, n, k, lda, ldb, ldc, relu, seed in (
        (19, 23, 17, 17, 17, 23, 1, 1),
        (32, 48, 40, 44, 40, 48, 0, 2),
        (8, 8, 64, 64, 64, 8, 1, 3),
    ):
        a = _matrix(m, k, lda, seed=seed, scale=0.1)
        b = _matrix(n, k, ldb, seed=seed + 10, scale=0.1)
        bias = torch.randn(n, dtype=torch.float32, device="mlu") * 0.1
        c = _matrix(m, n, ldc, seed=seed + 20, scale=0.0)  # output buffer
        grid = ((m + 15) // 16, (n + 15) // 16)
        matmul_bias_relu_kernel_f32[grid](a, b, bias, c, m, n, k, lda, ldb, ldc, relu,
                                          BLOCK_M=16, BLOCK_N=16, BLOCK_K=16)
        torch.mlu.synchronize()
        ref = _dense(a) @ _dense(b).t() + _dense(bias)
        if relu:
            ref = torch.relu(ref)
        results.append(_check(f"matmul_bias_relu_m{m}_n{n}_k{k}_relu{relu}", ref, c, atol=ATOL_MATMUL))


def _run_scale_bias(results: list[dict[str, object]]) -> None:
    for rows, cols, stride in ((21, 37, 40), (8, 16, 16), (33, 17, 20)):
        x = _matrix(rows, cols, stride, seed=4)
        scale = 0.5 + 0.01 * torch.arange(cols, dtype=torch.float32, device="mlu")
        bias = -0.2 + 0.005 * torch.arange(cols, dtype=torch.float32, device="mlu")
        y = _matrix(rows, cols, stride, seed=5, scale=0.0)
        grid = ((rows + 15) // 16, (cols + 15) // 16)
        scale_bias_kernel_f32[grid](x, scale, bias, y, rows, cols, stride, stride, 1,
                                    BLOCK_M=16, BLOCK_N=16)
        torch.mlu.synchronize()
        ref = _dense(x) * scale.detach().cpu() + bias.detach().cpu()
        results.append(_check(f"scale_bias_r{rows}_c{cols}_s{stride}", ref, y, atol=ATOL_ELEMENTWISE))


def _run_residual_add_relu(results: list[dict[str, object]]) -> None:
    for rows, cols, xs, rs, ys in ((15, 29, 32, 32, 32), (8, 8, 8, 8, 8), (33, 41, 44, 44, 44)):
        x = _matrix(rows, cols, xs, seed=6)
        r = _matrix(rows, cols, rs, seed=7)
        y = _matrix(rows, cols, ys, seed=8, scale=0.0)
        grid = ((rows + 15) // 16, (cols + 15) // 16)
        residual_add_relu_kernel_f32[grid](x, r, y, rows, cols, xs, rs, ys,
                                           BLOCK_M=16, BLOCK_N=16)
        torch.mlu.synchronize()
        ref = torch.relu(_dense(x) + _dense(r))
        results.append(_check(f"residual_add_relu_r{rows}_c{cols}", ref, y, atol=ATOL_ELEMENTWISE))


def _run_reorder_matmul(results: list[dict[str, object]]) -> None:
    for m, n, k, seed in ((13, 11, 19, 9), (24, 32, 40, 10), (5, 7, 33, 11)):
        a = _matrix(m, k, k, seed=seed, scale=0.1)
        b = _matrix(n, k, k, seed=seed + 10, scale=0.1)
        order = torch.as_tensor([(i * 7 + 3) % m for i in range(m)],
                                dtype=torch.int32, device="mlu")
        c = _matrix(m, n, n, seed=seed + 20, scale=0.0)
        grid = ((m + 31) // 32, (n + 31) // 32)
        reorder_matmul_kernel_f32[grid](a, order, b, c, m, n, k, k, 1, k, n,
                                        BLOCK_M=32, BLOCK_N=32, BLOCK_K=32)
        torch.mlu.synchronize()
        ref = _dense(a)[order.detach().cpu().long()] @ _dense(b).t()
        results.append(_check(f"reorder_matmul_m{m}_n{n}_k{k}", ref, c, atol=ATOL_MATMUL))


CXX_SMOKE_TEST = r'''
#include <cmath>
#include <cstdio>
#include "triton_fused_ops.h"
#include <cnrt.h>

static int failures = 0;
static void CheckClose(float got, float want, const char *what, int i) {
  if (std::fabs(got - want) > 2e-3f * (1.0f + std::fabs(want))) {
    std::fprintf(stderr, "MISMATCH %s[%d]: got=%f want=%f\n", what, i, got, want);
    failures++;
  }
}

int main() {
  if (cnrtSetDevice(0) != cnrtSuccess) return 2;
  cnrtQueue_t queue;
  if (cnrtQueueCreate(&queue) != cnrtSuccess) return 2;

  { // matmul_bias_relu: C = relu(A @ B^T + bias)
    const int M = 19, N = 23, K = 17, lda = K, ldb = K, ldc = N;
    float *a = new float[M * K], *b = new float[N * K], *bias = new float[N];
    float *cref = new float[M * N], *cgot = new float[M * N];
    for (int i = 0; i < M * K; i++) a[i] = -1.0f + 0.01f * (i % 200);
    for (int i = 0; i < N * K; i++) b[i] = -1.0f + 0.02f * (i % 150);
    for (int j = 0; j < N; j++) bias[j] = 0.5f - 0.01f * j;
    for (int i = 0; i < M; i++)
      for (int j = 0; j < N; j++) {
        float acc = bias[j];
        for (int k = 0; k < K; k++) acc += a[i * lda + k] * b[j * ldb + k];
        cref[i * ldc + j] = acc > 0.0f ? acc : 0.0f;
      }
    float *da, *db, *dbias, *dc;
    cnrtMalloc((void **)&da, sizeof(float) * M * K);
    cnrtMalloc((void **)&db, sizeof(float) * N * K);
    cnrtMalloc((void **)&dbias, sizeof(float) * N);
    cnrtMalloc((void **)&dc, sizeof(float) * M * N);
    cnrtMemcpy(da, a, sizeof(float) * M * K, cnrtMemcpyHostToDev);
    cnrtMemcpy(db, b, sizeof(float) * N * K, cnrtMemcpyHostToDev);
    cnrtMemcpy(dbias, bias, sizeof(float) * N, cnrtMemcpyHostToDev);
    triton_matmul_bias_relu_f32(da, db, dbias, dc, M, N, K, lda, ldb, ldc, 1, (void *)queue);
    cnrtQueueSync(queue);
    cnrtMemcpy(cgot, dc, sizeof(float) * M * N, cnrtMemcpyDevToHost);
    for (int i = 0; i < M * N; i++) CheckClose(cgot[i], cref[i], "matmul_bias_relu", i);
    cnrtFree(da); cnrtFree(db); cnrtFree(dbias); cnrtFree(dc);
    delete[] a; delete[] b; delete[] bias; delete[] cref; delete[] cgot;
    std::printf("[fused] matmul_bias_relu: %s\n", failures ? "FAIL" : "PASS");
  }

  { // scale_bias: Y[r,c] = X[r,c]*scale[c] + bias[c]
    const int rows = 21, cols = 37, xs = 40, ys = 40;
    float *x = new float[rows * xs], *scale = new float[cols], *bias = new float[cols];
    float *yref = new float[rows * ys], *ygot = new float[rows * ys];
    for (int i = 0; i < rows * xs; i++) x[i] = -2.0f + 0.03f * (i % 120);
    for (int j = 0; j < cols; j++) { scale[j] = 0.5f + 0.01f * j; bias[j] = -0.2f; }
    for (int r = 0; r < rows; r++)
      for (int c = 0; c < cols; c++)
        yref[r * ys + c] = x[r * xs + c] * scale[c] + bias[c];
    float *dx, *ds, *dbias, *dy;
    cnrtMalloc((void **)&dx, sizeof(float) * rows * xs);
    cnrtMalloc((void **)&ds, sizeof(float) * cols);
    cnrtMalloc((void **)&dbias, sizeof(float) * cols);
    cnrtMalloc((void **)&dy, sizeof(float) * rows * ys);
    cnrtMemcpy(dx, x, sizeof(float) * rows * xs, cnrtMemcpyHostToDev);
    cnrtMemcpy(ds, scale, sizeof(float) * cols, cnrtMemcpyHostToDev);
    cnrtMemcpy(dbias, bias, sizeof(float) * cols, cnrtMemcpyHostToDev);
    triton_scale_bias_f32(dx, ds, dbias, dy, rows, cols, xs, ys, 1, (void *)queue);
    cnrtQueueSync(queue);
    cnrtMemcpy(ygot, dy, sizeof(float) * rows * ys, cnrtMemcpyDevToHost);
    for (int i = 0; i < rows * ys; i++)
      if (i % ys < cols) CheckClose(ygot[i], yref[i], "scale_bias", i);
    cnrtFree(dx); cnrtFree(ds); cnrtFree(dbias); cnrtFree(dy);
    delete[] x; delete[] scale; delete[] bias; delete[] yref; delete[] ygot;
    std::printf("[fused] scale_bias: %s\n", failures ? "FAIL" : "PASS");
  }

  { // residual_add_relu: Y = relu(X + R)
    const int rows = 15, cols = 29, xs = 32, rs = 32, ys = 32;
    float *x = new float[rows * xs], *res = new float[rows * rs];
    float *yref = new float[rows * ys], *ygot = new float[rows * ys];
    for (int i = 0; i < rows * xs; i++) x[i] = -3.0f + 0.07f * (i % 90);
    for (int i = 0; i < rows * rs; i++) res[i] = 2.0f - 0.05f * (i % 80);
    for (int r = 0; r < rows; r++)
      for (int c = 0; c < cols; c++) {
        float v = x[r * xs + c] + res[r * rs + c];
        yref[r * ys + c] = v > 0 ? v : 0.0f;
      }
    float *dx, *dr, *dy;
    cnrtMalloc((void **)&dx, sizeof(float) * rows * xs);
    cnrtMalloc((void **)&dr, sizeof(float) * rows * rs);
    cnrtMalloc((void **)&dy, sizeof(float) * rows * ys);
    cnrtMemcpy(dx, x, sizeof(float) * rows * xs, cnrtMemcpyHostToDev);
    cnrtMemcpy(dr, res, sizeof(float) * rows * rs, cnrtMemcpyHostToDev);
    triton_residual_add_relu_f32(dx, dr, dy, rows, cols, xs, rs, ys, (void *)queue);
    cnrtQueueSync(queue);
    cnrtMemcpy(ygot, dy, sizeof(float) * rows * ys, cnrtMemcpyDevToHost);
    for (int i = 0; i < rows * ys; i++)
      if (i % ys < cols) CheckClose(ygot[i], yref[i], "residual_add_relu", i);
    cnrtFree(dx); cnrtFree(dr); cnrtFree(dy);
    delete[] x; delete[] res; delete[] yref; delete[] ygot;
    std::printf("[fused] residual_add_relu: %s\n", failures ? "FAIL" : "PASS");
  }

  { // reorder_matmul: C = gather(A, order) @ B^T
    const int M = 13, N = 11, K = 19, lda = K, lo = 1, ldb = K, ldc = N;
    int order[M];
    for (int i = 0; i < M; i++) order[i] = (i * 7 + 3) % M;
    float *a = new float[M * K], *b = new float[N * K];
    float *cref = new float[M * N], *cgot = new float[M * N];
    for (int i = 0; i < M * K; i++) a[i] = -0.5f + 0.02f * (i % 60);
    for (int i = 0; i < N * K; i++) b[i] = -0.8f + 0.03f * (i % 50);
    for (int i = 0; i < M; i++)
      for (int j = 0; j < N; j++) {
        float acc = 0.0f;
        for (int k = 0; k < K; k++) acc += a[order[i] * lda + k] * b[j * ldb + k];
        cref[i * ldc + j] = acc;
      }
    float *da, *db, *dc; int *dorder;
    cnrtMalloc((void **)&da, sizeof(float) * M * K);
    cnrtMalloc((void **)&db, sizeof(float) * N * K);
    cnrtMalloc((void **)&dc, sizeof(float) * M * N);
    cnrtMalloc((void **)&dorder, sizeof(int) * M);
    cnrtMemcpy(da, a, sizeof(float) * M * K, cnrtMemcpyHostToDev);
    cnrtMemcpy(db, b, sizeof(float) * N * K, cnrtMemcpyHostToDev);
    cnrtMemcpy(dorder, order, sizeof(int) * M, cnrtMemcpyHostToDev);
    triton_reorder_matmul_f32(da, dorder, db, dc, M, N, K, lda, lo, ldb, ldc, (void *)queue);
    cnrtQueueSync(queue);
    cnrtMemcpy(cgot, dc, sizeof(float) * M * N, cnrtMemcpyDevToHost);
    for (int i = 0; i < M * N; i++) CheckClose(cgot[i], cref[i], "reorder_matmul", i);
    cnrtFree(da); cnrtFree(db); cnrtFree(dc); cnrtFree(dorder);
    delete[] a; delete[] b; delete[] cref; delete[] cgot;
    std::printf("[fused] reorder_matmul: %s\n", failures ? "FAIL" : "PASS");
  }

  cnrtQueueDestroy(queue);
  std::printf("[fused] fused_ops C ABI smoke: %s (4/4 kernels)\n",
              failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
'''


def _run_cabi_smoke(out_dir: Path, env: dict[str, str]) -> dict[str, object]:
    neuware_home = Path(env["NEUWARE_HOME"])
    shared_lib = GENERATED_DIR / "triton_fused_ops.so"
    if not shared_lib.exists():
        return {"status": "skipped", "reason": f"generated artifact missing: {shared_lib}"}

    src = out_dir / "fused_cabi_smoke.cc"
    src.write_text(CXX_SMOKE_TEST, encoding="utf-8")
    binary = out_dir / "fused_cabi_smoke"
    compile_cmd = [
        "g++", "-std=c++17", "-O2",
        f"-I{GENERATED_DIR}", f"-I{neuware_home / 'include'}",
        str(src), str(shared_lib),
        f"-L{neuware_home / 'lib64'}", "-lcnrt",
        f"-Wl,-rpath,{neuware_home / 'lib64'}",
        f"-Wl,-rpath,{GENERATED_DIR.resolve()}",
        "-o", str(binary),
    ]
    proc = subprocess.run(compile_cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        return {"status": "failed", "stage": "compile",
                "stderr": proc.stderr, "command": " ".join(compile_cmd)}
    run = subprocess.run([str(binary)], capture_output=True, text=True, env=env)
    return {
        "status": "passed" if run.returncode == 0 else "failed",
        "stage": "cabi-smoke-run",
        "returncode": run.returncode,
        "stdout": run.stdout,
        "stderr": run.stderr,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--python-executable", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args(argv)

    env = _env()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, object]] = []
    _run_matmul_bias_relu(results)
    _run_scale_bias(results)
    _run_residual_add_relu(results)
    _run_reorder_matmul(results)

    failed = [item for item in results if not item["passed"]]
    direct_summary = {
        "status": "passed" if not failed else "failed",
        "passed": len(results) - len(failed),
        "failed": len(failed),
        "cases": results,
    }
    (args.out_dir / "direct-mlu-summary.json").write_text(
        json.dumps(direct_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    cabi = _run_cabi_smoke(args.out_dir, env)
    (args.out_dir / "cabi-smoke-summary.json").write_text(
        json.dumps(cabi, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    status = "passed"
    reason = "direct MLU replay and C ABI smoke both passed"
    if direct_summary["status"] != "passed":
        status = "failed"
        reason = "direct MLU replay failed"
    elif cabi["status"] != "passed":
        status = "failed"
        reason = f"C ABI smoke {cabi.get('status')}: {cabi.get('reason', cabi.get('stderr', ''))[:200]}"

    result = {
        "schema_version": "1.0",
        "platform": "cambricon",
        "module": "fused_ops",
        "status": status,
        "reason": reason,
        "passed": int(direct_summary["passed"]) + (1 if cabi["status"] == "passed" else 0),
        "failed": int(direct_summary["failed"]) + (0 if cabi["status"] == "passed" else 1),
        "summary": str(args.out_dir / "direct-mlu-summary.json"),
        "cases": results,
        "cabi_smoke": str(args.out_dir / "cabi-smoke-summary.json"),
    }
    (args.out_dir / "dispatch-module-summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
