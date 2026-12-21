#!/usr/bin/env python3
"""
Dispatch layer integration tests for Triton fused inference kernels.

Validates the exact C ABI contract that cudamatrix/cu-matrix.cc consumes under
HAVE_TRITON_FUSED_OPS (the CUDA-compat fused dispatch block used by
nnet3/nnet-normalize-component.cc BatchNormComponent and friends):

  TritonScaleBias          -> triton_scale_bias_f32
  TritonMatmulBiasRelu     -> triton_matmul_bias_relu_f32
  TritonResidualAddRelu    -> triton_residual_add_relu_f32
  TritonReorderMatmul      -> triton_reorder_matmul_f32

The shared object under test is produced by aot/nvidia/compile_fused_ops.py,
which shares its implementation with the T-HEAD CUDA-compatible entry.
"""

import ctypes
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).parents[5]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parents[1]))
from aot_loader import compile_so, load_lib

CC_PATH = ROOT / "generated/cudamatrix/triton_fused_ops.cc"

ATOL = 1e-3
RTOL = 1e-3

PASS = 0
FAIL = 0
FAILURES = []

SEED = 20261127


def _setup_lib(lib):
    VP = ctypes.c_void_p
    I = ctypes.c_int

    lib.triton_matmul_bias_relu_f32.restype = None
    lib.triton_matmul_bias_relu_f32.argtypes = [
        VP, VP, VP, VP, I, I, I, I, I, I, I, VP
    ]
    lib.triton_scale_bias_f32.restype = None
    lib.triton_scale_bias_f32.argtypes = [
        VP, VP, VP, VP, I, I, I, I, I, VP
    ]
    lib.triton_residual_add_relu_f32.restype = None
    lib.triton_residual_add_relu_f32.argtypes = [
        VP, VP, VP, I, I, I, I, I, VP
    ]
    lib.triton_reorder_matmul_f32.restype = None
    lib.triton_reorder_matmul_f32.argtypes = [
        VP, VP, VP, VP, I, I, I, I, I, I, I, VP
    ]
    return lib


LIB = _setup_lib(load_lib(compile_so(CC_PATH)))


def gptr(t):
    return None if t is None else ctypes.c_void_p(t.data_ptr())


def check(name, ref, got, atol=ATOL, rtol=RTOL):
    global PASS, FAIL
    ref_cpu = ref.detach().cpu().float()
    got_cpu = got.detach().cpu().float()
    ok = torch.allclose(ref_cpu, got_cpu, atol=atol, rtol=rtol)
    if ok:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        diff = (ref_cpu - got_cpu).abs()
        msg = f"max_diff={diff.max():.4e} mean_diff={diff.mean():.4e}"
        FAIL += 1
        FAILURES.append(f"{name}: {msg}")
        print(f"  FAIL  {name}: {msg}")


def _make_matrix(rows, cols, stride=None, *, scale=1.0):
    torch.manual_seed(SEED + rows * 31 + cols)
    stride = stride or cols
    storage = torch.randn(rows * stride, device="cuda", dtype=torch.float32) * scale
    return torch.as_strided(storage, (rows, cols), (stride, 1))


def _case_matmul_bias_relu(m, n, k, relu, stride_pad=0):
    a = _make_matrix(m, k, k + stride_pad, scale=0.1)
    b = _make_matrix(n, k, k + (stride_pad % 2), scale=0.1)
    torch.manual_seed(SEED + m + n)
    bias = torch.randn(n, device="cuda", dtype=torch.float32) * 0.1
    c = _make_matrix(m, n, n + stride_pad, scale=0.0)
    LIB.triton_matmul_bias_relu_f32(
        gptr(a), gptr(b), gptr(bias), gptr(c),
        m, n, k, a.stride(0), b.stride(0), c.stride(0), 1 if relu else 0, None,
    )
    torch.cuda.synchronize()
    ref = a.detach().cpu() @ b.detach().cpu().t() + bias.detach().cpu()
    if relu:
        ref = torch.relu(ref)
    check(f"matmul_bias_relu_{m}x{n}x{k}_relu{int(relu)}", ref, c)


def _case_scale_bias(rows, cols, stride):
    x = _make_matrix(rows, cols, stride)
    scale = 0.5 + 0.01 * torch.arange(cols, dtype=torch.float32, device="cuda")
    bias = -0.2 + 0.005 * torch.arange(cols, dtype=torch.float32, device="cuda")
    y = _make_matrix(rows, cols, stride, scale=0.0)
    LIB.triton_scale_bias_f32(
        gptr(x), gptr(scale), gptr(bias), gptr(y),
        rows, cols, x.stride(0), y.stride(0), 1, None,
    )
    torch.cuda.synchronize()
    ref = x.detach().cpu() * scale.cpu() + bias.cpu()
    check(f"scale_bias_{rows}x{cols}", ref, y)


def _case_residual_add_relu(rows, cols, stride):
    x = _make_matrix(rows, cols, stride)
    residual = _make_matrix(rows, cols, stride)
    y = _make_matrix(rows, cols, stride, scale=0.0)
    LIB.triton_residual_add_relu_f32(
        gptr(x), gptr(residual), gptr(y),
        rows, cols, x.stride(0), residual.stride(0), y.stride(0), None,
    )
    torch.cuda.synchronize()
    ref = torch.relu(x.detach().cpu() + residual.detach().cpu())
    check(f"residual_add_relu_{rows}x{cols}", ref, y)


def _case_reorder_matmul(m, n, k, with_minus_one=False):
    a = _make_matrix(m, k, k, scale=0.1)
    b = _make_matrix(n, k, k, scale=0.1)
    torch.manual_seed(SEED + m * 7 + n)
    order = torch.tensor([(i * 7 + 3) % m for i in range(m)], dtype=torch.int32, device="cuda")
    if with_minus_one:
        order = order.clone()
        for i in range(0, m, 5):
            order[i] = -1
    c = _make_matrix(m, n, n, scale=0.0)
    LIB.triton_reorder_matmul_f32(
        gptr(a), gptr(order), gptr(b), gptr(c),
        m, n, k, a.stride(0), 1, b.stride(0), c.stride(0), None,
    )
    torch.cuda.synchronize()
    a_cpu = a.detach().cpu()
    ref = a_cpu[order.cpu().long().clamp(min=0)] @ b.detach().cpu().t()
    if with_minus_one:
        mask = order.cpu() == -1
        ref[mask] = 0.0
    check(f"reorder_matmul_{m}x{n}x{k}_minusone{int(with_minus_one)}", ref, c)


def test_fused_ops():
    print("fused_ops dispatch integration tests (CUDA-compat)")
    _case_matmul_bias_relu(19, 23, 17, relu=True)
    _case_matmul_bias_relu(32, 48, 40, relu=False, stride_pad=3)
    _case_matmul_bias_relu(8, 8, 64, relu=True, stride_pad=1)

    _case_scale_bias(21, 37, 40)
    _case_scale_bias(8, 16, 16)
    _case_scale_bias(33, 17, 20)

    _case_residual_add_relu(15, 29, 32)
    _case_residual_add_relu(8, 8, 8)
    _case_residual_add_relu(33, 41, 44)

    _case_reorder_matmul(13, 11, 19)
    _case_reorder_matmul(24, 32, 40)
    _case_reorder_matmul(5, 7, 33, with_minus_one=True)


if __name__ == "__main__":
    test_fused_ops()
    print("\nResults: {} passed, {} failed".format(PASS, FAIL))
    if FAILURES:
        print("\nFailed tests:")
        for item in FAILURES:
            print(" -", item)
    raise SystemExit(1 if FAIL else 0)
