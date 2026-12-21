#!/usr/bin/env python3
"""
Dispatch layer integration tests for Triton reduction extension kernels (A8).

Validates the EXACT calling convention used by the C++ dispatch code:
  - cu-kernels.h : cuda_group_spec_pnorm (float)
    → triton_group_transform_reduce_f32
  - cu-kernels.h : cuda_frobenius_norm_sq_f32
    → triton_frobenius_norm_f32
  - cu-kernels.h : cuda_transform_reduce_mat_cols_f32
    → triton_transform_reduce_mat_cols_f32
  - cu-kernels.h : cuda_transform_reduce_mat_rows_f32
    → triton_transform_reduce_mat_rows_f32
  - cu-kernels.h : cuda_vec_transform_reduce_f32
    → triton_vec_transform_reduce_f32

Pre-init conventions:
  frobenius_norm: CALLER must zero result[0] before calling → t.zero_()
  vec_transform_reduce: CALLER must zero result[0] before calling → t.zero_()
  group/mat_cols/mat_rows: kernel writes result internally, no pre-init.

Run:
  cd "$KALDI_ROOT"/src/triton
  python tests/dispatch-test/dispatch-test-script/test_dispatch_reduction_ext.py
"""

import sys
import math
import ctypes
import math
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1]))
from aot_loader import compile_so, load_lib

ROOT     = Path(__file__).parents[5]
CC_PATH  = ROOT / "generated" / "cudamatrix" / "triton_reduction_ext.cc"

ATOL = 1e-4
RTOL = 1e-3
ATOL_LP = 1e-3  # LP norm is numerically less stable

PASS = 0
FAIL = 0
FAILURES = []


# ---------------------------------------------------------------------------
# Load shared library & declare signatures
# ---------------------------------------------------------------------------

def _bind_signatures(lib):
    VP = ctypes.c_void_p
    I  = ctypes.c_int
    F  = ctypes.c_float

    # triton_frobenius_norm_f32(result, mat, rows, cols, mat_stride, stream)
    lib.triton_frobenius_norm_f32.restype  = None
    lib.triton_frobenius_norm_f32.argtypes = [VP, VP, I, I, I, VP]

    # triton_transform_reduce_mat_cols_f32(result, mat, rows, cols, mat_stride, power, stream)
    lib.triton_transform_reduce_mat_cols_f32.restype  = None
    lib.triton_transform_reduce_mat_cols_f32.argtypes = [VP, VP, I, I, I, F, VP]

    # triton_transform_reduce_mat_rows_f32(result, mat, rows, cols, mat_stride, power, stream)
    lib.triton_transform_reduce_mat_rows_f32.restype  = None
    lib.triton_transform_reduce_mat_rows_f32.argtypes = [VP, VP, I, I, I, F, VP]

    # triton_group_transform_reduce_f32(y, x, rows, y_cols, src_stride, y_stride,
    #                                   group_size, power, stream)
    lib.triton_group_transform_reduce_f32.restype  = None
    lib.triton_group_transform_reduce_f32.argtypes = [VP, VP, I, I, I, I, I, F, VP]

    # triton_vec_transform_reduce_f32(result, vec, dim, power, stream)
    lib.triton_vec_transform_reduce_f32.restype  = None
    lib.triton_vec_transform_reduce_f32.argtypes = [VP, VP, I, F, VP]

    return lib


LIB = _bind_signatures(load_lib(compile_so(CC_PATH)))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def gptr(t):
    """GPU data pointer as ctypes void*."""
    return ctypes.c_void_p(t.data_ptr())


def check(name, ref, got, atol=ATOL, rtol=RTOL):
    global PASS, FAIL
    ref_f = ref.cpu().float()
    got_f = got.cpu().float()
    ok = torch.allclose(ref_f, got_f, atol=atol, rtol=rtol)
    if ok:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        d = (ref_f - got_f).abs()
        msg = f"max_diff={d.max():.4e}  mean_diff={d.mean():.4e}"
        FAIL += 1
        FAILURES.append(f"{name}: {msg}")
        print(f"  FAIL  {name}: {msg}")


def check_scalar(name, ref, got, atol=ATOL):
    """For scalar results."""
    global PASS, FAIL
    ref_v = float(ref.cpu())
    got_v = float(got.cpu())
    diff = abs(ref_v - got_v)
    ok = diff <= atol + RTOL * abs(ref_v)
    if ok:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        msg = f"diff={diff:.4e} ref={ref_v:.4e} got={got_v:.4e}"
        FAILURES.append(f"{name}: {msg}")
        print(f"  FAIL  {name}: {msg}")


# ---------------------------------------------------------------------------
# triton_frobenius_norm_f32 tests
# ---------------------------------------------------------------------------

def test_frobenius_norm():
    """
    Pre-init: result[0] = 0.0  (CALLER MUST zero before calling)
    result[0] += sum(mat[i,j]^2) for all i,j
    """
    print("\n[frobenius_norm_kernel_f32 → triton_frobenius_norm_f32]  (pre-init: zero)")
    cases = [(8, 16, 1), (64, 128, 2), (512, 256, 3), (33, 33, 4), (1, 64, 5)]
    for r, c, seed in cases:
        torch.manual_seed(seed)
        mat = torch.randn(r, c, device="cuda")
        ref = mat.cpu().pow(2).sum()
        result = torch.zeros(1, device="cuda")  # pre-init = 0.0
        LIB.triton_frobenius_norm_f32(gptr(result), gptr(mat), r, c, mat.stride(0), None)
        torch.cuda.synchronize()
        check_scalar(f"frobenius_norm({r}x{c})", ref, result, atol=ATOL)


# ---------------------------------------------------------------------------
# triton_group_transform_reduce_f32 tests
# ---------------------------------------------------------------------------

def _group_ref(x, group_size, num_groups, power):
    """Python/PyTorch reference for group L-norm."""
    rows = x.shape[0]
    result = torch.zeros(rows, num_groups)
    for g in range(num_groups):
        chunk = x[:, g*group_size:(g+1)*group_size].cpu()
        if power == 0.0:
            result[:, g] = (chunk != 0).float().sum(dim=1)
        elif power == 1.0:
            result[:, g] = chunk.abs().sum(dim=1)
        elif power == 2.0:
            result[:, g] = torch.norm(chunk, p=2, dim=1)
        elif math.isinf(power):
            result[:, g] = chunk.abs().max(dim=1).values
        else:
            result[:, g] = torch.norm(chunk, p=power, dim=1)
    return result


def test_group_transform_reduce_l0():
    """cuda_group_spec_pnorm(power=0) → _triton_group_l0norm_f32"""
    print("\n[group_transform_reduce_l0 → triton_group_transform_reduce_f32(power=0)]")
    cases = [(8, 16, 4, 1), (32, 64, 8, 2), (64, 128, 4, 3), (16, 16, 4, 4), (4, 32, 8, 5)]
    for r, in_cols, gs, seed in cases:
        torch.manual_seed(seed)
        x = torch.randn(r, in_cols, device="cuda")
        x[x.abs() < 0.3] = 0.0
        num_groups = in_cols // gs
        y = torch.empty(r, num_groups, device="cuda")
        ref = _group_ref(x, gs, num_groups, power=0.0)
        LIB.triton_group_transform_reduce_f32(
            gptr(y), gptr(x), r, num_groups,
            x.stride(0), y.stride(0), gs, ctypes.c_float(0.0), None)
        torch.cuda.synchronize()
        check(f"group_l0({r}x{in_cols},gs={gs})", ref, y)


def test_group_transform_reduce_l1():
    """cuda_group_spec_pnorm(power=1) → _triton_group_l1norm_f32"""
    print("\n[group_transform_reduce_l1 → triton_group_transform_reduce_f32(power=1)]")
    cases = [(8, 16, 4, 10), (32, 64, 8, 11), (64, 128, 4, 12), (16, 32, 8, 13), (4, 16, 4, 14)]
    for r, in_cols, gs, seed in cases:
        torch.manual_seed(seed)
        x = torch.randn(r, in_cols, device="cuda")
        num_groups = in_cols // gs
        y = torch.empty(r, num_groups, device="cuda")
        ref = _group_ref(x, gs, num_groups, power=1.0)
        LIB.triton_group_transform_reduce_f32(
            gptr(y), gptr(x), r, num_groups,
            x.stride(0), y.stride(0), gs, ctypes.c_float(1.0), None)
        torch.cuda.synchronize()
        check(f"group_l1({r}x{in_cols},gs={gs})", ref, y)


def test_group_transform_reduce_l2():
    """cuda_group_spec_pnorm(power=2) → _triton_group_l2norm_f32.
    This is the primary dispatch target for cuda_group_spec_pnorm."""
    print("\n[group_transform_reduce_l2 → triton_group_transform_reduce_f32(power=2)]")
    cases = [(8, 16, 4, 20), (32, 64, 8, 21), (64, 128, 4, 22), (128, 64, 8, 23), (4, 16, 4, 24)]
    for r, in_cols, gs, seed in cases:
        torch.manual_seed(seed)
        x = torch.randn(r, in_cols, device="cuda")
        num_groups = in_cols // gs
        y = torch.empty(r, num_groups, device="cuda")
        ref = _group_ref(x, gs, num_groups, power=2.0)
        LIB.triton_group_transform_reduce_f32(
            gptr(y), gptr(x), r, num_groups,
            x.stride(0), y.stride(0), gs, ctypes.c_float(2.0), None)
        torch.cuda.synchronize()
        check(f"group_l2({r}x{in_cols},gs={gs})", ref, y)


def test_group_transform_reduce_linf():
    """cuda_group_spec_pnorm(power=inf) → _triton_group_linf_f32"""
    print("\n[group_transform_reduce_linf → triton_group_transform_reduce_f32(power=inf)]")
    cases = [(8, 16, 4, 30), (32, 64, 8, 31), (64, 128, 4, 32), (16, 32, 8, 33), (4, 16, 4, 34)]
    for r, in_cols, gs, seed in cases:
        torch.manual_seed(seed)
        x = torch.randn(r, in_cols, device="cuda")
        num_groups = in_cols // gs
        y = torch.empty(r, num_groups, device="cuda")
        ref = _group_ref(x, gs, num_groups, power=float('inf'))
        LIB.triton_group_transform_reduce_f32(
            gptr(y), gptr(x), r, num_groups,
            x.stride(0), y.stride(0), gs, ctypes.c_float(float('inf')), None)
        torch.cuda.synchronize()
        check(f"group_linf({r}x{in_cols},gs={gs})", ref, y)


def test_group_transform_reduce_lp():
    """cuda_group_spec_pnorm(power=3.0) → _triton_group_lp_f32"""
    print("\n[group_transform_reduce_lp → triton_group_transform_reduce_f32(power=3)]")
    cases = [(8, 16, 4, 40), (32, 64, 8, 41), (16, 32, 8, 42), (4, 16, 4, 43), (64, 32, 4, 44)]
    for r, in_cols, gs, seed in cases:
        torch.manual_seed(seed)
        x = torch.randn(r, in_cols, device="cuda")
        num_groups = in_cols // gs
        y = torch.empty(r, num_groups, device="cuda")
        ref = _group_ref(x, gs, num_groups, power=3.0)
        LIB.triton_group_transform_reduce_f32(
            gptr(y), gptr(x), r, num_groups,
            x.stride(0), y.stride(0), gs, ctypes.c_float(3.0), None)
        torch.cuda.synchronize()
        check(f"group_lp3({r}x{in_cols},gs={gs})", ref, y, atol=ATOL_LP)


# ---------------------------------------------------------------------------
# triton_transform_reduce_mat_cols_f32 tests (per-row, Dispatch: all 5 modes)
# ---------------------------------------------------------------------------

def _mat_cols_ref(mat, power):
    """Python/PyTorch reference for per-row L-norm."""
    m = mat.cpu()
    if power == 0.0:
        return (m != 0).float().sum(dim=1)
    elif power == 1.0:
        return m.abs().sum(dim=1)
    elif power == 2.0:
        return torch.norm(m, p=2, dim=1)
    elif math.isinf(power):
        return m.abs().max(dim=1).values
    else:
        return torch.norm(m, p=power, dim=1)


def test_transform_reduce_mat_cols():
    """cuda_transform_reduce_mat_cols_f32 Dispatch → triton_transform_reduce_mat_cols_f32.
    Tests all 5 modes (L0, L1, L2, LINF, LP) with 2 cases each."""
    print("\n[cuda_transform_reduce_mat_cols_f32 Dispatch → triton_transform_reduce_mat_cols_f32]")

    # MODE 0: L0NORM — count non-zeros per row
    for seed, r, c in [(100, 16, 32), (101, 64, 128)]:
        torch.manual_seed(seed)
        mat = torch.randn(r, c, device="cuda")
        mat[mat.abs() < 0.3] = 0.0  # introduce some zeros
        result = torch.empty(r, device="cuda")
        ref = _mat_cols_ref(mat, 0.0)
        LIB.triton_transform_reduce_mat_cols_f32(
            gptr(result), gptr(mat), r, c, mat.stride(0),
            ctypes.c_float(0.0), None)
        torch.cuda.synchronize()
        check(f"dispatch_mat_cols_l0({r}x{c})", ref, result)

    # MODE 1: L1NORM — sum of |x| per row
    for seed, r, c in [(102, 32, 64), (103, 8, 16)]:
        torch.manual_seed(seed)
        mat = torch.randn(r, c, device="cuda")
        result = torch.empty(r, device="cuda")
        ref = _mat_cols_ref(mat, 1.0)
        LIB.triton_transform_reduce_mat_cols_f32(
            gptr(result), gptr(mat), r, c, mat.stride(0),
            ctypes.c_float(1.0), None)
        torch.cuda.synchronize()
        check(f"dispatch_mat_cols_l1({r}x{c})", ref, result)

    # MODE 2: L2NORM — sqrt(sum(x^2)) per row
    for seed, r, c in [(104, 32, 64), (105, 128, 256)]:
        torch.manual_seed(seed)
        mat = torch.randn(r, c, device="cuda")
        result = torch.empty(r, device="cuda")
        ref = _mat_cols_ref(mat, 2.0)
        LIB.triton_transform_reduce_mat_cols_f32(
            gptr(result), gptr(mat), r, c, mat.stride(0),
            ctypes.c_float(2.0), None)
        torch.cuda.synchronize()
        check(f"dispatch_mat_cols_l2({r}x{c})", ref, result)

    # MODE 3: LINFNORM — max(|x|) per row
    for seed, r, c in [(106, 16, 32), (107, 64, 64)]:
        torch.manual_seed(seed)
        mat = torch.randn(r, c, device="cuda")
        result = torch.empty(r, device="cuda")
        ref = _mat_cols_ref(mat, float('inf'))
        LIB.triton_transform_reduce_mat_cols_f32(
            gptr(result), gptr(mat), r, c, mat.stride(0),
            ctypes.c_float(float('inf')), None)
        torch.cuda.synchronize()
        check(f"dispatch_mat_cols_linf({r}x{c})", ref, result)

    # MODE 4: LPNORM (p=3.0) — (sum(|x|^3))^(1/3) per row
    for seed, r, c in [(108, 32, 64), (109, 16, 128)]:
        torch.manual_seed(seed)
        mat = torch.randn(r, c, device="cuda")
        result = torch.empty(r, device="cuda")
        ref = _mat_cols_ref(mat, 3.0)
        LIB.triton_transform_reduce_mat_cols_f32(
            gptr(result), gptr(mat), r, c, mat.stride(0),
            ctypes.c_float(3.0), None)
        torch.cuda.synchronize()
        check(f"dispatch_mat_cols_lp3({r}x{c})", ref, result, atol=ATOL_LP)


# ---------------------------------------------------------------------------
# triton_transform_reduce_mat_rows_f32 tests (per-col, Dispatch: all 5 modes)
# ---------------------------------------------------------------------------

def _mat_rows_ref(mat, power):
    """Python/PyTorch reference for per-column L-norm."""
    m = mat.cpu()
    if power == 0.0:
        return (m != 0).float().sum(dim=0)
    elif power == 1.0:
        return m.abs().sum(dim=0)
    elif power == 2.0:
        return torch.norm(m, p=2, dim=0)
    elif math.isinf(power):
        return m.abs().max(dim=0).values
    else:
        return torch.norm(m, p=power, dim=0)


def test_transform_reduce_mat_rows():
    """cuda_transform_reduce_mat_rows_f32 Dispatch → triton_transform_reduce_mat_rows_f32.
    Tests all 5 modes (L0, L1, L2, LINF, LP) with 2 cases each."""
    print("\n[cuda_transform_reduce_mat_rows_f32 Dispatch → triton_transform_reduce_mat_rows_f32]")

    # MODE 0: L0NORM — count non-zeros per column
    for seed, r, c in [(200, 32, 16), (201, 64, 32)]:
        torch.manual_seed(seed)
        mat = torch.randn(r, c, device="cuda")
        mat[mat.abs() < 0.3] = 0.0
        result = torch.empty(c, device="cuda")
        ref = _mat_rows_ref(mat, 0.0)
        LIB.triton_transform_reduce_mat_rows_f32(
            gptr(result), gptr(mat), r, c, mat.stride(0),
            ctypes.c_float(0.0), None)
        torch.cuda.synchronize()
        check(f"dispatch_mat_rows_l0({r}x{c})", ref, result)

    # MODE 1: L1NORM — sum of |x| per column
    for seed, r, c in [(202, 32, 16), (203, 128, 64)]:
        torch.manual_seed(seed)
        mat = torch.randn(r, c, device="cuda")
        result = torch.empty(c, device="cuda")
        ref = _mat_rows_ref(mat, 1.0)
        LIB.triton_transform_reduce_mat_rows_f32(
            gptr(result), gptr(mat), r, c, mat.stride(0),
            ctypes.c_float(1.0), None)
        torch.cuda.synchronize()
        check(f"dispatch_mat_rows_l1({r}x{c})", ref, result)

    # MODE 2: L2NORM — sqrt(sum(x^2)) per column
    for seed, r, c in [(204, 32, 16), (205, 64, 128)]:
        torch.manual_seed(seed)
        mat = torch.randn(r, c, device="cuda")
        result = torch.empty(c, device="cuda")
        ref = _mat_rows_ref(mat, 2.0)
        LIB.triton_transform_reduce_mat_rows_f32(
            gptr(result), gptr(mat), r, c, mat.stride(0),
            ctypes.c_float(2.0), None)
        torch.cuda.synchronize()
        check(f"dispatch_mat_rows_l2({r}x{c})", ref, result)

    # MODE 3: LINFNORM — max(|x|) per column
    for seed, r, c in [(206, 32, 16), (207, 64, 32)]:
        torch.manual_seed(seed)
        mat = torch.randn(r, c, device="cuda")
        result = torch.empty(c, device="cuda")
        ref = _mat_rows_ref(mat, float('inf'))
        LIB.triton_transform_reduce_mat_rows_f32(
            gptr(result), gptr(mat), r, c, mat.stride(0),
            ctypes.c_float(float('inf')), None)
        torch.cuda.synchronize()
        check(f"dispatch_mat_rows_linf({r}x{c})", ref, result)

    # MODE 4: LPNORM (p=3.0) — (sum(|x|^3))^(1/3) per column
    for seed, r, c in [(208, 32, 16), (209, 64, 32)]:
        torch.manual_seed(seed)
        mat = torch.randn(r, c, device="cuda")
        result = torch.empty(c, device="cuda")
        ref = _mat_rows_ref(mat, 3.0)
        LIB.triton_transform_reduce_mat_rows_f32(
            gptr(result), gptr(mat), r, c, mat.stride(0),
            ctypes.c_float(3.0), None)
        torch.cuda.synchronize()
        check(f"dispatch_mat_rows_lp3({r}x{c})", ref, result, atol=ATOL_LP)


# ---------------------------------------------------------------------------
# triton_vec_transform_reduce_f32 tests (Dispatch: all 5 modes)
# ---------------------------------------------------------------------------

def test_vec_transform_reduce():
    """cuda_vec_transform_reduce_f32 Dispatch → triton_vec_transform_reduce_f32.
    Pre-init: result[0] = 0.0.
    Tests all 5 modes (L0, L1, L2, LINF, LP) with 2 cases each."""
    print("\n[cuda_vec_transform_reduce_f32 Dispatch → triton_vec_transform_reduce_f32]  (pre-init: zero)")

    # MODE 0: L0NORM — count non-zeros
    for seed, dim in [(300, 256), (301, 512)]:
        torch.manual_seed(seed)
        vec = torch.randn(dim, device="cuda")
        vec[vec.abs() < 0.5] = 0.0
        result = torch.zeros(1, device="cuda")
        ref = (vec.cpu() != 0).float().sum()
        LIB.triton_vec_transform_reduce_f32(gptr(result), gptr(vec), dim, ctypes.c_float(0.0), None)
        torch.cuda.synchronize()
        check_scalar(f"dispatch_vec_l0(dim={dim})", ref, result)

    # MODE 1: L1NORM — sum of |x|
    for seed, dim in [(302, 256), (303, 1024)]:
        torch.manual_seed(seed)
        vec = torch.randn(dim, device="cuda")
        result = torch.zeros(1, device="cuda")
        ref = vec.cpu().abs().sum()
        LIB.triton_vec_transform_reduce_f32(gptr(result), gptr(vec), dim, ctypes.c_float(1.0), None)
        torch.cuda.synchronize()
        check_scalar(f"dispatch_vec_l1(dim={dim})", ref, result)

    # MODE 2: L2NORM — the AOT dispatcher internally handles sqrt
    # triton_vec_transform_reduce_f32 (public) returns the final sqrt result.
    # However, looking at the AOT dispatcher code: the public function calls
    # the mode-specific internal which accumulates sum(x^2); the dispatcher
    # does NOT do CPU-side post-processing (no sqrt in dispatcher).
    # The raw result from the kernel is sum(x^2); the AOT dispatcher wraps
    # this via the C-level dispatch but does NOT apply sqrt.
    # We match what the AOT integration test previously validated: raw sum(x^2).
    for seed, dim in [(304, 512), (305, 256)]:
        torch.manual_seed(seed)
        vec = torch.randn(dim, device="cuda")
        result = torch.zeros(1, device="cuda")
        ref_sq = vec.cpu().pow(2).sum()
        LIB.triton_vec_transform_reduce_f32(gptr(result), gptr(vec), dim, ctypes.c_float(2.0), None)
        torch.cuda.synchronize()
        check_scalar(f"dispatch_vec_l2_raw(dim={dim})", ref_sq, result)

    # MODE 3: LINFNORM — max(|x|) using atomic_max; result[0]=0 pre-init ok
    for seed, dim in [(306, 512), (307, 1024)]:
        torch.manual_seed(seed)
        vec = torch.randn(dim, device="cuda")
        result = torch.zeros(1, device="cuda")
        ref = vec.cpu().abs().max()
        LIB.triton_vec_transform_reduce_f32(gptr(result), gptr(vec), dim, ctypes.c_float(float('inf')), None)
        torch.cuda.synchronize()
        check_scalar(f"dispatch_vec_linf(dim={dim})", ref, result)

    # MODE 4: LPNORM (p=3): kernel accumulates sum(|x|^3), no post-processing in dispatcher
    for seed, dim in [(308, 256), (309, 512)]:
        torch.manual_seed(seed)
        vec = torch.randn(dim, device="cuda")
        result = torch.zeros(1, device="cuda")
        ref_raw = vec.cpu().abs().pow(3).sum()
        LIB.triton_vec_transform_reduce_f32(gptr(result), gptr(vec), dim, ctypes.c_float(3.0), None)
        torch.cuda.synchronize()
        check_scalar(f"dispatch_vec_lp3_raw(dim={dim})", ref_raw, result, atol=ATOL_LP)


# ---------------------------------------------------------------------------
# cuda_frobenius_norm_sq_f32 Dispatch tests (pre-init: zero)
# ---------------------------------------------------------------------------

def test_frobenius_norm_dispatch():
    """cuda_frobenius_norm_sq_f32 Dispatch → triton_frobenius_norm_f32.
    Pre-init: result[0] = 0.0 (CALLER MUST zero before calling).
    result[0] += sum(mat[i,j]^2) for all i,j.
    Tests 2+ cases matching the C++ dispatch calling convention."""
    print("\n[cuda_frobenius_norm_sq_f32 Dispatch → triton_frobenius_norm_f32]  (pre-init: zero)")
    cases = [(400, 16, 32), (401, 64, 128), (402, 128, 64), (403, 1, 128), (404, 32, 1)]
    for seed, r, c in cases:
        torch.manual_seed(seed)
        mat = torch.randn(r, c, device="cuda")
        ref = mat.cpu().pow(2).sum()
        result = torch.zeros(1, device="cuda")  # pre-init = 0.0 as required by dispatch
        LIB.triton_frobenius_norm_f32(gptr(result), gptr(mat), r, c, mat.stride(0), None)
        torch.cuda.synchronize()
        check_scalar(f"dispatch_frobenius({r}x{c})", ref, result, atol=ATOL)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not torch.cuda.is_available():
        print("SKIP: CUDA not available")
        return

    test_frobenius_norm()
    test_group_transform_reduce_l0()
    test_group_transform_reduce_l1()
    test_group_transform_reduce_l2()
    test_group_transform_reduce_linf()
    test_group_transform_reduce_lp()
    test_transform_reduce_mat_cols()
    test_transform_reduce_mat_rows()
    test_vec_transform_reduce()
    test_frobenius_norm_dispatch()

    print(f"\n{'='*60}")
    print(f"Results: {PASS} PASS, {FAIL} FAIL")
    if FAILURES:
        print("Failures:")
        for f in FAILURES:
            print(f"  - {f}")
    print('='*60)
    return FAIL


if __name__ == "__main__":
    sys.exit(main() or 0)
