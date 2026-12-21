#!/usr/bin/env python3
"""
Dispatch layer integration tests for Triton softmax_norm kernels.

Validates the EXACT calling convention used by the C++ dispatch code in
cu-kernels.h for the three new softmax_norm kernels:

  cuda_diff_softmax      → triton_diff_softmax_f32
  cuda_diff_log_softmax  → triton_diff_log_softmax_f32
  cuda_normalize_per_row → triton_normalize_per_row_f32

Strategy:
  1. Compile triton_softmax.cc into a shared library
  2. Call each C function with the IDENTICAL argument layout as the dispatch code
  3. Compare against PyTorch CUDA (proxy for original CUDA dispatch path)

Dispatch consistency: PyTorch CUDA serves as mathematical ground truth for both
  Triton dispatch path (triton_*_f32 via AOT) and original CUDA dispatch path
  (cudaF_* functions). If Triton ≈ PyTorch, dispatch consistency holds.
  Direct path comparison is validated by Kaldi's cu-matrix-test.cc compiled
  with -DHAVE_TRITON_SOFTMAX.

Dispatch conventions replicated from cu-kernels.h:
  diff_softmax:
    triton_diff_softmax_f32(x, value, diff,
                            dim.rows, dim.cols,
                            value_stride, diff_stride, dim.stride,
                            nullptr)
  diff_log_softmax:
    triton_diff_log_softmax_f32(in_deriv, out_value, out_deriv,
                                in_deriv_dim.rows, in_deriv_dim.cols,
                                out_value_stride, out_deriv_stride,
                                in_deriv_dim.stride,
                                nullptr)
  normalize_per_row:
    triton_normalize_per_row_f32(y, x,
                                  x_d.rows, x_d.cols,
                                  x_d.stride, y_stride,
                                  target_rms, (int)add_log_stddev,
                                  nullptr)

NOTE: All three kernels write their output unconditionally; no pre-init
required.

Run:
  cd "$KALDI_ROOT"/src/triton
  python tests/dispatch-test/dispatch-test-script/test_dispatch_softmax_norm.py
"""

import sys
import os
import ctypes
from pathlib import Path

import torch

ROOT      = Path(__file__).parents[5]
GENERATED = ROOT / "generated" / "cudamatrix"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parents[1]))
from aot_loader import compile_so, load_lib

CC_PATH = ROOT / "generated/cudamatrix/triton_softmax.cc"

ATOL = 1e-4
RTOL = 1e-3

PASS = 0
FAIL = 0
FAILURES = []


# ---------------------------------------------------------------------------
# Step 2: load & declare signatures
# ---------------------------------------------------------------------------

def _setup_lib(lib):
    VP = ctypes.c_void_p
    I  = ctypes.c_int
    F  = ctypes.c_float

    # triton_softmax_f32(out, inp, rows, cols, in_stride, out_stride, stream)
    lib.triton_softmax_f32.restype  = None
    lib.triton_softmax_f32.argtypes = [VP, VP, I, I, I, I, VP]

    # triton_log_softmax_f32(out, inp, rows, cols, in_stride, out_stride, stream)
    lib.triton_log_softmax_f32.restype  = None
    lib.triton_log_softmax_f32.argtypes = [VP, VP, I, I, I, I, VP]

    # triton_diff_softmax_f32(out, value, diff,
    #                         rows, cols, val_stride, diff_stride, out_stride,
    #                         stream)
    lib.triton_diff_softmax_f32.restype  = None
    lib.triton_diff_softmax_f32.argtypes = [VP, VP, VP, I, I, I, I, I, VP]

    # triton_diff_log_softmax_f32(in_deriv, out_value, out_deriv,
    #                              rows, cols,
    #                              outval_stride, outderiv_stride,
    #                              inderiv_stride,
    #                              stream)
    lib.triton_diff_log_softmax_f32.restype  = None
    lib.triton_diff_log_softmax_f32.argtypes = [VP, VP, VP, I, I, I, I, I, VP]

    # triton_normalize_per_row_f32(out, inp,
    #                               rows, cols, in_stride, out_stride,
    #                               target_rms, add_log_stddev,
    #                               stream)
    lib.triton_normalize_per_row_f32.restype  = None
    lib.triton_normalize_per_row_f32.argtypes = [VP, VP, I, I, I, I, F, I, VP]

    return lib


LIB = _setup_lib(load_lib(compile_so(CC_PATH)))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def gptr(t):
    return ctypes.c_void_p(t.data_ptr())


def check(name, ref, got, atol=ATOL, rtol=RTOL):
    global PASS, FAIL
    ok = torch.allclose(ref.cpu().float(), got.cpu().float(), atol=atol, rtol=rtol)
    if ok:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        d   = (ref.cpu().float() - got.cpu().float()).abs()
        msg = f"max_diff={d.max():.4e}  mean_diff={d.mean():.4e}"
        FAIL += 1
        FAILURES.append(f"{name}: {msg}")
        print(f"  FAIL  {name}: {msg}")


# ---------------------------------------------------------------------------
# Smoke test: softmax / log_softmax (already ✅ but verify shared lib works)
# ---------------------------------------------------------------------------

def test_softmax_smoke(lib):
    """
    cu-kernels.h dispatch:
        triton_softmax_f32(y, x, d.rows, d.cols, src_stride, d.stride, nullptr)
    """
    print("\n[cuda_softmax_reduce → triton_softmax_f32]  (smoke)")
    r, c = 64, 128
    x   = torch.randn(r, c, device="cuda")
    ref = torch.softmax(x, dim=1)
    out = torch.empty_like(x)
    lib.triton_softmax_f32(gptr(out), gptr(x), r, c,
                           x.stride(0), out.stride(0), None)
    torch.cuda.synchronize()
    check(f"softmax_smoke({r}x{c})", ref, out)


def test_log_softmax_smoke(lib):
    """
    cu-kernels.h dispatch:
        triton_log_softmax_f32(y, x, y_dim.rows, y_dim.cols,
                               x_stride, y_dim.stride, nullptr)
    """
    print("\n[cuda_log_softmax_reduce → triton_log_softmax_f32]  (smoke)")
    r, c = 64, 128
    x   = torch.randn(r, c, device="cuda")
    ref = torch.log_softmax(x, dim=1)
    out = torch.empty_like(x)
    lib.triton_log_softmax_f32(gptr(out), gptr(x), r, c,
                               x.stride(0), out.stride(0), None)
    torch.cuda.synchronize()
    check(f"log_softmax_smoke({r}x{c})", ref, out)


# ---------------------------------------------------------------------------
# diff_softmax (cu-kernels.h dispatch)
# ---------------------------------------------------------------------------

def test_diff_softmax(lib):
    """
    cu-kernels.h dispatch:
        triton_diff_softmax_f32(x, value, diff,
                                dim.rows, dim.cols,
                                value_stride, diff_stride, dim.stride,
                                nullptr)
    No pre-init: kernel writes out[i,j] = value[i,j]*(diff[i,j]-dot[i])
    x (out) is torch.empty (uninitialised) to confirm no pre-init needed.
    """
    print("\n[cuda_diff_softmax → triton_diff_softmax_f32]  (no pre-init)")
    cases = [(4, 8), (64, 128), (256, 512), (33, 33), (1, 64), (128, 1)]
    for r, c in cases:
        smax  = torch.softmax(torch.randn(r, c, device="cuda"), dim=1)
        diff  = torch.randn(r, c, device="cuda")
        dot   = (smax * diff).sum(dim=1, keepdim=True)
        ref   = smax * (diff - dot)
        out   = torch.empty_like(smax)           # uninitialised
        lib.triton_diff_softmax_f32(
            gptr(out), gptr(smax), gptr(diff),
            r, c,
            smax.stride(0), diff.stride(0), out.stride(0),
            None)
        torch.cuda.synchronize()
        check(f"diff_softmax({r}x{c})", ref, out)


# ---------------------------------------------------------------------------
# diff_log_softmax (cu-kernels.h dispatch)
# ---------------------------------------------------------------------------

def test_diff_log_softmax(lib):
    """
    cu-kernels.h dispatch:
        triton_diff_log_softmax_f32(in_deriv, out_value, out_deriv,
                                    in_deriv_dim.rows, in_deriv_dim.cols,
                                    out_value_stride, out_deriv_stride,
                                    in_deriv_dim.stride,
                                    nullptr)
    No pre-init: kernel writes in_deriv[i,j] = out_deriv[i,j]
                                               - exp(out_value[i,j])*sum_deriv
    in_deriv is torch.empty (uninitialised).
    """
    print("\n[cuda_diff_log_softmax → triton_diff_log_softmax_f32]  (no pre-init)")
    cases = [(4, 8), (64, 128), (256, 512), (33, 33), (1, 64), (128, 1)]
    for r, c in cases:
        lsmax    = torch.log_softmax(torch.randn(r, c, device="cuda"), dim=1)
        out_deriv = torch.randn(r, c, device="cuda")
        sum_d    = out_deriv.sum(dim=1, keepdim=True)
        ref      = out_deriv - torch.exp(lsmax) * sum_d
        in_deriv  = torch.empty_like(lsmax)      # uninitialised
        lib.triton_diff_log_softmax_f32(
            gptr(in_deriv), gptr(lsmax), gptr(out_deriv),
            r, c,
            lsmax.stride(0), out_deriv.stride(0), in_deriv.stride(0),
            None)
        torch.cuda.synchronize()
        check(f"diff_log_softmax({r}x{c})", ref, in_deriv)


# ---------------------------------------------------------------------------
# normalize_per_row (cu-kernels.h dispatch)
# ---------------------------------------------------------------------------

def test_normalize_per_row(lib):
    """
    cu-kernels.h dispatch:
        triton_normalize_per_row_f32(y, x,
                                      x_d.rows, x_d.cols,
                                      x_d.stride, y_stride,
                                      target_rms, (int)add_log_stddev,
                                      nullptr)
    add_log_stddev=0: out has same shape as x.
    add_log_stddev=1: out has cols+1 columns (last = log(stddev)).
    """
    print("\n[cuda_normalize_per_row → triton_normalize_per_row_f32]  (no pre-init)")

    # --- add_log_stddev=0 ---
    cases = [(4, 8), (64, 128), (256, 512), (33, 33), (1, 64), (64, 1)]
    for r, c in cases:
        x      = torch.randn(r, c, device="cuda")
        rms    = (x.pow(2).mean(dim=1, keepdim=True)).sqrt()
        scale  = 1.0 / rms.clamp(min=1e-6)
        ref    = x * scale
        y      = torch.empty_like(x)
        lib.triton_normalize_per_row_f32(
            gptr(y), gptr(x), r, c,
            x.stride(0), y.stride(0),
            ctypes.c_float(1.0), 0, None)
        torch.cuda.synchronize()
        check(f"normalize_per_row({r}x{c}, rms=1.0, log=0)", ref, y)

    # --- add_log_stddev=1 ---
    print("\n  [add_log_stddev=1 cases]")
    cases_log = [(64, 64), (32, 128), (33, 33)]
    for r, c in cases_log:
        x      = torch.randn(r, c, device="cuda")
        rms    = (x.pow(2).mean(dim=1, keepdim=True)).sqrt()
        scale  = 1.0 / rms.clamp(min=1e-6)
        ref_body = x * scale
        ref_log  = torch.log(rms.clamp(min=1e-6))
        ref      = torch.cat([ref_body, ref_log], dim=1)   # [r, c+1]
        # y must have c+1 columns
        y = torch.empty(r, c + 1, device="cuda")
        lib.triton_normalize_per_row_f32(
            gptr(y), gptr(x), r, c,
            x.stride(0), y.stride(0),
            ctypes.c_float(1.0), 1, None)
        torch.cuda.synchronize()
        check(f"normalize_per_row({r}x{c}, rms=1.0, log=1)", ref, y)

    # --- non-unit target_rms ---
    print("\n  [non-unit target_rms cases]")
    for target_rms in [0.5, 2.0]:
        r, c = 64, 64
        x     = torch.randn(r, c, device="cuda")
        rms   = (x.pow(2).mean(dim=1, keepdim=True)).sqrt()
        scale = target_rms / rms.clamp(min=1e-6)
        ref   = x * scale
        y     = torch.empty_like(x)
        lib.triton_normalize_per_row_f32(
            gptr(y), gptr(x), r, c,
            x.stride(0), y.stride(0),
            ctypes.c_float(target_rms), 0, None)
        torch.cuda.synchronize()
        check(f"normalize_per_row({r}x{c}, rms={target_rms}, log=0)", ref, y)


# ---------------------------------------------------------------------------
# kaldi_compat dispatch tests (from C++ cu-math-test.cc)
# Use same AOT C function dispatch path with Kaldi-range sizes and patterns
# ---------------------------------------------------------------------------

def test_normalize_per_row_kaldi_compat_scale5(lib):
    """
    UnitTestCuMathNormalizePerRow: rows=20, cols=30, Scale(5.0), target_rms=0.3456,
    add_log_stddev=1.  Verifies AOT dispatch with non-trivial scale and log output.
    """
    print("\n[kaldi_compat: triton_normalize_per_row_f32 scale5 target_rms=0.3456]")
    cases = [(20, 30), (35, 45), (64, 128)]
    target_rms = 0.3456
    for r, c in cases:
        x = torch.randn(r, c, device="cuda") * 5.0   # Scale(5.0) pattern
        rms = (x.pow(2).mean(dim=1, keepdim=True)).sqrt()
        scale = target_rms / rms.clamp(min=1e-6)
        ref_body = x * scale
        ref_log = torch.log(rms.clamp(min=1e-6))
        ref = torch.cat([ref_body, ref_log], dim=1)   # [r, c+1]
        y = torch.empty(r, c + 1, device="cuda")
        lib.triton_normalize_per_row_f32(
            gptr(y), gptr(x), r, c,
            x.stride(0), y.stride(0),
            ctypes.c_float(target_rms), 1, None)
        torch.cuda.synchronize()
        check(f"normalize_per_row_kaldi_compat({r}x{c},rms={target_rms},log=1)", ref, y)


def test_normalize_per_row_kaldi_compat_v2_relu_like(lib):
    """
    UnitTestCuMathNormalizePerRow_v2: 128x1024, ApplyFloor(0.0) (ReLU-like),
    add_log_stddev=0.  Verifies large-size dispatch with non-negative input.
    """
    print("\n[kaldi_compat: triton_normalize_per_row_f32 v2 128x1024 relu-like]")
    r, c = 128, 1024
    target_rms = 0.3456
    x = torch.randn(r, c, device="cuda") * 5.0   # Scale(5.0) pattern
    x = x.clamp(min=0.0)                          # ApplyFloor(0.0)
    rms = (x.pow(2).mean(dim=1, keepdim=True)).sqrt()
    scale = target_rms / rms.clamp(min=1e-6)
    ref = x * scale
    y = torch.empty_like(x)
    lib.triton_normalize_per_row_f32(
        gptr(y), gptr(x), r, c,
        x.stride(0), y.stride(0),
        ctypes.c_float(target_rms), 0, None)
    torch.cuda.synchronize()
    check(f"normalize_per_row_kaldi_compat_v2({r}x{c},rms={target_rms},log=0)", ref, y)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available.")
        sys.exit(1)

    print(f"Running dispatch tests on: {torch.cuda.get_device_name(0)}")
    print(f"Dispatch convention: replicates cu-kernels.h (HAVE_TRITON_SOFTMAX)")

    lib = LIB

    print("\n" + "="*60)
    print("Smoke tests  [softmax, log_softmax — already dispatched]")
    print("="*60)
    test_softmax_smoke(lib)
    test_log_softmax_smoke(lib)

    print("\n" + "="*60)
    print("New kernels  [diff_softmax, diff_log_softmax, normalize_per_row]")
    print("="*60)
    test_diff_softmax(lib)
    test_diff_log_softmax(lib)
    test_normalize_per_row(lib)

    print("\n" + "="*60)
    print("Kaldi-compat tests  [normalize_per_row — scale5, v2 relu-like]")
    print("="*60)
    test_normalize_per_row_kaldi_compat_scale5(lib)
    test_normalize_per_row_kaldi_compat_v2_relu_like(lib)

    total = PASS + FAIL
    print("\n" + "="*60)
    print(f"Results: {PASS}/{total} passed,  {FAIL}/{total} failed")
    print("="*60)

    if FAIL:
        print("\nFailed tests:")
        for f in FAILURES:
            print(f"  {f}")
        sys.exit(1)
    else:
        print("All dispatch tests passed!")
        sys.exit(0)


if __name__ == "__main__":
    main()
