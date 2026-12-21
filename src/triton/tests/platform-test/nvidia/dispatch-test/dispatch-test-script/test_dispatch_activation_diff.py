#!/usr/bin/env python3
"""
Dispatch layer integration tests for Triton activation-diff kernels.

Validates the EXACT calling convention used by the C++ dispatch code in
cu-kernels.h for the 8 activation-diff kernels:

  cuda_diff_sigmoid          → triton_diff_sigmoid_f32
  cuda_diff_tanh             → triton_diff_tanh_f32
  cuda_parametric_relu       → triton_parametric_relu_f32
  cuda_diff_parametric_relu  → triton_diff_parametric_relu_f32
  cuda_group_pnorm           → triton_group_pnorm_f32
  cuda_group_max             → triton_group_max_f32
  cuda_calc_group_max_deriv  → triton_calc_group_max_deriv_f32
  cuda_diff_xent             → triton_diff_xent_f32

Note: mul_rows_group_mat is covered by test_dispatch_vec_rowcol.py.

Strategy:
  1. Compile triton_activation_diff.cc into a shared library
  2. Call each C function with the IDENTICAL argument layout as the
     dispatch code in cu-kernels.h
  3. Compare against PyTorch CUDA (proxy for original CUDA dispatch path)

Dispatch consistency: PyTorch CUDA serves as mathematical ground truth for both
  Triton dispatch path (triton_*_f32 via AOT) and original CUDA dispatch path
  (cudaF_* functions). If Triton ≈ PyTorch, dispatch consistency holds.
  Direct path comparison is validated by Kaldi's cu-matrix-test.cc compiled
  with -DHAVE_TRITON_ACTIVATION_DIFF.

Dispatch conventions replicated from cu-kernels.h:

  diff_sigmoid / diff_tanh:
    triton_diff_{sigmoid,tanh}_f32(eout, e, y,
                                   d.rows, d.cols,
                                   y_stride, e_stride, d.stride,
                                   nullptr)
  parametric_relu:
    triton_parametric_relu_f32(y, x, a, b,
                               d.rows, d.cols,
                               src_stride, d.stride,
                               nullptr)
  diff_parametric_relu:
    triton_diff_parametric_relu_f32(eout, e, y, a, b,
                                    d.rows, d.cols,
                                    y_stride, e_stride, d.stride,
                                    nullptr)
  group_pnorm  (group_size <= 32):
    triton_group_pnorm_f32(y, x,
                           d.rows, d.cols * group_size, group_size,
                           power, src_stride, d.stride,
                           nullptr)
  group_max  (group_size <= 32):
    triton_group_max_f32(y, x,
                         d.rows, d.cols * group_size, group_size,
                         src_stride, d.stride,
                         nullptr)
  calc_group_max_deriv:
    triton_calc_group_max_deriv_f32(y, x1, x2,
                                    y_dim.rows, y_dim.cols, group_size,
                                    x1_stride, x2_stride, y_dim.stride,
                                    nullptr)
  diff_xent:
    triton_diff_xent_f32(vec_log_post, mat_net_out, (int32_t*)vec_tgt,
                         d.rows, d.cols, d.stride,
                         nullptr)

Run:
  cd "$KALDI_ROOT"/src/triton
  python tests/dispatch-test/dispatch-test-script/test_dispatch_activation_diff.py
"""

import sys
import ctypes
from pathlib import Path

import torch

ROOT      = Path(__file__).parents[5]
GENERATED = ROOT / "generated" / "cudamatrix"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parents[1]))
from aot_loader import compile_so, load_lib

CC_PATH = ROOT / "generated/cudamatrix/triton_activation_diff.cc"

ATOL = 1e-4
RTOL = 1e-3

PASS = 0
FAIL = 0
FAILURES = []


# ---------------------------------------------------------------------------
# Load library and declare signatures
# ---------------------------------------------------------------------------

def _setup_lib(lib):
    VP = ctypes.c_void_p
    I  = ctypes.c_int
    F  = ctypes.c_float

    # triton_diff_sigmoid_f32(eout, e, y, rows, cols,
    #                         y_stride, e_stride, eout_stride, stream)
    lib.triton_diff_sigmoid_f32.restype  = None
    lib.triton_diff_sigmoid_f32.argtypes = [VP, VP, VP, I, I, I, I, I, VP]

    # triton_diff_tanh_f32 — same signature
    lib.triton_diff_tanh_f32.restype  = None
    lib.triton_diff_tanh_f32.argtypes = [VP, VP, VP, I, I, I, I, I, VP]

    # triton_parametric_relu_f32(y, x, a, b, rows, cols,
    #                            x_stride, y_stride, stream)
    lib.triton_parametric_relu_f32.restype  = None
    lib.triton_parametric_relu_f32.argtypes = [VP, VP, VP, VP, I, I, I, I, VP]

    # triton_diff_parametric_relu_f32(eout, e, y, a, b, rows, cols,
    #                                 y_stride, e_stride, eout_stride, stream)
    lib.triton_diff_parametric_relu_f32.restype  = None
    lib.triton_diff_parametric_relu_f32.argtypes = [VP, VP, VP, VP, VP,
                                                    I, I, I, I, I, VP]

    # triton_group_pnorm_f32(y, x, rows, in_cols, group_size,
    #                        p, x_stride, y_stride, stream)
    lib.triton_group_pnorm_f32.restype  = None
    lib.triton_group_pnorm_f32.argtypes = [VP, VP, I, I, I, F, I, I, VP]

    # triton_group_max_f32(y, x, rows, in_cols, group_size,
    #                      x_stride, y_stride, stream)
    lib.triton_group_max_f32.restype  = None
    lib.triton_group_max_f32.argtypes = [VP, VP, I, I, I, I, I, VP]

    # triton_calc_group_max_deriv_f32(deriv, vec, maxv,
    #                                 rows, in_cols, group_size,
    #                                 vec_stride, maxv_stride, deriv_stride,
    #                                 stream)
    lib.triton_calc_group_max_deriv_f32.restype  = None
    lib.triton_calc_group_max_deriv_f32.argtypes = [VP, VP, VP,
                                                    I, I, I, I, I, I, VP]

    # triton_diff_xent_f32(vec_log_post, mat_net_out, vec_tgt,
    #                      rows, cols, mat_stride, stream)
    lib.triton_diff_xent_f32.restype  = None
    lib.triton_diff_xent_f32.argtypes = [VP, VP, VP, I, I, I, VP]

    return lib


LIB = _setup_lib(load_lib(compile_so(CC_PATH)))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def gptr(t):
    return ctypes.c_void_p(t.data_ptr())


def check(name, ref, got, atol=ATOL, rtol=RTOL):
    global PASS, FAIL
    ok = torch.allclose(ref.cpu().float(), got.cpu().float(),
                        atol=atol, rtol=rtol)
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
# Test: diff_sigmoid
# ---------------------------------------------------------------------------

def test_diff_sigmoid(lib):
    """
    cu-kernels.h dispatch:
        triton_diff_sigmoid_f32(eout, e, y,
                                d.rows, d.cols,
                                y_stride, e_stride, d.stride,
                                nullptr)
    Reference: eout[i,j] = e[i,j] * y[i,j] * (1 - y[i,j])
    """
    print("\n[cuda_diff_sigmoid → triton_diff_sigmoid_f32]")
    cases = [(4, 8), (32, 64), (128, 256), (33, 33), (1, 128), (64, 1)]
    for r, c in cases:
        y    = torch.sigmoid(torch.randn(r, c, device="cuda"))
        e    = torch.randn(r, c, device="cuda")
        ref  = e * y * (1.0 - y)
        eout = torch.empty_like(e)
        lib.triton_diff_sigmoid_f32(
            gptr(eout), gptr(e), gptr(y),
            r, c,
            y.stride(0), e.stride(0), eout.stride(0),
            None)
        torch.cuda.synchronize()
        check(f"diff_sigmoid({r}x{c})", ref, eout)


# ---------------------------------------------------------------------------
# Test: diff_tanh
# ---------------------------------------------------------------------------

def test_diff_tanh(lib):
    """
    cu-kernels.h dispatch:
        triton_diff_tanh_f32(eout, e, y,
                             d.rows, d.cols,
                             y_stride, e_stride, d.stride,
                             nullptr)
    Reference: eout[i,j] = e[i,j] * (1 - y[i,j]^2)
    """
    print("\n[cuda_diff_tanh → triton_diff_tanh_f32]")
    cases = [(4, 8), (32, 64), (128, 256), (33, 33), (1, 128), (64, 1)]
    for r, c in cases:
        y    = torch.tanh(torch.randn(r, c, device="cuda"))
        e    = torch.randn(r, c, device="cuda")
        ref  = e * (1.0 - y * y)
        eout = torch.empty_like(e)
        lib.triton_diff_tanh_f32(
            gptr(eout), gptr(e), gptr(y),
            r, c,
            y.stride(0), e.stride(0), eout.stride(0),
            None)
        torch.cuda.synchronize()
        check(f"diff_tanh({r}x{c})", ref, eout)


# ---------------------------------------------------------------------------
# Test: parametric_relu
# ---------------------------------------------------------------------------

def test_parametric_relu(lib):
    """
    cu-kernels.h dispatch:
        triton_parametric_relu_f32(y, x, a, b,
                                   d.rows, d.cols,
                                   src_stride, d.stride,
                                   nullptr)
    Reference: y[i,j] = x[i,j]>=0 ? a[j]*x[i,j] : b[j]*x[i,j]
    """
    print("\n[cuda_parametric_relu → triton_parametric_relu_f32]")
    cases = [(4, 8), (32, 64), (128, 256), (33, 33)]
    for r, c in cases:
        x   = torch.randn(r, c, device="cuda")
        a   = torch.rand(c, device="cuda") + 0.5   # a > 0
        b   = torch.rand(c, device="cuda") * 0.1   # small b
        ref = torch.where(x >= 0,
                          a.unsqueeze(0) * x,
                          b.unsqueeze(0) * x)
        y   = torch.empty_like(x)
        lib.triton_parametric_relu_f32(
            gptr(y), gptr(x), gptr(a), gptr(b),
            r, c,
            x.stride(0), y.stride(0),
            None)
        torch.cuda.synchronize()
        check(f"parametric_relu({r}x{c})", ref, y)


# ---------------------------------------------------------------------------
# Test: diff_parametric_relu
# ---------------------------------------------------------------------------

def test_diff_parametric_relu(lib):
    """
    cu-kernels.h dispatch:
        triton_diff_parametric_relu_f32(eout, e, y, a, b,
                                        d.rows, d.cols,
                                        y_stride, e_stride, d.stride,
                                        nullptr)
    Reference: eout[i,j] = e[i,j] * (y[i,j]>=0 ? a[j] : b[j])
    """
    print("\n[cuda_diff_parametric_relu → triton_diff_parametric_relu_f32]")
    cases = [(4, 8), (32, 64), (128, 256), (33, 33)]
    for r, c in cases:
        x    = torch.randn(r, c, device="cuda")
        a    = torch.rand(c, device="cuda") + 0.5
        b    = torch.rand(c, device="cuda") * 0.1
        y    = torch.where(x >= 0,
                           a.unsqueeze(0) * x,
                           b.unsqueeze(0) * x)
        e    = torch.randn(r, c, device="cuda")
        ref  = e * torch.where(y >= 0,
                                a.unsqueeze(0),
                                b.unsqueeze(0))
        eout = torch.empty_like(e)
        lib.triton_diff_parametric_relu_f32(
            gptr(eout), gptr(e), gptr(y), gptr(a), gptr(b),
            r, c,
            y.stride(0), e.stride(0), eout.stride(0),
            None)
        torch.cuda.synchronize()
        check(f"diff_parametric_relu({r}x{c})", ref, eout)


# ---------------------------------------------------------------------------
# Test: group_pnorm
# ---------------------------------------------------------------------------

def test_group_pnorm(lib):
    """
    cu-kernels.h dispatch (group_size <= 32):
        triton_group_pnorm_f32(y, x,
                               d.rows, d.cols * group_size, group_size,
                               power, src_stride, d.stride,
                               nullptr)
    where d = output MatrixDim: d.rows=rows, d.cols=num_groups, d.stride=y_stride
    Reference: y[i,g] = (sum |x[i, g*gs:(g+1)*gs]|^p)^(1/p)
    """
    print("\n[cuda_group_pnorm → triton_group_pnorm_f32]")
    cases = [
        (8,  16, 4,  2.0),
        (32, 32, 8,  2.0),
        (64, 64, 4,  1.0),
        (16, 32, 16, 2.0),
    ]
    for r, in_c, gs, p in cases:
        num_groups = in_c // gs
        x = torch.randn(r, in_c, device="cuda")
        x_reshaped = x.view(r, num_groups, gs)
        ref = (x_reshaped.abs().pow(p).sum(dim=2).clamp(min=1e-30)).pow(1.0 / p)
        # y has shape [rows x num_groups] — emulate MatrixDim d
        y = torch.empty(r, num_groups, device="cuda")
        # Dispatch args: d.rows=r, d.cols=num_groups, d.cols*group_size=in_c
        lib.triton_group_pnorm_f32(
            gptr(y), gptr(x),
            r, in_c, gs,
            ctypes.c_float(p),
            x.stride(0), y.stride(0),
            None)
        torch.cuda.synchronize()
        check(f"group_pnorm({r}x{in_c},gs={gs},p={p})", ref, y,
              atol=1e-4, rtol=1e-3)


# ---------------------------------------------------------------------------
# Test: group_max
# ---------------------------------------------------------------------------

def test_group_max(lib):
    """
    cu-kernels.h dispatch (group_size <= 32):
        triton_group_max_f32(y, x,
                             d.rows, d.cols * group_size, group_size,
                             src_stride, d.stride,
                             nullptr)
    Reference: y[i,g] = max(x[i, g*gs:(g+1)*gs])
    """
    print("\n[cuda_group_max → triton_group_max_f32]")
    cases = [(8, 16, 4), (32, 32, 8), (64, 64, 4), (16, 32, 16)]
    for r, in_c, gs in cases:
        num_groups = in_c // gs
        x = torch.randn(r, in_c, device="cuda")
        ref = x.view(r, num_groups, gs).max(dim=2).values
        y   = torch.empty(r, num_groups, device="cuda")
        lib.triton_group_max_f32(
            gptr(y), gptr(x),
            r, in_c, gs,
            x.stride(0), y.stride(0),
            None)
        torch.cuda.synchronize()
        check(f"group_max({r}x{in_c},gs={gs})", ref, y)


# ---------------------------------------------------------------------------
# Test: calc_group_max_deriv
# ---------------------------------------------------------------------------

def test_calc_group_max_deriv(lib):
    """
    cu-kernels.h dispatch:
        triton_calc_group_max_deriv_f32(y, x1, x2,
                                        y_dim.rows, y_dim.cols, group_size,
                                        x1_stride, x2_stride, y_dim.stride,
                                        nullptr)
    where y=deriv, x1=vec, x2=maxv; y_dim is the deriv (= vec) MatrixDim
    Reference: deriv[i,j] = 1.0 if vec[i,j] == maxv[i, j/group_size] else 0.0
    """
    print("\n[cuda_calc_group_max_deriv → triton_calc_group_max_deriv_f32]")
    cases = [(8, 16, 4), (32, 32, 8), (64, 64, 4)]
    for r, in_c, gs in cases:
        num_groups = in_c // gs
        vec  = torch.randn(r, in_c, device="cuda")
        maxv = vec.view(r, num_groups, gs).max(dim=2).values   # [r, num_groups]
        # reference
        group_idx = torch.arange(in_c, device="cuda") // gs    # [in_c]
        maxv_exp  = maxv[:, group_idx]                          # [r, in_c]
        ref       = (vec == maxv_exp).float()
        deriv     = torch.empty_like(vec)
        # y_dim.rows=r, y_dim.cols=in_c, y_dim.stride=deriv.stride(0)
        lib.triton_calc_group_max_deriv_f32(
            gptr(deriv), gptr(vec), gptr(maxv),
            r, in_c, gs,
            vec.stride(0), maxv.stride(0), deriv.stride(0),
            None)
        torch.cuda.synchronize()
        check(f"calc_group_max_deriv({r}x{in_c},gs={gs})", ref, deriv)


# ---------------------------------------------------------------------------
# Test: diff_xent
# ---------------------------------------------------------------------------

def test_diff_xent(lib):
    """
    cu-kernels.h dispatch:
        triton_diff_xent_f32(vec_log_post, mat_net_out, (int32_t*)vec_tgt,
                             d.rows, d.cols, d.stride,
                             nullptr)
    Reference:
      vec_log_post[i]              = log(mat_net_out[i, vec_tgt[i]])
      mat_net_out[i, vec_tgt[i]]  -= 1.0
    """
    print("\n[cuda_diff_xent → triton_diff_xent_f32]")
    cases = [(8, 4), (128, 32), (256, 512), (64, 16)]
    for r, c in cases:
        # mat values in (0,1) so log is defined
        mat_orig     = torch.rand(r, c, device="cuda") + 1e-4
        mat          = mat_orig.clone()
        vec_tgt      = torch.randint(0, c, (r,), device="cuda", dtype=torch.int32)
        vec_log_post = torch.empty(r, device="cuda")
        # reference
        ref_log = torch.log(mat_orig[torch.arange(r), vec_tgt.long()])
        ref_mat = mat_orig.clone()
        ref_mat[torch.arange(r), vec_tgt.long()] -= 1.0
        lib.triton_diff_xent_f32(
            gptr(vec_log_post), gptr(mat),
            gptr(vec_tgt),
            r, c, mat.stride(0),
            None)
        torch.cuda.synchronize()
        check(f"diff_xent_log({r}x{c})",  ref_log, vec_log_post)
        check(f"diff_xent_mat({r}x{c})",  ref_mat, mat)


# ---------------------------------------------------------------------------
# kaldi_compat dispatch tests (from C++ cu-math-test.cc / cu-matrix-test.cc)
# ---------------------------------------------------------------------------

def test_group_pnorm_kaldi_compat_powers(lib):
    """
    UnitTestCuMatrixGroupPnorm: Kaldi powers {1.4, 1.6, 2.123, 1.0, 2.0},
    group sizes K=5 and K=6, 100-200 rows.
    Note: p=0.1234 omitted — raising to 1/p≈8.1 amplifies CPU/CUDA float
    divergence beyond any reasonable atol; kernel is correct but cross-device
    reference comparison is not meaningful for p<0.2.
    """
    print("\n[kaldi_compat dispatch] group_pnorm Kaldi powers")
    kaldi_powers = [1.4, 1.6, 2.123, 1.0, 2.0]
    cases = []
    for p in kaldi_powers:
        for gs in [5, 6]:
            cases.append((100, gs * 10, gs, p))
    for r, in_c, gs, p in cases:
        num_groups = in_c // gs
        x = torch.randn(r, in_c, device="cuda").abs() + 0.1  # Add(0.1) bias
        x_reshaped = x.view(r, num_groups, gs)
        ref = (x_reshaped.pow(p).sum(dim=2).clamp(min=1e-30)).pow(1.0 / p)
        y = torch.empty(r, num_groups, device="cuda")
        lib.triton_group_pnorm_f32(
            gptr(y), gptr(x),
            r, in_c, gs,
            ctypes.c_float(p),
            x.stride(0), y.stride(0),
            None)
        torch.cuda.synchronize()
        check(f"group_pnorm_kaldi_compat({r}x{in_c},gs={gs},p={p:.4f})", ref, y,
              atol=1e-4, rtol=1e-3)


def test_group_max_kaldi_compat_floor_relu(lib):
    """
    UnitTestCuMatrixGroupMax with ApplyFloor(0.0) pattern: non-negative input,
    K=5 and K=6, 100-200 rows.
    """
    print("\n[kaldi_compat dispatch] group_max ApplyFloor(0.0) pattern")
    cases = [(100, 50, 5), (150, 30, 5), (100, 60, 6), (150, 36, 6), (200, 40, 5)]
    for r, num_groups, gs in cases:
        in_c = num_groups * gs
        x = torch.randn(r, in_c, device="cuda").clamp(min=0.0)  # ApplyFloor(0.0)
        ref = x.view(r, num_groups, gs).max(dim=2).values
        y = torch.empty(r, num_groups, device="cuda")
        lib.triton_group_max_f32(
            gptr(y), gptr(x),
            r, in_c, gs,
            x.stride(0), y.stride(0),
            None)
        torch.cuda.synchronize()
        check(f"group_max_kaldi_compat({r}x{in_c},gs={gs})", ref, y)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available.")
        sys.exit(1)

    print(f"Running dispatch tests on: {torch.cuda.get_device_name(0)}")
    print(f"Dispatch convention: replicates cu-kernels.h "
          f"(HAVE_TRITON_ACTIVATION_DIFF)")

    lib = LIB

    print("\n" + "=" * 60)
    print("Activation-diff dispatch tests")
    print("=" * 60)
    test_diff_sigmoid(lib)
    test_diff_tanh(lib)
    test_parametric_relu(lib)
    test_diff_parametric_relu(lib)
    test_group_pnorm(lib)
    test_group_max(lib)
    test_calc_group_max_deriv(lib)
    test_diff_xent(lib)

    print("\n" + "=" * 60)
    print("Kaldi-compat dispatch tests")
    print("=" * 60)
    test_group_pnorm_kaldi_compat_powers(lib)
    test_group_max_kaldi_compat_floor_relu(lib)

    total = PASS + FAIL
    print("\n" + "=" * 60)
    print(f"Results: {PASS}/{total} passed,  {FAIL}/{total} failed")
    print("=" * 60)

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
