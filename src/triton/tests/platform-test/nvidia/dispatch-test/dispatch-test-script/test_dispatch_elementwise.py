#!/usr/bin/env python3
"""
Integration tests for elementwise kernels — Layer 2 AOT C interface.

Testing layer : Layer 2 — AOT compiled C functions called via ctypes
                (generated/cudamatrix/triton_elementwise.cc)
Reference     : PyTorch CUDA ops
Convergence   : torch.allclose(ref, got, atol=1e-4, rtol=1e-4)

Run:
  cd "$KALDI_ROOT"/src/triton
  python tests/dispatch-test/dispatch-test-script/test_dispatch_elementwise.py
"""

import ctypes
import sys
from pathlib import Path

ROOT = Path(__file__).parents[5]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "dispatch-test"))

import torch
from aot_loader import compile_so, load_lib

CC_PATH = ROOT / "generated/cudamatrix/triton_elementwise.cc"

# ---------------------------------------------------------------------------
# Load AOT library and bind function signatures
# ---------------------------------------------------------------------------

def _setup_lib():
    so = compile_so(CC_PATH)
    lib = load_lib(so)

    P = ctypes.c_void_p
    I = ctypes.c_int
    F = ctypes.c_float

    # Standard unary: (float* y, const float* x, int rows, int cols,
    #                  int y_stride, int x_stride, CUstream)
    for name in ("sigmoid", "tanh", "exp", "log", "exp_special",
                 "heaviside", "soft_hinge"):
        fn = getattr(lib, f"triton_{name}_f32")
        fn.restype = None
        fn.argtypes = [P, P, I, I, I, I, P]

    # invert_elements: (float* mat, int rows, int cols, int stride, CUstream)
    lib.triton_invert_elements_f32.restype = None
    lib.triton_invert_elements_f32.argtypes = [P, I, I, I, P]

    # add_scalar, scale, set_const: (float* mat, int rows, int cols,
    #                                int stride, float value, CUstream)
    for name in ("add_scalar", "scale", "set_const"):
        fn = getattr(lib, f"triton_{name}_f32")
        fn.restype = None
        fn.argtypes = [P, I, I, I, F, P]

    # ceiling, floor: (float* y, const float* x, int rows, int cols,
    #                  int y_stride, int x_stride, float val, CUstream)
    for name in ("ceiling", "floor"):
        fn = getattr(lib, f"triton_{name}_f32")
        fn.restype = None
        fn.argtypes = [P, P, I, I, I, I, F, P]

    # exp_limited: (float* y, const float* x, int rows, int cols,
    #              int y_stride, int x_stride, float lower, float upper, CUstream)
    lib.triton_exp_limited_f32.restype = None
    lib.triton_exp_limited_f32.argtypes = [P, P, I, I, I, I, F, F, P]

    # pow: (float* y, const float* x, int rows, int cols,
    #       int y_stride, int x_stride, float power, CUstream)
    lib.triton_pow_f32.restype = None
    lib.triton_pow_f32.argtypes = [P, P, I, I, I, I, F, P]

    # pow_abs: (float* y, const float* x, int rows, int cols,
    #           int y_stride, int x_stride, float power, int include_sign, CUstream)
    lib.triton_pow_abs_f32.restype = None
    lib.triton_pow_abs_f32.argtypes = [P, P, I, I, I, I, F, I, P]

    # vec_apply_exp: (float* v, int n, CUstream)
    lib.triton_vec_apply_exp_f32.restype = None
    lib.triton_vec_apply_exp_f32.argtypes = [P, I, P]

    # vec_apply_log: (float* v, float* flag, int n, CUstream)
    lib.triton_vec_apply_log_f32.restype = None
    lib.triton_vec_apply_log_f32.argtypes = [P, P, I, P]

    # Binary: (float* mat, const float* src, int rows, int cols,
    #          int mat_stride, int src_stride, CUstream)
    for name in ("mul_elements", "div_elements", "max_elements", "min_elements"):
        fn = getattr(lib, f"triton_{name}_f32")
        fn.restype = None
        fn.argtypes = [P, P, I, I, I, I, P]

    # add_mat: (float* dst, const float* src, int rows, int cols,
    #           int dst_stride, int src_stride, float alpha, int trans, CUstream)
    lib.triton_add_mat_f32.restype = None
    lib.triton_add_mat_f32.argtypes = [P, P, I, I, I, I, F, I, P]

    # ensure_nonzero: (float* y, const float* x, int rows, int cols,
    #                  int y_stride, int x_stride, float epsilon, CUstream)
    lib.triton_ensure_nonzero_f32.restype = None
    lib.triton_ensure_nonzero_f32.argtypes = [P, P, I, I, I, I, F, P]

    return lib


LIB = _setup_lib()

# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

PASS = 0
FAIL = 0
TESTS = []


def ptr(t):
    return ctypes.c_void_p(t.data_ptr())


def check(name, ref, got, atol=1e-4, rtol=1e-4):
    global PASS, FAIL
    ok = torch.allclose(ref.cpu().float(), got.cpu().float(), atol=atol, rtol=rtol)
    if ok:
        PASS += 1
        TESTS.append((name, True, ""))
        print(f"  PASS  {name}")
    else:
        diff = (ref.cpu().float() - got.cpu().float()).abs()
        msg = f"max_diff={diff.max().item():.6e}"
        FAIL += 1
        TESTS.append((name, False, msg))
        print(f"  FAIL  {name}: {msg}")


def make(r, c, lo=-2.0, hi=2.0):
    return torch.rand(r, c, device="cuda") * (hi - lo) + lo


def make_pos(r, c):
    return make(r, c, lo=0.1, hi=3.0)


def sync():
    torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# elementwise_unary
# ---------------------------------------------------------------------------

def test_sigmoid():
    print("\n[triton_sigmoid_f32]")
    for i, (r, c) in enumerate([(1,1),(7,5),(16,16),(33,17),(64,128)]):
        x = make(r, c)
        ref = torch.sigmoid(x)
        y = torch.empty_like(x)
        LIB.triton_sigmoid_f32(ptr(y), ptr(x), r, c, y.stride(0), x.stride(0), None)
        sync()
        check(f"sigmoid_{i+1}({r}x{c})", ref, y)


def test_tanh():
    print("\n[triton_tanh_f32]")
    for i, (r, c) in enumerate([(1,1),(8,4),(16,16),(31,15),(64,64)]):
        x = make(r, c)
        ref = torch.tanh(x)
        y = torch.empty_like(x)
        LIB.triton_tanh_f32(ptr(y), ptr(x), r, c, y.stride(0), x.stride(0), None)
        sync()
        check(f"tanh_{i+1}({r}x{c})", ref, y)


def test_exp():
    print("\n[triton_exp_f32]")
    for i, (r, c) in enumerate([(1,1),(5,7),(16,16),(32,32),(64,64)]):
        x = make(r, c, lo=-2.0, hi=2.0)
        ref = torch.exp(x)
        y = torch.empty_like(x)
        LIB.triton_exp_f32(ptr(y), ptr(x), r, c, y.stride(0), x.stride(0), None)
        sync()
        check(f"exp_{i+1}({r}x{c})", ref, y)


def test_log():
    print("\n[triton_log_f32]")
    for i, (r, c) in enumerate([(1,1),(5,7),(16,16),(32,32),(64,64)]):
        x = make_pos(r, c)
        ref = torch.log(x)
        y = torch.empty_like(x)
        LIB.triton_log_f32(ptr(y), ptr(x), r, c, y.stride(0), x.stride(0), None)
        sync()
        check(f"log_{i+1}({r}x{c})", ref, y)


def test_exp_special():
    print("\n[triton_exp_special_f32]")
    for i, (r, c) in enumerate([(4,4),(8,8),(16,16),(32,32),(64,64)]):
        x = make(r, c, lo=-3.0, hi=3.0)
        ref = torch.where(x < 0, torch.exp(x), x + 1.0)
        y = torch.empty_like(x)
        LIB.triton_exp_special_f32(ptr(y), ptr(x), r, c, y.stride(0), x.stride(0), None)
        sync()
        check(f"exp_special_{i+1}({r}x{c})", ref, y)


def test_heaviside():
    print("\n[triton_heaviside_f32]")
    for i, (r, c) in enumerate([(4,4),(8,8),(16,16),(32,32),(64,64)]):
        x = make(r, c)
        ref = (x >= 0).float()
        y = torch.empty_like(x)
        LIB.triton_heaviside_f32(ptr(y), ptr(x), r, c, y.stride(0), x.stride(0), None)
        sync()
        check(f"heaviside_{i+1}({r}x{c})", ref, y)


def test_soft_hinge():
    print("\n[triton_soft_hinge_f32]")
    for i, (r, c) in enumerate([(4,4),(8,8),(16,16),(32,32),(64,64)]):
        x = make(r, c, lo=-2.0, hi=2.0)
        ref = torch.log1p(torch.exp(x))
        y = torch.empty_like(x)
        LIB.triton_soft_hinge_f32(ptr(y), ptr(x), r, c, y.stride(0), x.stride(0), None)
        sync()
        check(f"soft_hinge_{i+1}({r}x{c})", ref, y, atol=1e-3)


def test_invert_elements():
    print("\n[triton_invert_elements_f32]")
    for i, (r, c) in enumerate([(4,4),(8,8),(16,16),(32,32),(64,64)]):
        x = make_pos(r, c, ) if False else make(r, c, lo=0.5, hi=3.0)
        ref = 1.0 / x
        mat = x.clone()
        LIB.triton_invert_elements_f32(ptr(mat), r, c, mat.stride(0), None)
        sync()
        check(f"invert_{i+1}({r}x{c})", ref, mat)


def test_add_scalar():
    print("\n[triton_add_scalar_f32]")
    for i, (r, c, val) in enumerate([(4,4,1.0),(8,8,-0.5),(16,16,3.14),(32,32,0.0),(64,64,-100.0)]):
        x = make(r, c)
        ref = x + val
        mat = x.clone()
        LIB.triton_add_scalar_f32(ptr(mat), r, c, mat.stride(0), ctypes.c_float(val), None)
        sync()
        check(f"add_scalar_{i+1}({r}x{c},v={val})", ref, mat)


def test_scale():
    print("\n[triton_scale_f32]")
    for i, (r, c, val) in enumerate([(4,4,2.0),(8,8,0.5),(16,16,-1.0),(32,32,0.0),(64,64,1e-3)]):
        x = make(r, c)
        ref = x * val
        mat = x.clone()
        LIB.triton_scale_f32(ptr(mat), r, c, mat.stride(0), ctypes.c_float(val), None)
        sync()
        check(f"scale_{i+1}({r}x{c},v={val})", ref, mat)


def test_set_const():
    print("\n[triton_set_const_f32]")
    for i, (r, c, val) in enumerate([(4,4,0.0),(8,8,1.0),(16,16,-3.14),(32,32,100.0),(64,64,0.001)]):
        mat = make(r, c)
        ref = torch.full((r, c), val, device="cuda")
        LIB.triton_set_const_f32(ptr(mat), r, c, mat.stride(0), ctypes.c_float(val), None)
        sync()
        check(f"set_const_{i+1}({r}x{c},v={val})", ref, mat)


def test_ceiling():
    print("\n[triton_ceiling_f32]")
    for i, (r, c, cap) in enumerate([(8,8,1.0),(16,16,0.5),(16,16,-0.5),(32,32,1.5),(64,64,2.0)]):
        x = make(r, c)
        ref = torch.clamp_max(x, cap)
        y = torch.empty_like(x)
        LIB.triton_ceiling_f32(ptr(y), ptr(x), r, c, y.stride(0), x.stride(0),
                               ctypes.c_float(cap), None)
        sync()
        check(f"ceiling_{i+1}({r}x{c},cap={cap})", ref, y)


def test_floor():
    print("\n[triton_floor_f32]")
    for i, (r, c, fv) in enumerate([(8,8,-1.0),(16,16,0.0),(16,16,0.5),(32,32,-0.5),(64,64,-2.0)]):
        x = make(r, c)
        ref = torch.clamp_min(x, fv)
        y = torch.empty_like(x)
        LIB.triton_floor_f32(ptr(y), ptr(x), r, c, y.stride(0), x.stride(0),
                             ctypes.c_float(fv), None)
        sync()
        check(f"floor_{i+1}({r}x{c},floor={fv})", ref, y)


def test_exp_limited():
    print("\n[triton_exp_limited_f32]")
    cases = [(8,8,-5.0,5.0),(16,16,-10.0,10.0),(16,16,-1.0,1.0),(32,32,-2.0,2.0),(64,64,-88.0,88.0)]
    for i, (r, c, lo, hi) in enumerate(cases):
        x = make(r, c, lo=-100.0, hi=100.0)
        ref = torch.exp(x.clamp(lo, hi))
        y = torch.empty_like(x)
        LIB.triton_exp_limited_f32(ptr(y), ptr(x), r, c, y.stride(0), x.stride(0),
                                   ctypes.c_float(lo), ctypes.c_float(hi), None)
        sync()
        check(f"exp_limited_{i+1}({r}x{c},[{lo},{hi}])", ref, y)


def test_pow():
    print("\n[triton_pow_f32]")
    cases = [(8,8,2.0),(8,8,0.5),(16,16,3.0),(32,32,1.5),(64,64,0.333)]
    for i, (r, c, p) in enumerate(cases):
        x = make_pos(r, c)
        ref = torch.pow(x, p)
        y = torch.empty_like(x)
        LIB.triton_pow_f32(ptr(y), ptr(x), r, c, y.stride(0), x.stride(0),
                           ctypes.c_float(p), None)
        sync()
        check(f"pow_{i+1}({r}x{c},p={p})", ref, y)
    signed_cases = [(17, 11, 2.0), (19, 7, 3.0), (13, 9, -1.0)]
    for i, (r, c, p) in enumerate(signed_cases):
        x = make(r, c, lo=-2.0, hi=2.0)
        if p == -1.0:
            x = torch.where(x.abs() < 0.1, x.sign() * 0.1 + (x == 0), x)
        ref = torch.pow(x, p)
        y = torch.empty_like(x)
        LIB.triton_pow_f32(ptr(y), ptr(x), r, c, y.stride(0), x.stride(0),
                           ctypes.c_float(p), None)
        sync()
        check(f"pow_signed_{i+1}({r}x{c},p={p})", ref, y)


def test_pow_abs():
    print("\n[triton_pow_abs_f32]")
    cases = [(8,8,2.0,0),(8,8,2.0,1),(16,16,0.5,1),(32,32,1.5,0),(64,64,3.0,1)]
    for i, (r, c, p, sign) in enumerate(cases):
        x = make(r, c)
        ref = torch.pow(x.abs(), p)
        if sign:
            ref = ref * torch.sign(x)
            ref[x == 0.0] = 0.0
        y = torch.empty_like(x)
        LIB.triton_pow_abs_f32(ptr(y), ptr(x), r, c, y.stride(0), x.stride(0),
                               ctypes.c_float(p), ctypes.c_int(sign), None)
        sync()
        check(f"pow_abs_{i+1}({r}x{c},p={p},sign={sign})", ref, y, atol=1e-3)


def test_vec_apply_exp():
    print("\n[triton_vec_apply_exp_f32]")
    for i, n in enumerate([1, 7, 256, 1000, 4096]):
        v = torch.rand(n, device="cuda") * 4.0 - 2.0
        ref = torch.exp(v.clone())
        LIB.triton_vec_apply_exp_f32(ptr(v), ctypes.c_int(n), None)
        sync()
        check(f"vec_apply_exp_{i+1}(n={n})", ref, v)


def test_vec_apply_log():
    print("\n[triton_vec_apply_log_f32] all-positive")
    for i, n in enumerate([1, 7, 256, 1000, 4096]):
        v = torch.rand(n, device="cuda") * 3.0 + 0.1
        ref = torch.log(v.clone())
        flag = torch.zeros(1, device="cuda")
        LIB.triton_vec_apply_log_f32(ptr(v), ptr(flag), ctypes.c_int(n), None)
        sync()
        check(f"vec_apply_log_{i+1}(n={n})", ref, v)
        assert flag.item() == 0.0

    print("\n[triton_vec_apply_log_f32] with negatives")
    for n in [7, 256, 1000]:
        v = torch.rand(n, device="cuda") * 3.0 + 0.1
        v[n // 2] = -1.5
        ref = v.clone()
        pos = ref > 0.0
        ref[pos] = torch.log(ref[pos])
        flag = torch.zeros(1, device="cuda")
        LIB.triton_vec_apply_log_f32(ptr(v), ptr(flag), ctypes.c_int(n), None)
        sync()
        check(f"vec_apply_log_neg(n={n})", ref, v)
        assert flag.item() > 0.0


# ---------------------------------------------------------------------------
# elementwise_binary
# ---------------------------------------------------------------------------

def test_mul_elements():
    print("\n[triton_mul_elements_f32]")
    for i, (r, c) in enumerate([(4,4),(8,16),(33,17),(64,64),(128,32)]):
        mat = make(r, c)
        src = make(r, c)
        ref = mat.clone() * src
        out = mat.clone()
        LIB.triton_mul_elements_f32(ptr(out), ptr(src), r, c, out.stride(0), src.stride(0), None)
        sync()
        check(f"mul_elements_{i+1}({r}x{c})", ref, out)


def test_div_elements():
    print("\n[triton_div_elements_f32]")
    for i, (r, c) in enumerate([(4,4),(8,16),(33,17),(64,64),(128,32)]):
        mat = make(r, c)
        src = make(r, c, lo=0.5, hi=3.0)
        ref = mat.clone() / src
        out = mat.clone()
        LIB.triton_div_elements_f32(ptr(out), ptr(src), r, c, out.stride(0), src.stride(0), None)
        sync()
        check(f"div_elements_{i+1}({r}x{c})", ref, out)


def test_max_elements():
    print("\n[triton_max_elements_f32]")
    for i, (r, c) in enumerate([(4,4),(8,16),(33,17),(64,64),(128,32)]):
        mat = make(r, c)
        src = make(r, c)
        ref = torch.maximum(mat.clone(), src)
        out = mat.clone()
        LIB.triton_max_elements_f32(ptr(out), ptr(src), r, c, out.stride(0), src.stride(0), None)
        sync()
        check(f"max_elements_{i+1}({r}x{c})", ref, out)


def test_min_elements():
    print("\n[triton_min_elements_f32]")
    for i, (r, c) in enumerate([(4,4),(8,16),(33,17),(64,64),(128,32)]):
        mat = make(r, c)
        src = make(r, c)
        ref = torch.minimum(mat.clone(), src)
        out = mat.clone()
        LIB.triton_min_elements_f32(ptr(out), ptr(src), r, c, out.stride(0), src.stride(0), None)
        sync()
        check(f"min_elements_{i+1}({r}x{c})", ref, out)


def test_add_mat():
    print("\n[triton_add_mat_f32]")
    for i, (r, c, alpha) in enumerate([(4,4,1.0),(8,16,2.0),(33,17,-1.0),(64,64,0.5),(128,32,3.0)]):
        dst = make(r, c)
        src = make(r, c)
        ref = dst.clone() + alpha * src
        out = dst.clone()
        LIB.triton_add_mat_f32(ptr(out), ptr(src), r, c, out.stride(0), src.stride(0),
                               ctypes.c_float(alpha), ctypes.c_int(0), None)
        sync()
        check(f"add_mat_normal_{i+1}({r}x{c},a={alpha})", ref, out)
    # transposed
    for i, (n, alpha) in enumerate([(8,1.0),(16,-1.0),(32,0.5)]):
        dst = make(n, n)
        src = make(n, n)
        ref = dst.clone() + alpha * src.t()
        out = dst.clone()
        LIB.triton_add_mat_f32(ptr(out), ptr(src), n, n, out.stride(0), src.stride(0),
                               ctypes.c_float(alpha), ctypes.c_int(1), None)
        sync()
        check(f"add_mat_trans_{i+1}({n}x{n},a={alpha})", ref, out)


def test_ensure_nonzero():
    print("\n[triton_ensure_nonzero_f32]")
    for i, (r, c, eps) in enumerate([(4,4,1e-6),(8,16,1e-5),(33,17,1e-4),(64,64,0.01),(128,32,1e-3)]):
        x = make(r, c)
        abs_x = x.abs()
        sign = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
        ref = torch.maximum(abs_x, torch.tensor(eps, device="cuda")) * sign
        y = torch.empty_like(x)
        LIB.triton_ensure_nonzero_f32(ptr(y), ptr(x), r, c, y.stride(0), x.stride(0),
                                       ctypes.c_float(eps), None)
        sync()
        check(f"ensure_nonzero_{i+1}({r}x{c},eps={eps})", ref, y)


# ---------------------------------------------------------------------------
# Kaldi-compat dispatch tests (large sizes from cu-matrix-test.cc)
# ---------------------------------------------------------------------------

def test_sigmoid_kaldi_compat():
    print("\n[triton_sigmoid_f32 kaldi_compat]")
    for i, (r, c) in enumerate([(150,200),(100,300),(256,128),(300,100)]):
        x = torch.rand(r, c, device="cuda") + 0.1
        x = x * x
        ref = torch.sigmoid(x)
        y = torch.empty_like(x)
        LIB.triton_sigmoid_f32(ptr(y), ptr(x), r, c, y.stride(0), x.stride(0), None)
        sync()
        check(f"sigmoid_kaldi_{i+1}({r}x{c})", ref, y)


def test_scale_kaldi_compat():
    print("\n[triton_scale_f32 kaldi_compat]")
    for i, sval in enumerate([-1.0, -0.67, -0.34, -0.01, 0.32]):
        r, c = 150 + i*25, 200 + i*15
        x = make(r, c)
        ref = x * sval
        mat = x.clone()
        LIB.triton_scale_f32(ptr(mat), r, c, mat.stride(0), ctypes.c_float(sval), None)
        sync()
        check(f"scale_kaldi_{i+1}({r}x{c},s={sval:.2f})", ref, mat)


def test_mul_elements_kaldi_compat():
    print("\n[triton_mul_elements_f32 kaldi_compat]")
    for i, (r, c) in enumerate([(200,220),(156,300),(100,256),(300,150),(250,200)]):
        mat = make(r, c)
        src = make(r, c)
        ref = mat.clone() * src
        out = mat.clone()
        LIB.triton_mul_elements_f32(ptr(out), ptr(src), r, c, out.stride(0), src.stride(0), None)
        sync()
        check(f"mul_elements_kaldi_{i+1}({r}x{c})", ref, out)


def test_ensure_nonzero_kaldi_compat():
    print("\n[triton_ensure_nonzero_f32 kaldi_compat]")
    eps = 0.1
    for i, (r, c) in enumerate([(150,200),(200,150),(100,256),(250,120),(180,180)]):
        x = make(r, c)
        abs_x = x.abs()
        sign = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
        ref = torch.maximum(abs_x, torch.tensor(eps, device="cuda")) * sign
        y = torch.empty_like(x)
        LIB.triton_ensure_nonzero_f32(ptr(y), ptr(x), r, c, y.stride(0), x.stride(0),
                                       ctypes.c_float(eps), None)
        sync()
        check(f"ensure_nonzero_kaldi_{i+1}({r}x{c})", ref, y)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available.")
        sys.exit(1)

    print(f"Running AOT C interface tests on {torch.cuda.get_device_name(0)}")
    print("Module: triton_elementwise.so  (Layer 2 — ctypes → AOT C)")

    print("\n" + "="*60 + "\nelementwise_unary\n" + "="*60)
    test_sigmoid()
    test_tanh()
    test_exp()
    test_log()
    test_exp_special()
    test_heaviside()
    test_soft_hinge()
    test_invert_elements()
    test_add_scalar()
    test_scale()
    test_set_const()
    test_ceiling()
    test_floor()
    test_exp_limited()
    test_pow()
    test_pow_abs()
    test_vec_apply_exp()
    test_vec_apply_log()

    print("\n" + "="*60 + "\nelementwise_binary\n" + "="*60)
    test_mul_elements()
    test_div_elements()
    test_max_elements()
    test_min_elements()
    test_add_mat()
    test_ensure_nonzero()

    print("\n" + "="*60 + "\nkaldi_compat\n" + "="*60)
    test_sigmoid_kaldi_compat()
    test_scale_kaldi_compat()
    test_mul_elements_kaldi_compat()
    test_ensure_nonzero_kaldi_compat()

    print("\n" + "="*60)
    total = PASS + FAIL
    print(f"Results: {PASS}/{total} passed, {FAIL}/{total} failed")
    print("="*60)

    if FAIL > 0:
        print("\nFailed tests:")
        for name, ok, msg in TESTS:
            if not ok:
                print(f"  {name}: {msg}")
        sys.exit(1)
    else:
        print("All tests passed!")
        sys.exit(0)


if __name__ == "__main__":
    main()
