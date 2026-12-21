#!/usr/bin/env python3
"""
Dispatch layer integration tests for Triton compress kernels (A6).

Validates the EXACT calling convention used by the C++ dispatch code:
  - cu-kernels.h: cuda_mat_compress_sign (BaseFloat->uint8)
                  cuda_mat_compress (BaseFloat->int8/uint8/int16/uint16)
                  cuda_mat_uncompress (int8/uint8/int16/uint16->BaseFloat)

Strategy:
  1. Compile triton_compress.cc into a shared library
  2. Call each C function with IDENTICAL pre-conditions as the dispatch code
  3. Compare against PyTorch CPU reference (proxy for original CUDA dispatch path)

Typed entry points use the integer type name in place of the _f32 suffix.

Run:
  cd "$KALDI_ROOT"/src/triton
  python3 tests/platform-test/nvidia/dispatch-test/dispatch-test-script/test_dispatch_compress.py
"""

import sys
import ctypes
import numpy as np
from pathlib import Path

import torch

ROOT = Path(__file__).parents[5]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parents[1]))
from aot_loader import compile_so, load_lib

CC_PATH = ROOT / "generated/cudamatrix/triton_compress.cc"

ATOL  = 1.0    # integer quantization: error ≤ 0.5 ULP in integer domain
ATOL_F = 1e-4  # float uncompress: exact multiply, tiny FP rounding

PASS     = 0
FAIL     = 0
FAILURES = []


def check(name, got, ref, atol=ATOL):
    global PASS, FAIL
    got_t = got.float() if isinstance(got, torch.Tensor) else torch.tensor([got], dtype=torch.float32)
    ref_t = ref.float() if isinstance(ref, torch.Tensor) else torch.tensor([ref], dtype=torch.float32)
    if torch.allclose(got_t.cpu(), ref_t.cpu(), atol=atol, rtol=0.0):
        print(f"  PASS  {name}")
        PASS += 1
    else:
        diff = (got_t.cpu() - ref_t.cpu()).abs().max().item()
        print(f"  FAIL  {name}  max_diff={diff:.3e}")
        FAIL += 1
        FAILURES.append(name)


LIB = load_lib(compile_so(CC_PATH))


def ptr(t):
    return ctypes.c_void_p(t.data_ptr())


def setup_lib(lib):
    F = ctypes.c_float
    P = ctypes.c_void_p
    I = ctypes.c_int

    # compress_uint8_sign(src, rows, cols, src_stride, dest, dest_stride, stream)
    lib.triton_compress_uint8_sign.argtypes = [P, I, I, I, P, I, P]
    lib.triton_compress_uint8_sign.restype  = None

    # compress_bounds_check_{int8,uint8,int16,uint16}(src, rows, cols, src_stride, dest, dest_stride, inv_scale, stream)
    for fn in ["triton_compress_bounds_check_int8",
               "triton_compress_bounds_check_uint8",
               "triton_compress_bounds_check_int16",
               "triton_compress_bounds_check_uint16",
               "triton_compress_no_bounds_check_int8",
               "triton_compress_no_bounds_check_uint8",
               "triton_compress_no_bounds_check_int16",
               "triton_compress_no_bounds_check_uint16"]:
        getattr(lib, fn).argtypes = [P, I, I, I, P, I, F, P]
        getattr(lib, fn).restype  = None

    # uncompress_{int8,uint8,int16,uint16}(dest, rows, cols, dest_stride, src, src_stride, scale, stream)
    for fn in ["triton_uncompress_int8",
               "triton_uncompress_uint8",
               "triton_uncompress_int16",
               "triton_uncompress_uint16"]:
        getattr(lib, fn).argtypes = [P, I, I, I, P, I, F, P]
        getattr(lib, fn).restype  = None


setup_lib(LIB)


# ---------------------------------------------------------------------------
# Reference implementations
# ---------------------------------------------------------------------------

def ref_compress_uint8_sign(src):
    return (src > 0.0).to(torch.uint8)


def ref_compress_bounds_check(src, inv_scale, min_v, max_v):
    return torch.clamp(torch.round(src * inv_scale), min_v, max_v)


def ref_compress_no_bounds_check(src, inv_scale):
    return torch.round(src * inv_scale)


def ref_uncompress(src_int, scale):
    return src_int.float() * scale


# ---------------------------------------------------------------------------
# 1. triton_compress_uint8_sign
# ---------------------------------------------------------------------------

def test_compress_uint8_sign(lib):
    print("=== [dispatch] compress_uint8_sign ===")

    cases = [
        # (rows, cols, seed)
        (8,  16, 1),
        (6,  12, 2),
        (5,  10, 3),
        (16, 32, 4),
        (4,   8, 5),
    ]

    for (rows, cols, seed) in cases:
        torch.manual_seed(seed)
        src = torch.randn(rows, cols, dtype=torch.float32, device="cuda")
        dest = torch.zeros(rows, cols, dtype=torch.uint8, device="cuda")

        lib.triton_compress_uint8_sign(
            ptr(src.flatten()), rows, cols, cols,
            ptr(dest.flatten()), cols, None)
        torch.cuda.synchronize()

        ref = ref_compress_uint8_sign(src.cpu())
        check(f"compress_uint8_sign/r{rows}c{cols}_seed{seed}",
              dest.cpu(), ref, atol=0.0)


# ---------------------------------------------------------------------------
# 2. triton_compress_bounds_check_{int8,uint8,int16,uint16}
# ---------------------------------------------------------------------------

def test_compress_bounds_check(lib):
    print("=== [dispatch] compress_bounds_check ===")

    # (fn_name, th_dtype, min_v, max_v, scale)
    type_cases = [
        ("triton_compress_bounds_check_int8",   torch.int8,  -128,   127,   1.0),
        ("triton_compress_bounds_check_uint8",  torch.uint8,    0,   255,  64.0),
        ("triton_compress_bounds_check_int16",  torch.int16, -32768, 32767, 1.0),
        ("triton_compress_bounds_check_uint16", torch.int16,     0,  65535, 256.0),
    ]

    seeds = [10, 11, 12, 13, 14]
    matrix_sizes = [(8, 16), (6, 12), (10, 20), (4, 8), (16, 32)]

    for (fn_name, th_dtype, min_v, max_v, scale) in type_cases:
        inv_scale = 1.0 / scale
        fn = getattr(lib, fn_name)
        for (rows, cols), seed in zip(matrix_sizes, seeds):
            torch.manual_seed(seed)
            # Use data that may go out of range to test clamping
            src = torch.randn(rows, cols, dtype=torch.float32, device="cuda") * scale * 1.5
            dest = torch.zeros(rows, cols, dtype=th_dtype, device="cuda")

            fn(ptr(src.flatten()), rows, cols, cols,
               ptr(dest.flatten()), cols, inv_scale, None)
            torch.cuda.synchronize()

            ref = ref_compress_bounds_check(src.cpu(), inv_scale, min_v, max_v)
            check(f"{fn_name}/r{rows}c{cols}_seed{seed}",
                  dest.float().cpu(), ref, atol=ATOL)


# ---------------------------------------------------------------------------
# 3. triton_compress_no_bounds_check_{int8,uint8,int16,uint16}
# ---------------------------------------------------------------------------

def test_compress_no_bounds_check(lib):
    print("=== [dispatch] compress_no_bounds_check ===")

    type_cases = [
        ("triton_compress_no_bounds_check_int8",   torch.int8,  -128,    127,    1.0,  False),
        ("triton_compress_no_bounds_check_uint8",  torch.uint8,    0,    255,   64.0,  False),
        ("triton_compress_no_bounds_check_int16",  torch.int16, -32768,  32767,  1.0,  False),
        # uint16: dest stored as int16 bits; limit data to [0, 32767] to avoid sign-extension
        # ambiguity in comparison (no_bounds_check caller-guarantees; we test the safe range).
        ("triton_compress_no_bounds_check_uint16", torch.int16,     0,   32767, 256.0, True),
    ]

    seeds = [20, 21, 22, 23, 24]
    matrix_sizes = [(8, 16), (6, 12), (10, 20), (4, 8), (16, 32)]

    for (fn_name, th_dtype, min_v, max_v, scale, uint16_mode) in type_cases:
        inv_scale = 1.0 / scale
        fn = getattr(lib, fn_name)
        for (rows, cols), seed in zip(matrix_sizes, seeds):
            torch.manual_seed(seed)
            # Generate strictly in-range data (no saturation expected)
            range_half = (max_v - max(min_v, 0)) / 2.0 * 0.8
            center = (min_v + max_v) / 2.0
            src_int = (torch.rand(rows, cols) * 2.0 - 1.0) * range_half + center
            if min_v == 0:
                src_int = src_int.abs()
            src = (src_int * scale).to(torch.float32).to("cuda")
            dest = torch.zeros(rows, cols, dtype=th_dtype, device="cuda")

            fn(ptr(src.flatten()), rows, cols, cols,
               ptr(dest.flatten()), cols, inv_scale, None)
            torch.cuda.synchronize()

            ref = ref_compress_no_bounds_check(src.cpu(), inv_scale)
            check(f"{fn_name}/r{rows}c{cols}_seed{seed}",
                  dest.float().cpu(), ref, atol=ATOL)


# ---------------------------------------------------------------------------
# 4. triton_uncompress_{int8,uint8,int16,uint16}
# ---------------------------------------------------------------------------

def test_uncompress(lib):
    print("=== [dispatch] uncompress ===")

    type_cases = [
        ("triton_uncompress_int8",   torch.int8,  -128,    127,    1.0),
        ("triton_uncompress_uint8",  torch.uint8,    0,    255,   64.0),
        ("triton_uncompress_int16",  torch.int16, -32768,  32767,  1.0),
        ("triton_uncompress_uint16", torch.int16,     0,   65535, 256.0),
    ]

    seeds = [30, 31, 32, 33, 34]
    matrix_sizes = [(8, 16), (6, 12), (10, 20), (4, 8), (16, 32)]

    for (fn_name, th_dtype, min_v, max_v, scale) in type_cases:
        fn = getattr(lib, fn_name)
        for (rows, cols), seed in zip(matrix_sizes, seeds):
            torch.manual_seed(seed)
            np.random.seed(seed)
            # Create integer source in-range
            src_np = np.random.randint(min_v, min(max_v + 1, 32767), size=(rows, cols)).astype(np.int16)
            src_t  = torch.from_numpy(src_np).to(th_dtype).to("cuda")
            dest   = torch.zeros(rows, cols, dtype=torch.float32, device="cuda")

            fn(ptr(dest.flatten()), rows, cols, cols,
               ptr(src_t.flatten()), cols, scale, None)
            torch.cuda.synchronize()

            ref = ref_uncompress(src_t.cpu(), scale)
            check(f"{fn_name}/r{rows}c{cols}_seed{seed}",
                  dest.cpu(), ref, atol=ATOL_F)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available. Dispatch tests require a GPU.")
        sys.exit(1)

    print("=" * 60)
    print("compress dispatch integration tests (A6)")
    print("=" * 60)

    test_compress_uint8_sign(LIB)
    test_compress_bounds_check(LIB)
    test_compress_no_bounds_check(LIB)
    test_uncompress(LIB)

    print("\n" + "=" * 60)
    print(f"Results: {PASS} PASS  {FAIL} FAIL  (total {PASS + FAIL})")
    print("=" * 60)

    if FAIL > 0:
        print("\nFailed tests:")
        for name in FAILURES:
            print(f"  FAIL  {name}")
        sys.exit(1)
    else:
        print("All tests PASSED.")


if __name__ == "__main__":
    main()
