#!/usr/bin/env python3
"""
Dispatch layer integration tests for Triton mat_copy_ext kernels.

Validates the EXACT calling convention used by the C++ dispatch code:
  - cu-kernels.h: cuda_copy_from_mat (ff), cuda_copy_from_mat_trans (ff),
                  cuda_add_mat (A_trans=1 path), cuda_add_mat_blocks,
                  cuda_add_mat_repeated, cuda_mat_copy_range_clamped,
                  cuda_batched_copy_mats (per-matrix loop over triton_copy_from_mat_f32)

Strategy:
  1. Compile triton_mat_copy_ext.cc into a shared library
  2. Call each C function with the IDENTICAL pre-init logic as the dispatch code
  3. Compare against PyTorch CUDA (proxy for original CUDA dispatch path)

Run:
  cd "$KALDI_ROOT"/src/triton
  python tests/dispatch-test/dispatch-test-script/test_dispatch_mat_copy_ext.py
"""

import sys
import ctypes
from pathlib import Path

import torch

ROOT     = Path(__file__).parents[5]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parents[1]))
from aot_loader import compile_so, load_lib

CC_PATH = ROOT / "generated/cudamatrix/triton_mat_copy_ext.cc"

ATOL = 1e-4
RTOL = 1e-3

PASS = 0
FAIL = 0
FAILURES = []


def check(name, got, ref, atol=ATOL):
    global PASS, FAIL
    got_t = got if isinstance(got, torch.Tensor) else torch.tensor([got])
    ref_t = ref if isinstance(ref, torch.Tensor) else torch.tensor([ref])
    if torch.allclose(got_t.float(), ref_t.float(), atol=atol, rtol=RTOL):
        print(f"  PASS  {name}")
        PASS += 1
    else:
        diff = (got_t.float() - ref_t.float()).abs().max().item()
        print(f"  FAIL  {name}  max_diff={diff:.2e}")
        FAIL += 1
        FAILURES.append(name)


LIB = load_lib(compile_so(CC_PATH))


def ptr(t):
    return ctypes.c_void_p(t.data_ptr())


def setup_lib(lib):
    F = ctypes.c_float
    P = ctypes.c_void_p
    I = ctypes.c_int

    # copy_from_mat_f32(dst, src, rows, cols, dst_stride, src_stride, stream)
    lib.triton_copy_from_mat_f32.argtypes = [P, P, I, I, I, I, P]
    lib.triton_copy_from_mat_f32.restype  = None

    # copy_from_mat_trans_f32(dst, src, src_rows, src_cols, dst_stride, src_stride, stream)
    lib.triton_copy_from_mat_trans_f32.argtypes = [P, P, I, I, I, I, P]
    lib.triton_copy_from_mat_trans_f32.restype  = None

    # add_mat_trans_f32(dst, src, rows, cols, dst_stride, src_stride, alpha, stream)
    lib.triton_add_mat_trans_f32.argtypes = [P, P, I, I, I, I, F, P]
    lib.triton_add_mat_trans_f32.restype  = None

    # add_mat_blocks_f32(dst, src, rows, cols, dst_stride, src_stride,
    #                    num_row_blocks, num_col_blocks, alpha, stream)
    lib.triton_add_mat_blocks_f32.argtypes = [P, P, I, I, I, I, I, I, F, P]
    lib.triton_add_mat_blocks_f32.restype  = None

    # add_mat_blocks_trans_f32(dst, src, rows, cols, dst_stride, src_stride,
    #                          num_row_blocks, num_col_blocks, alpha, stream)
    lib.triton_add_mat_blocks_trans_f32.argtypes = [P, P, I, I, I, I, I, I, F, P]
    lib.triton_add_mat_blocks_trans_f32.restype  = None

    # add_mat_repeated_f32(dst, src, dst_rows, dst_cols, dst_stride,
    #                      src_rows, src_cols, src_stride, alpha, stream)
    lib.triton_add_mat_repeated_f32.argtypes = [P, P, I, I, I, I, I, I, F, P]
    lib.triton_add_mat_repeated_f32.restype  = None

    # mat_copy_range_clamped_f32(dst, src, row_start, row_end, num_cols,
    #                            dst_stride, src_stride, clamp_low, clamp_high, stream)
    lib.triton_mat_copy_range_clamped_f32.argtypes = [P, P, I, I, I, I, I, I, I, P]
    lib.triton_mat_copy_range_clamped_f32.restype  = None


# ---------------------------------------------------------------------------

def test_copy_from_mat(lib):
    print("=== [dispatch] copy_from_mat ===")
    for rows, cols in [(1, 1), (4, 8), (16, 32), (64, 64)]:
        torch.manual_seed(rows * 100 + cols)
        src = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        dst = torch.zeros(rows, cols, device="cuda", dtype=torch.float32)
        lib.triton_copy_from_mat_f32(
            ptr(dst), ptr(src),
            rows, cols, cols, cols, None)
        torch.cuda.synchronize()
        check(f"rows={rows},cols={cols}", dst, src)


def test_copy_from_mat_trans(lib):
    print("=== [dispatch] copy_from_mat_trans ===")
    for src_rows, src_cols in [(1, 1), (4, 8), (16, 32), (32, 16)]:
        torch.manual_seed(src_rows * 100 + src_cols)
        src = torch.randn(src_rows, src_cols, device="cuda", dtype=torch.float32)
        dst = torch.zeros(src_cols, src_rows, device="cuda", dtype=torch.float32)
        lib.triton_copy_from_mat_trans_f32(
            ptr(dst), ptr(src),
            src_rows, src_cols, src_rows, src_cols, None)
        torch.cuda.synchronize()
        ref = src.T.contiguous()
        check(f"src={src_rows}x{src_cols}", dst, ref)


def test_add_mat_trans(lib):
    print("=== [dispatch] add_mat_trans ===")
    for rows, cols in [(1, 1), (4, 8), (16, 32), (32, 16)]:
        for alpha in [1.0, -0.5]:
            torch.manual_seed(rows * 100 + cols + int(abs(alpha) * 10))
            src = torch.randn(cols, rows, device="cuda", dtype=torch.float32)
            dst = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
            ref = dst.clone() + alpha * src.T
            lib.triton_add_mat_trans_f32(
                ptr(dst), ptr(src),
                rows, cols, cols, rows, alpha, None)
            torch.cuda.synchronize()
            check(f"rows={rows},cols={cols},alpha={alpha}", dst, ref)


def test_add_mat_blocks(lib):
    print("=== [dispatch] add_mat_blocks ===")
    # dst: (rows, cols), src: (rows*nr, cols*nc) tiled and summed into dst
    for (rows, cols, nr, nc) in [(4, 4, 2, 2), (3, 5, 3, 2), (8, 8, 1, 4)]:
        torch.manual_seed(rows * 1000 + cols + nr * 100 + nc)
        dst = torch.zeros(rows, cols, device="cuda", dtype=torch.float32)
        alpha = 1.0
        src_rows = rows * nr
        src_cols = cols * nc
        src = torch.randn(src_rows, src_cols, device="cuda", dtype=torch.float32)
        # reference: sum all (nr*nc) blocks of size (rows, cols)
        ref = torch.zeros(rows, cols, device="cuda", dtype=torch.float32)
        for rb in range(nr):
            for cb in range(nc):
                ref += src[rb*rows:(rb+1)*rows, cb*cols:(cb+1)*cols]
        ref = ref * alpha
        lib.triton_add_mat_blocks_f32(
            ptr(dst), ptr(src),
            rows, cols, cols, src_cols, nr, nc, alpha, None)
        torch.cuda.synchronize()
        check(f"dst={rows}x{cols},blocks={nr}x{nc}", dst, ref)


def test_add_mat_blocks_trans(lib):
    print("=== [dispatch] add_mat_blocks_trans ===")
    # dst: (rows, cols), src is transposed blocks: src has (cols*nr, rows*nc)
    for (rows, cols, nr, nc) in [(4, 4, 2, 2), (3, 5, 3, 2), (6, 4, 2, 3)]:
        torch.manual_seed(rows * 1000 + cols + nr * 77 + nc)
        dst = torch.zeros(rows, cols, device="cuda", dtype=torch.float32)
        alpha = 1.0
        # src shape: (cols * nr, rows * nc) because each block gets transposed
        src = torch.randn(cols * nr, rows * nc, device="cuda", dtype=torch.float32)
        ref = torch.zeros(rows, cols, device="cuda", dtype=torch.float32)
        for rb in range(nr):
            for cb in range(nc):
                block = src[rb*cols:(rb+1)*cols, cb*rows:(cb+1)*rows]
                ref += block.T  # transpose each block
        ref = ref * alpha
        lib.triton_add_mat_blocks_trans_f32(
            ptr(dst), ptr(src),
            rows, cols, cols, rows * nc, nr, nc, alpha, None)
        torch.cuda.synchronize()
        check(f"dst={rows}x{cols},blocks={nr}x{nc}", dst, ref)


def test_add_mat_repeated(lib):
    print("=== [dispatch] add_mat_repeated ===")
    for (dst_r, dst_c, src_r, src_c) in [
        (4, 6, 2, 3), (8, 8, 2, 4), (6, 9, 3, 3), (4, 4, 4, 4)
    ]:
        for alpha in [1.0, -2.0]:
            torch.manual_seed(dst_r * 100 + dst_c + src_r * 10 + int(abs(alpha)))
            src = torch.randn(src_r, src_c, device="cuda", dtype=torch.float32)
            dst = torch.zeros(dst_r, dst_c, device="cuda", dtype=torch.float32)
            # reference: tile src to fill dst
            nr = dst_r // src_r
            nc = dst_c // src_c
            ref = torch.zeros(dst_r, dst_c, device="cuda", dtype=torch.float32)
            for rb in range(nr):
                for cb in range(nc):
                    ref[rb*src_r:(rb+1)*src_r, cb*src_c:(cb+1)*src_c] += src * alpha
            lib.triton_add_mat_repeated_f32(
                ptr(dst), ptr(src),
                dst_r, dst_c, dst_c, src_r, src_c, src_c, alpha, None)
            torch.cuda.synchronize()
            check(f"dst={dst_r}x{dst_c},src={src_r}x{src_c},alpha={alpha}", dst, ref)


def test_mat_copy_range_clamped(lib):
    print("=== [dispatch] mat_copy_range_clamped ===")
    # dst[row - row_start, col] = src[clamp(row, clamp_low, clamp_high), col]
    # for row in [row_start, row_end)
    src_rows = 10
    num_cols = 8
    torch.manual_seed(42)
    src = torch.randn(src_rows, num_cols, device="cuda", dtype=torch.float32)
    cases = [
        (0, 5, 0, 9),      # row_start=0, row_end=5, clamp [0, 9]
        (2, 7, 0, 9),      # row_start=2
        (-2, 5, 0, 9),     # row_start negative: clamp kicks in
        (7, 12, 0, 9),     # row_end beyond src: clamp high
        (3, 8, 3, 7),      # narrow clamp range
    ]
    for (row_start, row_end, clamp_low, clamp_high) in cases:
        dst_rows = row_end - row_start
        dst = torch.zeros(dst_rows, num_cols, device="cuda", dtype=torch.float32)
        # reference
        ref = torch.zeros(dst_rows, num_cols, device="cpu", dtype=torch.float32)
        src_cpu = src.cpu()
        for i in range(dst_rows):
            r = max(clamp_low, min(clamp_high, row_start + i))
            ref[i] = src_cpu[r]
        lib.triton_mat_copy_range_clamped_f32(
            ptr(dst), ptr(src),
            row_start, row_end, num_cols,
            num_cols, num_cols, clamp_low, clamp_high, None)
        torch.cuda.synchronize()
        check(f"range=[{row_start},{row_end}),clamp=[{clamp_low},{clamp_high}]",
              dst, ref.cuda())


def test_batched_copy_mats(lib):
    """Validate Dispatch loop: for each matrix call triton_copy_from_mat_f32.
    Mirrors the cu-kernels.h cuda_batched_copy_mats(float) Triton branch:
      for i in range(num_mats):
        triton_copy_from_mat_f32(outputs[i], inputs[i], num_rows[i], num_cols[i],
                                  ldo[i], ldi[i], nullptr)
    """
    global PASS, FAIL
    print("=== [dispatch] batched_copy_mats (per-matrix loop) ===")
    # Case 1: 4 matrices of the same shape
    torch.manual_seed(1001)
    shapes = [(4, 8), (4, 8), (4, 8), (4, 8)]
    srcs = [torch.randn(r, c, device="cuda", dtype=torch.float32) for r, c in shapes]
    dsts = [torch.zeros(r, c, device="cuda", dtype=torch.float32) for r, c in shapes]
    for (rows, cols), src, dst in zip(shapes, srcs, dsts):
        lib.triton_copy_from_mat_f32(ptr(dst), ptr(src), rows, cols, cols, cols, None)
    torch.cuda.synchronize()
    ok = all(torch.allclose(d, s, atol=ATOL) for d, s in zip(dsts, srcs))
    if ok:
        print("  PASS  batch=4,shape=4x8_all_same")
        PASS += 1
    else:
        print("  FAIL  batch=4,shape=4x8_all_same")
        FAIL += 1
        FAILURES.append("batch=4,shape=4x8_all_same")

    # Case 2: 3 matrices with different shapes
    torch.manual_seed(1002)
    shapes2 = [(2, 3), (8, 16), (5, 7)]
    srcs2 = [torch.randn(r, c, device="cuda", dtype=torch.float32) for r, c in shapes2]
    dsts2 = [torch.zeros(r, c, device="cuda", dtype=torch.float32) for r, c in shapes2]
    for (rows, cols), src, dst in zip(shapes2, srcs2, dsts2):
        lib.triton_copy_from_mat_f32(ptr(dst), ptr(src), rows, cols, cols, cols, None)
    torch.cuda.synchronize()
    ok2 = all(torch.allclose(d, s, atol=ATOL) for d, s in zip(dsts2, srcs2))
    if ok2:
        print("  PASS  batch=3,mixed_shapes")
        PASS += 1
    else:
        print("  FAIL  batch=3,mixed_shapes")
        FAIL += 1
        FAILURES.append("batch=3,mixed_shapes")

    # Case 3: single matrix (degenerate batch)
    torch.manual_seed(1003)
    src3 = torch.randn(16, 32, device="cuda", dtype=torch.float32)
    dst3 = torch.zeros(16, 32, device="cuda", dtype=torch.float32)
    lib.triton_copy_from_mat_f32(ptr(dst3), ptr(src3), 16, 32, 32, 32, None)
    torch.cuda.synchronize()
    check("batch=1,shape=16x32", dst3, src3)


# ---------------------------------------------------------------------------

def main():
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available")
        sys.exit(1)

    lib = LIB
    setup_lib(lib)

    # Warm up CUDA context before any Triton init calls
    _ = torch.zeros(1, device="cuda")
    torch.cuda.synchronize()

    test_copy_from_mat(lib)
    test_copy_from_mat_trans(lib)
    test_add_mat_trans(lib)
    test_add_mat_blocks(lib)
    test_add_mat_blocks_trans(lib)
    test_add_mat_repeated(lib)
    test_mat_copy_range_clamped(lib)
    test_batched_copy_mats(lib)

    print(f"\n{'='*40}")
    print(f"Results: {PASS} passed, {FAIL} failed")
    if FAILURES:
        print("Failed tests:")
        for f in FAILURES:
            print(f"  {f}")
        sys.exit(1)
    else:
        print("All dispatch tests passed.")


if __name__ == "__main__":
    main()
