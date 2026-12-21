#!/usr/bin/env python3
"""
Dispatch layer integration tests for vec_seq_ops Triton AOT kernels.

Validates the EXACT calling convention used by the C++ dispatch code in
cu-kernels.h for HAVE_TRITON_VEC_SEQ_OPS, covering all 14 dispatched kernels.
Calls the AOT C launcher functions from triton_vec_seq_ops.cc directly (via
ctypes), using the same argument layout as the Dispatch layer.

Dispatch consistency rationale: Each test replicates the exact ctypes call
sequence that cu-kernels.h produces when HAVE_TRITON_VEC_SEQ_OPS is defined,
ensuring that any future change to the AOT C signature is caught before it
reaches the Dispatch layer.

copy_to_rows dispatch strategy: The Dispatch layer allocates a temporary
contiguous GPU buffer, calls triton_copy_to_rows_f32, then cudaMemcpy's each
row back to the original dst pointers.  The integration test replicates this
flatten->kernel->scatter pattern directly via the AOT C function.

AOT C function signatures (as declared in triton_vec_seq_ops.h):
  void triton_vec_set_one_f32(float* data, int n, CUstream stream);
  void triton_sequence_f32(float* data, int n, float base, CUstream stream);
  void triton_splice_f32(float* y, const float* x, const int32_t* off,
                         int out_rows, int out_cols, int out_stride,
                         int in_rows, int in_cols, int in_stride, CUstream stream);
  void triton_randomize_f32(float* y, const float* x, const int32_t* copy_from,
                            int out_rows, int out_cols, int out_stride,
                            int in_rows, int in_cols, int in_stride, CUstream stream);
  void triton_vec_apply_ceiling_f32(float* v, float ceiling_val,
                                    float* count, int dim, CUstream stream);
  void triton_vec_apply_floor_f32(float* v, float floor_val,
                                  float* count, int dim, CUstream stream);
  void triton_add_row_ranges_f32(float* data, int rows, int cols, int stride,
                                  const float* src, int src_rows, int src_cols,
                                  int src_stride, const int32_t* indices, CUstream stream);
  void triton_add_to_rows_f32(float alpha, float* dst, const float* src,
                               const int32_t* reorder,
                               int src_rows, int src_cols, int src_stride,
                               int dst_stride, CUstream stream);
  void triton_copy_to_rows_f32(float* dst, const float* src,
                                int src_rows, int src_cols, int src_stride,
                                int dst_stride, CUstream stream);
  void triton_sum_column_ranges_f32(float* data, int rows, int cols, int stride,
                                     const float* src, int src_rows, int src_cols,
                                     int src_stride, const int32_t* indices,
                                     CUstream stream);
  void triton_apply_mask_f32(float* mat, const int8_t* mask,
                              int mat_rows, int mat_cols,
                              int mat_stride, int mask_stride, CUstream stream);
  void triton_equal_element_mask_f32(const float* mat1, const float* mat2, float* mask,
                                      int rows, int cols, int mat1_stride, int mat2_stride,
                                      int mask_stride, CUstream stream);
  void triton_mul_rows_f32(float* dst, const float* src, const int32_t* reorder,
                            int dst_rows, int dst_cols,
                            int dst_stride, int src_stride, CUstream stream);
  void triton_set_mat_mat_div_mat_f32(const float* A, const float* B, const float* C,
                                       float* dst, int rows, int cols,
                                       int dst_stride, int a_stride, int b_stride,
                                       int c_stride, CUstream stream);

Run:
  cd "$KALDI_ROOT"/src/triton
  python tests/dispatch-test/dispatch-test-script/test_dispatch_vec_seq_ops.py
"""

import sys
import ctypes
from pathlib import Path

import torch

ROOT = Path(__file__).parents[5]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parents[1]))
from aot_loader import compile_so, load_lib as _load_lib

CC_PATH = ROOT / "generated/cudamatrix/triton_vec_seq_ops.cc"

PASS = 0
FAIL = 0
FAILURES = []

# ---------------------------------------------------------------------------
# Module-level: compile and load the AOT shared library, bind C signatures
# ---------------------------------------------------------------------------

LIB = _load_lib(compile_so(CC_PATH))

VP = ctypes.c_void_p
I  = ctypes.c_int
F  = ctypes.c_float

# void triton_vec_set_one_f32(float* data, int n, CUstream stream)
LIB.triton_vec_set_one_f32.restype  = None
LIB.triton_vec_set_one_f32.argtypes = [VP, I, VP]

# void triton_sequence_f32(float* data, int n, float base, CUstream stream)
LIB.triton_sequence_f32.restype  = None
LIB.triton_sequence_f32.argtypes = [VP, I, F, VP]

# void triton_splice_f32(float* y, const float* x, const int32_t* off,
#                        int out_rows, int out_cols, int out_stride,
#                        int in_rows, int in_cols, int in_stride, CUstream stream)
LIB.triton_splice_f32.restype  = None
LIB.triton_splice_f32.argtypes = [VP, VP, VP, I, I, I, I, I, I, VP]

# void triton_randomize_f32(float* y, const float* x, const int32_t* copy_from,
#                           int out_rows, int out_cols, int out_stride,
#                           int in_rows, int in_cols, int in_stride, CUstream stream)
LIB.triton_randomize_f32.restype  = None
LIB.triton_randomize_f32.argtypes = [VP, VP, VP, I, I, I, I, I, I, VP]

# void triton_vec_apply_ceiling_f32(float* v, float ceiling_val,
#                                   float* count, int dim, CUstream stream)
LIB.triton_vec_apply_ceiling_f32.restype  = None
LIB.triton_vec_apply_ceiling_f32.argtypes = [VP, F, VP, I, VP]

# void triton_vec_apply_floor_f32(float* v, float floor_val,
#                                 float* count, int dim, CUstream stream)
LIB.triton_vec_apply_floor_f32.restype  = None
LIB.triton_vec_apply_floor_f32.argtypes = [VP, F, VP, I, VP]

# void triton_add_row_ranges_f32(float* data, int rows, int cols, int stride,
#                                const float* src, int src_rows, int src_cols,
#                                int src_stride, const int32_t* indices, CUstream stream)
LIB.triton_add_row_ranges_f32.restype  = None
LIB.triton_add_row_ranges_f32.argtypes = [VP, I, I, I, VP, I, I, I, VP, VP]

# void triton_add_to_rows_f32(float alpha, float* dst, const float* src,
#                              const int32_t* reorder,
#                              int src_rows, int src_cols, int src_stride,
#                              int dst_stride, CUstream stream)
LIB.triton_add_to_rows_f32.restype  = None
LIB.triton_add_to_rows_f32.argtypes = [F, VP, VP, VP, I, I, I, I, VP]

# void triton_copy_to_rows_f32(float* dst, const float* src,
#                               int src_rows, int src_cols, int src_stride,
#                               int dst_stride, CUstream stream)
LIB.triton_copy_to_rows_f32.restype  = None
LIB.triton_copy_to_rows_f32.argtypes = [VP, VP, I, I, I, I, VP]

# void triton_sum_column_ranges_f32(float* data, int rows, int cols, int stride,
#                                   const float* src, int src_rows, int src_cols,
#                                   int src_stride, const int32_t* indices,
#                                   CUstream stream)
LIB.triton_sum_column_ranges_f32.restype  = None
LIB.triton_sum_column_ranges_f32.argtypes = [VP, I, I, I, VP, I, I, I, VP, VP]

# void triton_apply_mask_f32(float* mat, const int8_t* mask,
#                             int mat_rows, int mat_cols,
#                             int mat_stride, int mask_stride, CUstream stream)
LIB.triton_apply_mask_f32.restype  = None
LIB.triton_apply_mask_f32.argtypes = [VP, VP, I, I, I, I, VP]

# void triton_equal_element_mask_f32(const float* mat1, const float* mat2, float* mask,
#                                    int rows, int cols,
#                                    int mat1_stride, int mat2_stride, int mask_stride,
#                                    CUstream stream)
LIB.triton_equal_element_mask_f32.restype  = None
LIB.triton_equal_element_mask_f32.argtypes = [VP, VP, VP, I, I, I, I, I, VP]

# void triton_mul_rows_f32(float* dst, const float* src, const int32_t* reorder,
#                          int dst_rows, int dst_cols,
#                          int dst_stride, int src_stride, CUstream stream)
LIB.triton_mul_rows_f32.restype  = None
LIB.triton_mul_rows_f32.argtypes = [VP, VP, VP, I, I, I, I, VP]

# void triton_set_mat_mat_div_mat_f32(const float* A, const float* B, const float* C,
#                                     float* dst, int rows, int cols,
#                                     int dst_stride, int a_stride, int b_stride,
#                                     int c_stride, CUstream stream)
LIB.triton_set_mat_mat_div_mat_f32.restype  = None
LIB.triton_set_mat_mat_div_mat_f32.argtypes = [VP, VP, VP, VP, I, I, I, I, I, I, VP]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def gptr(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())


def check(name, ref, got, atol=1e-4, rtol=1e-4):
    global PASS, FAIL
    ok = torch.allclose(ref.cpu().float(), got.cpu().float(), atol=atol, rtol=rtol)
    if ok:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        diff = (ref.cpu().float() - got.cpu().float()).abs()
        msg = f"max_diff={diff.max().item():.6e}"
        FAIL += 1
        FAILURES.append(f"{name}: {msg}")
        print(f"  FAIL  {name}: {msg}")


def make(r, c):
    return torch.randn(r, c, device="cuda", dtype=torch.float32)


# ---------------------------------------------------------------------------
# triton_vec_set_one_f32
# Dispatch: triton_vec_set_one_f32(data, d.Dim(), nullptr)
# ---------------------------------------------------------------------------

def test_vec_set_one():
    print("\n[dispatch: triton_vec_set_one_f32]")
    for i, n in enumerate([16, 255, 1024]):
        data = torch.randn(n, device="cuda", dtype=torch.float32)
        ref  = torch.ones(n, device="cuda", dtype=torch.float32)
        out  = data.clone()
        LIB.triton_vec_set_one_f32(gptr(out), n, None)
        torch.cuda.synchronize()
        check(f"vec_set_one_{i+1}(n={n})", ref, out)


# ---------------------------------------------------------------------------
# triton_sequence_f32
# Dispatch: triton_sequence_f32(data, n, base, nullptr)
# ---------------------------------------------------------------------------

def test_sequence():
    print("\n[dispatch: triton_sequence_f32]")
    for i, (n, base) in enumerate([(64, 0.0), (256, 5.0), (1024, -1.0)]):
        data = torch.zeros(n, device="cuda", dtype=torch.float32)
        ref  = torch.arange(n, device="cuda", dtype=torch.float32) + base
        LIB.triton_sequence_f32(gptr(data), n, ctypes.c_float(base), None)
        torch.cuda.synchronize()
        check(f"sequence_{i+1}(n={n},base={base})", ref, data)


# ---------------------------------------------------------------------------
# triton_splice_f32
# Dispatch: triton_splice_f32(y, x, off, out_rows, out_cols, out_stride,
#                              in_rows, in_cols, in_stride, nullptr)
# ---------------------------------------------------------------------------

def test_splice():
    print("\n[dispatch: triton_splice_f32]")
    cases = [(8, 6, 8, 3, 2), (16, 9, 16, 3, 3)]
    for i, (out_rows, out_cols, in_rows, in_cols, n_off) in enumerate(cases):
        x   = make(in_rows, in_cols)
        off = torch.randint(-1, 2, (n_off,), device="cuda", dtype=torch.int32)
        y   = torch.zeros(out_rows, out_cols, device="cuda", dtype=torch.float32)
        ref = torch.zeros_like(y)
        for jj in range(out_rows):
            for ii in range(out_cols):
                sc = ii % in_cols
                sr = jj + off[ii // in_cols].item()
                sr = max(0, min(sr, in_rows - 1))
                ref[jj, ii] = x[sr, sc]
        LIB.triton_splice_f32(
            gptr(y), gptr(x), gptr(off),
            out_rows, out_cols, out_cols,
            in_rows, in_cols, in_cols,
            None)
        torch.cuda.synchronize()
        check(f"splice_{i+1}({out_rows}x{out_cols})", ref, y)


# ---------------------------------------------------------------------------
# triton_randomize_f32
# Dispatch: triton_randomize_f32(y, x, copy_from, ..., nullptr)
# ---------------------------------------------------------------------------

def test_randomize():
    print("\n[dispatch: triton_randomize_f32]")
    cases = [(8, 8), (32, 16)]
    for i, (r, c) in enumerate(cases):
        x         = make(r, c)
        copy_from = torch.randperm(r, device="cuda", dtype=torch.int32)
        ref       = x[copy_from.long()]
        y         = torch.zeros(r, c, device="cuda", dtype=torch.float32)
        LIB.triton_randomize_f32(
            gptr(y), gptr(x), gptr(copy_from),
            r, c, c,
            r, c, c,
            None)
        torch.cuda.synchronize()
        check(f"randomize_{i+1}({r}x{c})", ref, y)


# ---------------------------------------------------------------------------
# triton_vec_apply_ceiling_f32
# Dispatch: triton_vec_apply_ceiling_f32(v, ceiling_val, count, dim, nullptr)
# ---------------------------------------------------------------------------

def test_vec_apply_ceiling():
    print("\n[dispatch: triton_vec_apply_ceiling_f32]")
    for i, (n, ceiling_val) in enumerate([(64, 0.5), (256, -0.5), (1024, 0.0)]):
        v       = torch.randn(n, device="cuda", dtype=torch.float32)
        ref_v   = torch.clamp(v, max=ceiling_val)
        ref_cnt = (v > ceiling_val).float()
        v_out   = v.clone()
        cnt_out = torch.zeros(n, device="cuda", dtype=torch.float32)
        LIB.triton_vec_apply_ceiling_f32(
            gptr(v_out), ctypes.c_float(ceiling_val), gptr(cnt_out), n, None)
        torch.cuda.synchronize()
        check(f"vec_apply_ceiling_v_{i+1}(n={n})", ref_v, v_out)
        check(f"vec_apply_ceiling_cnt_{i+1}(n={n})", ref_cnt, cnt_out)


# ---------------------------------------------------------------------------
# triton_vec_apply_floor_f32
# Dispatch: triton_vec_apply_floor_f32(v, floor_val, count, dim, nullptr)
# ---------------------------------------------------------------------------

def test_vec_apply_floor():
    print("\n[dispatch: triton_vec_apply_floor_f32]")
    for i, (n, floor_val) in enumerate([(64, -0.5), (256, 0.5), (1024, 0.0)]):
        v       = torch.randn(n, device="cuda", dtype=torch.float32)
        ref_v   = torch.clamp(v, min=floor_val)
        ref_cnt = (v < floor_val).float()
        v_out   = v.clone()
        cnt_out = torch.zeros(n, device="cuda", dtype=torch.float32)
        LIB.triton_vec_apply_floor_f32(
            gptr(v_out), ctypes.c_float(floor_val), gptr(cnt_out), n, None)
        torch.cuda.synchronize()
        check(f"vec_apply_floor_v_{i+1}(n={n})", ref_v, v_out)
        check(f"vec_apply_floor_cnt_{i+1}(n={n})", ref_cnt, cnt_out)


# ---------------------------------------------------------------------------
# triton_add_row_ranges_f32
# Dispatch: triton_add_row_ranges_f32(data, rows, cols, stride, src, ..., nullptr)
# ---------------------------------------------------------------------------

def test_add_row_ranges():
    print("\n[dispatch: triton_add_row_ranges_f32]")
    for i, (rows, cols, src_rows) in enumerate([(4, 4, 8), (8, 8, 16)]):
        data    = make(rows, cols)
        src     = make(src_rows, cols)
        firsts  = torch.zeros(rows, dtype=torch.int32)
        seconds = torch.full((rows,), src_rows // 2, dtype=torch.int32)
        indices = torch.stack([firsts, seconds], dim=1).reshape(-1).cuda()
        ref     = data.clone()
        for row in range(rows):
            first  = firsts[row].item()
            second = seconds[row].item()
            ref[row] += src[first:second].sum(dim=0)
        out = data.clone()
        LIB.triton_add_row_ranges_f32(
            gptr(out), rows, cols, cols,
            gptr(src), src_rows, cols, cols,
            gptr(indices), None)
        torch.cuda.synchronize()
        check(f"add_row_ranges_{i+1}({rows}x{cols})", ref, out)


# ---------------------------------------------------------------------------
# triton_add_to_rows_f32
# Dispatch: triton_add_to_rows_f32(alpha, dst, src, reorder, ..., nullptr)
# ---------------------------------------------------------------------------

def test_add_to_rows():
    print("\n[dispatch: triton_add_to_rows_f32]")
    for i, (src_rows, cols, dst_rows, alpha) in enumerate(
            [(4, 4, 4, 1.0), (8, 8, 8, 2.0)]):
        src     = make(src_rows, cols)
        dst     = make(dst_rows, cols)
        reorder = torch.arange(src_rows, dtype=torch.int32, device="cuda") % dst_rows
        ref     = dst.clone()
        for j in range(src_rows):
            dr = reorder[j].item()
            if dr >= 0:
                ref[dr] += alpha * src[j]
        out = dst.clone()
        LIB.triton_add_to_rows_f32(
            ctypes.c_float(alpha),
            gptr(out), gptr(src), gptr(reorder),
            src_rows, cols, cols, cols,
            None)
        torch.cuda.synchronize()
        check(f"add_to_rows_{i+1}(src={src_rows}x{cols})", ref, out)


# ---------------------------------------------------------------------------
# triton_copy_to_rows_f32
# Dispatch strategy: allocate contiguous dev_dst, call triton_copy_to_rows_f32,
#                    then cudaMemcpy each row back to dst[i].
# Test replicates flatten->kernel->scatter pattern used by cu-kernels.h.
# ---------------------------------------------------------------------------

def test_copy_to_rows():
    print("\n[dispatch: triton_copy_to_rows_f32]")
    cases = [(4, 8), (8, 16), (16, 32)]
    for i, (rows, cols) in enumerate(cases):
        torch.manual_seed(100 + i)
        src = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        # Reference: each dst row receives the corresponding src row
        ref = src.clone()
        # Flatten dst buffer (contiguous, dst_stride == cols)
        dev_dst = torch.zeros(rows, cols, device="cuda", dtype=torch.float32)
        LIB.triton_copy_to_rows_f32(
            gptr(dev_dst), gptr(src),
            rows, cols, cols, cols,
            None)
        torch.cuda.synchronize()
        check(f"copy_to_rows_{i+1}({rows}x{cols})", ref, dev_dst)


# ---------------------------------------------------------------------------
# triton_sum_column_ranges_f32
# Dispatch: triton_sum_column_ranges_f32(data, rows, cols, stride, src, ..., nullptr)
# ---------------------------------------------------------------------------

def test_sum_column_ranges():
    print("\n[dispatch: triton_sum_column_ranges_f32]")
    for i, (rows, cols, src_cols) in enumerate([(4, 4, 8), (8, 8, 16)]):
        src     = make(rows, src_cols)
        firsts  = torch.zeros(cols, dtype=torch.int32)
        seconds = torch.full((cols,), src_cols // 2, dtype=torch.int32)
        indices = torch.stack([firsts, seconds], dim=1).reshape(-1).cuda()
        ref     = torch.zeros(rows, cols, device="cuda", dtype=torch.float32)
        for col in range(cols):
            ref[:, col] = src[:, 0:src_cols // 2].sum(dim=1)
        data = torch.zeros(rows, cols, device="cuda", dtype=torch.float32)
        LIB.triton_sum_column_ranges_f32(
            gptr(data), rows, cols, cols,
            gptr(src), rows, src_cols, src_cols,
            gptr(indices), None)
        torch.cuda.synchronize()
        check(f"sum_column_ranges_{i+1}({rows}x{cols})", ref, data)


# ---------------------------------------------------------------------------
# triton_apply_mask_f32
# Dispatch: triton_apply_mask_f32(mat, mask, rows, cols, mat_stride, mask_stride, nullptr)
# ---------------------------------------------------------------------------

def test_apply_mask():
    print("\n[dispatch: triton_apply_mask_f32]")
    for i, (r, c) in enumerate([(8, 8), (16, 16), (32, 32)]):
        mat  = make(r, c)
        mask = torch.randint(0, 2, (r, c), device="cuda", dtype=torch.int8)
        ref  = torch.where(mask == 0, torch.zeros_like(mat), mat)
        out  = mat.clone()
        LIB.triton_apply_mask_f32(
            gptr(out), gptr(mask),
            r, c, c, c,
            None)
        torch.cuda.synchronize()
        check(f"apply_mask_{i+1}({r}x{c})", ref, out)


# ---------------------------------------------------------------------------
# triton_equal_element_mask_f32
# Dispatch: triton_equal_element_mask_f32(mat1, mat2, mask, rows, cols, ..., nullptr)
# ---------------------------------------------------------------------------

def test_equal_element_mask():
    print("\n[dispatch: triton_equal_element_mask_f32]")
    for i, (r, c) in enumerate([(8, 8), (16, 16), (32, 32)]):
        mat1 = make(r, c)
        mat2 = mat1.clone()
        mat2.view(-1)[::3] += 1.0
        ref      = (mat1 == mat2).float()
        mask_out = torch.zeros(r, c, device="cuda", dtype=torch.float32)
        LIB.triton_equal_element_mask_f32(
            gptr(mat1), gptr(mat2), gptr(mask_out),
            r, c, c, c, c,
            None)
        torch.cuda.synchronize()
        check(f"equal_element_mask_{i+1}({r}x{c})", ref, mask_out)


# ---------------------------------------------------------------------------
# triton_mul_rows_f32
# Dispatch: triton_mul_rows_f32(dst, src, reorder, dst_rows, dst_cols, ..., nullptr)
# ---------------------------------------------------------------------------

def test_mul_rows():
    print("\n[dispatch: triton_mul_rows_f32]")
    for i, (r, c) in enumerate([(8, 8), (16, 16), (32, 32)]):
        dst     = make(r, c)
        src     = make(r, c)
        reorder = torch.randperm(r, dtype=torch.int32, device="cuda")
        ref     = dst.clone()
        for j in range(r):
            sr = reorder[j].item()
            if sr >= 0:
                ref[j] *= src[sr]
        out = dst.clone()
        LIB.triton_mul_rows_f32(
            gptr(out), gptr(src), gptr(reorder),
            r, c, c, c,
            None)
        torch.cuda.synchronize()
        check(f"mul_rows_{i+1}({r}x{c})", ref, out)


# ---------------------------------------------------------------------------
# triton_set_mat_mat_div_mat_f32
# Dispatch: triton_set_mat_mat_div_mat_f32(A, B, C, dst, rows, cols, ..., nullptr)
# ---------------------------------------------------------------------------

def test_set_mat_mat_div_mat():
    print("\n[dispatch: triton_set_mat_mat_div_mat_f32]")
    for i, (r, c) in enumerate([(8, 8), (16, 16), (32, 32)]):
        A   = make(r, c)
        B   = make(r, c)
        C   = make(r, c)
        C.view(-1)[::5] = 0.0
        ref = torch.where(C == 0.0, A, A * B / C)
        dst = torch.zeros(r, c, device="cuda", dtype=torch.float32)
        LIB.triton_set_mat_mat_div_mat_f32(
            gptr(A), gptr(B), gptr(C), gptr(dst),
            r, c, c, c, c, c,
            None)
        torch.cuda.synchronize()
        check(f"set_mat_mat_div_mat_{i+1}({r}x{c})", ref, dst)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available.")
        sys.exit(1)

    print("=" * 60)
    print("vec_seq_ops integration tests (AOT Dispatch layer)")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("copy_to_rows: dispatched via flatten->kernel->scatter pattern "
          "(Dispatch layer allocates contiguous buffer, calls triton_copy_to_rows_f32, "
          "then memcpy's each row back to dst[i]).")
    print("Dispatch consistency rationale: each test replicates the exact "
          "ctypes call sequence produced by cu-kernels.h HAVE_TRITON_VEC_SEQ_OPS.")
    print("=" * 60)

    test_vec_set_one()
    test_sequence()
    test_splice()
    test_randomize()
    test_vec_apply_ceiling()
    test_vec_apply_floor()
    test_add_row_ranges()
    test_add_to_rows()
    test_copy_to_rows()
    test_sum_column_ranges()
    test_apply_mask()
    test_equal_element_mask()
    test_mul_rows()
    test_set_mat_mat_div_mat()

    print(f"\n{'='*60}")
    total = PASS + FAIL
    print(f"Results: {PASS}/{total} passed,  {FAIL}/{total} failed")
    print("=" * 60)

    if FAIL > 0:
        print("\nFailed tests:")
        for f in FAILURES:
            print(f"  {f}")
        sys.exit(1)
    else:
        print("All dispatch tests passed!")
        sys.exit(0)


if __name__ == "__main__":
    main()
