#!/usr/bin/env python3
"""
Dispatch layer integration tests for Triton i-vector feature kernels.

Validates the EXACT calling convention used by the C++ dispatch code in:
  cudafeat/online-ivector-feature-cuda.cc  (HAVE_TRITON_IVECTOR blocks)

Strategy:
  1. Compile triton_ivector.cc into a shared library (PTX embedded in .h)
  2. Call each C function with the IDENTICAL argument layout as the dispatch code
  3. Compare against PyTorch / CPU reference

Dispatch conventions replicated from source file:

  [SpliceFeats]
    triton_splice_features_f32(
        feats.Data(), spliced_feats->Data(),
        feats.NumRows(), feats.NumCols(), left, size,
        feats.Stride(), spliced_feats->Stride(),
        nullptr)

  [ComputePosteriors — square_matrix]
    triton_square_matrix_f32(
        feats.Data(), feats_sq.Data(),
        feats.NumRows(), feats.NumCols(),
        feats.Stride(), feats_sq.Stride(),
        nullptr)

  [ComputeIvectorFromStats — batched_gemv_reduce]
    /* linear pre-zeroed via linear.SetZero() */
    triton_batched_gemv_reduce_f32(
        ie_Sigma_inv_M_f_.Data(), X.Data(), linear.Data(),
        feat_dim_, ivector_dim_,
        ie_Sigma_inv_M_f_.Stride(), X.Stride(),
        num_gauss_,
        nullptr)

  [ComputePosteriors — get_matrix_sum_double_buffer]  (when max_count > 0)
    triton_get_matrix_sum_double_buffer_f32(
        posteriors->Data(), tot_post_.Data(),
        b_,
        posteriors->NumRows(), posteriors->NumCols(),
        posteriors->Stride(), info_.posterior_scale,
        nullptr)

  [ComputeIvectorFromStats — update_linear_and_quadratic_terms]
    triton_update_linear_and_quadratic_terms_f32(
        quadratic.NumRows(), old_num_frames, prior_offset_,
        tot_post_.Data() + b_,
        info_.max_count,
        quadratic.Data(), linear.Data(),
        nullptr)

Run:
  cd "$KALDI_ROOT"/src/triton
  python tests/dispatch-test/dispatch-test-script/test_dispatch_ivector.py
"""

import sys
import ctypes
from pathlib import Path

import torch

ROOT      = Path(__file__).parents[5]
GENERATED = ROOT / "generated" / "cudafeat"

sys.path.insert(0, str(Path(__file__).parents[1]))
from aot_loader import compile_so, load_lib as _load_lib

CC_PATH = ROOT / "generated/cudafeat/triton_ivector.cc"

ATOL = 1e-4
RTOL = 1e-3

PASS     = 0
FAIL     = 0
FAILURES = []

LIB = _load_lib(compile_so(CC_PATH))


# ---------------------------------------------------------------------------
# Load shared library and declare C signatures
# ---------------------------------------------------------------------------

def load_lib():
    lib = LIB
    VP = ctypes.c_void_p
    I  = ctypes.c_int
    F  = ctypes.c_float

    # triton_square_matrix_f32(feats, feats_sq,
    #                           num_rows, num_cols, ldf, lds, stream)
    lib.triton_square_matrix_f32.restype  = None
    lib.triton_square_matrix_f32.argtypes = [VP, VP, I, I, I, I, VP]

    # triton_splice_features_f32(feats, sfeats,
    #                             num_frames, feat_dim, left, size,
    #                             ldf, lds, stream)
    lib.triton_splice_features_f32.restype  = None
    lib.triton_splice_features_f32.argtypes = [VP, VP, I, I, I, I, I, I, VP]

    # triton_batched_gemv_reduce_f32(A, X, C,
    #                                 rows, cols, lda, ldx, batch_size, stream)
    lib.triton_batched_gemv_reduce_f32.restype  = None
    lib.triton_batched_gemv_reduce_f32.argtypes = [VP, VP, VP, I, I, I, I, I, VP]

    # triton_get_matrix_sum_double_buffer_f32(A, retval,
    #                                          b, num_rows, num_cols, lda, scale, stream)
    lib.triton_get_matrix_sum_double_buffer_f32.restype  = None
    lib.triton_get_matrix_sum_double_buffer_f32.argtypes = [VP, VP, I, I, I, I, F, VP]

    # triton_update_linear_and_quadratic_terms_f32(n, old_num_frames, prior_offset,
    #                                               cur_tot_weight, max_count,
    #                                               quadratic, linear, stream)
    lib.triton_update_linear_and_quadratic_terms_f32.restype  = None
    lib.triton_update_linear_and_quadratic_terms_f32.argtypes = [I, F, F, VP, I, VP, VP, VP]

    lib.triton_matmul_nt_t_f32.restype  = None
    lib.triton_matmul_nt_t_f32.argtypes = [VP, VP, VP, I, I, I, I, I, I, F, F, VP]

    lib.triton_matmul_t_nt_f32.restype  = None
    lib.triton_matmul_t_nt_f32.argtypes = [VP, VP, VP, I, I, I, I, I, I, F, F, VP]

    lib.triton_matvec_t_f32.restype  = None
    lib.triton_matvec_t_f32.argtypes = [VP, VP, VP, I, I, I, F, F, VP]

    return lib


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def gptr(t: torch.Tensor) -> ctypes.c_void_p:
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
# Test: triton_square_matrix_f32
# Dispatch convention (ComputePosteriors):
#   triton_square_matrix_f32(
#       feats.Data(), feats_sq.Data(),
#       feats.NumRows(), feats.NumCols(),
#       feats.Stride(), feats_sq.Stride(), nullptr)
# ---------------------------------------------------------------------------

def test_square_matrix(lib):
    print("\n[triton_square_matrix_f32]")
    cases = [
        (64,  64,  "square"),
        (100, 40,  "typical_ivector"),
        (1,   40,  "single_row"),
        (33,  33,  "odd_dims"),
        (256, 256, "large"),
        (32,  39,  "non_pow2_cols"),
    ]
    for T, F, tag in cases:
        feats    = torch.randn(T, F, device="cuda")
        feats_sq = torch.empty_like(feats)
        lib.triton_square_matrix_f32(
            gptr(feats), gptr(feats_sq),
            T, F,
            feats.stride(0), feats_sq.stride(0),
            None)
        torch.cuda.synchronize()
        check(f"square_matrix({T}x{F}) [{tag}]", feats ** 2, feats_sq)


# ---------------------------------------------------------------------------
# Test: triton_splice_features_f32
# Dispatch convention (SpliceFeats):
#   triton_splice_features_f32(
#       feats.Data(), spliced_feats->Data(),
#       feats.NumRows(), feats.NumCols(), left, size,
#       feats.Stride(), spliced_feats->Stride(), nullptr)
# ---------------------------------------------------------------------------

def ref_splice(feats_cpu, num_frames, feat_dim, left, size):
    out = torch.empty(num_frames, feat_dim * size)
    for f in range(num_frames):
        for i in range(size):
            r = max(0, min(f + i + left, num_frames - 1))
            out[f, i * feat_dim: (i + 1) * feat_dim] = feats_cpu[r, :feat_dim]
    return out


def test_splice_features(lib):
    print("\n[triton_splice_features_f32]")
    cases = [
        (32,  40, -2, 5,  "typical_left2_right2"),
        (64,  40,  0, 1,  "no_context"),
        (8,   20, -3, 7,  "left_boundary"),
        (8,   20,  0, 5,  "right_boundary"),
        (1,   40, -2, 5,  "single_frame"),
        (100, 40, -5, 11, "large_context"),
    ]
    for num_frames, feat_dim, left, size, tag in cases:
        feats  = torch.randn(num_frames, feat_dim, device="cuda")
        sfeats = torch.empty(num_frames, feat_dim * size, device="cuda")
        lib.triton_splice_features_f32(
            gptr(feats), gptr(sfeats),
            num_frames, feat_dim, left, size,
            feats.stride(0), sfeats.stride(0),
            None)
        torch.cuda.synchronize()
        ref = ref_splice(feats.cpu(), num_frames, feat_dim, left, size)
        check(f"splice_features({num_frames}x{feat_dim}, l={left}, sz={size}) [{tag}]",
              ref, sfeats.cpu())


# ---------------------------------------------------------------------------
# Test: triton_batched_gemv_reduce_f32
# Dispatch convention (ComputeIvectorFromStats):
#   /* linear pre-zeroed via linear.SetZero() */
#   triton_batched_gemv_reduce_f32(
#       ie_Sigma_inv_M_f_.Data(), X.Data(), linear.Data(),
#       feat_dim_, ivector_dim_,
#       ie_Sigma_inv_M_f_.Stride(), X.Stride(),
#       num_gauss_, nullptr)
# ie_Sigma_inv_M_f_ shape: [num_gauss * feat_dim, ivector_dim]
# X shape: [num_gauss, feat_dim]
# linear shape: [ivector_dim]  (pre-zeroed)
# ---------------------------------------------------------------------------

def ref_batched_gemv(A, X_mat, rows, cols):
    """For each batch b: C += A[b,:rows,:cols].T @ X[b,:rows]."""
    C = torch.zeros(cols, dtype=A.dtype, device=A.device)
    for b in range(A.shape[0]):
        C += A[b, :rows, :cols].t() @ X_mat[b, :rows]
    return C


def test_batched_gemv_reduce(lib):
    print("\n[triton_batched_gemv_reduce_f32]")
    cases = [
        (128, 40, 100, "typical_ivector"),
        (1,   20,  50, "single_batch"),
        (16,  40, 100, "small_batch"),
        (64,  39,  97, "non_pow2"),
        (128, 40, 200, "large_ivector_dim"),
    ]
    for num_gauss, feat_dim, ivector_dim, tag in cases:
        # ie_Sigma_inv_M_f_: [num_gauss, feat_dim, ivector_dim] (lda=feat_dim stride)
        A = torch.randn(num_gauss, feat_dim, ivector_dim, device="cuda")
        X = torch.randn(num_gauss, feat_dim, device="cuda")
        C = torch.zeros(ivector_dim, device="cuda")  # pre-zeroed (linear.SetZero())

        # Dispatch call replication:
        #   A.Data() → A_ptr  (shape: num_gauss * feat_dim * ivector_dim contiguous)
        #   X.Data() → X_ptr  (shape: num_gauss * feat_dim contiguous)
        #   rows = feat_dim, cols = ivector_dim, lda = ivector_dim, ldx = feat_dim
        lib.triton_batched_gemv_reduce_f32(
            gptr(A), gptr(X), gptr(C),
            feat_dim, ivector_dim,
            A.stride(1),   # lda = ivector_dim
            X.stride(0),   # ldx = feat_dim (distance between batch X vectors)
            num_gauss,
            None)
        torch.cuda.synchronize()

        C_ref = ref_batched_gemv(A, X, feat_dim, ivector_dim)
        check(f"batched_gemv(num_gauss={num_gauss}, feat={feat_dim}, iv={ivector_dim}) [{tag}]",
              C_ref, C, atol=1e-3, rtol=1e-2)


# ---------------------------------------------------------------------------
# Test: triton_get_matrix_sum_double_buffer_f32
# Dispatch convention (ComputePosteriors — max_count > 0):
#   triton_get_matrix_sum_double_buffer_f32(
#       posteriors->Data(), tot_post_.Data(),
#       b_,
#       posteriors->NumRows(), posteriors->NumCols(),
#       posteriors->Stride(), info_.posterior_scale,
#       nullptr)
# ---------------------------------------------------------------------------

def ref_matrix_sum(A_cpu, scale):
    return float(A_cpu.sum()) * scale


def test_get_matrix_sum_double_buffer(lib):
    print("\n[triton_get_matrix_sum_double_buffer_f32]")
    cases = [
        (64,  80,  0, 1.0,  "typical_b0"),
        (32,  40,  1, 0.5,  "typical_b1_scaled"),
        (1,   40,  0, 2.0,  "single_row"),
        (33,  47,  0, 1.0,  "odd_dims"),
        (128, 128, 1, 0.25, "large"),
    ]
    for num_rows, num_cols, b, scale, tag in cases:
        torch.manual_seed(b * 100 + num_rows)
        A      = torch.randn(num_rows, num_cols, device="cuda")
        retval = torch.zeros(2, device="cuda")
        lib.triton_get_matrix_sum_double_buffer_f32(
            gptr(A), gptr(retval),
            b,
            num_rows, num_cols,
            A.stride(0), ctypes.c_float(scale),
            None)
        torch.cuda.synchronize()
        ref = ref_matrix_sum(A.cpu(), scale)
        got = float(retval.cpu()[b])
        check(f"get_matrix_sum_db({num_rows}x{num_cols}, b={b}, scale={scale}) [{tag}]",
              torch.tensor([ref]), torch.tensor([got]), atol=1e-1)

    # Verify that the "next" buffer slot is zeroed
    torch.manual_seed(999)
    A = torch.randn(16, 16, device="cuda")
    retval = torch.ones(2, device="cuda") * 999.0
    lib.triton_get_matrix_sum_double_buffer_f32(
        gptr(A), gptr(retval), 0, 16, 16, A.stride(0), ctypes.c_float(1.0), None)
    torch.cuda.synchronize()
    next_val = float(retval.cpu()[1])
    global PASS, FAIL
    if abs(next_val) < 1e-6:
        PASS += 1
        print(f"  PASS  get_matrix_sum_db/next_buffer_zeroed")
    else:
        FAIL += 1
        FAILURES.append(f"get_matrix_sum_db/next_buffer_zeroed: retval[1]={next_val:.4e}")
        print(f"  FAIL  get_matrix_sum_db/next_buffer_zeroed: retval[1]={next_val:.4e}")


# ---------------------------------------------------------------------------
# Test: triton_update_linear_and_quadratic_terms_f32
# Dispatch convention (ComputeIvectorFromStats):
#   triton_update_linear_and_quadratic_terms_f32(
#       quadratic.NumRows(), old_num_frames, prior_offset_,
#       tot_post_.Data() + b_,
#       info_.max_count,
#       quadratic.Data(), linear.Data(),
#       nullptr)
# quadratic is a packed symmetric matrix (lower-triangular row-major).
# ---------------------------------------------------------------------------

def ref_update_lq(n, old_num_frames, prior_offset, cur_weight, max_count, quad_cpu, lin_cpu):
    new_num_frames = old_num_frames + cur_weight
    if max_count != 0:
        old_prior_scale = max(old_num_frames, float(max_count)) / max_count
        new_prior_scale = max(new_num_frames, float(max_count)) / max_count
        psc = 1.0 + (new_prior_scale - old_prior_scale)
    else:
        psc = 1.0
    q = quad_cpu.clone()
    l = lin_cpu.clone()
    for i in range(n):
        diag_idx = ((i + 1) * (i + 2) // 2) - 1
        q[diag_idx] += psc
    l[0] += prior_offset * psc
    return q, l


def test_update_linear_and_quadratic_terms(lib):
    print("\n[triton_update_linear_and_quadratic_terms_f32]")
    cases = [
        (20,  0.0,  0.1,  30.0,  0,    "max_count=0"),
        (50,  100.0, 0.5, 200.0, 300,  "max_count>0_capped"),
        (30,  5.0,  0.2,  10.0, 1000,  "below_max_count"),
        (100, 0.0,  0.3,  75.0,  200,  "typical_ivector_dim"),
    ]
    for n, old_frames, prior_off, cur_w_val, max_count, tag in cases:
        torch.manual_seed(n)
        packed_size = n * (n + 1) // 2
        quadratic = torch.randn(packed_size, device="cuda")
        linear    = torch.randn(n, device="cuda")
        # tot_post_ buffer — dispatch uses tot_post_.Data() + b_
        # We simulate b_=0: pass a 1-element tensor pointing at cur_w_val
        tot_post = torch.tensor([cur_w_val, 0.0], device="cuda")
        q_ref, l_ref = ref_update_lq(n, old_frames, prior_off, cur_w_val,
                                      max_count, quadratic.cpu(), linear.cpu())
        # Exact dispatch call: tot_post_.Data() + b_ with b_=0
        lib.triton_update_linear_and_quadratic_terms_f32(
            n,
            ctypes.c_float(old_frames),
            ctypes.c_float(prior_off),
            gptr(tot_post),   # pointer to tot_post[0] == cur_w_val
            max_count,
            gptr(quadratic),
            gptr(linear),
            None)
        torch.cuda.synchronize()
        check(f"update_lq({tag}) quadratic", q_ref, quadratic.cpu())
        check(f"update_lq({tag}) linear",    l_ref, linear.cpu())


def test_matmul_nt_t(lib):
    print("\n[triton_matmul_nt_t_f32]")
    cases = [
        (20, 7, 15, 1.0, 0.0, "basic"),
        (13, 9, 11, 0.75, 0.25, "beta_accumulate"),
        (33, 5, 17, -0.5, 1.0, "odd_dims"),
        # Shape-specialized variant path (exact (N, K) match with M >= 128):
        # the batched nnet3 decode GEMMs from the aishell profiles.
        (9472, 850, 315, 1.0, 1.0, "specialized_n850_k315"),
        (6400, 850, 2550, 1.0, 1.0, "specialized_n850_k2550"),
        (6400, 3072, 850, 1.0, 1.0, "specialized_n3072_k850"),
        # LibriSpeech + chime6 shapes (TDNN-F factorized architecture).
        # Large-N affine shapes use 128x128 tile; small-N linear shapes use
        # per-shape tiles (128x32 or 64x128).  M large enough to clear BLOCK_M.
        (2048, 1536, 220, 1.0, 1.0, "libri_tdnn1_n1536_k220"),
        (2048, 1536, 320, 1.0, 1.0, "libri_tdnnf_n1536_k320"),
        (2048, 1536, 256, 1.0, 1.0, "prefinal_n1536_k256"),
        (2048, 6024, 256, 1.0, 1.0, "libri_output_n6024_k256"),
        (2048, 3816, 256, 1.0, 1.0, "chime6_output_n3816_k256"),
        (2048, 160, 3072, 1.0, 1.0, "tdnnf_linear_n160_k3072"),
        (2048, 256, 1536, 1.0, 1.0, "prefinal_l_n256_k1536"),
        (2048, 256, 2560, 1.0, 1.0, "chime6_tdnnf7_n256_k2560"),
        # (N, K) matches a tuned entry but M < BLOCK_M: must take the
        # generic fallback (dispatch-rule guard).
        (50, 850, 315, 1.0, 1.0, "small_m_generic_fallback"),
        # No (N, K) match: generic fallback.
        (6400, 850, 777, 1.0, 1.0, "unmatched_nk_generic_fallback"),
    ]
    for M, N, K, alpha, beta, tag in cases:
        A = torch.randn(M, K, device="cuda")
        B = torch.randn(N, K, device="cuda")
        C = torch.randn(M, N, device="cuda")
        C0 = C.cpu().clone()
        lib.triton_matmul_nt_t_f32(
            gptr(A), gptr(B), gptr(C),
            M, N, K,
            A.stride(0), B.stride(0), C.stride(0),
            ctypes.c_float(alpha), ctypes.c_float(beta),
            None)
        torch.cuda.synchronize()
        ref = alpha * (A.cpu() @ B.cpu().t()) + beta * C0
        check(f"matmul_nt_t({tag})", ref, C.cpu(), atol=1e-3, rtol=1e-2)


def test_matmul_t_nt(lib):
    print("\n[triton_matmul_t_nt_f32]")
    cases = [
        (6, 10, 17, 1.0, 0.0, "basic"),
        (8, 12, 19, 1.25, -0.5, "beta_accumulate"),
        (5, 33, 9, -0.75, 0.2, "rectangular"),
    ]
    for M, N, K, alpha, beta, tag in cases:
        A = torch.randn(K, M, device="cuda")
        B = torch.randn(K, N, device="cuda")
        C = torch.randn(M, N, device="cuda")
        C0 = C.cpu().clone()
        lib.triton_matmul_t_nt_f32(
            gptr(A), gptr(B), gptr(C),
            M, N, K,
            A.stride(0), B.stride(0), C.stride(0),
            ctypes.c_float(alpha), ctypes.c_float(beta),
            None)
        torch.cuda.synchronize()
        ref = alpha * (A.cpu().t() @ B.cpu()) + beta * C0
        check(f"matmul_t_nt({tag})", ref, C.cpu(), atol=1e-3, rtol=1e-2)


def test_matvec_t(lib):
    print("\n[triton_matvec_t_f32]")
    cases = [
        (14, 33, 1.0, 0.0, "basic"),
        (9, 37, 1.25, -0.5, "beta_accumulate"),
        (40, 5050, 1.0, 0.0, "ivector_packed_dim"),
    ]
    for rows, cols, alpha, beta, tag in cases:
        A = torch.randn(rows, cols, device="cuda")
        x = torch.randn(rows, device="cuda")
        y = torch.randn(cols, device="cuda")
        y0 = y.cpu().clone()
        lib.triton_matvec_t_f32(
            gptr(A), gptr(x), gptr(y),
            rows, cols, A.stride(0),
            ctypes.c_float(alpha), ctypes.c_float(beta),
            None)
        torch.cuda.synchronize()
        ref = alpha * (A.cpu().t() @ x.cpu()) + beta * y0
        check(f"matvec_t({tag})", ref, y.cpu(), atol=1e-3, rtol=1e-2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available.")
        sys.exit(1)

    print(f"Running dispatch tests on: {torch.cuda.get_device_name(0)}")
    print("Dispatch convention: replicates HAVE_TRITON_IVECTOR dispatch blocks")

    lib = load_lib()

    print("\n" + "=" * 60)
    print("triton_square_matrix_f32")
    print("=" * 60)
    test_square_matrix(lib)

    print("\n" + "=" * 60)
    print("triton_splice_features_f32")
    print("=" * 60)
    test_splice_features(lib)

    print("\n" + "=" * 60)
    print("triton_batched_gemv_reduce_f32")
    print("=" * 60)
    test_batched_gemv_reduce(lib)

    print("\n" + "=" * 60)
    print("triton_get_matrix_sum_double_buffer_f32")
    print("=" * 60)
    test_get_matrix_sum_double_buffer(lib)

    print("\n" + "=" * 60)
    print("triton_update_linear_and_quadratic_terms_f32")
    print("=" * 60)
    test_update_linear_and_quadratic_terms(lib)

    print("\n" + "=" * 60)
    print("triton_matmul_nt_t_f32")
    print("=" * 60)
    test_matmul_nt_t(lib)

    print("\n" + "=" * 60)
    print("triton_matmul_t_nt_f32")
    print("=" * 60)
    test_matmul_t_nt(lib)

    print("\n" + "=" * 60)
    print("triton_matvec_t_f32")
    print("=" * 60)
    test_matvec_t(lib)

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
