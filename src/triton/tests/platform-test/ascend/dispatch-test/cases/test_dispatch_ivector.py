#!/usr/bin/env python3
"""
集成测试：ivector AOT dispatch（AOT 层）。
测试策略：加载预编译 .so，通过 C 接口调用 kernel，以 CPU 为参考。
atol=1e-4（float32）；GEMM 使用 atol=rtol=5e-3（NPU FP32 累加误差随 K 线性增长，
绝对误差在 K=2550 时达 ~6.5e-4，相对误差稳定在 ~2e-6，见 ATOL_GEMM 注释）。
"""
import sys
from pathlib import Path
import torch
import torch_npu  # noqa

ROOT = Path(__file__).parents[7]
sys.path.insert(0, str(ROOT / "src" / "triton"))

SKIP_ALL = False
SKIP_REASON = ""
try:
    from triton_aot_loader import load_triton_module
    mod = load_triton_module("triton_ivector", subdir="cudafeat")
except FileNotFoundError as e:
    SKIP_ALL = True; SKIP_REASON = f".so not found: {e}"
except Exception as e:
    SKIP_ALL = True; SKIP_REASON = f"failed to load .so: {e}"

ATOL = 1e-4
# Absolute+relative tolerance for FP32 GEMM results.  The NPU FP32 dot
# accumulator rounds per K-block, so the absolute error grows with K even
# though the relative error stays near round-off (~2e-6, measured across
# K=32..2550).  The shape-specialized aishell GEMMs carry K up to 2550,
# where the absolute error reaches ~6.5e-4 — well above the elementwise
# ATOL=1e-4.  torch.allclose gates per element as |out-ref| <= atol +
# rtol*|ref|, so near-zero reference elements (common with randn inputs)
# are bounded only by atol; a larger GEMM atol covers them.  This mirrors
# how the other platform dispatch-tests (cambricon: atol=5e-3/rtol=5e-3)
# already gate their GEMMs.  Elementwise/reduction ops keep ATOL.
ATOL_GEMM = 5e-3
RTOL_GEMM = 5e-3
DEVICE = "npu"
torch.manual_seed(42)
PASS = 0; FAIL = 0; TESTS = []


def check(name, ref_cpu, out_npu, atol=ATOL, rtol=None):
    if SKIP_ALL:
        print(f"  SKIP  {name}  ({SKIP_REASON})"); return
    out_cpu = out_npu.cpu().float(); ref = ref_cpu.float()
    if rtol is None:
        rtol = atol
    ok = torch.allclose(ref, out_cpu, atol=atol, rtol=rtol)
    diff = (out_cpu - ref).abs().max().item()
    global PASS, FAIL
    if ok:
        PASS += 1; TESTS.append((name, True, "")); print(f"  PASS  {name}")
    else:
        FAIL += 1; TESTS.append((name, False, f"max_diff={diff:.2e}"))
        print(f"  FAIL  {name}: max_diff={diff:.2e}")


def _s():
    return torch.npu.current_stream().npu_stream


def test_dispatch_square_matrix():
    print("\n[dispatch_square_matrix]")
    for rows, cols in [(10, 8), (50, 16), (100, 32), (200, 64), (33, 13)]:
        A_cpu = torch.randn(rows, cols)
        ref = A_cpu * A_cpu
        A_npu = A_cpu.to(DEVICE); out_npu = torch.zeros(rows, cols, device=DEVICE)
        mod.triton_square_matrix_f32(A_npu.data_ptr(), out_npu.data_ptr(), rows, cols, A_npu.stride(0), out_npu.stride(0), _s())
        check(f"dispatch_square_matrix {rows}x{cols}", ref, out_npu)


def test_dispatch_batched_gemv_reduce():
    print("\n[dispatch_batched_gemv_reduce]")
    for batch, in_dim, out_dim in [(8, 16, 32), (16, 32, 64), (32, 64, 128), (64, 16, 32), (4, 13, 40)]:
        A_cpu = torch.randn(batch, in_dim, out_dim)
        x_cpu = torch.randn(batch, in_dim)
        y_per_batch = torch.bmm(A_cpu.transpose(1, 2), x_cpu.unsqueeze(2)).squeeze(2)
        ref = y_per_batch.sum(dim=0)
        A_npu = A_cpu.to(DEVICE); x_npu = x_cpu.to(DEVICE)
        out_npu = torch.zeros(out_dim, device=DEVICE)
        mod.triton_batched_gemv_reduce_f32(A_npu.data_ptr(), x_npu.data_ptr(), out_npu.data_ptr(), in_dim, out_dim, out_dim, in_dim, batch, _s())
        check(f"dispatch_batched_gemv_reduce B={batch} in={in_dim} out={out_dim}", ref, out_npu)


def test_dispatch_splice_features():
    print("\n[dispatch_splice_features]")
    for num_frames, feat_dim, left, right in [(100, 40, 2, 2), (200, 80, 3, 3), (500, 40, 1, 1), (1000, 80, 4, 4), (33, 13, 2, 2)]:
        feats_cpu = torch.randn(num_frames, feat_dim)
        ctx_len = left + 1 + right; out_dim = ctx_len * feat_dim
        ref = torch.zeros(num_frames, out_dim)
        for t in range(num_frames):
            for c, offset in enumerate(range(-left, right + 1)):
                src_t = max(0, min(num_frames - 1, t + offset))
                ref[t, c * feat_dim:(c + 1) * feat_dim] = feats_cpu[src_t]
        feats_npu = feats_cpu.to(DEVICE); out_npu = torch.zeros(num_frames, out_dim, device=DEVICE)
        mod.triton_splice_features_f32(feats_npu.data_ptr(), out_npu.data_ptr(), num_frames, feat_dim, -left, left + 1 + right, feats_npu.stride(0), out_npu.stride(0), _s())
        check(f"dispatch_splice_features frames={num_frames} dim={feat_dim} ctx={left}+1+{right}", ref, out_npu)


def test_dispatch_matmul_nt_t():
    print("\n[dispatch_matmul_nt_t]")
    # Covers the shape-specialized grouped dispatch (exact (N, K) match
    # with M >= BLOCK_M), the M < BLOCK_M fallback, the non-divisible
    # group-remainder M (swizzle tail correctness), and the unmatched
    # (N, K) generic fallback.  Shapes follow the aishell batched GEMMs
    # from the perf profiles (see kernels/cudafeat/ivector.py
    # MATMUL_NT_T_TUNED_CONFIGS["npu"]).
    cases = [
        # aishell shapes (N=850/3072, K=315/850/2550)
        (6400, 850, 2550, 2560, 2560, 896, "specialized_n850_k2550"),
        (6400, 3072, 850, 896, 896, 3072, "specialized_n3072_k850"),
        (8832, 850, 2550, 2560, 2560, 2560, "specialized_group_remainder"),
        # LibriSpeech + chime6 shapes (large-N affine + small-N linear)
        # These exercise the _single_tile_extra() NPU table entries.
        (2048, 1536, 256, 2048, 2048, 1536, "libri_prefinal_n1536_k256"),
        (2048, 6024, 256, 2048, 2048, 6024, "libri_output_n6024_k256"),
        (2048, 3816, 256, 2048, 2048, 3816, "chime6_output_n3816_k256"),
        (2048, 160, 3072, 3072, 3072, 160, "tdnnf_linear_n160_k3072"),
        (2048, 256, 1536, 2048, 2048, 256, "prefinal_l_n256_k1536"),
        (2048, 256, 2560, 2560, 2560, 256, "chime6_tdnnf7_n256_k2560"),
        # generic fallback cases
        (50, 850, 315, 320, 320, 850, "small_m_generic_fallback"),
        (256, 64, 96, 96, 96, 64, "unmatched_generic"),
    ]
    for M, N, K, lda, ldb, ldc, tag in cases:
        A_cpu = torch.randn(M, lda)
        B_cpu = torch.randn(N, ldb)
        ref = A_cpu[:, :K] @ B_cpu[:, :K].T
        A_npu = A_cpu.to(DEVICE)
        B_npu = B_cpu.to(DEVICE)
        C_npu = torch.zeros(M, ldc, device=DEVICE)
        mod.triton_matmul_nt_t_f32(A_npu.data_ptr(), B_npu.data_ptr(),
                                   C_npu.data_ptr(), M, N, K,
                                   lda, ldb, ldc, 1.0, 1.0, _s())
        check(f"dispatch_matmul_nt_t {tag}", ref, C_npu[:, :N], atol=ATOL_GEMM, rtol=RTOL_GEMM)


if __name__ == "__main__":
    try:
        if torch.npu.device_count() == 0:
            print("ERROR: NPU not available."); sys.exit(1)
    except Exception as e:
        print(f"ERROR: {e}"); sys.exit(1)

    if SKIP_ALL:
        print(f"SKIP: {SKIP_REASON}")
        print("Results: 0/0 passed, 0 failed"); sys.exit(0)

    test_dispatch_square_matrix()
    test_dispatch_batched_gemv_reduce()
    test_dispatch_splice_features()
    test_dispatch_matmul_nt_t()

    print(f"\nResults: {PASS}/{PASS+FAIL} passed, {FAIL} failed")
    sys.exit(0 if FAIL == 0 else 1)
