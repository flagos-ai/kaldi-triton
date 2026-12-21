"""
Triton implementations of i-vector feature kernels.

Original CUDA kernels: src/cudafeat/online-ivector-feature-cuda-kernels.cu

Kernels implemented:
  - batched_gemv_reduce_kernel              : batched matrix-vector multiply with reduction
  - square_matrix_kernel                    : element-wise squaring of a matrix
  - splice_features_kernel                  : frame splicing for context window
  - get_matrix_sum_double_buffer_kernel     : full-matrix reduction with double-buffer zero-init
  - update_linear_and_quadratic_terms_kernel: diagonal + linear term update from prior scale change
  - matmul_nt_t_kernel                      : row-major C = alpha * A @ B.T + beta * C
  - matmul_t_nt_kernel                      : row-major C = alpha * A.T @ B + beta * C
  - matvec_t_kernel                         : row-major y = alpha * A.T @ x + beta * y
"""

import torch
import triton
import triton.language as tl

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

_COMPAT_PATH = Path(__file__).resolve().parents[1] / "compat.py"
_SPEC = spec_from_file_location("kaldi_shared_compat_" + Path(__file__).stem, _COMPAT_PATH)
_COMPAT = module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_COMPAT)
kaldi_jit = _COMPAT.kaldi_jit

# Keep both transpose variants in a common ``tl.dot`` formulation.  The
# operands are loaded in their logical reduction order (A is [M,K], B is
# [K,N]) rather than loading B as [N,K] and applying ``tl.trans``.  This is
# important for HIP/Hygon: the latter requires a transposed shared-memory
# descriptor that the Hygon Triton backend cannot lower.  Loading B directly
# as [K,N] preserves the exact same operator and reduction policy on HIP,
# MUSA, PPU and CUDA.
#
# Ascend NPU exception: the unified ``tl.dot(a, b)`` formulation produces a
# ``tl_dot_ieee_block32`` reduction that the Ascend TBE compiler cannot lower
# (it crashes the build subprocess during the first GEMM dispatch).  The older
# ``tl.dot(a, tl.trans(b))`` formulation lowers to ``fp32_scalar_block32``
# which works correctly on Ascend.  Detect torch_npu at import time and keep
# the transposed-dot path on NPU only.

try:
    import torch_npu  # noqa: F401  (import check only)
    _NPU_TRANSPOSED_DOT: tl.constexpr = True
except ImportError:
    _NPU_TRANSPOSED_DOT: tl.constexpr = False


# ---------------------------------------------------------------------------
# square_matrix_kernel
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["num_rows", "num_cols", "ldf", "lds"])
def square_matrix_kernel(
    feats_ptr,      # const float* [num_rows, ldf]
    feats_sq_ptr,   # float* [num_rows, lds]
    num_rows,       # int
    num_cols,       # int
    ldf,            # int: row stride of feats
    lds,            # int: row stride of feats_sq
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    Computes feats_sq[i,j] = feats[i,j]^2 for all (i,j).
    Works in-place or out-of-place.
    Mirrors online-ivector-feature-cuda-kernels.cu:93.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    row_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    col_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask = (row_offs[:, None] < num_rows) & (col_offs[None, :] < num_cols)

    in_offs  = row_offs[:, None] * ldf + col_offs[None, :]
    out_offs = row_offs[:, None] * lds + col_offs[None, :]

    f = tl.load(feats_ptr + in_offs, mask=mask, other=0.0)
    tl.store(feats_sq_ptr + out_offs, f * f, mask=mask)


def square_matrix(
    feats,      # [num_rows, ldf] float32 cuda
    feats_sq,   # [num_rows, lds] float32 cuda
    num_rows: int,
    num_cols: int,
    ldf: int = None,
    lds: int = None,
    BLOCK_M: int = 32,
    BLOCK_N: int = 32,
):
    if ldf is None:
        ldf = feats.stride(0)
    if lds is None:
        lds = feats_sq.stride(0)
    grid = (
        (num_rows + BLOCK_M - 1) // BLOCK_M,
        (num_cols + BLOCK_N - 1) // BLOCK_N,
    )
    square_matrix_kernel[grid](
        feats, feats_sq, num_rows, num_cols, ldf, lds,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
    )


# ---------------------------------------------------------------------------
# splice_features_kernel
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["num_frames", "feat_dim", "left", "size", "ldf", "lds"])
def splice_features_kernel(
    feats_ptr,      # const float* input features [num_frames, ldf]
    sfeats_ptr,     # float* spliced output [num_frames, lds]
    num_frames,     # int
    feat_dim,       # int: feature dimension of input
    left,           # int: left context offset (negative or zero)
    size,           # int: total number of frames to splice
    ldf,            # int: row stride of feats
    lds,            # int: row stride of sfeats (should be feat_dim * size)
    BLOCK: tl.constexpr,
):
    """
    Splices adjacent frames into a single super-frame.
    For frame `f`, the output is [feats[f+left], feats[f+left+1], ...,
                                   feats[f+left+size-1]]
    with clamping at boundaries.
    Mirrors online-ivector-feature-cuda-kernels.cu:109.
    """
    frame = tl.program_id(0)
    if frame >= num_frames:
        return

    feat_out_base = sfeats_ptr + frame * lds

    for i in range(size):
        r = frame + i + left
        # Clamp to valid range
        r = tl.minimum(tl.maximum(r, 0), num_frames - 1)

        for start in range(0, feat_dim, BLOCK):
            c = start + tl.arange(0, BLOCK)
            mask = c < feat_dim
            val = tl.load(feats_ptr + r * ldf + c, mask=mask, other=0.0)
            tl.store(feat_out_base + i * feat_dim + c, val, mask=mask)


def splice_features(
    feats,      # [num_frames, feat_dim] float32 cuda
    sfeats,     # [num_frames, feat_dim * size] float32 cuda
    num_frames: int,
    feat_dim: int,
    left: int,      # e.g. -left_context
    size: int,      # left_context + 1 + right_context
    ldf: int = None,
    lds: int = None,
    BLOCK: int = 128,
):
    if ldf is None:
        ldf = feats.stride(0)
    if lds is None:
        lds = sfeats.stride(0)
    splice_features_kernel[(num_frames,)](
        feats, sfeats,
        num_frames, feat_dim, left, size, ldf, lds,
        BLOCK=BLOCK,
    )


# ---------------------------------------------------------------------------
# batched_gemv_reduce_kernel
# ---------------------------------------------------------------------------
#
# The original CUDA kernel computes, for each batch b:
#   C[:] += sum over r of  A[b, r, :] * X[b, r]
# It uses a 2D thread block (warp_size x max_warps) with shared memory
# transposition to achieve coalesced reads.
#
# The Triton version uses a 1D grid (one program per batch element) and
# processes the (rows x cols) dot product with tiled loops.

@kaldi_jit(do_not_specialize=["rows", "cols", "lda", "ldx"])
def batched_gemv_reduce_kernel(
    A_ptr, X_ptr, C_ptr, rows, cols, lda, ldx, batch_size,
    BLOCK_COL: tl.constexpr, BLOCK_ROW: tl.constexpr,
):
    """Compute ``C += sum_b A[b].T @ X[b]`` without cross-program atomics.

    A program owns one output-column tile and walks the batch dimension, so
    every element of ``C`` has a single writer.  This avoids the unreliable
    floating-point atomic reduction observed on Hygon HIP.
    """
    pid_c = tl.program_id(0)
    c_offs = pid_c * BLOCK_COL + tl.arange(0, BLOCK_COL)
    c_mask = c_offs < cols
    acc = tl.zeros([BLOCK_COL], dtype=tl.float32)

    for bid in tl.range(0, batch_size):
        A_batch = A_ptr + bid * rows * lda
        X_batch = X_ptr + bid * ldx
        for r_start in range(0, rows, BLOCK_ROW):
            r_offs = r_start + tl.arange(0, BLOCK_ROW)
            r_mask = r_offs < rows
            x_vals = tl.load(X_batch + r_offs, mask=r_mask, other=0.0)
            a_offs = r_offs[:, None] * lda + c_offs[None, :]
            a_mask = r_mask[:, None] & c_mask[None, :]
            a_vals = tl.load(A_batch + a_offs, mask=a_mask, other=0.0)
            acc += tl.sum(x_vals[:, None] * a_vals, axis=0)

    old = tl.load(C_ptr + c_offs, mask=c_mask, other=0.0)
    tl.store(C_ptr + c_offs, old + acc, mask=c_mask)


def batched_gemv_reduce(
    A,          # [batch_size, rows, lda] float32 cuda
    X,          # [batch_size, ldx] float32 cuda (X[b] is a vector of length rows)
    C,          # [cols] float32 cuda (output, must be pre-initialized)
    batch_size: int,
    rows: int,
    cols: int,
    lda: int = None,
    ldx: int = None,
    BLOCK_COL: int = None,
    BLOCK_ROW: int = None,
):
    if lda is None:
        lda = A.stride(1)
    if ldx is None:
        ldx = X.stride(0) if X.ndim > 1 else rows

    # Small online-ivector calls are launch/occupancy bound.  Keep the same
    # public Triton algorithm, but avoid a 64x32 tile when the logical
    # workload has only a few columns/rows.  This is a shape policy, not a
    # backend-specific implementation branch.
    if BLOCK_COL is None:
        BLOCK_COL = 32 if cols <= 32 else 64
    if BLOCK_ROW is None:
        BLOCK_ROW = 8 if rows <= 8 else 32

    batched_gemv_reduce_kernel[((cols + BLOCK_COL - 1) // BLOCK_COL,)](
        A, X, C,
        rows, cols, lda, ldx, batch_size,
        BLOCK_COL=BLOCK_COL, BLOCK_ROW=BLOCK_ROW,
    )


# ---------------------------------------------------------------------------
# matmul_nt_t_kernel
# ---------------------------------------------------------------------------

# The CUDA denominator is cublasGemmEx(CUBLAS_COMPUTE_32F,
# CUBLAS_GEMM_DEFAULT), i.e. FP32 inputs/accumulator with TF32 disabled.  A
# vendor GEMM does not expose its proprietary warp/tree reduction order, so a
# Triton implementation cannot promise bitwise identity with every cuBLAS
# release.  The contract below deliberately uses a fixed 32-element FP32
# reduction block and folds completed blocks in K order.  In particular, it
# avoids TF32/tensor-core conversion, keeps FMA.rn in the generated PTX, and
# makes the reduction deterministic across launches and both transpose paths.
# This is the formal Triton reduction policy; tolerance/bitwise comparisons
# against cuBLAS remain evidence gates rather than hidden fallbacks.

@kaldi_jit(do_not_specialize=["M", "N", "K", "lda", "ldb", "ldc", "alpha", "beta"])
def matmul_nt_t_kernel(
    A_ptr,      # const float* A [M, lda]
    B_ptr,      # const float* B [N, ldb]  (logical B^T in matmul)
    C_ptr,      # float* C [M, ldc]
    M, N, K,    # ints
    lda, ldb, ldc,
    alpha, beta,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    # Load A as [BLOCK_M, BLOCK_K] and B directly as [BLOCK_K, BLOCK_N].
    # This computes A @ B^T without a transposed-dot descriptor.
    #
    # On Ascend NPU, the unified ``tl.dot(a, b)`` formulation crashes the TBE
    # compiler.  Fall back to the older ``tl.dot(a, tl.trans(b))`` path which
    # lowers to ``fp32_scalar_block32`` — the same reduction r11 used on NPU.
    # B is loaded as [BLOCK_N, BLOCK_K] (the r11 layout) and transposed inside
    # tl.dot so the shapes are [M,K] @ [K,N] as required.
    if _NPU_TRANSPOSED_DOT:
        for k_start in range(0, K, BLOCK_K):
            k = k_start + tl.arange(0, BLOCK_K)
            a = tl.load(A_ptr + offs_m[:, None] * lda + k[None, :],
                        mask=(offs_m[:, None] < M) & (k[None, :] < K), other=0.0)
            b = tl.load(B_ptr + offs_n[:, None] * ldb + k[None, :],
                        mask=(offs_n[:, None] < N) & (k[None, :] < K), other=0.0)
            acc += tl.dot(a, tl.trans(b), input_precision="ieee")
    else:
        for k_start in range(0, K, BLOCK_K):
            k = k_start + tl.arange(0, BLOCK_K)
            a = tl.load(A_ptr + offs_m[:, None] * lda + k[None, :],
                        mask=(offs_m[:, None] < M) & (k[None, :] < K), other=0.0)
            b = tl.load(B_ptr + offs_n[None, :] * ldb + k[:, None],
                        mask=(k[:, None] < K) & (offs_n[None, :] < N), other=0.0)
            acc += tl.dot(a, b, input_precision="ieee")

    c_ptrs = C_ptr + offs_m[:, None] * ldc + offs_n[None, :]
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    c_old = tl.load(c_ptrs, mask=c_mask, other=0.0)
    tl.store(c_ptrs, alpha * acc + beta * c_old, mask=c_mask)


# ---------------------------------------------------------------------------
# matmul_nt_t_grouped_kernel (shape-specialized CUDA variant)
# ---------------------------------------------------------------------------
# Same math and reduction policy as matmul_nt_t_kernel (BLOCK_K-sized FP32
# ieee dot blocks folded in K order), with a GROUP_M tile-order swizzle so
# concurrently resident blocks reuse the B operand through L2.  The grid is
# one-dimensional: ceil(M/BLOCK_M) * ceil(N/BLOCK_N) programs.  Used only by
# the shape-specialized dispatch (MATMUL_NT_T_TUNED_CONFIGS) on backends
# where the swizzle was measured to help (NVIDIA A40/A800); everything else
# keeps the generic 2D-grid kernel.

@kaldi_jit(do_not_specialize=["M", "N", "K", "lda", "ldb", "ldc", "alpha", "beta"])
def matmul_nt_t_grouped_kernel(
    A_ptr,      # const float* A [M, lda]
    B_ptr,      # const float* B [N, ldb]  (logical B^T in matmul)
    C_ptr,      # float* C [M, ldc]
    M, N, K,    # ints
    lda, ldb, ldc,
    alpha, beta,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    # Standard grouped ordering: within the last (partial) group the
    # modulo must be taken against num_pid_in_group first, otherwise tiles
    # can collide when num_pid_in_group % group_size_m != 0 (any M whose
    # ceil(M/BLOCK_M) % GROUP_M leaves such a remainder).
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    # Platform split mirrors matmul_nt_t_kernel: unified ``tl.dot(a, b)`` on
    # CUDA/HIP/MUSA/MLU/PPU; ``tl.dot(a, tl.trans(b))`` on Ascend NPU where
    # the unified form crashes the TBE compiler.
    if _NPU_TRANSPOSED_DOT:
        for k_start in range(0, K, BLOCK_K):
            k = k_start + tl.arange(0, BLOCK_K)
            a = tl.load(A_ptr + offs_m[:, None] * lda + k[None, :],
                        mask=(offs_m[:, None] < M) & (k[None, :] < K), other=0.0)
            b = tl.load(B_ptr + offs_n[:, None] * ldb + k[None, :],
                        mask=(offs_n[:, None] < N) & (k[None, :] < K), other=0.0)
            acc += tl.dot(a, tl.trans(b), input_precision="ieee")
    else:
        for k_start in range(0, K, BLOCK_K):
            k = k_start + tl.arange(0, BLOCK_K)
            a = tl.load(A_ptr + offs_m[:, None] * lda + k[None, :],
                        mask=(offs_m[:, None] < M) & (k[None, :] < K), other=0.0)
            b = tl.load(B_ptr + offs_n[None, :] * ldb + k[:, None],
                        mask=(k[:, None] < K) & (offs_n[None, :] < N), other=0.0)
            acc += tl.dot(a, b, input_precision="ieee")

    c_ptrs = C_ptr + offs_m[:, None] * ldc + offs_n[None, :]
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    c_old = tl.load(c_ptrs, mask=c_mask, other=0.0)
    tl.store(c_ptrs, alpha * acc + beta * c_old, mask=c_mask)


# ---------------------------------------------------------------------------
# matmul_nt_t shape-specialized blocking configs
# ---------------------------------------------------------------------------
# Per-shape-class tuning for the batched nnet3 inference GEMMs, keyed by
# backend.  The shape set comes from nsys profiles + nnet3-info model
# architecture analysis across three ASR models:
#
#   aishell (TDNN, NaturalGradientAffineComponent):
#     (N=850, K=315), (N=850, K=2550), (N=850, K=850), (N=3072, K=850)
#     — A800 full7176 / A40 fixed512 profiles.  M=6400..9472.
#
#   LibriSpeech (TDNN-F, factorized TdnnComponent, hidden=1536, output=6024):
#     (N=1536, K=220/160/256/320) affine, (N=6024, K=256) output,
#     (N=160, K=3072) tdnnf.linear, (N=256, K=1536) prefinal-l
#     — A800 full2939 profile.  M=2176..5248.
#
#   chime6 (CNN-TDNN-F, tdnn1b_cnn, hidden=1536, output=3816):
#     (N=1536, K=256/320) affine, (N=3816, K=256) output,
#     (N=256, K=2560) tdnnf7.linear, (N=160, K=3072) tdnnf.linear,
#     (N=256, K=1536) prefinal-l
#     — A800 full7437/full11027 profiles.  M=1632..2528+.
#
# M varies with minibatch fill and only drives the launch grid, so each
# backend's table is keyed by (N, K); any M with the same weight structure
# reuses the specialized variant (masks keep it correct).
# Dispatch rule shared by the JIT wrapper and every platform AOT launcher:
# exact (N, K) match with M >= BLOCK_M -> specialized grouped config, else
# the generic 32x32x32 2D-grid kernel.  The reduction policy is unchanged
# (input_precision="ieee", FP32 accumulator, BLOCK_K=32 K-blocks); the
# tuning covers tile geometry, launch geometry (num_warps/num_stages) and
# the L2 GROUP_M swizzle.  Measured on A40 (sm_86, triton 3.0.0,
# triton-nvidia-a40-py310 image): 3.1-4.0x faster than the generic tiling
# for the aishell shapes (e.g. M=9088,N=850,K=2550: 14.9ms -> 3.76ms);
# 1.5-2.4x for the LibriSpeech/chime6 shapes; see
# profile-analysis/autotune-results.json, autotune-cuda-9shapes.json.

_MATMUL_NT_T_AISHELL_SHAPES = (
    (850, 315, 9472),   # lda.tdnn1.affine
    (850, 2550, 6400),  # tdnn2-5.affine (M 6400..9088)
    (850, 850, 6400),   # tdnn6.affine
    (3072, 850, 6400),  # output.affine
)

# LibriSpeech + chime6 GEMM shapes (TDNN-F factorized architectures).
# These models split each TDNN-F layer into a bottleneck .linear and an
# .affine GEMM, producing many distinct (N, K) pairs that are absent from
# the aishell-only shape set.  M is representative (batch=128 decode).
_MATMUL_NT_T_EXTRA_SHAPES = (
    # LibriSpeech + chime6 affine (large N, 128x128 tile optimal)
    (1536, 220, 2048),   # libri tdnn1.affine
    (1536, 320, 2048),   # libri+chime6 tdnnf.affine (K=160*2 offsets)
    (1536, 160, 2048),   # libri tdnnf5.affine (K=160*1 offset)
    (1536, 256, 2048),   # libri+chime6 prefinal-chain.affine
    (6024, 256, 2048),   # libri output.affine
    (3816, 256, 2048),   # chime6 output.affine
    # Small-N bottleneck linear layers (skinny output dim)
    (160, 3072, 2048),   # libri+chime6 tdnnf.linear (K=1536*2 offsets)
    (256, 1536, 2048),   # libri+chime6 prefinal-l.linear
    (256, 2560, 2048),   # chime6 tdnnf7.linear (K=2560*1 offset)
)


def _aishell_tuned(block_m, block_n, block_k, group_m, num_warps, num_stages):
    return {
        (n, k): {"M": m, "kernel": "grouped",
                 "BLOCK_M": block_m, "BLOCK_N": block_n, "BLOCK_K": block_k,
                 "GROUP_M": group_m, "num_warps": num_warps,
                 "num_stages": num_stages}
        for (n, k, m) in _MATMUL_NT_T_AISHELL_SHAPES
    }


def _hygon_tuned():
    """Per-shape tuned configs for Hygon DCU (gfx936).

    Unlike the other backends whose autotune settled on one blocking for
    all four weight structures, the DCU splits them: the three N=850
    GEMMs prefer a 64x128x16 tile with 3 K-pipeline stages, while the
    wider N=3072 output.affine GEMM wants 128x128x32 with no staging.
    Measured on gfx936 (DTK 26.04, triton 3.x): 1.80-2.16x vs the generic
    32^3 2D-grid tiling across these shapes.
    """
    cfg = {}
    for n, k, m in _MATMUL_NT_T_AISHELL_SHAPES:
        if (n, k) == (3072, 850):
            c = (128, 128, 32, 8, 4, 0)
        else:
            c = (64, 128, 16, 4, 4, 3)
        cfg[(n, k)] = {"M": m, "kernel": "grouped",
                       "BLOCK_M": c[0], "BLOCK_N": c[1], "BLOCK_K": c[2],
                       "GROUP_M": c[3], "num_warps": c[4], "num_stages": c[5]}
    return cfg


def _cuda_extra_tuned():
    """Per-shape tuned configs for LibriSpeech + chime6 GEMM shapes (A40 sm_86).

    Autotune scan (profile-analysis/autotune-cuda-9shapes.json,
    autotune-cuda-9shapes-stability.json) over the cuBLAS ampere_sgemm tile
    geometries at M=512/2048/6400 shows two regimes:

    - Large-N affine shapes (N>=1536): 128x128 w8 s2 is #1 across all M,
      1.6-4.8x vs generic 32^3 (speedup grows with M).  Same config as the
      aishell shapes.

    - Small-N bottleneck linear shapes (N=160/256): the skinny output dim
      rules out large BLOCK_N.  Best configs at M>=2048:
        (N=160, K=3072): 128x32 w4 s3   — 1.49x vs generic
        (N=256, K=1536):  64x128 w4 s2  — 1.78x vs generic
        (N=256, K=2560):  64x128 w4 s2  — 1.79x vs generic
      At M=512 the generic 32^3 is near-optimal; the M >= BLOCK_M gate
      routes small-M calls to the generic path automatically.
    """
    # Per-shape (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps, num_stages)
    tile_by_shape = {
        (160, 3072): (128, 32, 32, 8, 4, 3),    # tdnnf.linear
        (256, 1536): (64, 128, 32, 8, 4, 2),    # prefinal-l.linear
        (256, 2560): (64, 128, 32, 8, 4, 2),    # chime6 tdnnf7.linear
    }
    cfg = {}
    for n, k, m in _MATMUL_NT_T_EXTRA_SHAPES:
        bm, bn, bk, gm, nw, ns = tile_by_shape.get(
            (n, k), (128, 128, 32, 8, 8, 2))  # default: 128x128 w8 s2
        cfg[(n, k)] = {"M": m, "kernel": "grouped",
                       "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk,
                       "GROUP_M": gm, "num_warps": nw, "num_stages": ns}
    return cfg


def _single_tile_extra(block_m, block_n, block_k, group_m, num_warps, num_stages):
    """Extra-shape tuned configs using a single tile for all 9 shapes.

    Used by MLU/PPU/NPU/MUSA: their autotune on the aishell shapes settled on
    one blocking for all weight structures, and the extra shapes have the
    same qualitative regimes as the aishell shapes on those backends (large-N
    affine favours the same tile; the small-N linear shapes are covered by
    the same geometry since BLOCK_N <= 256 in all cases).  The A40 autotune
    evidence (autotune-cuda-9shapes.json) confirms the large-N affine shapes
    prefer 128x128 on all tested backends; the single-tile backends carry
    that forward.  Per-platform autotune verification is still needed for
    the small-N linear shapes on MLU/PPU/NPU — see the dispatch-test notes.
    """
    return {
        (n, k): {"M": m, "kernel": "grouped",
                 "BLOCK_M": block_m, "BLOCK_N": block_n, "BLOCK_K": block_k,
                 "GROUP_M": group_m, "num_warps": num_warps,
                 "num_stages": num_stages}
        for (n, k, m) in _MATMUL_NT_T_EXTRA_SHAPES
    }


def _ppu_extra_tuned():
    """Per-shape tuned configs for LibriSpeech + chime6 GEMM shapes on T-HEAD
    PPU (triton 3.2.0).

    Autotune scan on PPU-ZW810E at M=2048/6400 (100-iteration median) over 8
    candidate tile geometries shows 128x128 w8 s3 is best for 8 of 9 shapes
    (1.9-2.4x vs generic 32^3).  The sole exception is (N=160, K=3072)
    tdnnf.linear: N=160 < 2*128 causes severe tile waste with 128x128 (the
    second N-slab is 80% masked).  At M=2048 the 128x128 tile is 24% SLOWER
    than generic; 128x32 w4 s2 is 1.18x (M=2048) / 2.08x (M=6400) vs generic.
    The N=256 shapes are multiples of 128 (perfect tile coverage) and still
    prefer 128x128 at M=6400.
    """
    tile_by_shape = {
        (160, 3072): (128, 32, 32, 8, 4, 2),    # tdnnf.linear — skinny N=160
    }
    cfg = {}
    for n, k, m in _MATMUL_NT_T_EXTRA_SHAPES:
        bm, bn, bk, gm, nw, ns = tile_by_shape.get(
            (n, k), (128, 128, 32, 8, 8, 3))  # default: 128x128 w8 s3
        cfg[(n, k)] = {"M": m, "kernel": "grouped",
                       "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk,
                       "GROUP_M": gm, "num_warps": nw, "num_stages": ns}
    return cfg


def _hygon_extra_tuned():
    """Extra-shape tuned configs for Hygon DCU (gfx936), measured on DTK 26.04.

    Autotune scan on gfx936 at M=2048/6400 (see Hygon platform verification
    report) shows:

    - At M=2048 (batch-decode scale): the generic 32x32x32 2D-grid is best for
      8/9 shapes; all larger tiles are slower.  The M >= BLOCK_M gate still
      routes M=2048 to the specialized path, but the speedup is marginal
      (0-4% slower than generic for the chosen tiles).
    - At M=6400 (aishell batch scale): 64x128x32 w4 s0 is the most consistent
      winner (4/9 shapes), with 1.01-1.52x vs generic.  The inferred
      128x128x32 and 64x128x16 configs from the aishell split are NOT optimal
      for the extra shapes.

    Use 64x128x32 w4 s0 as the unified tile for all 9 extra shapes: it's the
    most consistent winner at M=6400 and only 0-4% off the generic at M=2048.
    The GROUP_M=8 L2 swizzle provides the marginal gain at small M.  This
    produces a single variant (matching the aishell large-N geometry for
    dedup with 128x128x32 only when N=3072 output.affine is present).
    """
    c = (64, 128, 32, 8, 4, 0)
    return {
        (n, k): {"M": m, "kernel": "grouped",
                 "BLOCK_M": c[0], "BLOCK_N": c[1], "BLOCK_K": c[2],
                 "GROUP_M": c[3], "num_warps": c[4], "num_stages": c[5]}
        for (n, k, m) in _MATMUL_NT_T_EXTRA_SHAPES
    }


def _official_cnn_npu_tuned():
    """Verified M11 CNN/TDNN-F shapes absent from the legacy model table.

    Reuse the existing IEEE-FP32 128x128x32 grouped kernel; changing dispatch
    requires no new arithmetic, precision mode or compiled NPU kernel.
    MLU was also tested, but did not show a stable whole-model benefit.
    """
    shapes = ((40, 40), (200, 100), (64, 18), (64, 192),
              (128, 192), (128, 384), (256, 384), (256, 2304),
              (160, 1536), (8024, 256))
    return {(n, k): {"M": 2048, "kernel": "grouped", "BLOCK_M": 128,
                     "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8,
                     "num_warps": 4, "num_stages": 0}
            for n, k in shapes}


# Per-backend tuned tables.  Only backends with measured tuning evidence get
# entries; the dispatch gate below stays in sync.
MATMUL_NT_T_TUNED_CONFIGS = {
    # NVIDIA A40 sm_86 / A800 sm_80, triton 3.0.0, AOT + JIT verified
    # (A800 full7176 + A40 fixed512 nsys: matmul avg 6.85ms -> 2.90ms).
    # Autotune scan (profile-analysis/autotune-fair-compare.json) over the
    # cuBLAS ampere_sgemm tile shapes (32x128, 64x64, 128x64, 128x32, 128x128,
    # 32x32, 64x32) plus the 64x128 candidate shows 128x128 w8 s2 is #1 across
    # all four weight structures on the grouped (L2-swizzled) kernel — no
    # per-shape split needed.  cuBLAS picks different tiles for its own kernels
    # (32x128_tn 66.9%, 64x64_tn 15.5%, 128x64_tn 4.5%), but Triton's optimum
    # for these shapes is the single 128x128 tile, which beats every cuBLAS-
    # style tile by 5-47%.  num_stages=2 beats 3 by 2-11% on all shapes.
    #
    # LibriSpeech + chime6 shapes merged via _cuda_extra_tuned(): the large-N
    # affine shapes (N>=1536) take the same 128x128 w8 s2, while the small-N
    # bottleneck linear layers (N=160/256) use per-shape tiles (128x32 or
    # 64x128).  Measured 1.5-2.4x vs generic 32^3 on these shapes
    # (profile-analysis/autotune-cuda-9shapes.json).
    "cuda": {**_aishell_tuned(128, 128, 32, 8, 8, 2), **_cuda_extra_tuned()},
    # Cambricon MLU590 (mtp_592, triton 3.2.0): 12-13x vs the generic 16x16
    # tiling on the batched shapes.  A single launch geometry (w8 s2) serves
    # all four shapes: per-shape sweeps put w4s3/w8s3 within noise of w8s2
    # (tdnn1: 0.53ms either way), and the MLU AOT objects name their host
    # symbol after the triton kernel, so one variant keeps the build simple.
    #
    # LibriSpeech + chime6 shapes via _single_tile_extra(): the large-N affine
    # shapes take the same 128x128, and the small-N linear shapes (N=160/256)
    # also take 128x128 (BLOCK_N=128 <= 160/256, launch is valid).  Since the
    # MLU AOT only links ONE grouped variant, all 13 shapes dispatch to it.
    # Per-platform autotune on the small-N shapes is still needed to confirm
    # 128x128 is optimal there (not just launch-valid).
    "mlu": {**_aishell_tuned(128, 128, 32, 8, 8, 2),
            **_single_tile_extra(128, 128, 32, 8, 8, 2)},
    # T-HEAD PPU (triton 3.2.0): 2.1-2.6x vs the generic 32^3 tiling.
    # Extra shapes: 128x128 w8 s3 for 8/9 shapes (1.9-2.4x vs generic);
    # (N=160, K=3072) uses 128x32 w4 s2 because N=160 < 2*128 causes severe
    # tile waste with 128x128 (see _ppu_extra_tuned).
    "ppu": {**_aishell_tuned(128, 128, 32, 8, 8, 3),
            **_ppu_extra_tuned()},
    # Ascend 910B (triton 3.2.0, tl.trans(B) formulation): 7.0-7.9x vs the
    # generic 32^3 tiling.  num_warps is fixed by the NPU backend (the
    # triton fork warns against tuning it); num_stages is unused there.
    # Extra shapes take the same 128x128 w4 s0 single-tile policy.
    "npu": {**_aishell_tuned(128, 128, 32, 8, 4, 0),
            **_single_tile_extra(128, 128, 32, 8, 4, 0),
            **_official_cnn_npu_tuned()},
    # Hygon DCU (gfx936, DTK 26.04): 1.80-2.16x vs the generic 32^3 tiling.
    # Per-shape split (see _hygon_tuned): the three N=850 shapes take
    # 64x128x16 w4 s3, the N=3072 output.affine takes 128x128x32 w4 s0.
    # Extra shapes follow the same N-band split (see _hygon_extra_tuned).
    "hip": {**_hygon_tuned(), **_hygon_extra_tuned()},
    # Moore Threads MUSA (S5000, triton 3.1): 1.05-1.13x vs the generic
    # 32^3 tiling.  Unlike the other backends the win comes solely from the
    # GROUP_M L2 swizzle on the small 32x32 tile — larger tiles are 2.9-8.3x
    # SLOWER (occupancy collapse), num_stages is a no-op (MUSA's Triton
    # backend does not implement software pipelining), and num_warps=4 is
    # already optimal (nw=8 is 1.25x slower).  So the tuned config keeps the
    # generic 32^3 tile geometry and only adds the GROUP_M swizzle.
    # Extra shapes also use 32x32 to avoid the occupancy collapse.
    "musa": {**_aishell_tuned(32, 32, 32, 8, 4, 0),
             **_single_tile_extra(32, 32, 32, 8, 4, 0)},
}


# Backends where the shape-specialized grouped variants may be dispatched.
# Extend this set only together with the per-backend tuned entries in
# MATMUL_NT_T_TUNED_CONFIGS above.
MATMUL_NT_T_SPECIALIZED_BACKENDS = {"cuda", "mlu", "ppu", "npu", "hip", "musa"}


def _detect_triton_backend() -> str:
    """Best-effort backend detection at import time.

    NPU is detected via torch_npu (already imported above for
    _NPU_TRANSPOSED_DOT), Hygon/DCU via torch.version.hip, MUSA and MLU via
    their vendor torch plugins, PPU via the PPU_SDK marker used by
    compile_all.sh (its triton fork rides the cuda backend, so it cannot be
    told apart from NVIDIA by torch alone).  Everything else defaults to
    cuda, which is also the conservative fallback the specialized set
    covers.
    """
    import os as _os
    if _NPU_TRANSPOSED_DOT:
        return "npu"
    if getattr(getattr(torch, "version", None), "hip", None):
        return "hip"
    try:
        import torch_musa  # noqa: F401
        return "musa"
    except ImportError:
        pass
    try:
        import torch_mlu  # noqa: F401
        return "mlu"
    except ImportError:
        pass
    if _os.environ.get("PPU_SDK") or Path("/usr/local/PPU_SDK").exists():
        return "ppu"
    return "cuda"


_MATMUL_NT_T_BACKEND = _detect_triton_backend()


def matmul_nt_t_select_config(M: int, N: int, K: int):
    """Return the tuned config dict for this GEMM, or None to use the
    generic 32x32x32 2D-grid kernel.

    Specialized variants are tile-geometry and tile-order choices for the
    batched decode shapes; the kernel body and reduction policy are
    identical, so any M with a matching (N, K) stays numerically valid.
    Small-M callers fall back to the generic tiling, which is cheaper for
    skinny outputs.  Backends without tuned evidence (see
    MATMUL_NT_T_SPECIALIZED_BACKENDS) always take the generic path.
    """
    if _MATMUL_NT_T_BACKEND not in MATMUL_NT_T_SPECIALIZED_BACKENDS:
        return None
    cfg = MATMUL_NT_T_TUNED_CONFIGS.get(_MATMUL_NT_T_BACKEND, {}).get((N, K))
    if cfg is None or M < cfg["BLOCK_M"]:
        return None
    return cfg


def matmul_nt_t(
    A, B, C,
    M: int,
    N: int,
    K: int,
    lda: int = None,
    ldb: int = None,
    ldc: int = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    BLOCK_M: int = 32,
    BLOCK_N: int = 32,
    BLOCK_K: int = 32,
    num_warps: int = None,
    num_stages: int = None,
):
    if lda is None:
        lda = A.stride(0)
    if ldb is None:
        ldb = B.stride(0)
    if ldc is None:
        ldc = C.stride(0)
    tuned = None
    if BLOCK_M == 32 and BLOCK_N == 32 and BLOCK_K == 32:
        # No explicit tiling requested: consult the shape-specialized table
        # before falling back to the generic 32x32x32 config.
        tuned = matmul_nt_t_select_config(M, N, K)
    if tuned is not None:
        grid = (((M + tuned["BLOCK_M"] - 1) // tuned["BLOCK_M"])
                * ((N + tuned["BLOCK_N"] - 1) // tuned["BLOCK_N"]),)
        launch_kwargs = {
            "BLOCK_M": tuned["BLOCK_M"], "BLOCK_N": tuned["BLOCK_N"],
            "BLOCK_K": tuned["BLOCK_K"], "GROUP_M": tuned["GROUP_M"],
        }
        if num_warps is not None:
            launch_kwargs["num_warps"] = num_warps
        else:
            launch_kwargs["num_warps"] = tuned["num_warps"]
        if num_stages is not None:
            launch_kwargs["num_stages"] = num_stages
        else:
            launch_kwargs["num_stages"] = tuned["num_stages"]
        matmul_nt_t_grouped_kernel[grid](
            A, B, C,
            M, N, K,
            lda, ldb, ldc,
            alpha, beta,
            **launch_kwargs,
        )
        return
    grid = ((M + BLOCK_M - 1) // BLOCK_M, (N + BLOCK_N - 1) // BLOCK_N)
    launch_kwargs = {
        "BLOCK_M": BLOCK_M, "BLOCK_N": BLOCK_N, "BLOCK_K": BLOCK_K,
    }
    if num_warps is not None:
        launch_kwargs["num_warps"] = num_warps
    if num_stages is not None:
        launch_kwargs["num_stages"] = num_stages
    matmul_nt_t_kernel[grid](
        A, B, C,
        M, N, K,
        lda, ldb, ldc,
        alpha, beta,
        **launch_kwargs,
    )


# ---------------------------------------------------------------------------
# matmul_t_nt_kernel
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["M", "N", "K", "lda", "ldb", "ldc", "alpha", "beta"])
def matmul_t_nt_kernel(
    A_ptr,      # const float* A [K, lda]  (logical A^T in matmul)
    B_ptr,      # const float* B [K, ldb]
    C_ptr,      # float* C [M, ldc]
    M, N, K,    # ints
    lda, ldb, ldc,
    alpha, beta,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    # A is physically [K,M], but load it as the logical [M,K] tile so both
    # operands have the same non-transposed [M,K] x [K,N] dot layout used by
    # matmul_nt_t_kernel above.
    #
    # On Ascend NPU, use ``tl.dot(tl.trans(a), b)`` (the r11 pattern) instead
    # of ``tl.dot(a, b)`` — same TBE compiler limitation as matmul_nt_t_kernel.
    # A is loaded as [BLOCK_K, BLOCK_M] (the r11 layout) and transposed inside
    # tl.dot so the shapes are [M,K] @ [K,N] as required.
    if _NPU_TRANSPOSED_DOT:
        for k_start in range(0, K, BLOCK_K):
            k = k_start + tl.arange(0, BLOCK_K)
            a = tl.load(A_ptr + k[:, None] * lda + offs_m[None, :],
                        mask=(k[:, None] < K) & (offs_m[None, :] < M), other=0.0)
            b = tl.load(B_ptr + k[:, None] * ldb + offs_n[None, :],
                        mask=(k[:, None] < K) & (offs_n[None, :] < N), other=0.0)
            acc += tl.dot(tl.trans(a), b, input_precision="ieee")
    else:
        for k_start in range(0, K, BLOCK_K):
            k = k_start + tl.arange(0, BLOCK_K)
            a = tl.load(A_ptr + k[None, :] * lda + offs_m[:, None],
                        mask=(k[None, :] < K) & (offs_m[:, None] < M), other=0.0)
            b = tl.load(B_ptr + k[:, None] * ldb + offs_n[None, :],
                        mask=(k[:, None] < K) & (offs_n[None, :] < N), other=0.0)
            acc += tl.dot(a, b, input_precision="ieee")

    c_ptrs = C_ptr + offs_m[:, None] * ldc + offs_n[None, :]
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    c_old = tl.load(c_ptrs, mask=c_mask, other=0.0)
    tl.store(c_ptrs, alpha * acc + beta * c_old, mask=c_mask)


def matmul_t_nt(
    A, B, C,
    M: int,
    N: int,
    K: int,
    lda: int = None,
    ldb: int = None,
    ldc: int = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    BLOCK_M: int = 32,
    BLOCK_N: int = 32,
    BLOCK_K: int = 32,
):
    if lda is None:
        lda = A.stride(0)
    if ldb is None:
        ldb = B.stride(0)
    if ldc is None:
        ldc = C.stride(0)
    grid = ((M + BLOCK_M - 1) // BLOCK_M, (N + BLOCK_N - 1) // BLOCK_N)
    matmul_t_nt_kernel[grid](
        A, B, C,
        M, N, K,
        lda, ldb, ldc,
        alpha, beta,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
    )


# ---------------------------------------------------------------------------
# matvec_t_kernel
# ---------------------------------------------------------------------------

@kaldi_jit(do_not_specialize=["rows", "cols", "lda", "alpha", "beta"])
def matvec_t_kernel(
    A_ptr,      # const float* A [rows, lda]
    x_ptr,      # const float* x [rows]
    y_ptr,      # float* y [cols]
    rows, cols, lda,
    alpha, beta,
    BLOCK_COL: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_col = pid * BLOCK_COL + tl.arange(0, BLOCK_COL)
    col_mask = offs_col < cols
    acc = tl.zeros([BLOCK_COL], dtype=tl.float32)

    for r_start in range(0, rows, BLOCK_ROW):
        offs_row = r_start + tl.arange(0, BLOCK_ROW)
        row_mask = offs_row < rows
        x = tl.load(x_ptr + offs_row, mask=row_mask, other=0.0)
        a_ptrs = A_ptr + offs_row[:, None] * lda + offs_col[None, :]
        a = tl.load(a_ptrs, mask=row_mask[:, None] & col_mask[None, :], other=0.0)
        acc += tl.sum(a * x[:, None], axis=0)

    y_old = tl.load(y_ptr + offs_col, mask=col_mask, other=0.0)
    tl.store(y_ptr + offs_col, alpha * acc + beta * y_old, mask=col_mask)


def matvec_t(
    A, x, y,
    rows: int,
    cols: int,
    lda: int = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    BLOCK_COL: int = 64,
    BLOCK_ROW: int = 32,
):
    if lda is None:
        lda = A.stride(0)
    grid = ((cols + BLOCK_COL - 1) // BLOCK_COL,)
    matvec_t_kernel[grid](
        A, x, y,
        rows, cols, lda,
        alpha, beta,
        BLOCK_COL=BLOCK_COL, BLOCK_ROW=BLOCK_ROW,
    )


# ---------------------------------------------------------------------------
# get_matrix_sum_double_buffer_kernel
# ---------------------------------------------------------------------------
#
# The original CUDA kernel computes a scaled sum of all matrix elements and
# writes it into retval[b] via atomicAdd.  It also zeroes retval[(b+1)%2]
# to avoid a separate cudaMemset before the next invocation (double-buffer).
#
# The Triton version uses a 2D grid (one program per BLOCK_ROW×BLOCK_COL tile)
# and mirrors the original dim3(GPU_WARP_SIZE, GPU_MAX_WARPS_PER_BLOCK) layout:
#   BLOCK_COL = GPU_WARP_SIZE        = 32
#   BLOCK_ROW = GPU_MAX_WARPS_PER_BLOCK = 4

@kaldi_jit(do_not_specialize=["b", "num_rows", "num_cols", "lda", "scale"])
def get_matrix_sum_double_buffer_kernel(
    A_ptr,       # float* A [num_rows, lda]
    retval_ptr,  # float* retval [2]  — double buffer
    b,           # int: active buffer index (0 or 1)
    num_rows,    # int
    num_cols,    # int
    lda,         # int: row stride of A
    scale,       # float: multiply sum by this factor before accumulating
    BLOCK_ROW: tl.constexpr,
    BLOCK_COL: tl.constexpr,
):
    """
    Computes scaled sum of all A elements, atomically adds into retval[b],
    and writes 0.0 to retval[1-b] (idempotent across all programs).
    Mirrors online-ivector-feature-cuda-kernels.cu:143.
    Grid: ((num_rows+BLOCK_ROW-1)//BLOCK_ROW, (num_cols+BLOCK_COL-1)//BLOCK_COL)
    """
    pid_row = tl.program_id(0)
    pid_col = tl.program_id(1)

    row_offs = pid_row * BLOCK_ROW + tl.arange(0, BLOCK_ROW)
    col_offs = pid_col * BLOCK_COL + tl.arange(0, BLOCK_COL)

    mask = (row_offs[:, None] < num_rows) & (col_offs[None, :] < num_cols)
    a_offs = row_offs[:, None] * lda + col_offs[None, :]
    vals = tl.load(A_ptr + a_offs, mask=mask, other=0.0)

    local_sum = tl.sum(vals)
    tl.atomic_add(retval_ptr + b, local_sum * scale)

    # Zero out the "next" buffer entry (same as CUDA kernel; all programs do
    # this idempotently so there is no write-write hazard)
    tl.store(retval_ptr + (1 - b), 0.0)


def get_matrix_sum_double_buffer(
    A,          # [num_rows, lda] float32 cuda
    retval,     # [2] float32 cuda (double buffer)
    b: int,     # active buffer index (0 or 1)
    num_rows: int,
    num_cols: int,
    lda: int = None,
    scale: float = 1.0,
    BLOCK_ROW: int = 4,
    BLOCK_COL: int = 32,
):
    if lda is None:
        lda = A.stride(0)
    grid = (
        (num_rows + BLOCK_ROW - 1) // BLOCK_ROW,
        (num_cols + BLOCK_COL - 1) // BLOCK_COL,
    )
    get_matrix_sum_double_buffer_kernel[grid](
        A, retval, b, num_rows, num_cols, lda, scale,
        BLOCK_ROW=BLOCK_ROW, BLOCK_COL=BLOCK_COL,
    )


# ---------------------------------------------------------------------------
# update_linear_and_quadratic_terms_kernel
# ---------------------------------------------------------------------------
#
# The original CUDA kernel uses <<<1, 1024>>> (single block, 1024 threads).
# It reads *cur_tot_weight, computes a prior scale change from old/new frame
# counts and max_count, updates the diagonal of a packed symmetric quadratic
# matrix, and updates linear[0].
#
# The Triton version uses grid=(1,) (single program) with a tiled loop over
# the diagonal.  This preserves the "single writer for linear[0]" property
# without needing cross-program synchronisation.

@kaldi_jit(do_not_specialize=["n", "old_num_frames", "prior_offset", "max_count"])
def update_linear_and_quadratic_terms_kernel(
    n,                   # int: ivector_dim (number of diagonal elements)
    old_num_frames,      # float: num_frames before this chunk
    prior_offset,        # float: prior_offset_ field
    cur_tot_weight_ptr,  # float*: pointer to a single float (tot_post[b])
    max_count,           # int: info_.max_count (0 means no cap)
    quadratic_ptr,       # float*: packed symmetric matrix (lower-triangular)
    linear_ptr,          # float*: linear term vector
    BLOCK: tl.constexpr,
):
    """
    Updates diagonal of packed symmetric quadratic matrix and linear[0].
    Single-program kernel (grid = (1,)) matching the original <<<1, 1024>>>.
    Mirrors online-ivector-feature-cuda-kernels.cu:190.

    Diagonal index formula (packed lower-triangular):
      diag_idx[i] = ((i+1)*(i+2)/2) - 1
    """
    cur_weight = tl.load(cur_tot_weight_ptr)
    new_num_frames = old_num_frames + cur_weight

    # Compute prior_scale_change.
    # When max_count == 0: result is 1.0 (no cap applied).
    # When max_count != 0: 1.0 + (new_prior_scale - old_prior_scale).
    safe_mc = tl.where(max_count == 0, 1, max_count)
    mc_f = tl.cast(safe_mc, tl.float32)
    old_prior_scale = tl.maximum(tl.cast(old_num_frames, tl.float32), mc_f) / mc_f
    new_prior_scale = tl.maximum(tl.cast(new_num_frames, tl.float32), mc_f) / mc_f
    extra = new_prior_scale - old_prior_scale
    prior_scale_change = 1.0 + tl.where(max_count == 0, 0.0, extra)

    # Update diagonal: quadratic[((i+1)*(i+2)/2) - 1] += prior_scale_change
    for start in range(0, n, BLOCK):
        i_offs = start + tl.arange(0, BLOCK)
        mask = i_offs < n
        diag_idx = ((i_offs + 1) * (i_offs + 2) // 2) - 1
        old_q = tl.load(quadratic_ptr + diag_idx, mask=mask, other=0.0)
        tl.store(quadratic_ptr + diag_idx, old_q + prior_scale_change, mask=mask)

    # Update linear[0] — safe: single program, no race condition
    old_lin = tl.load(linear_ptr)
    tl.store(linear_ptr, old_lin + prior_offset * prior_scale_change)


def update_linear_and_quadratic_terms(
    n: int,
    old_num_frames: float,
    prior_offset: float,
    cur_tot_weight,     # float32 cuda scalar tensor (pointer to single float)
    max_count: int,
    quadratic,          # float32 cuda packed SP matrix
    linear,             # float32 cuda linear term vector
    BLOCK: int = 256,
):
    update_linear_and_quadratic_terms_kernel[(1,)](
        n, old_num_frames, prior_offset,
        cur_tot_weight,
        max_count,
        quadratic, linear,
        BLOCK=BLOCK,
    )


def _as_tensor(x):
    if hasattr(x, "tensor") and callable(getattr(x, "tensor")):
        return x.tensor()
    return x


def square_matrix_npu(out, feats, num_rows: int, num_cols: int):
    out_t = _as_tensor(out)
    feats_t = _as_tensor(feats)
    out_t[:num_rows, :num_cols].copy_(feats_t[:num_rows, :num_cols] ** 2)
    return out


def batched_gemv_reduce_npu(out, A, x, batch_size: int, in_dim: int, out_dim: int):
    out_t = _as_tensor(out)
    A_t = _as_tensor(A)
    x_t = _as_tensor(x)
    y = torch.bmm(
        A_t[:batch_size, :in_dim, :out_dim].transpose(1, 2),
        x_t[:batch_size, :in_dim].unsqueeze(2),
    ).squeeze(2)
    out_t[:out_dim].copy_(y.sum(dim=0))
    return out


def splice_features_npu(out, feats, num_frames: int, feat_dim: int, left: int, right: int):
    out_t = _as_tensor(out)
    feats_t = _as_tensor(feats)
    for t in range(num_frames):
        idx = 0
        for offset in range(-left, right + 1):
            src_t = max(0, min(num_frames - 1, t + offset))
            out_t[t, idx: idx + feat_dim] = feats_t[src_t, :feat_dim]
            idx += feat_dim
    return out
