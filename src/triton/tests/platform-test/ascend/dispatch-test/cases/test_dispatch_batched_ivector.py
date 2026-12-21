#!/usr/bin/env python3
"""Dispatch-test case: batched_ivector via the 3-layer npu_rt .so.

Loads generated/cudafeat/triton_batched_ivector.so (pure C-ABI, CANN rt;
built by aot/ascend/compile_npu_rt.py) through the shared triton_aot_loader
and validates every ABI function against the JIT launcher on identical
fixtures (A/B).  compute_linear_term accumulates with atomic_add, so it is
compared with tolerance instead of bit-exactness.

The .so launches on the caller's stream; torch.npu.synchronize() before each
call closes the ordering window against pending torch-side writes.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

ROOT = Path(__file__).resolve().parents[7]
TRITON_ROOT = ROOT / "src" / "triton"
sys.path.insert(0, str(TRITON_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kernels.cudafeat.batched_ivector import (  # noqa: E402
    batched_square_matrix_kernel_f32,
    batched_zero_invalid_posteriors_kernel_f32,
    batched_splice_features_kernel_f32,
    batched_shift_feats_kernel_f32,
    batched_stash_feats_kernel_f32,
    batched_update_linear_quadratic_kernel_f32,
    batched_compute_linear_term_kernel_f32,
    batched_convert_sp_to_dense_kernel_f32,
    batched_sum_posteriors_kernel_f32,
    batched_initialize_channels_kernel_f32,
    batched_apply_and_update_stash_kernel_f32,
)

from triton_aot_loader import load_triton_module  # noqa: E402

GENERATED = TRITON_ROOT / "generated" / "cudafeat"
MANIFEST_PATH = GENERATED / "triton_batched_ivector_npu_rt.json"
COMPILE_SCRIPT = TRITON_ROOT / "aot" / "ascend" / "compile_npu_rt.py"
COMPILE_ARGS = ["--only", "batched_ivector"]
EXPECTED_SYMBOLS = [
    "triton_batched_square_matrix_f32",
    "triton_batched_zero_invalid_posteriors_f32",
    "triton_batched_splice_features_f32",
    "triton_batched_shift_feats_f32",
    "triton_batched_stash_feats_f32",
    "triton_batched_update_linear_quadratic_f32",
    "triton_batched_compute_linear_term_f32",
    "triton_batched_convert_sp_to_dense_f32",
    "triton_batched_sum_posteriors_f32",
    "triton_batched_initialize_channels_f32",
    "triton_batched_apply_and_update_stash_f32",
]

DEVICE = "npu"
PASS = 0
FAIL = 0


def _check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}: {detail}")


def _ensure_module():
    if not MANIFEST_PATH.exists() or not (GENERATED / "triton_batched_ivector.so").exists():
        proc = subprocess.run(
            [sys.executable, str(COMPILE_SCRIPT), *COMPILE_ARGS],
            cwd=str(ROOT), capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr or proc.stdout or f"compile failed: {proc.returncode}")
    payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if payload.get("module") != "batched_ivector":
        raise RuntimeError(f"manifest module mismatch: {payload.get('module')!r}")
    return payload


def _ivector_lanes(num_lanes, chunk_frames, num_chunk_samples=256):
    # Channel field (offset 0) must be distinct per lane: channel-indexed
    # stash buffers are written per (frame, lane) program, and two lanes
    # sharing a channel would produce overlapping concurrent stores — a
    # data race whose outcome is undefined on Ascend (writes get dropped
    # nondeterministically).  Kaldi semantics map each lane to its own
    # channel stash, so distinct channels is the realistic configuration.
    flat = []
    for lane in range(num_lanes):
        flat.extend([lane, num_chunk_samples, 0, chunk_frames, 0, 0, 0])
    return torch.tensor(flat, dtype=torch.int32, device=DEVICE)


def _call(mod, sym, *vals):
    torch.npu.synchronize()
    getattr(mod, sym)(*vals)
    torch.npu.synchronize()


def _same(a, b):
    return torch.equal(a, b)


def main() -> int:
    _ensure_module()
    mod = load_triton_module("triton_batched_ivector", subdir="cudafeat")

    # symbol presence
    import ctypes
    lib = ctypes.CDLL(str(GENERATED / "triton_batched_ivector.so"))
    missing = [s for s in EXPECTED_SYMBOLS if not hasattr(lib, s)]
    _check("abi_symbols", not missing, f"missing={missing}")

    torch.manual_seed(97)

    # --- square_matrix ---
    chunk_frames, num_cols, num_lanes = 8, 16, 2
    ldf, stridef, lds, strides = num_cols, chunk_frames * num_cols, num_cols, chunk_frames * num_cols
    feats = torch.randn(num_lanes * stridef, device=DEVICE)
    sq_j, sq_s = torch.zeros_like(feats), torch.zeros_like(feats)
    batched_square_matrix_kernel_f32[((chunk_frames + 31) // 32, (num_cols + 31) // 32, num_lanes)](
        feats, ldf, stridef, sq_j, lds, strides, chunk_frames, num_cols, num_lanes,
        BLOCK_M=32, BLOCK_N=32)
    _call(mod, "triton_batched_square_matrix_f32",
          feats.data_ptr(), ldf, stridef, sq_s.data_ptr(), lds, strides,
          chunk_frames, num_cols, num_lanes, 0)
    _check("square_matrix", _same(sq_j, sq_s))

    # --- zero_invalid_posteriors (deterministic after the row-loop fix) ---
    chunk_size, num_gauss, right, num_lanes = 16, 8, 2, 2
    ldp, stridep = num_gauss, chunk_size * num_gauss
    lanes = _ivector_lanes(num_lanes, chunk_frames=chunk_size)
    post = torch.rand(num_lanes * stridep, device=DEVICE)
    p_j, p_s = post.clone(), post.clone()
    batched_zero_invalid_posteriors_kernel_f32[((num_gauss + 31) // 32, (chunk_size + 31) // 32, num_lanes)](
        lanes, p_j, ldp, stridep, chunk_size, num_gauss, right, num_lanes,
        BLOCK_M=32, BLOCK_N=32)
    _call(mod, "triton_batched_zero_invalid_posteriors_f32",
          lanes.data_ptr(), p_s.data_ptr(), ldp, stridep, chunk_size,
          num_gauss, right, num_lanes, 0)
    _check("zero_invalid_posteriors", _same(p_j, p_s))

    # --- splice_features ---
    chunk_size, feat_dim, left, right, num_lanes = 16, 16, 2, 2, 2
    ldi, stridei = feat_dim, chunk_size * feat_dim
    ldst, stridest = feat_dim, 4 * feat_dim
    ldo = (left + right + 1) * feat_dim
    strideo = chunk_size * ldo
    lanes = _ivector_lanes(num_lanes, chunk_frames=chunk_size)
    feats_in = torch.randn(num_lanes * stridei, device=DEVICE)
    feats_stash = torch.randn(2 * stridest, device=DEVICE)
    out_j = torch.zeros(num_lanes * strideo, device=DEVICE)
    out_s = torch.zeros(num_lanes * strideo, device=DEVICE)
    batched_splice_features_kernel_f32[(chunk_size, num_lanes)](
        lanes, feats_in, ldi, stridei, feats_stash, ldst, stridest, out_j,
        ldo, strideo, chunk_size, feat_dim, left, right, num_lanes, BLOCK_C=32)
    _call(mod, "triton_batched_splice_features_f32",
          lanes.data_ptr(), feats_in.data_ptr(), ldi, stridei,
          feats_stash.data_ptr(), ldst, stridest, out_s.data_ptr(), ldo,
          strideo, chunk_size, feat_dim, left, right, num_lanes, 0)
    _check("splice_features", _same(out_j, out_s))

    # --- shift_feats ---
    ssize, feat_dim, chunk_size, num_lanes = 4, 16, 16, 2
    lds, strides = feat_dim, ssize * feat_dim
    lanes = _ivector_lanes(num_lanes, chunk_frames=chunk_size)
    stash = torch.randn(2 * strides, device=DEVICE)
    st_j, st_s = stash.clone(), stash.clone()
    src_j, src_s = stash.clone(), stash.clone()
    batched_shift_feats_kernel_f32[(num_lanes, ssize)](
        lanes, src_j, lds, strides, st_j, ssize, lds, strides, chunk_size,
        feat_dim, num_lanes, BLOCK_C=32)
    _call(mod, "triton_batched_shift_feats_f32",
          lanes.data_ptr(), src_s.data_ptr(), lds, strides, st_s.data_ptr(),
          ssize, lds, strides, chunk_size, feat_dim, num_lanes, 0)
    _check("shift_feats", _same(st_j, st_s))

    # --- stash_feats ---
    lanes = _ivector_lanes(num_lanes, chunk_frames=chunk_size)
    feats = torch.randn(num_lanes * stridef, device=DEVICE)
    st_j = torch.zeros(2 * strides, device=DEVICE)
    st_s = torch.zeros(2 * strides, device=DEVICE)
    batched_stash_feats_kernel_f32[(ssize, num_lanes)](
        lanes, feats, ldf, stridef, st_j, ssize, lds, strides, chunk_size,
        feat_dim, num_lanes, BLOCK_C=32)
    _call(mod, "triton_batched_stash_feats_f32",
          lanes.data_ptr(), feats.data_ptr(), ldf, stridef, st_s.data_ptr(),
          ssize, lds, strides, chunk_size, feat_dim, num_lanes, 0)
    _check("stash_feats", _same(st_j, st_s))

    # --- update_linear_quadratic ---
    ivector_dim, num_lanes = 128, 2
    ldq, strideq, stridel = ivector_dim, ivector_dim * ivector_dim, ivector_dim
    lanes = _ivector_lanes(num_lanes, chunk_frames=16)
    quad = torch.randn(num_lanes * strideq, device=DEVICE)
    lin = torch.randn(num_lanes * stridel, device=DEVICE)
    q_j, q_s = quad.clone(), quad.clone()
    l_j, l_s = lin.clone(), lin.clone()
    batched_update_linear_quadratic_kernel_f32[(num_lanes,)](
        lanes, q_j, ldq, strideq, l_j, stridel, ivector_dim, 1.0, 1.0, 0,
        num_lanes, BLOCK_D=128)
    _call(mod, "triton_batched_update_linear_quadratic_f32",
          lanes.data_ptr(), q_s.data_ptr(), ldq, strideq, l_s.data_ptr(),
          stridel, ivector_dim, 1.0, 1.0, 0, num_lanes, 0)
    _check("update_linear_quadratic", _same(q_j, q_s) and _same(l_j, l_s))

    # --- compute_linear_term (atomic_add: tolerance, not bit-exact) ---
    num_gauss, feat_dim, ivector_dim, num_lanes = 8, 16, 128, 2
    lds, ldx, stridex, stridel = ivector_dim, feat_dim, num_gauss * feat_dim, ivector_dim
    sigma = torch.randn(num_gauss * feat_dim * lds, device=DEVICE)
    X = torch.randn(num_lanes * stridex, device=DEVICE)
    lin_j = torch.zeros(num_lanes * stridel, device=DEVICE)
    lin_s = torch.zeros(num_lanes * stridel, device=DEVICE)
    batched_compute_linear_term_kernel_f32[(num_gauss,)](
        sigma, lds, X, ldx, stridex, lin_j, stridel, num_gauss, feat_dim,
        ivector_dim, num_lanes, BLOCK_C=128, BLOCK_R=16)
    _call(mod, "triton_batched_compute_linear_term_f32",
          sigma.data_ptr(), lds, X.data_ptr(), ldx, stridex, lin_s.data_ptr(),
          stridel, num_gauss, feat_dim, ivector_dim, num_lanes, 0)
    _check("compute_linear_term",
           torch.allclose(lin_j, lin_s, rtol=1e-5, atol=1e-6))

    # --- convert_sp_to_dense ---
    n, num_lanes = 32, 2
    strides_sp, lda, stridea = n * (n + 1) // 2, n, n * n
    lanes = _ivector_lanes(num_lanes, chunk_frames=16)
    A_sp = torch.randn(num_lanes * strides_sp, device=DEVICE)
    A_j = torch.zeros(num_lanes * stridea, device=DEVICE)
    A_s = torch.zeros(num_lanes * stridea, device=DEVICE)
    batched_convert_sp_to_dense_kernel_f32[((n + 31) // 32, (n + 31) // 32, num_lanes)](
        lanes, A_sp, strides_sp, A_j, lda, stridea, n, num_lanes,
        BLOCK_M=32, BLOCK_N=32)
    _call(mod, "triton_batched_convert_sp_to_dense_f32",
          lanes.data_ptr(), A_sp.data_ptr(), strides_sp, A_s.data_ptr(), lda,
          stridea, n, num_lanes, 0)
    _check("convert_sp_to_dense", _same(A_j, A_s))

    # --- sum_posteriors ---
    chunk_size, num_gauss, num_lanes = 16, 8, 2
    ldp, stridep, strideg = num_gauss, chunk_size * num_gauss, num_gauss
    lanes = _ivector_lanes(num_lanes, chunk_frames=chunk_size)
    post = torch.rand(num_lanes * stridep, device=DEVICE)
    g_j = torch.zeros(num_lanes * strideg, device=DEVICE)
    g_s = torch.zeros(num_lanes * strideg, device=DEVICE)
    batched_sum_posteriors_kernel_f32[((num_gauss + 127) // 128, num_lanes)](
        lanes, post, ldp, stridep, g_j, strideg, chunk_size, num_gauss, 1.0,
        num_lanes, BLOCK_N=128)
    _call(mod, "triton_batched_sum_posteriors_f32",
          lanes.data_ptr(), post.data_ptr(), ldp, stridep, g_s.data_ptr(),
          strideg, chunk_size, num_gauss, 1.0, num_lanes, 0)
    _check("sum_posteriors", _same(g_j, g_s))

    # --- initialize_channels ---
    num_gauss, feat_dim, num_lanes = 8, 16, 2
    strideg, ldx, stridex = num_gauss, feat_dim, num_gauss * feat_dim
    lanes = _ivector_lanes(num_lanes, chunk_frames=16)
    g_j = torch.zeros(num_lanes * strideg, device=DEVICE)
    g_s = torch.zeros(num_lanes * strideg, device=DEVICE)
    X_j = torch.zeros(num_lanes * stridex, device=DEVICE)
    X_s = torch.zeros(num_lanes * stridex, device=DEVICE)
    batched_initialize_channels_kernel_f32[(num_lanes,)](
        lanes, g_j, strideg, X_j, ldx, stridex, num_gauss, feat_dim,
        num_lanes, BLOCK_N=32, BLOCK_C=32)
    _call(mod, "triton_batched_initialize_channels_f32",
          lanes.data_ptr(), g_s.data_ptr(), strideg, X_s.data_ptr(), ldx,
          stridex, num_gauss, feat_dim, num_lanes, 0)
    _check("initialize_channels", _same(g_j, g_s) and _same(X_j, X_s))

    # --- apply_and_update_stash ---
    lanes = _ivector_lanes(num_lanes, chunk_frames=16)
    gamma = torch.rand(num_lanes * strideg, device=DEVICE)
    X = torch.randn(num_lanes * stridex, device=DEVICE)
    lds, strides_st = feat_dim, num_gauss * feat_dim
    gam_j, gam_s = gamma.clone(), gamma.clone()
    gs_j = torch.zeros(num_lanes * strideg, device=DEVICE)
    gs_s = torch.zeros(num_lanes * strideg, device=DEVICE)
    X_j, X_s = X.clone(), X.clone()
    Xs_j = torch.zeros(num_lanes * strides_st, device=DEVICE)
    Xs_s = torch.zeros(num_lanes * strides_st, device=DEVICE)
    batched_apply_and_update_stash_kernel_f32[(num_lanes,)](
        lanes, gam_j, gs_j, strideg, X_j, ldx, stridex, Xs_j, lds,
        strides_st, num_gauss, feat_dim, num_lanes, BLOCK_N=32, BLOCK_C=32)
    _call(mod, "triton_batched_apply_and_update_stash_f32",
          lanes.data_ptr(), gam_s.data_ptr(), gs_s.data_ptr(), strideg,
          X_s.data_ptr(), ldx, stridex, Xs_s.data_ptr(), lds, strides_st,
          num_gauss, feat_dim, num_lanes, 0)
    _check("apply_and_update_stash",
           _same(gam_j, gam_s) and _same(gs_j, gs_s) and _same(X_j, X_s)
           and _same(Xs_j, Xs_s))

    print(f"\nResults: {PASS} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    if torch.npu.device_count() == 0:
        print("ERROR: NPU not available.")
        sys.exit(1)
    raise SystemExit(main())
