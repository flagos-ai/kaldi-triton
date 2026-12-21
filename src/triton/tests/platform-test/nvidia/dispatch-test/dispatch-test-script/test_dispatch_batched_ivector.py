#!/usr/bin/env python3
"""
Dispatch integration tests for batched i-vector Triton AOT kernels.

These tests call the C launcher functions from triton_batched_ivector.cc
directly (via ctypes) and validate output against NumPy/PyTorch reference
implementations, using the exact same call convention as the Dispatch layer
in src/cudafeat/feature-online-batched-ivector-cuda.cc.

LaneDesc flat layout (7 × int32 per lane):
  [lane*7+0] = channel
  [lane*7+1] = num_chunk_samples   (unused by most kernels)
  [lane*7+2] = current_sample      (unused by most kernels)
  [lane*7+3] = num_chunk_frames
  [lane*7+4] = current_frame
  [lane*7+5] = last
  [lane*7+6] = first               (unused by most kernels)

Run:
  cd "$KALDI_ROOT"/src/triton
  python tests/dispatch-test/dispatch-test-script/test_dispatch_batched_ivector.py
  pytest tests/dispatch-test/dispatch-test-script/test_dispatch_batched_ivector.py
"""

import ctypes
import sys
from pathlib import Path

import numpy as np
import torch

try:
    import pytest
    HAS_PYTEST = True
except ImportError:
    HAS_PYTEST = False

ROOT      = Path(__file__).parents[5]
GENERATED = ROOT / "generated" / "cudafeat"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parents[1]))
from aot_loader import compile_so, load_lib as _load_lib

CC_PATH = ROOT / "generated/cudafeat/triton_batched_ivector.cc"

DEVICE = "cuda"
ATOL   = 1e-4
RTOL   = 0.0

PASS     = 0
FAIL     = 0
FAILURES = []

LIB = _load_lib(compile_so(CC_PATH))


def skip_no_cuda():
    if not torch.cuda.is_available():
        if HAS_PYTEST:
            pytest.skip("CUDA not available")
        else:
            print("SKIP: CUDA not available")
            sys.exit(0)


def load_lib():
    return LIB


def ptr(t):
    """Return ctypes void* from a CUDA tensor."""
    return ctypes.c_void_p(t.data_ptr())


def null():
    return ctypes.c_void_p(0)


def make_lanes(lanes_list):
    """Build flat int32 lanes tensor from list of dicts."""
    flat = []
    for ld in lanes_list:
        flat += [
            ld.get("channel", 0),
            ld.get("num_chunk_samples", 0),
            ld.get("current_sample", 0),
            ld.get("num_chunk_frames", 0),
            ld.get("current_frame", 0),
            ld.get("last", 0),
            ld.get("first", 0),
        ]
    return torch.tensor(flat, dtype=torch.int32, device=DEVICE)


def check(name, got, ref, atol=ATOL, rtol=RTOL):
    global PASS, FAIL, FAILURES
    got_np = got.cpu().float().numpy() if isinstance(got, torch.Tensor) else np.array(got)
    ref_np = ref.cpu().float().numpy() if isinstance(ref, torch.Tensor) else np.array(ref)
    max_diff = float(np.abs(got_np - ref_np).max())
    ok = bool(np.allclose(got_np, ref_np, atol=atol, rtol=rtol))
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name}  max_diff={max_diff:.2e}  atol={atol:.2e}")
    if ok:
        PASS += 1
    else:
        FAIL += 1
        FAILURES.append(name)
    return ok


# ---------------------------------------------------------------------------
# triton_batched_square_matrix_f32
# ---------------------------------------------------------------------------

class TestDispatchBatchedSquareMatrix:
    """Dispatch integration: triton_batched_square_matrix_f32."""

    def test_single_lane(self):
        """Single lane, element-wise square."""
        skip_no_cuda()
        torch.manual_seed(101)
        lib = load_lib()
        chunk_frames = 8
        num_cols     = 16
        num_lanes    = 1
        ldf          = num_cols
        stridef      = chunk_frames * ldf

        feats = torch.randn(num_lanes * chunk_frames, num_cols, device=DEVICE)
        out   = torch.zeros_like(feats)

        lib.triton_batched_square_matrix_f32(
            ptr(feats), ctypes.c_int(ldf), ctypes.c_int(stridef),
            ptr(out),   ctypes.c_int(ldf), ctypes.c_int(stridef),
            ctypes.c_int(chunk_frames), ctypes.c_int(num_cols),
            ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        ref = feats ** 2
        assert check("square_matrix single lane", out, ref), "square_matrix single lane mismatch"

    def test_multi_lane(self):
        """Three lanes, verify each independently."""
        skip_no_cuda()
        torch.manual_seed(102)
        lib = load_lib()
        chunk_frames = 10
        num_cols     = 12
        num_lanes    = 3
        ldf          = num_cols
        stridef      = chunk_frames * ldf

        feats = torch.randn(num_lanes * chunk_frames, num_cols, device=DEVICE)
        out   = torch.zeros_like(feats)

        lib.triton_batched_square_matrix_f32(
            ptr(feats), ctypes.c_int(ldf), ctypes.c_int(stridef),
            ptr(out),   ctypes.c_int(ldf), ctypes.c_int(stridef),
            ctypes.c_int(chunk_frames), ctypes.c_int(num_cols),
            ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        ref = feats ** 2
        assert check("square_matrix multi-lane", out, ref), "square_matrix multi-lane mismatch"

    def test_in_place(self):
        """In-place squaring (src == dst, as used in ComputePosteriors)."""
        skip_no_cuda()
        torch.manual_seed(103)
        lib = load_lib()
        chunk_frames = 6
        num_cols     = 8
        num_lanes    = 2
        ldf          = num_cols
        stridef      = chunk_frames * ldf

        feats = torch.randn(num_lanes * chunk_frames, num_cols, device=DEVICE)
        ref   = feats ** 2

        lib.triton_batched_square_matrix_f32(
            ptr(feats), ctypes.c_int(ldf), ctypes.c_int(stridef),
            ptr(feats), ctypes.c_int(ldf), ctypes.c_int(stridef),
            ctypes.c_int(chunk_frames), ctypes.c_int(num_cols),
            ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        assert check("square_matrix in-place", feats, ref), "square_matrix in-place mismatch"

    def test_large(self):
        """Larger dimensions."""
        skip_no_cuda()
        torch.manual_seed(104)
        lib = load_lib()
        chunk_frames = 50
        num_cols     = 100
        num_lanes    = 4
        ldf          = num_cols
        stridef      = chunk_frames * ldf

        feats = torch.randn(num_lanes * chunk_frames, num_cols, device=DEVICE)
        out   = torch.zeros_like(feats)

        lib.triton_batched_square_matrix_f32(
            ptr(feats), ctypes.c_int(ldf), ctypes.c_int(stridef),
            ptr(out),   ctypes.c_int(ldf), ctypes.c_int(stridef),
            ctypes.c_int(chunk_frames), ctypes.c_int(num_cols),
            ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        ref = feats ** 2
        assert check("square_matrix large", out, ref), "square_matrix large mismatch"


# ---------------------------------------------------------------------------
# triton_batched_zero_invalid_posteriors_f32
# ---------------------------------------------------------------------------

class TestDispatchBatchedZeroInvalidPosteriors:
    """Dispatch integration: triton_batched_zero_invalid_posteriors_f32."""

    def _ref_zero_invalid(self, posteriors_np, lane_cfg, chunk_size, num_gauss, right):
        """NumPy reference: zero posteriors at invalid (global_frame < 0 or >= num_computed)."""
        num_chunk_frames = lane_cfg["num_chunk_frames"]
        current_frame    = lane_cfg["current_frame"]
        last             = lane_cfg.get("last", 0)
        num_computed = current_frame + num_chunk_frames
        if last == 0:
            num_computed -= right
        out = posteriors_np.copy()
        for row in range(chunk_size):
            global_frame = current_frame + row - right
            invalid = (global_frame < 0) or (global_frame >= num_computed)
            if invalid:
                out[row, :] = 0.0
        return out

    def test_basic(self):
        """Basic: some rows should be zeroed by right-context padding."""
        skip_no_cuda()
        torch.manual_seed(201)
        lib = load_lib()
        chunk_size = 8
        num_gauss  = 10
        right      = 2
        num_lanes  = 1
        ldp        = num_gauss
        stridep    = chunk_size * ldp

        lane_cfg  = {"channel": 0, "num_chunk_frames": chunk_size, "current_frame": 0, "last": 0}
        lanes     = make_lanes([lane_cfg])
        posteriors = torch.ones(num_lanes * chunk_size, num_gauss, device=DEVICE)

        lib.triton_batched_zero_invalid_posteriors_f32(
            ptr(lanes),
            ptr(posteriors), ctypes.c_int(ldp), ctypes.c_int(stridep),
            ctypes.c_int(chunk_size), ctypes.c_int(num_gauss),
            ctypes.c_int(right), ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        ref_np = self._ref_zero_invalid(
            posteriors.cpu().numpy().reshape(chunk_size, num_gauss),
            lane_cfg, chunk_size, num_gauss, right)
        ref = torch.from_numpy(ref_np).to(DEVICE)
        assert check("zero_invalid basic", posteriors, ref), "zero_invalid basic mismatch"

    def test_last_chunk(self):
        """Last chunk (last=1): no right-context offset."""
        skip_no_cuda()
        torch.manual_seed(202)
        lib = load_lib()
        chunk_size = 8
        num_gauss  = 6
        right      = 2
        num_lanes  = 1
        ldp        = num_gauss
        stridep    = chunk_size * ldp

        lane_cfg  = {"channel": 0, "num_chunk_frames": chunk_size, "current_frame": 0, "last": 1}
        lanes     = make_lanes([lane_cfg])
        posteriors = torch.ones(num_lanes * chunk_size, num_gauss, device=DEVICE)

        lib.triton_batched_zero_invalid_posteriors_f32(
            ptr(lanes),
            ptr(posteriors), ctypes.c_int(ldp), ctypes.c_int(stridep),
            ctypes.c_int(chunk_size), ctypes.c_int(num_gauss),
            ctypes.c_int(right), ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        ref_np = self._ref_zero_invalid(
            posteriors.cpu().numpy().reshape(chunk_size, num_gauss),
            lane_cfg, chunk_size, num_gauss, right)
        ref = torch.from_numpy(ref_np).to(DEVICE)
        assert check("zero_invalid last chunk", posteriors, ref), "zero_invalid last chunk mismatch"

    def test_nonzero_current_frame(self):
        """Continuing chunk: current_frame > 0."""
        skip_no_cuda()
        torch.manual_seed(203)
        lib = load_lib()
        chunk_size = 8
        num_gauss  = 8
        right      = 2
        num_lanes  = 1
        ldp        = num_gauss
        stridep    = chunk_size * ldp

        lane_cfg  = {"channel": 0, "num_chunk_frames": chunk_size, "current_frame": 4, "last": 0}
        lanes     = make_lanes([lane_cfg])
        posteriors = torch.ones(num_lanes * chunk_size, num_gauss, device=DEVICE)

        lib.triton_batched_zero_invalid_posteriors_f32(
            ptr(lanes),
            ptr(posteriors), ctypes.c_int(ldp), ctypes.c_int(stridep),
            ctypes.c_int(chunk_size), ctypes.c_int(num_gauss),
            ctypes.c_int(right), ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        ref_np = self._ref_zero_invalid(
            posteriors.cpu().numpy().reshape(chunk_size, num_gauss),
            lane_cfg, chunk_size, num_gauss, right)
        ref = torch.from_numpy(ref_np).to(DEVICE)
        assert check("zero_invalid nonzero_frame", posteriors, ref), \
            "zero_invalid nonzero_frame mismatch"

    def test_multi_lane(self):
        """Multiple lanes with different frame offsets."""
        skip_no_cuda()
        torch.manual_seed(204)
        lib = load_lib()
        chunk_size = 8
        num_gauss  = 4
        right      = 1
        num_lanes  = 3
        ldp        = num_gauss
        stridep    = chunk_size * ldp

        lane_cfgs = [
            {"channel": 0, "num_chunk_frames": chunk_size, "current_frame": 0, "last": 0},
            {"channel": 1, "num_chunk_frames": 5,          "current_frame": 8, "last": 0},
            {"channel": 2, "num_chunk_frames": chunk_size, "current_frame": 0, "last": 1},
        ]
        lanes      = make_lanes(lane_cfgs)
        posteriors = torch.ones(num_lanes * chunk_size, num_gauss, device=DEVICE)
        ref_all    = torch.zeros_like(posteriors)

        lib.triton_batched_zero_invalid_posteriors_f32(
            ptr(lanes),
            ptr(posteriors), ctypes.c_int(ldp), ctypes.c_int(stridep),
            ctypes.c_int(chunk_size), ctypes.c_int(num_gauss),
            ctypes.c_int(right), ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        for li, cfg in enumerate(lane_cfgs):
            lane_post = posteriors[li * chunk_size:(li + 1) * chunk_size].cpu().numpy()
            ref_np = self._ref_zero_invalid(lane_post, cfg, chunk_size, num_gauss, right)
            ref_all[li * chunk_size:(li + 1) * chunk_size] = torch.from_numpy(ref_np).to(DEVICE)

        assert check("zero_invalid multi-lane", posteriors, ref_all), \
            "zero_invalid multi-lane mismatch"


# ---------------------------------------------------------------------------
# triton_batched_splice_features_f32
# ---------------------------------------------------------------------------

class TestDispatchBatchedSpliceFeatures:
    """Dispatch integration: triton_batched_splice_features_f32."""

    def _ref_splice(self, feats_np, stash_np, lane_cfg, chunk_size, feat_dim, left, right):
        """NumPy reference for splice_features_batched."""
        num_chunk_frames = lane_cfg["num_chunk_frames"]
        current_frame    = lane_cfg["current_frame"]
        last             = lane_cfg.get("last", 0)
        ssize  = left + right
        size   = ssize + 1
        num_valid_frames    = current_frame + num_chunk_frames
        num_computed_frames = num_valid_frames if last else num_valid_frames - right

        out = np.zeros((chunk_size, size * feat_dim), dtype=np.float32)
        for oframe in range(chunk_size):
            local_frame  = oframe - right
            global_frame = current_frame + local_frame
            if global_frame < 0 or global_frame >= num_computed_frames:
                continue
            for splice_idx in range(size):
                i = splice_idx - left
                g_in = global_frame + i
                l_in = local_frame  + i
                if g_in < 0:
                    l_in = 0
                if g_in >= num_valid_frames:
                    l_in = num_chunk_frames - 1
                if l_in < 0:
                    stash_row = l_in + ssize
                    val = stash_np[stash_row]
                else:
                    val = feats_np[l_in]
                out[oframe, splice_idx * feat_dim:(splice_idx + 1) * feat_dim] = val
        return out

    def test_basic_no_stash(self):
        """Single lane, left=0, right=0 (no stash needed)."""
        skip_no_cuda()
        torch.manual_seed(301)
        lib = load_lib()
        chunk_size = 8
        feat_dim   = 6
        left       = 0
        right      = 0
        num_lanes  = 1
        ssize      = left + right
        size       = ssize + 1
        ldi        = feat_dim
        stridei    = chunk_size * ldi
        ldst       = feat_dim
        stridest   = ssize * ldst if ssize > 0 else feat_dim
        ldo        = size * feat_dim
        strideo    = chunk_size * ldo

        feats   = torch.randn(num_lanes * chunk_size, feat_dim, device=DEVICE)
        stash   = torch.zeros(max(num_lanes, 1) * max(ssize, 1), feat_dim, device=DEVICE)
        out     = torch.zeros(num_lanes * chunk_size, ldo, device=DEVICE)

        lane_cfg = {"channel": 0, "num_chunk_frames": chunk_size, "current_frame": 0, "last": 1}
        lanes    = make_lanes([lane_cfg])

        lib.triton_batched_splice_features_f32(
            ptr(lanes),
            ptr(feats), ctypes.c_int(ldi), ctypes.c_int(stridei),
            ptr(stash), ctypes.c_int(ldst), ctypes.c_int(stridest),
            ptr(out),   ctypes.c_int(ldo),  ctypes.c_int(strideo),
            ctypes.c_int(chunk_size), ctypes.c_int(feat_dim),
            ctypes.c_int(left), ctypes.c_int(right),
            ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        ref_np = self._ref_splice(feats.cpu().numpy(), stash.cpu().numpy(),
                                   lane_cfg, chunk_size, feat_dim, left, right)
        assert check("splice basic no-stash", out.cpu(), torch.from_numpy(ref_np)), \
            "splice basic no-stash mismatch"

    def test_with_context(self):
        """Single lane, left=2, right=2, uses stash for early frames."""
        skip_no_cuda()
        torch.manual_seed(302)
        lib = load_lib()
        chunk_size = 8
        feat_dim   = 4
        left       = 2
        right      = 2
        num_lanes  = 1
        num_ch     = 1
        ssize      = left + right
        size       = ssize + 1
        ldi        = feat_dim
        stridei    = chunk_size * ldi
        ldst       = feat_dim
        stridest   = ssize * ldst
        ldo        = size * feat_dim
        strideo    = chunk_size * ldo

        feats = torch.randn(num_lanes * chunk_size, feat_dim, device=DEVICE)
        stash = torch.randn(num_ch * ssize, feat_dim, device=DEVICE)
        out   = torch.zeros(num_lanes * chunk_size, ldo, device=DEVICE)

        lane_cfg = {"channel": 0, "num_chunk_frames": chunk_size, "current_frame": 0, "last": 1}
        lanes    = make_lanes([lane_cfg])

        lib.triton_batched_splice_features_f32(
            ptr(lanes),
            ptr(feats), ctypes.c_int(ldi), ctypes.c_int(stridei),
            ptr(stash), ctypes.c_int(ldst), ctypes.c_int(stridest),
            ptr(out),   ctypes.c_int(ldo),  ctypes.c_int(strideo),
            ctypes.c_int(chunk_size), ctypes.c_int(feat_dim),
            ctypes.c_int(left), ctypes.c_int(right),
            ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        ref_np = self._ref_splice(
            feats.cpu().numpy(), stash.cpu().numpy(),
            lane_cfg, chunk_size, feat_dim, left, right)
        assert check("splice with context", out.cpu(), torch.from_numpy(ref_np)), \
            "splice with context mismatch"

    def test_multi_lane_not_last(self):
        """Multiple lanes, not last (right rows zeroed at tail)."""
        skip_no_cuda()
        torch.manual_seed(303)
        lib = load_lib()
        chunk_size = 10
        feat_dim   = 4
        left       = 1
        right      = 1
        num_lanes  = 2
        num_ch     = 2
        ssize      = left + right
        size       = ssize + 1
        ldi        = feat_dim
        stridei    = chunk_size * ldi
        ldst       = feat_dim
        stridest   = ssize * ldst
        ldo        = size * feat_dim
        strideo    = chunk_size * ldo

        feats = torch.randn(num_lanes * chunk_size, feat_dim, device=DEVICE)
        stash = torch.zeros(num_ch * ssize, feat_dim, device=DEVICE)
        out   = torch.zeros(num_lanes * chunk_size, ldo, device=DEVICE)

        lane_cfgs = [
            {"channel": 0, "num_chunk_frames": chunk_size, "current_frame": 0, "last": 0},
            {"channel": 1, "num_chunk_frames": chunk_size, "current_frame": 0, "last": 0},
        ]
        lanes = make_lanes(lane_cfgs)

        lib.triton_batched_splice_features_f32(
            ptr(lanes),
            ptr(feats), ctypes.c_int(ldi), ctypes.c_int(stridei),
            ptr(stash), ctypes.c_int(ldst), ctypes.c_int(stridest),
            ptr(out),   ctypes.c_int(ldo),  ctypes.c_int(strideo),
            ctypes.c_int(chunk_size), ctypes.c_int(feat_dim),
            ctypes.c_int(left), ctypes.c_int(right),
            ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        all_ok = True
        for li, cfg in enumerate(lane_cfgs):
            f_np = feats[li * chunk_size:(li + 1) * chunk_size].cpu().numpy()
            s_np = stash[cfg["channel"] * ssize:(cfg["channel"] + 1) * ssize].cpu().numpy()
            ref_np = self._ref_splice(f_np, s_np, cfg, chunk_size, feat_dim, left, right)
            got = out[li * chunk_size:(li + 1) * chunk_size].cpu()
            ok = check(f"splice multi-lane {li}", got, torch.from_numpy(ref_np))
            if not ok:
                all_ok = False
        assert all_ok, "splice multi-lane mismatch"


# ---------------------------------------------------------------------------
# triton_batched_shift_feats_f32 + triton_batched_stash_feats_f32
# ---------------------------------------------------------------------------

class TestDispatchBatchedStashFeats:
    """Dispatch integration: shift_feats + stash_feats (two-phase stash update)."""

    def _ref_stash(self, feats_np, stash_np, lane_cfg, feat_dim, ssize):
        """NumPy reference for the two-phase stash_feats."""
        num_chunk_frames = lane_cfg["num_chunk_frames"]
        stash = stash_np.copy()
        # Phase 1: shift
        for dst in range(ssize):
            src = dst + num_chunk_frames
            if src < ssize:
                stash[dst] = stash[src]
        # Phase 2: copy last ssize rows of feats
        for frame in range(ssize):
            r = num_chunk_frames - ssize + frame
            if 0 <= r < num_chunk_frames:
                stash[frame] = feats_np[r]
        return stash

    def test_full_chunk(self):
        """chunk >= ssize: shift is no-op, last ssize rows copied."""
        skip_no_cuda()
        torch.manual_seed(401)
        lib = load_lib()
        chunk_size = 10
        feat_dim   = 6
        left       = 2
        right      = 2
        ssize      = left + right
        num_lanes  = 1
        num_ch     = 1
        ldf        = feat_dim
        stridef    = chunk_size * ldf
        lds        = feat_dim
        strides_s  = ssize * lds

        feats  = torch.randn(num_lanes * chunk_size, feat_dim, device=DEVICE)
        stash  = torch.zeros(num_ch * ssize, feat_dim, device=DEVICE)
        stash_snapshot = stash.clone()
        lane_cfg = {"channel": 0, "num_chunk_frames": chunk_size}
        lanes    = make_lanes([lane_cfg])

        lib.triton_batched_shift_feats_f32(
            ptr(lanes),
            ptr(stash_snapshot), ctypes.c_int(lds), ctypes.c_int(strides_s),
            ptr(stash), ctypes.c_int(ssize), ctypes.c_int(lds), ctypes.c_int(strides_s),
            ctypes.c_int(chunk_size), ctypes.c_int(feat_dim),
            ctypes.c_int(num_lanes), null())
        lib.triton_batched_stash_feats_f32(
            ptr(lanes),
            ptr(feats), ctypes.c_int(ldf), ctypes.c_int(stridef),
            ptr(stash), ctypes.c_int(ssize), ctypes.c_int(lds), ctypes.c_int(strides_s),
            ctypes.c_int(chunk_size), ctypes.c_int(feat_dim),
            ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        ref_np = self._ref_stash(
            feats.cpu().numpy(), stash.cpu().numpy()[:ssize],
            lane_cfg, feat_dim, ssize)
        # Note: ref_stash works on pre-stash content; since stash was all zeros
        # and chunk >= ssize, shift does nothing, so we just compare stash after.
        # Recompute from scratch (stash started at 0):
        feats_np = feats.cpu().numpy()
        stash_init = np.zeros((ssize, feat_dim), dtype=np.float32)
        ref_np = self._ref_stash(feats_np, stash_init, lane_cfg, feat_dim, ssize)
        assert check("stash full_chunk", stash.cpu(), torch.from_numpy(ref_np)), \
            "stash full_chunk mismatch"

    def test_partial_chunk(self):
        """chunk < ssize: shift moves remaining rows, then fill."""
        skip_no_cuda()
        torch.manual_seed(402)
        lib = load_lib()
        chunk_size = 3
        feat_dim   = 4
        left       = 2
        right      = 3
        ssize      = left + right
        num_lanes  = 1
        num_ch     = 1
        ldf        = feat_dim
        stridef    = chunk_size * ldf
        lds        = feat_dim
        strides_s  = ssize * lds

        feats  = torch.randn(num_lanes * chunk_size, feat_dim, device=DEVICE)
        stash_init = torch.randn(num_ch * ssize, feat_dim, device=DEVICE)
        stash  = stash_init.clone()
        stash_snapshot = stash_init.clone()
        lane_cfg = {"channel": 0, "num_chunk_frames": chunk_size}
        lanes    = make_lanes([lane_cfg])

        lib.triton_batched_shift_feats_f32(
            ptr(lanes),
            ptr(stash_snapshot), ctypes.c_int(lds), ctypes.c_int(strides_s),
            ptr(stash), ctypes.c_int(ssize), ctypes.c_int(lds), ctypes.c_int(strides_s),
            ctypes.c_int(chunk_size), ctypes.c_int(feat_dim),
            ctypes.c_int(num_lanes), null())
        lib.triton_batched_stash_feats_f32(
            ptr(lanes),
            ptr(feats), ctypes.c_int(ldf), ctypes.c_int(stridef),
            ptr(stash), ctypes.c_int(ssize), ctypes.c_int(lds), ctypes.c_int(strides_s),
            ctypes.c_int(chunk_size), ctypes.c_int(feat_dim),
            ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        ref_np = self._ref_stash(
            feats.cpu().numpy(),
            stash_init.cpu().numpy().reshape(ssize, feat_dim),
            lane_cfg, feat_dim, ssize)
        assert check("stash partial_chunk", stash.cpu(), torch.from_numpy(ref_np)), \
            "stash partial_chunk mismatch"

    def test_multi_lane(self):
        """Multiple lanes, different channels."""
        skip_no_cuda()
        torch.manual_seed(403)
        lib = load_lib()
        chunk_size = 8
        feat_dim   = 4
        left       = 1
        right      = 2
        ssize      = left + right
        num_lanes  = 2
        num_ch     = 2
        ldf        = feat_dim
        stridef    = chunk_size * ldf
        lds        = feat_dim
        strides_s  = ssize * lds

        feats      = torch.randn(num_lanes * chunk_size, feat_dim, device=DEVICE)
        stash_init = torch.zeros(num_ch * ssize, feat_dim, device=DEVICE)
        stash      = stash_init.clone()
        stash_snapshot = stash_init.clone()
        lane_cfgs  = [
            {"channel": 0, "num_chunk_frames": chunk_size},
            {"channel": 1, "num_chunk_frames": chunk_size},
        ]
        lanes = make_lanes(lane_cfgs)

        lib.triton_batched_shift_feats_f32(
            ptr(lanes),
            ptr(stash_snapshot), ctypes.c_int(lds), ctypes.c_int(strides_s),
            ptr(stash), ctypes.c_int(ssize), ctypes.c_int(lds), ctypes.c_int(strides_s),
            ctypes.c_int(chunk_size), ctypes.c_int(feat_dim),
            ctypes.c_int(num_lanes), null())
        lib.triton_batched_stash_feats_f32(
            ptr(lanes),
            ptr(feats), ctypes.c_int(ldf), ctypes.c_int(stridef),
            ptr(stash), ctypes.c_int(ssize), ctypes.c_int(lds), ctypes.c_int(strides_s),
            ctypes.c_int(chunk_size), ctypes.c_int(feat_dim),
            ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        all_ok = True
        for li, cfg in enumerate(lane_cfgs):
            ch = cfg["channel"]
            f_np = feats[li * chunk_size:(li + 1) * chunk_size].cpu().numpy()
            si_np = stash_init[ch * ssize:(ch + 1) * ssize].cpu().numpy()
            ref_np = self._ref_stash(f_np, si_np, cfg, feat_dim, ssize)
            got = stash[ch * ssize:(ch + 1) * ssize].cpu()
            ok = check(f"stash multi-lane {li}", got, torch.from_numpy(ref_np))
            if not ok:
                all_ok = False
        assert all_ok, "stash multi-lane mismatch"


# ---------------------------------------------------------------------------
# triton_batched_sum_posteriors_f32
# ---------------------------------------------------------------------------

class TestDispatchBatchedSumPosteriors:
    """Dispatch integration: triton_batched_sum_posteriors_f32."""

    def test_single_lane(self):
        """Single lane: sum over chunk_size rows."""
        skip_no_cuda()
        torch.manual_seed(501)
        lib = load_lib()
        chunk_size  = 16
        num_gauss   = 32
        post_scale  = 0.1
        num_lanes   = 1
        ldp         = num_gauss
        stridep     = chunk_size * ldp
        strideg     = num_gauss

        posteriors = torch.randn(num_lanes * chunk_size, num_gauss, device=DEVICE).abs()
        gamma      = torch.zeros(num_lanes * num_gauss, device=DEVICE)
        lane_cfg   = {"channel": 0, "num_chunk_frames": chunk_size}
        lanes      = make_lanes([lane_cfg])

        lib.triton_batched_sum_posteriors_f32(
            ptr(lanes),
            ptr(posteriors), ctypes.c_int(ldp), ctypes.c_int(stridep),
            ptr(gamma), ctypes.c_int(strideg),
            ctypes.c_int(chunk_size), ctypes.c_int(num_gauss),
            ctypes.c_float(post_scale), ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        ref = post_scale * posteriors.sum(dim=0)
        assert check("sum_posteriors single lane", gamma, ref), \
            "sum_posteriors single lane mismatch"

    def test_multi_lane(self):
        """Multiple lanes: each sums its own rows."""
        skip_no_cuda()
        torch.manual_seed(502)
        lib = load_lib()
        chunk_size  = 8
        num_gauss   = 16
        post_scale  = 0.5
        num_lanes   = 3
        ldp         = num_gauss
        stridep     = chunk_size * ldp
        strideg     = num_gauss

        posteriors = torch.randn(num_lanes * chunk_size, num_gauss, device=DEVICE).abs()
        gamma      = torch.zeros(num_lanes * num_gauss, device=DEVICE)
        lane_cfgs  = [
            {"channel": 0, "num_chunk_frames": chunk_size},
            {"channel": 1, "num_chunk_frames": chunk_size},
            {"channel": 2, "num_chunk_frames": chunk_size},
        ]
        lanes = make_lanes(lane_cfgs)

        lib.triton_batched_sum_posteriors_f32(
            ptr(lanes),
            ptr(posteriors), ctypes.c_int(ldp), ctypes.c_int(stridep),
            ptr(gamma), ctypes.c_int(strideg),
            ctypes.c_int(chunk_size), ctypes.c_int(num_gauss),
            ctypes.c_float(post_scale), ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        all_ok = True
        for li in range(num_lanes):
            ref = post_scale * posteriors[li * chunk_size:(li + 1) * chunk_size].sum(dim=0)
            got = gamma[li * num_gauss:(li + 1) * num_gauss]
            ok = check(f"sum_posteriors lane {li}", got, ref)
            if not ok:
                all_ok = False
        assert all_ok, "sum_posteriors multi-lane mismatch"

    def test_scale_zero(self):
        """post_scale=0: output should be all zeros."""
        skip_no_cuda()
        torch.manual_seed(503)
        lib = load_lib()
        chunk_size  = 4
        num_gauss   = 8
        post_scale  = 0.0
        num_lanes   = 1
        ldp         = num_gauss
        stridep     = chunk_size * ldp
        strideg     = num_gauss

        posteriors = torch.randn(num_lanes * chunk_size, num_gauss, device=DEVICE)
        gamma      = torch.ones(num_lanes * num_gauss, device=DEVICE)
        lanes      = make_lanes([{"channel": 0, "num_chunk_frames": chunk_size}])

        lib.triton_batched_sum_posteriors_f32(
            ptr(lanes),
            ptr(posteriors), ctypes.c_int(ldp), ctypes.c_int(stridep),
            ptr(gamma), ctypes.c_int(strideg),
            ctypes.c_int(chunk_size), ctypes.c_int(num_gauss),
            ctypes.c_float(post_scale), ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        ref = torch.zeros(num_gauss)
        assert check("sum_posteriors scale_zero", gamma.cpu(), ref), \
            "sum_posteriors scale_zero mismatch"


# ---------------------------------------------------------------------------
# triton_batched_initialize_channels_f32
# ---------------------------------------------------------------------------

class TestDispatchBatchedInitializeChannels:
    """Dispatch integration: triton_batched_initialize_channels_f32."""

    def test_first_chunk(self):
        """current_frame=0: should zero gamma and X for channel."""
        skip_no_cuda()
        torch.manual_seed(601)
        lib = load_lib()
        num_gauss  = 8
        feat_dim   = 10
        num_lanes  = 1
        num_ch     = 1
        strideg    = num_gauss
        ldx        = feat_dim
        stridex    = num_gauss * ldx

        gamma = torch.ones(num_ch * num_gauss, device=DEVICE)
        X     = torch.ones(num_ch * num_gauss * feat_dim, device=DEVICE)
        lane_cfg = {"channel": 0, "current_frame": 0, "num_chunk_frames": 8}
        lanes    = make_lanes([lane_cfg])

        lib.triton_batched_initialize_channels_f32(
            ptr(lanes),
            ptr(gamma), ctypes.c_int(strideg),
            ptr(X), ctypes.c_int(ldx), ctypes.c_int(stridex),
            ctypes.c_int(num_gauss), ctypes.c_int(feat_dim),
            ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        assert check("init_channels first_chunk gamma",
                     gamma.cpu(), torch.zeros(num_ch * num_gauss)), \
            "init_channels first_chunk gamma mismatch"
        assert check("init_channels first_chunk X",
                     X.cpu(), torch.zeros(num_ch * num_gauss * feat_dim)), \
            "init_channels first_chunk X mismatch"

    def test_not_first_chunk(self):
        """current_frame>0: should NOT zero gamma or X."""
        skip_no_cuda()
        torch.manual_seed(602)
        lib = load_lib()
        num_gauss  = 6
        feat_dim   = 8
        num_lanes  = 1
        num_ch     = 1
        strideg    = num_gauss
        ldx        = feat_dim
        stridex    = num_gauss * ldx

        gamma = torch.ones(num_ch * num_gauss, device=DEVICE)
        X     = torch.ones(num_ch * num_gauss * feat_dim, device=DEVICE)
        lane_cfg = {"channel": 0, "current_frame": 5, "num_chunk_frames": 8}
        lanes    = make_lanes([lane_cfg])

        lib.triton_batched_initialize_channels_f32(
            ptr(lanes),
            ptr(gamma), ctypes.c_int(strideg),
            ptr(X), ctypes.c_int(ldx), ctypes.c_int(stridex),
            ctypes.c_int(num_gauss), ctypes.c_int(feat_dim),
            ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        # Should remain all ones (no modification)
        assert check("init_channels non_first gamma",
                     gamma.cpu(), torch.ones(num_ch * num_gauss)), \
            "init_channels non_first gamma mismatch"
        assert check("init_channels non_first X",
                     X.cpu(), torch.ones(num_ch * num_gauss * feat_dim)), \
            "init_channels non_first X mismatch"

    def test_mixed_first_and_not(self):
        """Two lanes: one first-chunk (zeroed), one continuing (unchanged)."""
        skip_no_cuda()
        torch.manual_seed(603)
        lib = load_lib()
        num_gauss  = 4
        feat_dim   = 6
        num_lanes  = 2
        num_ch     = 2
        strideg    = num_gauss
        ldx        = feat_dim
        stridex    = num_gauss * ldx

        gamma = torch.ones(num_ch * num_gauss, device=DEVICE)
        X     = torch.ones(num_ch * num_gauss * feat_dim, device=DEVICE)
        lane_cfgs = [
            {"channel": 0, "current_frame": 0,  "num_chunk_frames": 8},
            {"channel": 1, "current_frame": 10, "num_chunk_frames": 8},
        ]
        lanes = make_lanes(lane_cfgs)

        lib.triton_batched_initialize_channels_f32(
            ptr(lanes),
            ptr(gamma), ctypes.c_int(strideg),
            ptr(X), ctypes.c_int(ldx), ctypes.c_int(stridex),
            ctypes.c_int(num_gauss), ctypes.c_int(feat_dim),
            ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        # Channel 0 (first chunk): zeroed
        ok1 = check("init_channels mixed ch0 gamma",
                    gamma[:num_gauss].cpu(), torch.zeros(num_gauss))
        ok2 = check("init_channels mixed ch0 X",
                    X[:num_gauss * feat_dim].cpu(), torch.zeros(num_gauss * feat_dim))
        # Channel 1 (continuing): unchanged
        ok3 = check("init_channels mixed ch1 gamma",
                    gamma[num_gauss:].cpu(), torch.ones(num_gauss))
        ok4 = check("init_channels mixed ch1 X",
                    X[num_gauss * feat_dim:].cpu(), torch.ones(num_gauss * feat_dim))
        assert all([ok1, ok2, ok3, ok4]), "init_channels mixed mismatch"


# ---------------------------------------------------------------------------
# triton_batched_apply_and_update_stash_f32
# ---------------------------------------------------------------------------

class TestDispatchBatchedApplyAndUpdateStash:
    """Dispatch integration: triton_batched_apply_and_update_stash_f32."""

    def _ref_apply_stash(self, gamma_np, gamma_stash_np, X_np, X_stash_np):
        """NumPy reference: add and write back to both gamma and X arrays."""
        g = gamma_stash_np + gamma_np
        x = X_stash_np + X_np
        return g, g.copy(), x, x.copy()

    def test_single_lane(self):
        """Single lane: gamma and X stashes updated."""
        skip_no_cuda()
        torch.manual_seed(701)
        lib = load_lib()
        num_gauss  = 8
        feat_dim   = 10
        num_lanes  = 1
        num_ch     = 1
        strideg    = num_gauss
        ldx        = feat_dim
        stridex    = num_gauss * ldx
        lds        = feat_dim
        strides_s  = num_gauss * lds

        gamma       = torch.randn(num_lanes * num_gauss, device=DEVICE)
        gamma_stash = torch.randn(num_ch    * num_gauss, device=DEVICE)
        X           = torch.randn(num_lanes * num_gauss * feat_dim, device=DEVICE)
        X_stash     = torch.randn(num_ch    * num_gauss * feat_dim, device=DEVICE)

        gamma_np       = gamma.cpu().numpy()
        gamma_stash_np = gamma_stash.cpu().numpy()
        X_np           = X.cpu().numpy().reshape(num_gauss, feat_dim)
        X_stash_np     = X_stash.cpu().numpy().reshape(num_gauss, feat_dim)

        lane_cfg = {"channel": 0, "num_chunk_frames": 8}
        lanes    = make_lanes([lane_cfg])

        lib.triton_batched_apply_and_update_stash_f32(
            ptr(lanes),
            ptr(gamma), ptr(gamma_stash), ctypes.c_int(strideg),
            ptr(X), ctypes.c_int(ldx), ctypes.c_int(stridex),
            ptr(X_stash), ctypes.c_int(lds), ctypes.c_int(strides_s),
            ctypes.c_int(num_gauss), ctypes.c_int(feat_dim),
            ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        ref_g = gamma_stash_np + gamma_np
        ref_X = X_stash_np + X_np
        ok1 = check("apply_stash gamma",       gamma.cpu(),       torch.from_numpy(ref_g))
        ok2 = check("apply_stash gamma_stash", gamma_stash.cpu(), torch.from_numpy(ref_g))
        ok3 = check("apply_stash X",
                    X.cpu().reshape(num_gauss, feat_dim), torch.from_numpy(ref_X))
        ok4 = check("apply_stash X_stash",
                    X_stash.cpu().reshape(num_gauss, feat_dim), torch.from_numpy(ref_X))
        assert all([ok1, ok2, ok3, ok4]), "apply_stash single-lane mismatch"

    def test_multi_lane(self):
        """Multiple lanes: each lane updates its own channel stash."""
        skip_no_cuda()
        torch.manual_seed(702)
        lib = load_lib()
        num_gauss  = 4
        feat_dim   = 6
        num_lanes  = 2
        num_ch     = 2
        strideg    = num_gauss
        ldx        = feat_dim
        stridex    = num_gauss * ldx
        lds        = feat_dim
        strides_s  = num_gauss * lds

        gamma       = torch.randn(num_lanes * num_gauss, device=DEVICE)
        gamma_stash = torch.randn(num_ch    * num_gauss, device=DEVICE)
        X           = torch.randn(num_lanes * num_gauss * feat_dim, device=DEVICE)
        X_stash     = torch.randn(num_ch    * num_gauss * feat_dim, device=DEVICE)

        gamma_np       = gamma.cpu().numpy().reshape(num_lanes, num_gauss)
        gamma_stash_np = gamma_stash.cpu().numpy().reshape(num_ch, num_gauss)
        X_np           = X.cpu().numpy().reshape(num_lanes, num_gauss, feat_dim)
        X_stash_np     = X_stash.cpu().numpy().reshape(num_ch, num_gauss, feat_dim)

        lane_cfgs = [
            {"channel": 0, "num_chunk_frames": 8},
            {"channel": 1, "num_chunk_frames": 8},
        ]
        lanes = make_lanes(lane_cfgs)

        lib.triton_batched_apply_and_update_stash_f32(
            ptr(lanes),
            ptr(gamma), ptr(gamma_stash), ctypes.c_int(strideg),
            ptr(X), ctypes.c_int(ldx), ctypes.c_int(stridex),
            ptr(X_stash), ctypes.c_int(lds), ctypes.c_int(strides_s),
            ctypes.c_int(num_gauss), ctypes.c_int(feat_dim),
            ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        gamma_got       = gamma.cpu().numpy().reshape(num_lanes, num_gauss)
        gamma_stash_got = gamma_stash.cpu().numpy().reshape(num_ch, num_gauss)
        X_got           = X.cpu().numpy().reshape(num_lanes, num_gauss, feat_dim)
        X_stash_got     = X_stash.cpu().numpy().reshape(num_ch, num_gauss, feat_dim)

        all_ok = True
        for li, cfg in enumerate(lane_cfgs):
            ch = cfg["channel"]
            ref_g = gamma_stash_np[ch] + gamma_np[li]
            ref_X = X_stash_np[ch]    + X_np[li]
            ok1 = check(f"apply_stash lane{li} gamma",       gamma_got[li],       ref_g)
            ok2 = check(f"apply_stash lane{li} gamma_stash", gamma_stash_got[ch], ref_g)
            ok3 = check(f"apply_stash lane{li} X",           X_got[li],           ref_X)
            ok4 = check(f"apply_stash lane{li} X_stash",     X_stash_got[ch],     ref_X)
            if not all([ok1, ok2, ok3, ok4]):
                all_ok = False
        assert all_ok, "apply_stash multi-lane mismatch"


# ---------------------------------------------------------------------------
# triton_batched_compute_linear_term_f32
# ---------------------------------------------------------------------------

class TestDispatchBatchedComputeLinearTerm:
    """Dispatch integration: triton_batched_compute_linear_term_f32."""

    def _ref_linear(self, sigma_np, X_np, ivector_dim, num_gauss, feat_dim, num_lanes):
        """NumPy reference: linear[lane] += sum_g X[lane,g,:] @ sigma[g].T."""
        # sigma: [num_gauss, feat_dim, ivector_dim] but stored as [num_gauss*feat_dim, ivector_dim]
        linear = np.zeros((num_lanes, ivector_dim), dtype=np.float32)
        for g in range(num_gauss):
            A = sigma_np[g * feat_dim:(g + 1) * feat_dim, :]  # (feat_dim, ivector_dim)
            for lane in range(num_lanes):
                x_vec = X_np[lane, g, :]  # (feat_dim,)
                linear[lane] += x_vec @ A  # (ivector_dim,)
        return linear

    def test_single_lane(self):
        """Single lane, small dimensions."""
        skip_no_cuda()
        torch.manual_seed(801)
        lib = load_lib()
        num_gauss   = 4
        feat_dim    = 6
        ivector_dim = 8
        num_lanes   = 1
        lds         = ivector_dim  # row stride of sigma
        ldx         = feat_dim
        stridex     = num_gauss * ldx
        stridel     = ivector_dim

        sigma  = torch.randn(num_gauss * feat_dim, ivector_dim, device=DEVICE)
        X      = torch.randn(num_lanes * num_gauss, feat_dim, device=DEVICE)
        linear = torch.zeros(num_lanes * ivector_dim, device=DEVICE)

        lib.triton_batched_compute_linear_term_f32(
            ptr(sigma), ctypes.c_int(lds),
            ptr(X), ctypes.c_int(ldx), ctypes.c_int(stridex),
            ptr(linear), ctypes.c_int(stridel),
            ctypes.c_int(num_gauss), ctypes.c_int(feat_dim),
            ctypes.c_int(ivector_dim), ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        sigma_np = sigma.cpu().numpy()
        X_np     = X.cpu().numpy().reshape(num_lanes, num_gauss, feat_dim)
        ref      = self._ref_linear(sigma_np, X_np, ivector_dim, num_gauss, feat_dim, num_lanes)
        assert check("compute_linear single lane", linear.cpu().reshape(num_lanes, ivector_dim),
                     torch.from_numpy(ref), atol=1e-3), "compute_linear single lane mismatch"

    def test_multi_lane(self):
        """Multiple lanes: each accumulates independently."""
        skip_no_cuda()
        torch.manual_seed(802)
        lib = load_lib()
        num_gauss   = 6
        feat_dim    = 8
        ivector_dim = 10
        num_lanes   = 3
        lds         = ivector_dim
        ldx         = feat_dim
        stridex     = num_gauss * ldx
        stridel     = ivector_dim

        sigma  = torch.randn(num_gauss * feat_dim, ivector_dim, device=DEVICE)
        X      = torch.randn(num_lanes * num_gauss, feat_dim, device=DEVICE)
        linear = torch.zeros(num_lanes * ivector_dim, device=DEVICE)

        lib.triton_batched_compute_linear_term_f32(
            ptr(sigma), ctypes.c_int(lds),
            ptr(X), ctypes.c_int(ldx), ctypes.c_int(stridex),
            ptr(linear), ctypes.c_int(stridel),
            ctypes.c_int(num_gauss), ctypes.c_int(feat_dim),
            ctypes.c_int(ivector_dim), ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        sigma_np = sigma.cpu().numpy()
        X_np     = X.cpu().numpy().reshape(num_lanes, num_gauss, feat_dim)
        ref      = self._ref_linear(sigma_np, X_np, ivector_dim, num_gauss, feat_dim, num_lanes)
        assert check("compute_linear multi-lane", linear.cpu().reshape(num_lanes, ivector_dim),
                     torch.from_numpy(ref), atol=1e-3), "compute_linear multi-lane mismatch"

    def test_accumulates_into_existing(self):
        """linear is pre-zeroed by caller (as in Dispatch), result matches reference."""
        skip_no_cuda()
        torch.manual_seed(803)
        lib = load_lib()
        num_gauss   = 3
        feat_dim    = 4
        ivector_dim = 6
        num_lanes   = 2
        lds         = ivector_dim
        ldx         = feat_dim
        stridex     = num_gauss * ldx
        stridel     = ivector_dim

        sigma  = torch.randn(num_gauss * feat_dim, ivector_dim, device=DEVICE)
        X      = torch.randn(num_lanes * num_gauss, feat_dim, device=DEVICE)
        linear = torch.zeros(num_lanes * ivector_dim, device=DEVICE)  # pre-zeroed

        lib.triton_batched_compute_linear_term_f32(
            ptr(sigma), ctypes.c_int(lds),
            ptr(X), ctypes.c_int(ldx), ctypes.c_int(stridex),
            ptr(linear), ctypes.c_int(stridel),
            ctypes.c_int(num_gauss), ctypes.c_int(feat_dim),
            ctypes.c_int(ivector_dim), ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        sigma_np = sigma.cpu().numpy()
        X_np     = X.cpu().numpy().reshape(num_lanes, num_gauss, feat_dim)
        ref      = self._ref_linear(sigma_np, X_np, ivector_dim, num_gauss, feat_dim, num_lanes)
        assert check("compute_linear pre-zeroed", linear.cpu().reshape(num_lanes, ivector_dim),
                     torch.from_numpy(ref), atol=1e-3), "compute_linear pre-zeroed mismatch"


# ---------------------------------------------------------------------------
# triton_batched_convert_sp_to_dense_f32
# ---------------------------------------------------------------------------

class TestDispatchBatchedConvertSpToDense:
    """Dispatch integration: triton_batched_convert_sp_to_dense_f32."""

    def _sp_idx(self, i, j):
        row = max(i, j)
        col = min(i, j)
        return row * (row + 1) // 2 + col

    def _ref_sp_to_dense(self, A_sp_np, n):
        """NumPy reference: expand packed symmetric matrix to dense."""
        A = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            for j in range(n):
                A[i, j] = A_sp_np[self._sp_idx(i, j)]
        return A

    def test_single_lane(self):
        """Single lane, small n."""
        skip_no_cuda()
        torch.manual_seed(901)
        lib = load_lib()
        n          = 4
        num_lanes  = 1
        sp_size    = n * (n + 1) // 2
        strides    = sp_size
        lda        = n
        stridea    = n * lda

        A_sp  = torch.randn(num_lanes * sp_size, device=DEVICE)
        A_out = torch.zeros(num_lanes * n * n, device=DEVICE)
        lanes = make_lanes([{"channel": 0, "num_chunk_frames": 8}])

        lib.triton_batched_convert_sp_to_dense_f32(
            ptr(lanes),
            ptr(A_sp),  ctypes.c_int(strides),
            ptr(A_out), ctypes.c_int(lda), ctypes.c_int(stridea),
            ctypes.c_int(n), ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        ref = self._ref_sp_to_dense(A_sp.cpu().numpy(), n)
        assert check("sp_to_dense single lane",
                     A_out.cpu().reshape(n, n), torch.from_numpy(ref)), \
            "sp_to_dense single lane mismatch"

    def test_multi_lane(self):
        """Multiple lanes with different SP matrices."""
        skip_no_cuda()
        torch.manual_seed(902)
        lib = load_lib()
        n          = 6
        num_lanes  = 3
        sp_size    = n * (n + 1) // 2
        strides    = sp_size
        lda        = n
        stridea    = n * lda

        A_sp  = torch.randn(num_lanes * sp_size, device=DEVICE)
        A_out = torch.zeros(num_lanes * n * n, device=DEVICE)
        lane_cfgs = [
            {"channel": 0, "num_chunk_frames": 8},
            {"channel": 1, "num_chunk_frames": 8},
            {"channel": 2, "num_chunk_frames": 8},
        ]
        lanes = make_lanes(lane_cfgs)

        lib.triton_batched_convert_sp_to_dense_f32(
            ptr(lanes),
            ptr(A_sp),  ctypes.c_int(strides),
            ptr(A_out), ctypes.c_int(lda), ctypes.c_int(stridea),
            ctypes.c_int(n), ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        all_ok = True
        for li in range(num_lanes):
            sp_np = A_sp[li * sp_size:(li + 1) * sp_size].cpu().numpy()
            ref   = self._ref_sp_to_dense(sp_np, n)
            got   = A_out[li * n * n:(li + 1) * n * n].cpu().reshape(n, n)
            ok = check(f"sp_to_dense lane {li}", got, torch.from_numpy(ref))
            if not ok:
                all_ok = False
        assert all_ok, "sp_to_dense multi-lane mismatch"

    def test_symmetry(self):
        """Verify output is symmetric."""
        skip_no_cuda()
        torch.manual_seed(903)
        lib = load_lib()
        n          = 8
        num_lanes  = 1
        sp_size    = n * (n + 1) // 2
        strides    = sp_size
        lda        = n
        stridea    = n * lda

        A_sp  = torch.randn(num_lanes * sp_size, device=DEVICE)
        A_out = torch.zeros(num_lanes * n * n, device=DEVICE)
        lanes = make_lanes([{"channel": 0, "num_chunk_frames": 8}])

        lib.triton_batched_convert_sp_to_dense_f32(
            ptr(lanes),
            ptr(A_sp),  ctypes.c_int(strides),
            ptr(A_out), ctypes.c_int(lda), ctypes.c_int(stridea),
            ctypes.c_int(n), ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        A = A_out.cpu().reshape(n, n)
        assert check("sp_to_dense symmetry", A, A.T), "output not symmetric"


# ---------------------------------------------------------------------------
# triton_batched_update_linear_quadratic_f32
# ---------------------------------------------------------------------------

class TestDispatchBatchedUpdateLinearQuadratic:
    """Dispatch integration: triton_batched_update_linear_quadratic_f32."""

    def _ref_update(self, quad_np, linear_np, lane_cfg, ivector_dim, prior_offset,
                    posterior_scale, max_count):
        """NumPy reference for update_linear_and_quadratic_terms."""
        num_chunk_frames = lane_cfg["num_chunk_frames"]
        current_frame    = lane_cfg["current_frame"]
        old_num_frames = 0.0
        new_num_frames = (current_frame + num_chunk_frames) * posterior_scale
        old_num_frames_scaled = old_num_frames * posterior_scale

        if max_count == 0:
            prior_scale_change = 1.0
        else:
            old_prior = max(old_num_frames_scaled, float(max_count)) / max_count
            new_prior = max(new_num_frames, float(max_count)) / max_count
            prior_scale_change = 1.0 + new_prior - old_prior

        quad_out   = quad_np.copy()
        linear_out = linear_np.copy()
        # Update diagonal
        for i in range(ivector_dim):
            quad_out[i, i] += prior_scale_change
        # Update linear[0]
        linear_out[0] += prior_offset * prior_scale_change
        return quad_out, linear_out

    def test_single_lane_no_max_count(self):
        """Single lane, max_count=0 (prior_scale_change=1.0)."""
        skip_no_cuda()
        torch.manual_seed(1001)
        lib = load_lib()
        ivector_dim    = 6
        num_lanes      = 1
        prior_offset   = 100.0
        posterior_scale = 1.0
        max_count      = 0
        ldq            = ivector_dim
        strideq        = ivector_dim * ldq
        stridel        = ivector_dim

        quad   = torch.zeros(num_lanes * ivector_dim * ivector_dim, device=DEVICE)
        linear = torch.randn(num_lanes * ivector_dim, device=DEVICE)
        lane_cfg = {"channel": 0, "num_chunk_frames": 8, "current_frame": 0}
        lanes    = make_lanes([lane_cfg])

        quad_np   = quad.cpu().numpy().reshape(ivector_dim, ivector_dim)
        linear_np = linear.cpu().numpy()

        lib.triton_batched_update_linear_quadratic_f32(
            ptr(lanes),
            ptr(quad), ctypes.c_int(ldq), ctypes.c_int(strideq),
            ptr(linear), ctypes.c_int(stridel),
            ctypes.c_int(ivector_dim), ctypes.c_float(prior_offset),
            ctypes.c_float(posterior_scale), ctypes.c_int(max_count),
            ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        ref_q, ref_l = self._ref_update(quad_np, linear_np, lane_cfg,
                                         ivector_dim, prior_offset, posterior_scale, max_count)
        ok1 = check("update_lq quad no_max_count",
                    quad.cpu().reshape(ivector_dim, ivector_dim), torch.from_numpy(ref_q))
        ok2 = check("update_lq linear no_max_count",
                    linear.cpu(), torch.from_numpy(ref_l))
        assert ok1 and ok2, "update_lq no_max_count mismatch"

    def test_single_lane_with_max_count(self):
        """Single lane, max_count>0 (prior scale adjusts)."""
        skip_no_cuda()
        torch.manual_seed(1002)
        lib = load_lib()
        ivector_dim    = 8
        num_lanes      = 1
        prior_offset   = 80.0
        posterior_scale = 0.1
        max_count      = 200
        ldq            = ivector_dim
        strideq        = ivector_dim * ldq
        stridel        = ivector_dim

        quad   = torch.zeros(num_lanes * ivector_dim * ivector_dim, device=DEVICE)
        linear = torch.randn(num_lanes * ivector_dim, device=DEVICE)
        lane_cfg = {"channel": 0, "num_chunk_frames": 16, "current_frame": 0}
        lanes    = make_lanes([lane_cfg])

        quad_np   = quad.cpu().numpy().reshape(ivector_dim, ivector_dim)
        linear_np = linear.cpu().numpy()

        lib.triton_batched_update_linear_quadratic_f32(
            ptr(lanes),
            ptr(quad), ctypes.c_int(ldq), ctypes.c_int(strideq),
            ptr(linear), ctypes.c_int(stridel),
            ctypes.c_int(ivector_dim), ctypes.c_float(prior_offset),
            ctypes.c_float(posterior_scale), ctypes.c_int(max_count),
            ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        ref_q, ref_l = self._ref_update(quad_np, linear_np, lane_cfg,
                                         ivector_dim, prior_offset, posterior_scale, max_count)
        ok1 = check("update_lq quad with_max_count",
                    quad.cpu().reshape(ivector_dim, ivector_dim), torch.from_numpy(ref_q))
        ok2 = check("update_lq linear with_max_count",
                    linear.cpu(), torch.from_numpy(ref_l))
        assert ok1 and ok2, "update_lq with_max_count mismatch"

    def test_multi_lane(self):
        """Multiple lanes with different frame counts."""
        skip_no_cuda()
        torch.manual_seed(1003)
        lib = load_lib()
        ivector_dim    = 4
        num_lanes      = 3
        prior_offset   = 50.0
        posterior_scale = 0.5
        max_count      = 100
        ldq            = ivector_dim
        strideq        = ivector_dim * ldq
        stridel        = ivector_dim

        quad   = torch.zeros(num_lanes * ivector_dim * ivector_dim, device=DEVICE)
        linear = torch.randn(num_lanes * ivector_dim, device=DEVICE)
        lane_cfgs = [
            {"channel": 0, "num_chunk_frames": 8,  "current_frame": 0},
            {"channel": 1, "num_chunk_frames": 12, "current_frame": 8},
            {"channel": 2, "num_chunk_frames": 4,  "current_frame": 20},
        ]
        lanes = make_lanes(lane_cfgs)

        quad_np   = quad.cpu().numpy().reshape(num_lanes, ivector_dim, ivector_dim)
        linear_np = linear.cpu().numpy().reshape(num_lanes, ivector_dim)

        lib.triton_batched_update_linear_quadratic_f32(
            ptr(lanes),
            ptr(quad), ctypes.c_int(ldq), ctypes.c_int(strideq),
            ptr(linear), ctypes.c_int(stridel),
            ctypes.c_int(ivector_dim), ctypes.c_float(prior_offset),
            ctypes.c_float(posterior_scale), ctypes.c_int(max_count),
            ctypes.c_int(num_lanes), null())
        torch.cuda.synchronize()

        quad_got   = quad.cpu().numpy().reshape(num_lanes, ivector_dim, ivector_dim)
        linear_got = linear.cpu().numpy().reshape(num_lanes, ivector_dim)

        all_ok = True
        for li, cfg in enumerate(lane_cfgs):
            ref_q, ref_l = self._ref_update(
                quad_np[li], linear_np[li], cfg,
                ivector_dim, prior_offset, posterior_scale, max_count)
            ok1 = check(f"update_lq quad lane{li}",   quad_got[li],   ref_q)
            ok2 = check(f"update_lq linear lane{li}", linear_got[li], ref_l)
            if not (ok1 and ok2):
                all_ok = False
        assert all_ok, "update_lq multi-lane mismatch"


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_all():
    if not torch.cuda.is_available():
        print("SKIP: no CUDA")
        sys.exit(0)

    print(f"Device: {torch.cuda.get_device_name(0)}")
    print()

    suites = [
        TestDispatchBatchedSquareMatrix(),
        TestDispatchBatchedZeroInvalidPosteriors(),
        TestDispatchBatchedSpliceFeatures(),
        TestDispatchBatchedStashFeats(),
        TestDispatchBatchedSumPosteriors(),
        TestDispatchBatchedInitializeChannels(),
        TestDispatchBatchedApplyAndUpdateStash(),
        TestDispatchBatchedComputeLinearTerm(),
        TestDispatchBatchedConvertSpToDense(),
        TestDispatchBatchedUpdateLinearQuadratic(),
    ]
    for suite in suites:
        for name in dir(suite):
            if name.startswith("test_"):
                fn = getattr(suite, name)
                print(f"[{suite.__class__.__name__}] {name}")
                try:
                    fn()
                except Exception as e:
                    global FAIL, FAILURES
                    FAIL += 1
                    FAILURES.append(f"{suite.__class__.__name__}.{name}: {e}")
                    print(f"  [FAIL] Exception: {e}")

    total = PASS + FAIL
    print()
    print("=" * 50)
    print(f"Results: {PASS}/{total} passed, {FAIL}/{total} failed")
    if FAILURES:
        print("Failed tests:")
        for f in FAILURES:
            print(f"  {f}")
        print("[OVERALL] FAIL")
        sys.exit(1)
    else:
        print("[OVERALL] PASS")
        sys.exit(0)


if __name__ == "__main__":
    run_all()
