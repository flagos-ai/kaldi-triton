#!/usr/bin/env python3
"""
Dispatch integration tests for batched CMVN Triton AOT kernels.

These tests call the C launcher functions from triton_batched_cmvn.cc
directly (via ctypes) and validate output against NumPy/PyTorch reference
implementations, using the exact same call convention as the Dispatch layer
in src/cudafeat/feature-online-batched-cmvn-cuda.cc.

LaneDesc flat layout (7 × int32 per lane):
  [lane*7+0] = channel
  [lane*7+1] = num_chunk_samples  (unused by these kernels)
  [lane*7+2] = current_sample     (unused by these kernels)
  [lane*7+3] = num_chunk_frames
  [lane*7+4] = current_frame
  [lane*7+5] = last               (unused by these kernels)
  [lane*7+6] = first              (unused by these kernels)

Run:
  cd "$KALDI_ROOT"/src/triton
  python tests/dispatch-test/dispatch-test-script/test_dispatch_batched_cmvn.py
  pytest tests/dispatch-test/dispatch-test-script/test_dispatch_batched_cmvn.py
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

CC_PATH = ROOT / "generated/cudafeat/triton_batched_cmvn.cc"

DEVICE = "cuda"
ATOL   = 1e-3
RTOL   = 1e-4  # for large-magnitude outputs (near-zero variance)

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
# NumPy reference implementations (same as unit test)
# ---------------------------------------------------------------------------

def ref_compute_cmvn_stats(data_np, lane_cfg, feat_dim, chunk_size, scf, num_frags,
                            existing_stats=None):
    start_frame = lane_cfg.get("current_frame", 0)
    num_chunk_frames = lane_cfg.get("num_chunk_frames", chunk_size)
    stats = (existing_stats.copy() if existing_stats is not None
             else np.zeros(feat_dim * num_frags * 2, dtype=np.float32))

    for feat in range(feat_dim):
        running, running_sq = 0.0, 0.0
        if start_frame > 0:
            prev_abs = start_frame - 1
            prev_frag = (prev_abs // scf) % num_frags
            prev_sidx = feat * num_frags + prev_frag
            running    = stats[prev_sidx * 2]
            running_sq = stats[prev_sidx * 2 + 1]

        for f in range(chunk_size):
            is_valid = f < num_chunk_frames
            val = data_np[f, feat] if is_valid else 0.0
            running    += val
            running_sq += val * val

            is_boundary     = (f % scf == scf - 1)
            is_last         = (f == num_chunk_frames - 1)
            is_partial_last = is_last and not is_boundary

            if is_valid and (is_boundary or is_last):
                write_sum    = running
                write_sum_sq = running_sq
                if is_partial_last:
                    in_frag     = f % scf + 1
                    not_in_frag = scf - in_frag
                    write_sum    += val * not_in_frag
                    write_sum_sq += val * val * not_in_frag

                abs_frame = start_frame + f
                frag_col  = (abs_frame // scf) % num_frags
                sidx      = feat * num_frags + frag_col
                stats[sidx * 2]     = write_sum
                stats[sidx * 2 + 1] = write_sum_sq
    return stats


def ref_apply_cmvn(data_np, stats_np, lane_cfg, feat_dim, chunk_size, scf,
                   cmvn_window, num_frags):
    current_frame    = lane_cfg.get("current_frame", 0)
    num_chunk_frames = lane_cfg.get("num_chunk_frames", chunk_size)

    output = np.zeros((chunk_size, feat_dim), dtype=np.float32)
    for f in range(chunk_size):
        if f >= num_chunk_frames:
            break
        frame        = current_frame + f
        frag_col     = (frame // scf) % num_frags
        old_frag_col = ((frame - cmvn_window) // scf) % num_frags
        window_length = min(frame + 1, cmvn_window)

        for feat in range(feat_dim):
            sidx     = feat * num_frags + frag_col
            old_sidx = feat * num_frags + old_frag_col

            sum_x  = stats_np[sidx * 2]
            sum_sq = stats_np[sidx * 2 + 1]
            if frame >= cmvn_window:
                sum_x  -= stats_np[old_sidx * 2]
                sum_sq -= stats_np[old_sidx * 2 + 1]

            mean = sum_x / window_length
            var  = sum_sq / window_length - mean * mean
            var  = max(float(var), 1e-20)
            output[f, feat] = (data_np[f, feat] - mean) / np.sqrt(var)
    return output


# ---------------------------------------------------------------------------
# triton_batched_compute_cmvn_stats_f32
# ---------------------------------------------------------------------------

class TestDispatchBatchedComputeCmvnStats:
    """Dispatch integration: triton_batched_compute_cmvn_stats_f32."""

    def test_single_lane(self):
        """Single lane, full chunk, scf=4."""
        skip_no_cuda()
        torch.manual_seed(301)
        lib = load_lib()
        feat_dim   = 8
        chunk_size = 16
        scf        = 4
        cmn_window = 8
        num_frags  = (chunk_size + cmn_window) // scf  # 6
        num_lanes  = 1
        num_channels = 1
        ldi      = feat_dim
        stridei  = chunk_size * ldi
        lds      = feat_dim * num_frags * 2

        data_t   = torch.randn(chunk_size, feat_dim, device=DEVICE)
        in_flat  = data_t.reshape(-1).contiguous()
        stats_t  = torch.zeros(num_channels * lds, device=DEVICE)
        lane_cfg = {"channel": 0, "num_chunk_frames": chunk_size, "current_frame": 0}
        lanes    = make_lanes([lane_cfg])

        lib.triton_batched_compute_cmvn_stats_f32(
            ptr(lanes),
            ptr(in_flat), ctypes.c_int(ldi), ctypes.c_int(stridei),
            ptr(stats_t), ctypes.c_int(lds),
            ctypes.c_int(feat_dim), ctypes.c_int(chunk_size),
            ctypes.c_int(scf), ctypes.c_int(cmn_window),
            ctypes.c_int(num_frags), ctypes.c_int(num_lanes),
            null())
        torch.cuda.synchronize()

        ref = ref_compute_cmvn_stats(data_t.cpu().numpy(), lane_cfg,
                                      feat_dim, chunk_size, scf, num_frags)
        assert check("single lane stats", stats_t.cpu()[:lds], torch.from_numpy(ref)), \
            "single lane stats mismatch"

    def test_multi_lane(self):
        """Three lanes, different channels."""
        skip_no_cuda()
        torch.manual_seed(302)
        lib = load_lib()
        feat_dim   = 6
        chunk_size = 12
        scf        = 3
        cmn_window = 9
        num_frags  = (chunk_size + cmn_window) // scf  # 7
        num_lanes  = 3
        num_channels = 3
        ldi      = feat_dim
        stridei  = chunk_size * ldi
        lds      = feat_dim * num_frags * 2

        in_t    = torch.randn(num_lanes, chunk_size, feat_dim, device=DEVICE)
        in_flat = in_t.reshape(-1).contiguous()
        stats_t = torch.zeros(num_channels * lds, device=DEVICE)
        lane_cfgs = [{"channel": 0, "num_chunk_frames": chunk_size, "current_frame": 0},
                     {"channel": 1, "num_chunk_frames": chunk_size, "current_frame": 0},
                     {"channel": 2, "num_chunk_frames": chunk_size, "current_frame": 0}]
        lanes = make_lanes(lane_cfgs)

        lib.triton_batched_compute_cmvn_stats_f32(
            ptr(lanes),
            ptr(in_flat), ctypes.c_int(ldi), ctypes.c_int(stridei),
            ptr(stats_t), ctypes.c_int(lds),
            ctypes.c_int(feat_dim), ctypes.c_int(chunk_size),
            ctypes.c_int(scf), ctypes.c_int(cmn_window),
            ctypes.c_int(num_frags), ctypes.c_int(num_lanes),
            null())
        torch.cuda.synchronize()

        all_ok = True
        for li, cfg in enumerate(lane_cfgs):
            ch  = cfg["channel"]
            ref = ref_compute_cmvn_stats(in_t[li].cpu().numpy(), cfg,
                                          feat_dim, chunk_size, scf, num_frags)
            got = stats_t.cpu()[ch * lds: (ch + 1) * lds]
            ok  = check(f"multi-lane ch {ch}", got, torch.from_numpy(ref))
            if not ok:
                all_ok = False
        assert all_ok, "multi-lane stats mismatch"

    def test_partial_chunk(self):
        """Partial chunk (num_chunk_frames < chunk_size)."""
        skip_no_cuda()
        torch.manual_seed(303)
        lib = load_lib()
        feat_dim   = 4
        chunk_size = 20
        scf        = 4
        cmn_window = 16
        num_frags  = (chunk_size + cmn_window) // scf  # 9
        num_lanes  = 1
        num_channels = 1
        ldi      = feat_dim
        stridei  = chunk_size * ldi
        lds      = feat_dim * num_frags * 2
        num_active = 13

        data_t  = torch.randn(chunk_size, feat_dim, device=DEVICE)
        stats_t = torch.zeros(num_channels * lds, device=DEVICE)
        lane_cfg = {"channel": 0, "num_chunk_frames": num_active, "current_frame": 0}
        lanes   = make_lanes([lane_cfg])

        lib.triton_batched_compute_cmvn_stats_f32(
            ptr(lanes),
            ptr(data_t.reshape(-1).contiguous()), ctypes.c_int(ldi), ctypes.c_int(stridei),
            ptr(stats_t), ctypes.c_int(lds),
            ctypes.c_int(feat_dim), ctypes.c_int(chunk_size),
            ctypes.c_int(scf), ctypes.c_int(cmn_window),
            ctypes.c_int(num_frags), ctypes.c_int(num_lanes),
            null())
        torch.cuda.synchronize()

        ref = ref_compute_cmvn_stats(data_t.cpu().numpy(), lane_cfg,
                                      feat_dim, chunk_size, scf, num_frags)
        assert check("partial chunk stats", stats_t.cpu()[:lds], torch.from_numpy(ref)), \
            "partial chunk stats mismatch"

    def test_nonzero_start_frame(self):
        """start_frame > 0 (continuing chunk with pre-filled stats)."""
        skip_no_cuda()
        torch.manual_seed(304)
        lib = load_lib()
        feat_dim   = 4
        chunk_size = 16
        scf        = 4
        cmn_window = 8
        num_frags  = (chunk_size + cmn_window) // scf  # 6
        num_lanes  = 1
        num_channels = 1
        ldi      = feat_dim
        stridei  = chunk_size * ldi
        lds      = feat_dim * num_frags * 2
        start_frame = 8

        data_t  = torch.randn(chunk_size, feat_dim, device=DEVICE)
        # Pre-fill stats from a "previous chunk" (frames 0..7)
        prev_cfg  = {"channel": 0, "num_chunk_frames": start_frame, "current_frame": 0}
        ref_prev  = ref_compute_cmvn_stats(data_t[:start_frame].cpu().numpy(), prev_cfg,
                                            feat_dim, start_frame, scf, num_frags)
        stats_t   = torch.from_numpy(ref_prev.copy()).to(DEVICE)

        lane_cfg = {"channel": 0, "num_chunk_frames": chunk_size, "current_frame": start_frame}
        lanes   = make_lanes([lane_cfg])

        lib.triton_batched_compute_cmvn_stats_f32(
            ptr(lanes),
            ptr(data_t.reshape(-1).contiguous()), ctypes.c_int(ldi), ctypes.c_int(stridei),
            ptr(stats_t), ctypes.c_int(lds),
            ctypes.c_int(feat_dim), ctypes.c_int(chunk_size),
            ctypes.c_int(scf), ctypes.c_int(cmn_window),
            ctypes.c_int(num_frags), ctypes.c_int(num_lanes),
            null())
        torch.cuda.synchronize()

        ref_full = ref_compute_cmvn_stats(data_t.cpu().numpy(), lane_cfg,
                                           feat_dim, chunk_size, scf, num_frags,
                                           existing_stats=ref_prev)
        assert check("nonzero start_frame stats", stats_t.cpu()[:lds],
                     torch.from_numpy(ref_full)), "nonzero start_frame mismatch"

    def test_large_chunk(self):
        """Large feat_dim and chunk_size."""
        skip_no_cuda()
        torch.manual_seed(305)
        lib = load_lib()
        feat_dim   = 40
        chunk_size = 64
        scf        = 8
        cmn_window = 48
        num_frags  = (chunk_size + cmn_window) // scf  # 14
        num_lanes  = 2
        num_channels = 2
        ldi      = feat_dim
        stridei  = chunk_size * ldi
        lds      = feat_dim * num_frags * 2

        in_t    = torch.randn(num_lanes, chunk_size, feat_dim, device=DEVICE)
        in_flat = in_t.reshape(-1).contiguous()
        stats_t = torch.zeros(num_channels * lds, device=DEVICE)
        lane_cfgs = [{"channel": 0, "num_chunk_frames": chunk_size, "current_frame": 0},
                     {"channel": 1, "num_chunk_frames": chunk_size, "current_frame": 0}]
        lanes = make_lanes(lane_cfgs)

        lib.triton_batched_compute_cmvn_stats_f32(
            ptr(lanes),
            ptr(in_flat), ctypes.c_int(ldi), ctypes.c_int(stridei),
            ptr(stats_t), ctypes.c_int(lds),
            ctypes.c_int(feat_dim), ctypes.c_int(chunk_size),
            ctypes.c_int(scf), ctypes.c_int(cmn_window),
            ctypes.c_int(num_frags), ctypes.c_int(num_lanes),
            null())
        torch.cuda.synchronize()

        all_ok = True
        for li, cfg in enumerate(lane_cfgs):
            ch  = cfg["channel"]
            ref = ref_compute_cmvn_stats(in_t[li].cpu().numpy(), cfg,
                                          feat_dim, chunk_size, scf, num_frags)
            got = stats_t.cpu()[ch * lds: (ch + 1) * lds]
            ok  = check(f"large chunk lane {li}", got, torch.from_numpy(ref))
            if not ok:
                all_ok = False
        assert all_ok, "large chunk stats mismatch"


# ---------------------------------------------------------------------------
# triton_batched_apply_cmvn_f32
# ---------------------------------------------------------------------------

class TestDispatchBatchedApplyCmvn:
    """Dispatch integration: triton_batched_apply_cmvn_f32."""

    def test_basic_single_lane(self):
        """Single lane, start_frame=0, full window."""
        skip_no_cuda()
        torch.manual_seed(401)
        lib = load_lib()
        feat_dim    = 8
        chunk_size  = 16
        scf         = 4
        cmvn_window = 8
        num_frags   = (chunk_size + cmvn_window) // scf  # 6
        num_lanes   = 1
        ldi = feat_dim
        ldo = feat_dim
        stridei = chunk_size * ldi
        strideo = chunk_size * ldo
        lds = feat_dim * num_frags * 2

        data_t   = torch.randn(chunk_size, feat_dim, device=DEVICE)
        out_t    = torch.zeros_like(data_t)
        lane_cfg = {"channel": 0, "num_chunk_frames": chunk_size, "current_frame": 0}
        lanes    = make_lanes([lane_cfg])

        ref_stats = ref_compute_cmvn_stats(data_t.cpu().numpy(), lane_cfg,
                                            feat_dim, chunk_size, scf, num_frags)
        stats_t = torch.from_numpy(ref_stats).to(DEVICE)

        lib.triton_batched_apply_cmvn_f32(
            ptr(lanes),
            ptr(data_t.reshape(-1).contiguous()), ctypes.c_int(ldi), ctypes.c_int(stridei),
            ptr(stats_t), ctypes.c_int(lds),
            ptr(out_t.reshape(-1)), ctypes.c_int(ldo), ctypes.c_int(strideo),
            ctypes.c_int(cmvn_window), ctypes.c_int(feat_dim), ctypes.c_int(chunk_size),
            ctypes.c_int(scf), ctypes.c_int(num_frags), ctypes.c_int(num_lanes),
            null())
        torch.cuda.synchronize()

        ref_out = ref_apply_cmvn(data_t.cpu().numpy(), ref_stats, lane_cfg,
                                  feat_dim, chunk_size, scf, cmvn_window, num_frags)
        assert check("basic apply", out_t.cpu(), torch.from_numpy(ref_out)), \
            "basic apply mismatch"

    def test_multi_lane(self):
        """Multiple lanes."""
        skip_no_cuda()
        torch.manual_seed(402)
        lib = load_lib()
        feat_dim    = 6
        chunk_size  = 12
        scf         = 3
        cmvn_window = 9
        num_frags   = (chunk_size + cmvn_window) // scf  # 7
        num_lanes   = 3
        num_channels = 3
        ldi = feat_dim
        ldo = feat_dim
        stridei = chunk_size * ldi
        strideo = chunk_size * ldo
        lds = feat_dim * num_frags * 2

        in_t    = torch.randn(num_lanes, chunk_size, feat_dim, device=DEVICE)
        out_t   = torch.zeros_like(in_t)
        stats_t = torch.zeros(num_channels * lds, device=DEVICE)
        lane_cfgs = [{"channel": 0, "num_chunk_frames": chunk_size, "current_frame": 0},
                     {"channel": 1, "num_chunk_frames": chunk_size, "current_frame": 0},
                     {"channel": 2, "num_chunk_frames": chunk_size, "current_frame": 0}]
        lanes = make_lanes(lane_cfgs)

        for li, cfg in enumerate(lane_cfgs):
            ch = cfg["channel"]
            rs = ref_compute_cmvn_stats(in_t[li].cpu().numpy(), cfg,
                                         feat_dim, chunk_size, scf, num_frags)
            stats_t[ch * lds: (ch + 1) * lds] = torch.from_numpy(rs).to(DEVICE)

        lib.triton_batched_apply_cmvn_f32(
            ptr(lanes),
            ptr(in_t.reshape(-1).contiguous()), ctypes.c_int(ldi), ctypes.c_int(stridei),
            ptr(stats_t), ctypes.c_int(lds),
            ptr(out_t.reshape(-1)), ctypes.c_int(ldo), ctypes.c_int(strideo),
            ctypes.c_int(cmvn_window), ctypes.c_int(feat_dim), ctypes.c_int(chunk_size),
            ctypes.c_int(scf), ctypes.c_int(num_frags), ctypes.c_int(num_lanes),
            null())
        torch.cuda.synchronize()

        all_ok = True
        for li, cfg in enumerate(lane_cfgs):
            ch = cfg["channel"]
            rs = stats_t[ch * lds: (ch + 1) * lds].cpu().numpy()
            ref_out = ref_apply_cmvn(in_t[li].cpu().numpy(), rs, cfg,
                                      feat_dim, chunk_size, scf, cmvn_window, num_frags)
            ok = check(f"multi-lane {li}", out_t[li].cpu(), torch.from_numpy(ref_out))
            if not ok:
                all_ok = False
        assert all_ok, "multi-lane apply mismatch"

    def test_window_subtraction(self):
        """Window subtraction active (frame >= cmvn_window)."""
        skip_no_cuda()
        torch.manual_seed(403)
        lib = load_lib()
        feat_dim    = 8
        chunk_size  = 32
        scf         = 4
        cmvn_window = 8
        num_frags   = (chunk_size + cmvn_window) // scf  # 10
        num_lanes   = 1
        ldi = feat_dim
        ldo = feat_dim
        stridei = chunk_size * ldi
        strideo = chunk_size * ldo
        lds = feat_dim * num_frags * 2

        data_t   = torch.randn(chunk_size, feat_dim, device=DEVICE)
        out_t    = torch.zeros_like(data_t)
        lane_cfg = {"channel": 0, "num_chunk_frames": chunk_size, "current_frame": 0}
        lanes    = make_lanes([lane_cfg])

        ref_stats = ref_compute_cmvn_stats(data_t.cpu().numpy(), lane_cfg,
                                            feat_dim, chunk_size, scf, num_frags)
        stats_t = torch.from_numpy(ref_stats).to(DEVICE)

        lib.triton_batched_apply_cmvn_f32(
            ptr(lanes),
            ptr(data_t.reshape(-1).contiguous()), ctypes.c_int(ldi), ctypes.c_int(stridei),
            ptr(stats_t), ctypes.c_int(lds),
            ptr(out_t.reshape(-1)), ctypes.c_int(ldo), ctypes.c_int(strideo),
            ctypes.c_int(cmvn_window), ctypes.c_int(feat_dim), ctypes.c_int(chunk_size),
            ctypes.c_int(scf), ctypes.c_int(num_frags), ctypes.c_int(num_lanes),
            null())
        torch.cuda.synchronize()

        ref_out = ref_apply_cmvn(data_t.cpu().numpy(), ref_stats, lane_cfg,
                                  feat_dim, chunk_size, scf, cmvn_window, num_frags)
        assert check("window subtraction", out_t.cpu(), torch.from_numpy(ref_out)), \
            "window subtraction mismatch"

    def test_partial_chunk(self):
        """Partial chunk (only active frames output)."""
        skip_no_cuda()
        torch.manual_seed(404)
        lib = load_lib()
        feat_dim    = 4
        chunk_size  = 20
        scf         = 4
        cmvn_window = 16
        num_frags   = (chunk_size + cmvn_window) // scf  # 9
        num_lanes   = 1
        num_active  = 13
        ldi = feat_dim
        ldo = feat_dim
        stridei = chunk_size * ldi
        strideo = chunk_size * ldo
        lds = feat_dim * num_frags * 2

        data_t   = torch.randn(chunk_size, feat_dim, device=DEVICE)
        out_t    = torch.zeros_like(data_t)
        lane_cfg = {"channel": 0, "num_chunk_frames": num_active, "current_frame": 0}
        lanes    = make_lanes([lane_cfg])

        ref_stats = ref_compute_cmvn_stats(data_t.cpu().numpy(), lane_cfg,
                                            feat_dim, chunk_size, scf, num_frags)
        stats_t = torch.from_numpy(ref_stats).to(DEVICE)

        lib.triton_batched_apply_cmvn_f32(
            ptr(lanes),
            ptr(data_t.reshape(-1).contiguous()), ctypes.c_int(ldi), ctypes.c_int(stridei),
            ptr(stats_t), ctypes.c_int(lds),
            ptr(out_t.reshape(-1)), ctypes.c_int(ldo), ctypes.c_int(strideo),
            ctypes.c_int(cmvn_window), ctypes.c_int(feat_dim), ctypes.c_int(chunk_size),
            ctypes.c_int(scf), ctypes.c_int(num_frags), ctypes.c_int(num_lanes),
            null())
        torch.cuda.synchronize()

        ref_out = ref_apply_cmvn(data_t.cpu().numpy(), ref_stats, lane_cfg,
                                  feat_dim, chunk_size, scf, cmvn_window, num_frags)
        assert check("partial chunk (active)", out_t[:num_active].cpu(),
                     torch.from_numpy(ref_out[:num_active])), "partial chunk mismatch"

    def test_large_feat(self):
        """Large feature dimension (feat_dim=80)."""
        skip_no_cuda()
        torch.manual_seed(405)
        lib = load_lib()
        feat_dim    = 80
        chunk_size  = 16
        scf         = 4
        cmvn_window = 8
        num_frags   = (chunk_size + cmvn_window) // scf  # 6
        num_lanes   = 2
        num_channels = 2
        ldi = feat_dim
        ldo = feat_dim
        stridei = chunk_size * ldi
        strideo = chunk_size * ldo
        lds = feat_dim * num_frags * 2

        in_t    = torch.randn(num_lanes, chunk_size, feat_dim, device=DEVICE)
        out_t   = torch.zeros_like(in_t)
        stats_t = torch.zeros(num_channels * lds, device=DEVICE)
        lane_cfgs = [{"channel": 0, "num_chunk_frames": chunk_size, "current_frame": 0},
                     {"channel": 1, "num_chunk_frames": chunk_size, "current_frame": 0}]
        lanes = make_lanes(lane_cfgs)

        for li, cfg in enumerate(lane_cfgs):
            ch = cfg["channel"]
            rs = ref_compute_cmvn_stats(in_t[li].cpu().numpy(), cfg,
                                         feat_dim, chunk_size, scf, num_frags)
            stats_t[ch * lds: (ch + 1) * lds] = torch.from_numpy(rs).to(DEVICE)

        lib.triton_batched_apply_cmvn_f32(
            ptr(lanes),
            ptr(in_t.reshape(-1).contiguous()), ctypes.c_int(ldi), ctypes.c_int(stridei),
            ptr(stats_t), ctypes.c_int(lds),
            ptr(out_t.reshape(-1)), ctypes.c_int(ldo), ctypes.c_int(strideo),
            ctypes.c_int(cmvn_window), ctypes.c_int(feat_dim), ctypes.c_int(chunk_size),
            ctypes.c_int(scf), ctypes.c_int(num_frags), ctypes.c_int(num_lanes),
            null())
        torch.cuda.synchronize()

        all_ok = True
        for li, cfg in enumerate(lane_cfgs):
            ch = cfg["channel"]
            rs = stats_t[ch * lds: (ch + 1) * lds].cpu().numpy()
            ref_out = ref_apply_cmvn(in_t[li].cpu().numpy(), rs, cfg,
                                      feat_dim, chunk_size, scf, cmvn_window, num_frags)
            ok = check(f"large feat lane {li}", out_t[li].cpu(), torch.from_numpy(ref_out))
            if not ok:
                all_ok = False
        assert all_ok, "large feat apply mismatch"


# ---------------------------------------------------------------------------
# End-to-end: compute_stats → apply_cmvn
# ---------------------------------------------------------------------------

class TestDispatchBatchedCmvnE2E:
    """End-to-end dispatch test: compute_stats → apply_cmvn."""

    def test_e2e_single_lane(self):
        """E2E: compute_stats then apply_cmvn, single lane."""
        skip_no_cuda()
        torch.manual_seed(501)
        lib = load_lib()
        feat_dim    = 16
        chunk_size  = 32
        scf         = 4
        cmvn_window = 16
        num_frags   = (chunk_size + cmvn_window) // scf  # 12
        num_lanes   = 1
        num_channels = 1
        ldi = feat_dim
        ldo = feat_dim
        stridei = chunk_size * ldi
        strideo = chunk_size * ldo
        lds = feat_dim * num_frags * 2

        data_t  = torch.randn(chunk_size, feat_dim, device=DEVICE)
        out_t   = torch.zeros_like(data_t)
        stats_t = torch.zeros(num_channels * lds, device=DEVICE)
        lane_cfg = {"channel": 0, "num_chunk_frames": chunk_size, "current_frame": 0}
        lanes    = make_lanes([lane_cfg])

        lib.triton_batched_compute_cmvn_stats_f32(
            ptr(lanes),
            ptr(data_t.reshape(-1).contiguous()), ctypes.c_int(ldi), ctypes.c_int(stridei),
            ptr(stats_t), ctypes.c_int(lds),
            ctypes.c_int(feat_dim), ctypes.c_int(chunk_size),
            ctypes.c_int(scf), ctypes.c_int(cmvn_window),
            ctypes.c_int(num_frags), ctypes.c_int(num_lanes),
            null())

        lib.triton_batched_apply_cmvn_f32(
            ptr(lanes),
            ptr(data_t.reshape(-1).contiguous()), ctypes.c_int(ldi), ctypes.c_int(stridei),
            ptr(stats_t), ctypes.c_int(lds),
            ptr(out_t.reshape(-1)), ctypes.c_int(ldo), ctypes.c_int(strideo),
            ctypes.c_int(cmvn_window), ctypes.c_int(feat_dim), ctypes.c_int(chunk_size),
            ctypes.c_int(scf), ctypes.c_int(num_frags), ctypes.c_int(num_lanes),
            null())
        torch.cuda.synchronize()

        data_np   = data_t.cpu().numpy()
        ref_stats = ref_compute_cmvn_stats(data_np, lane_cfg, feat_dim, chunk_size, scf, num_frags)
        ref_out   = ref_apply_cmvn(data_np, ref_stats, lane_cfg,
                                    feat_dim, chunk_size, scf, cmvn_window, num_frags)
        assert check("e2e single lane", out_t.cpu(), torch.from_numpy(ref_out), atol=5e-3), \
            "e2e single lane mismatch"

    def test_e2e_multi_lane(self):
        """E2E: compute_stats then apply_cmvn, multiple lanes."""
        skip_no_cuda()
        torch.manual_seed(502)
        lib = load_lib()
        feat_dim    = 8
        chunk_size  = 24
        scf         = 4
        cmvn_window = 16
        num_frags   = (chunk_size + cmvn_window) // scf  # 10
        num_lanes   = 3
        num_channels = 3
        ldi = feat_dim
        ldo = feat_dim
        stridei = chunk_size * ldi
        strideo = chunk_size * ldo
        lds = feat_dim * num_frags * 2

        in_t    = torch.randn(num_lanes, chunk_size, feat_dim, device=DEVICE)
        out_t   = torch.zeros_like(in_t)
        stats_t = torch.zeros(num_channels * lds, device=DEVICE)
        lane_cfgs = [{"channel": 0, "num_chunk_frames": chunk_size, "current_frame": 0},
                     {"channel": 1, "num_chunk_frames": chunk_size, "current_frame": 0},
                     {"channel": 2, "num_chunk_frames": chunk_size, "current_frame": 0}]
        lanes = make_lanes(lane_cfgs)

        lib.triton_batched_compute_cmvn_stats_f32(
            ptr(lanes),
            ptr(in_t.reshape(-1).contiguous()), ctypes.c_int(ldi), ctypes.c_int(stridei),
            ptr(stats_t), ctypes.c_int(lds),
            ctypes.c_int(feat_dim), ctypes.c_int(chunk_size),
            ctypes.c_int(scf), ctypes.c_int(cmvn_window),
            ctypes.c_int(num_frags), ctypes.c_int(num_lanes),
            null())

        lib.triton_batched_apply_cmvn_f32(
            ptr(lanes),
            ptr(in_t.reshape(-1).contiguous()), ctypes.c_int(ldi), ctypes.c_int(stridei),
            ptr(stats_t), ctypes.c_int(lds),
            ptr(out_t.reshape(-1)), ctypes.c_int(ldo), ctypes.c_int(strideo),
            ctypes.c_int(cmvn_window), ctypes.c_int(feat_dim), ctypes.c_int(chunk_size),
            ctypes.c_int(scf), ctypes.c_int(num_frags), ctypes.c_int(num_lanes),
            null())
        torch.cuda.synchronize()

        all_ok = True
        for li, cfg in enumerate(lane_cfgs):
            ch  = cfg["channel"]
            ref_s = ref_compute_cmvn_stats(in_t[li].cpu().numpy(), cfg,
                                            feat_dim, chunk_size, scf, num_frags)
            ref_out = ref_apply_cmvn(in_t[li].cpu().numpy(), ref_s, cfg,
                                      feat_dim, chunk_size, scf, cmvn_window, num_frags)
            ok = check(f"e2e lane {li}", out_t[li].cpu(), torch.from_numpy(ref_out), atol=5e-3)
            if not ok:
                all_ok = False
        assert all_ok, "e2e multi-lane mismatch"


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
        TestDispatchBatchedComputeCmvnStats(),
        TestDispatchBatchedApplyCmvn(),
        TestDispatchBatchedCmvnE2E(),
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
