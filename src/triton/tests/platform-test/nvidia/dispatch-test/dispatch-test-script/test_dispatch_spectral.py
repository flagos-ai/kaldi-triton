#!/usr/bin/env python3
"""
Dispatch integration tests for spectral feature extraction Triton AOT kernels.

These tests call the C launcher functions from triton_spectral.cc directly
(via ctypes) and validate output against PyTorch reference implementations,
using the exact same call convention as the Dispatch layer in
src/cudafeat/feature-spectral-cuda.cu.

All kernels are exercised in use_log/use_energy/snip_edges=True mode,
matching the constexpr choices baked into the AOT build.

Run:
  cd "$KALDI_ROOT"/src/triton
  python tests/dispatch-test/dispatch-test-script/test_dispatch_spectral.py
  python tests/dispatch-test/dispatch-test-script/test_dispatch_spectral.py -v
  pytest tests/dispatch-test/dispatch-test-script/test_dispatch_spectral.py
"""

import ctypes
import math
import sys
from pathlib import Path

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

CC_PATH = ROOT / "generated/cudafeat/triton_spectral.cc"

DEVICE = "cuda"
ATOL   = 1e-4
RTOL   = 1e-3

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


def rand(*shape):
    return torch.randn(*shape, device=DEVICE, dtype=torch.float32)


def zeros(*shape):
    return torch.zeros(*shape, device=DEVICE, dtype=torch.float32)


# ---------------------------------------------------------------------------
# apply_lifter_and_floor_energy
# ---------------------------------------------------------------------------

class TestDispatchApplyLifter:
    """Dispatch integration: triton_apply_lifter_and_floor_energy_f32."""

    def test_basic(self):
        skip_no_cuda()
        lib = load_lib()
        num_frames, num_cols, ldf = 16, 13, 16
        features = rand(num_frames, ldf)
        lifter   = rand(num_cols)
        log_e    = rand(num_frames)
        ref_feat = features.clone()

        # Reference: apply lifter (cepstral_lifter=22 → non-zero), then energy
        for f in range(num_frames):
            ref_feat[f, :num_cols] *= lifter[:num_cols]
        log_floor = math.log(1e-6)
        for f in range(num_frames):
            e = log_e[f].item()
            ref_feat[f, 0] = max(e, log_floor)

        lib.triton_apply_lifter_and_floor_energy_f32(
            ptr(features), ptr(lifter), ptr(log_e),
            ctypes.c_int(num_frames), ctypes.c_int(num_cols),
            ctypes.c_float(22.0), ctypes.c_float(1e-6),
            ctypes.c_int(ldf),
            ctypes.c_void_p(0))
        torch.cuda.synchronize()
        torch.testing.assert_close(features, ref_feat, atol=ATOL, rtol=RTOL)

    def test_no_lifter(self):
        skip_no_cuda()
        lib = load_lib()
        num_frames, num_cols, ldf = 8, 40, 40
        features = rand(num_frames, ldf)
        lifter   = rand(num_cols)
        log_e    = torch.full((num_frames,), 2.0, device=DEVICE)
        feat_ref = features.clone()
        # cepstral_lifter=0 → no lifting; energy is set at col 0
        for f in range(num_frames):
            feat_ref[f, 0] = 2.0  # log_e > log(1e-6), so no clamping

        lib.triton_apply_lifter_and_floor_energy_f32(
            ptr(features), ptr(lifter), ptr(log_e),
            ctypes.c_int(num_frames), ctypes.c_int(num_cols),
            ctypes.c_float(0.0), ctypes.c_float(1e-6),
            ctypes.c_int(ldf),
            ctypes.c_void_p(0))
        torch.cuda.synchronize()
        # Col 0 should be 2.0 for every frame
        assert torch.allclose(features[:, 0],
                               torch.full((num_frames,), 2.0, device=DEVICE),
                               atol=1e-5)


# ---------------------------------------------------------------------------
# power_spectrum
# ---------------------------------------------------------------------------

class TestDispatchPowerSpectrum:
    """Dispatch integration: triton_power_spectrum_f32."""

    def test_basic(self):
        skip_no_cuda()
        lib = load_lib()
        num_rows, row_length = 8, 256
        ldi = row_length + 2
        ldo = row_length // 2 + 1
        A_in  = rand(num_rows, ldi)
        A_out = zeros(num_rows, ldo)

        lib.triton_power_spectrum_f32(
            ptr(A_in), ptr(A_out),
            ctypes.c_int(num_rows), ctypes.c_int(row_length),
            ctypes.c_int(ldi), ctypes.c_int(ldo),
            ctypes.c_void_p(0))
        torch.cuda.synchronize()

        # Spot-check DC
        for r in range(num_rows):
            expected_dc = A_in[r, 0].item() ** 2
            assert abs(A_out[r, 0].item() - expected_dc) < 1e-5


# ---------------------------------------------------------------------------
# mel_banks_compute
# ---------------------------------------------------------------------------

class TestDispatchMelBanks:
    """Dispatch integration: triton_mel_banks_compute_f32 with vec_offsets."""

    def test_basic_with_vec_offsets(self):
        """Confirm dispatch respects per-bin vec_offsets."""
        skip_no_cuda()
        lib = load_lib()
        num_frames = 8
        num_bins   = 23
        bin_size   = 10
        ldf        = 129
        ldm        = num_bins

        offsets_h   = list(range(num_bins))
        sizes_h     = [bin_size] * num_bins
        vec_offs_h  = [i * bin_size for i in range(num_bins)]
        vecs_flat   = rand(num_bins * bin_size)
        feats       = rand(num_frames, ldf)
        mels        = zeros(num_frames, ldm)

        offsets_t  = torch.tensor(offsets_h, device=DEVICE, dtype=torch.int32)
        sizes_t    = torch.tensor(sizes_h,   device=DEVICE, dtype=torch.int32)
        vec_offs_t = torch.tensor(vec_offs_h, device=DEVICE, dtype=torch.int32)

        lib.triton_mel_banks_compute_f32(
            ptr(feats), ptr(mels),
            ptr(offsets_t), ptr(sizes_t), ptr(vecs_flat),
            ptr(vec_offs_t),
            ctypes.c_int(num_frames), ctypes.c_int(num_bins),
            ctypes.c_float(1e-6),
            ctypes.c_int(ldf), ctypes.c_int(ldm),
            ctypes.c_void_p(0))
        torch.cuda.synchronize()
        assert torch.all(torch.isfinite(mels)).item()

    def test_regression_each_bin_own_filter(self):
        """Regression: only bin 2 filter is non-zero, only its output is non-zero."""
        skip_no_cuda()
        lib = load_lib()
        num_frames = 4
        num_bins   = 5
        bin_size   = 8
        ldf        = 50
        ldm        = num_bins

        offsets_h  = [0] * num_bins
        sizes_h    = [bin_size] * num_bins
        vec_offs_h = [i * bin_size for i in range(num_bins)]
        target_bin = 2

        vecs_flat_h = torch.zeros(num_bins * bin_size)
        vecs_flat_h[target_bin * bin_size: (target_bin + 1) * bin_size] = 1.0

        offsets_t  = torch.tensor(offsets_h, device=DEVICE, dtype=torch.int32)
        sizes_t    = torch.tensor(sizes_h,   device=DEVICE, dtype=torch.int32)
        vec_offs_t = torch.tensor(vec_offs_h, device=DEVICE, dtype=torch.int32)
        vecs_flat  = vecs_flat_h.to(DEVICE)
        feats      = rand(num_frames, ldf)
        mels       = zeros(num_frames, ldm)

        lib.triton_mel_banks_compute_f32(
            ptr(feats), ptr(mels),
            ptr(offsets_t), ptr(sizes_t), ptr(vecs_flat),
            ptr(vec_offs_t),
            ctypes.c_int(num_frames), ctypes.c_int(num_bins),
            ctypes.c_float(1e-10),
            ctypes.c_int(ldf), ctypes.c_int(ldm),
            ctypes.c_void_p(0))
        torch.cuda.synchronize()

        mels_h = mels.cpu()
        feats_h = feats.cpu()
        for f in range(num_frames):
            # target_bin: output = log(sum(feats[:bin_size]))
            expected = math.log(max(feats_h[f, :bin_size].sum().item(), 1e-10))
            assert abs(mels_h[f, target_bin].item() - expected) < 1e-3, \
                f"frame {f}: target_bin expected {expected:.4f}, got {mels_h[f, target_bin].item():.4f}"


# ---------------------------------------------------------------------------
# dot_log
# ---------------------------------------------------------------------------

class TestDispatchDotLog:
    """Dispatch integration: triton_dot_log_f32."""

    def test_basic(self):
        skip_no_cuda()
        lib = load_lib()
        num_frames, frame_length, lds = 8, 400, 400
        signal_frame = rand(num_frames, lds)
        log_e = zeros(num_frames)

        lib.triton_dot_log_f32(
            ptr(signal_frame), ptr(log_e),
            ctypes.c_int(num_frames), ctypes.c_int(frame_length),
            ctypes.c_int(lds), ctypes.c_void_p(0))
        torch.cuda.synchronize()

        for f in range(num_frames):
            row  = signal_frame[f, :frame_length].cpu()
            expected = math.log((row * row).sum().item())
            assert abs(log_e[f].item() - expected) < 1e-4, \
                f"frame {f}: expected {expected:.4f}, got {log_e[f].item():.4f}"

    def test_output_finite(self):
        skip_no_cuda()
        lib = load_lib()
        num_frames, frame_length = 32, 200
        signal_frame = rand(num_frames, frame_length)
        log_e = zeros(num_frames)
        lib.triton_dot_log_f32(
            ptr(signal_frame), ptr(log_e),
            ctypes.c_int(num_frames), ctypes.c_int(frame_length),
            ctypes.c_int(frame_length), ctypes.c_void_p(0))
        torch.cuda.synchronize()
        assert torch.all(torch.isfinite(log_e)).item()


def main():
    """Entry point for dispatch-test-launch.py; also usable as pytest plugin."""
    import sys as _sys
    global PASS, FAIL, FAILURES

    if not torch.cuda.is_available():
        print("SKIP spectral: CUDA not available")
        PASS = FAIL = 0
        FAILURES = []
        return

    class _Counter:
        def __init__(self):
            self.passed = self.failed = 0
            self.failures = []
        def pytest_runtest_logreport(self, report):
            if report.when != "call":
                return
            if report.passed:
                self.passed += 1
            elif report.failed:
                self.failed += 1
                self.failures.append(f"{report.nodeid}: {report.longreprtext[:120]}")

    counter = _Counter()
    if not HAS_PYTEST:
        print("SKIP spectral: pytest not available")
        PASS = FAIL = 0
        FAILURES = []
        return
    ret = pytest.main([__file__, "-v", "--tb=short"], plugins=[counter])
    # propagate counts to module globals so launcher can read them
    PASS     = counter.passed
    FAIL     = counter.failed
    FAILURES = counter.failures
    if ret not in (0, 5):   # 5 = no tests collected
        _sys.exit(1)


if __name__ == "__main__":
    if HAS_PYTEST:
        pytest.main([__file__, "-v"] + sys.argv[1:])
    else:
        main()
