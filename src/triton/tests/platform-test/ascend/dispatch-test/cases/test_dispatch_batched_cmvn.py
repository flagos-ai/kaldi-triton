#!/usr/bin/env python3
"""Integration tests for batched_cmvn via the new Ascend AOT extension path."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch_npu  # noqa

ROOT = Path(__file__).parents[7]
sys.path.insert(0, str(ROOT / "src" / "triton"))

from kernels.cudafeat import batched_cmvn as batched_cmvn_ops

DEVICE = "npu"
PASS = 0
FAIL = 0
torch.manual_seed(42)
GENERATED = ROOT / "src" / "triton" / "generated" / "cudafeat"
MANIFEST_PATH = GENERATED / "triton_batched_cmvn_npu_rt.json"
COMPILE_SCRIPT = ROOT / "src" / "triton" / "aot" / "ascend" / "compile_npu_rt.py"
EXPECTED_KERNELS = {"batched_compute_cmvn_stats_kernel_f32", "batched_apply_cmvn_kernel_f32"}


def _ensure_module():
    if not MANIFEST_PATH.exists():
        proc = subprocess.run(
            [sys.executable, str(COMPILE_SCRIPT), "--only", "batched_cmvn"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            env=os.environ.copy(),
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr or proc.stdout or f"compile failed: {proc.returncode}")
    payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    kernels = payload.get("kernels", [])
    entry_names = {k["entry_name"] for k in kernels} if isinstance(kernels, list) else set(kernels)
    missing = sorted(EXPECTED_KERNELS - entry_names)
    if missing:
        raise RuntimeError(f"manifest missing kernels: {missing}")
    return batched_cmvn_ops


MOD = _ensure_module()


def _make_lanes(lanes_list):
    flat = []
    for lane in lanes_list:
        flat.extend([
            lane.get("channel", 0),
            lane.get("num_chunk_samples", 0),
            lane.get("current_sample", 0),
            lane.get("num_chunk_frames", 0),
            lane.get("current_frame", 0),
            lane.get("last", 0),
            lane.get("first", 0),
        ])
    return torch.tensor(flat, dtype=torch.int32, device=DEVICE)


def _check(name, got, ref, atol=1e-3, rtol=1e-4):
    global PASS, FAIL
    got_np = got.cpu().float().numpy() if isinstance(got, torch.Tensor) else np.array(got)
    ref_np = ref.cpu().float().numpy() if isinstance(ref, torch.Tensor) else np.array(ref)
    max_diff = float(np.abs(got_np - ref_np).max())
    ok = bool(np.allclose(got_np, ref_np, atol=atol, rtol=rtol))
    if ok:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}: max_diff={max_diff:.2e}")


def _ref_compute(data_np, lane_cfg, feat_dim, chunk_size, scf, num_frags, existing_stats=None):
    start_frame = lane_cfg.get("current_frame", 0)
    num_chunk_frames = lane_cfg.get("num_chunk_frames", chunk_size)
    stats = existing_stats.copy() if existing_stats is not None else np.zeros(feat_dim * num_frags * 2, dtype=np.float32)
    for feat in range(feat_dim):
        running = 0.0
        running_sq = 0.0
        if start_frame > 0:
            prev_abs = start_frame - 1
            prev_frag = (prev_abs // scf) % num_frags
            prev_sidx = feat * num_frags + prev_frag
            running = stats[prev_sidx * 2]
            running_sq = stats[prev_sidx * 2 + 1]
        for f in range(chunk_size):
            is_valid = f < num_chunk_frames
            val = data_np[f, feat] if is_valid else 0.0
            running += val
            running_sq += val * val
            is_boundary = (f % scf == scf - 1)
            is_last = (f == num_chunk_frames - 1)
            is_partial_last = is_last and not is_boundary
            if is_valid and (is_boundary or is_last):
                write_sum = running
                write_sum_sq = running_sq
                if is_partial_last:
                    in_frag = f % scf + 1
                    not_in_frag = scf - in_frag
                    write_sum += val * not_in_frag
                    write_sum_sq += val * val * not_in_frag
                abs_frame = start_frame + f
                frag_col = (abs_frame // scf) % num_frags
                sidx = feat * num_frags + frag_col
                stats[sidx * 2] = write_sum
                stats[sidx * 2 + 1] = write_sum_sq
    return stats


def _ref_apply(data_np, stats_np, lane_cfg, feat_dim, chunk_size, scf, cmvn_window, num_frags):
    current_frame = lane_cfg.get("current_frame", 0)
    num_chunk_frames = lane_cfg.get("num_chunk_frames", chunk_size)
    output = np.zeros((chunk_size, feat_dim), dtype=np.float32)
    for f in range(chunk_size):
        if f >= num_chunk_frames:
            break
        frame = current_frame + f
        frag_col = (frame // scf) % num_frags
        old_frag_col = ((frame - cmvn_window) // scf) % num_frags
        window_length = min(frame + 1, cmvn_window)
        for feat in range(feat_dim):
            sidx = feat * num_frags + frag_col
            old_sidx = feat * num_frags + old_frag_col
            sum_x = stats_np[sidx * 2]
            sum_sq = stats_np[sidx * 2 + 1]
            if frame >= cmvn_window:
                sum_x -= stats_np[old_sidx * 2]
                sum_sq -= stats_np[old_sidx * 2 + 1]
            mean = sum_x / window_length
            var = sum_sq / window_length - mean * mean
            var = max(float(var), 1e-20)
            output[f, feat] = (data_np[f, feat] - mean) / np.sqrt(var)
    return output


def test_dispatch_compute_single_lane():
    print("\n[dispatch_compute] single lane")
    feat_dim, chunk_size, scf, cmn_window = 8, 16, 4, 8
    num_frags = (chunk_size + cmn_window) // scf
    ldi = feat_dim
    stridei = chunk_size * ldi
    lds = feat_dim * num_frags * 2
    data = torch.randn(chunk_size, feat_dim, device=DEVICE)
    stats = torch.zeros(lds, device=DEVICE)
    lane_cfg = {"channel": 0, "num_chunk_frames": chunk_size, "current_frame": 0}
    lanes = _make_lanes([lane_cfg])
    MOD.batched_compute_cmvn_stats_npu(
        lanes, data.reshape(1, chunk_size, feat_dim),
        ldi, stridei, stats.view(1, lds), lds, feat_dim, chunk_size,
        scf, cmn_window, num_frags, 1, 1)
    ref = torch.from_numpy(_ref_compute(data.cpu().numpy(), lane_cfg, feat_dim, chunk_size, scf, num_frags))
    _check("dispatch compute single", stats, ref)


def test_dispatch_compute_multi_lane():
    print("\n[dispatch_compute] multi lane")
    feat_dim, chunk_size, scf, cmn_window, num_lanes = 6, 12, 3, 9, 3
    num_frags = (chunk_size + cmn_window) // scf
    ldi = feat_dim
    stridei = chunk_size * ldi
    lds = feat_dim * num_frags * 2
    data = torch.randn(num_lanes, chunk_size, feat_dim, device=DEVICE)
    stats = torch.zeros(num_lanes, lds, device=DEVICE)
    lane_cfgs = [
        {"channel": 0, "num_chunk_frames": chunk_size, "current_frame": 0},
        {"channel": 1, "num_chunk_frames": chunk_size, "current_frame": 0},
        {"channel": 2, "num_chunk_frames": chunk_size, "current_frame": 0},
    ]
    lanes = _make_lanes(lane_cfgs)
    MOD.batched_compute_cmvn_stats_npu(
        lanes, data, ldi, stridei, stats, lds,
        feat_dim, chunk_size, scf, cmn_window, num_frags, num_lanes, num_lanes)
    for i, cfg in enumerate(lane_cfgs):
        ref = torch.from_numpy(_ref_compute(data[i].cpu().numpy(), cfg, feat_dim, chunk_size, scf, num_frags))
        _check(f"dispatch compute lane={i}", stats[i], ref)


def test_dispatch_compute_partial_and_start_frame():
    print("\n[dispatch_compute] partial + start_frame")
    feat_dim, chunk_size, scf, cmn_window, start_frame = 4, 16, 4, 8, 8
    num_frags = (chunk_size + cmn_window) // scf
    ldi = feat_dim
    stridei = chunk_size * ldi
    lds = feat_dim * num_frags * 2
    data = torch.randn(chunk_size, feat_dim, device=DEVICE)
    prev_cfg = {"channel": 0, "num_chunk_frames": start_frame, "current_frame": 0}
    prev = _ref_compute(data[:start_frame].cpu().numpy(), prev_cfg, feat_dim, start_frame, scf, num_frags)
    stats = torch.from_numpy(prev.copy()).to(DEVICE)
    lane_cfg = {"channel": 0, "num_chunk_frames": chunk_size, "current_frame": start_frame}
    lanes = _make_lanes([lane_cfg])
    MOD.batched_compute_cmvn_stats_npu(
        lanes, data.reshape(1, chunk_size, feat_dim),
        ldi, stridei, stats.view(1, lds), lds, feat_dim, chunk_size,
        scf, cmn_window, num_frags, 1, 1)
    ref = torch.from_numpy(_ref_compute(data.cpu().numpy(), lane_cfg, feat_dim, chunk_size, scf, num_frags, existing_stats=prev))
    _check("dispatch compute start_frame", stats, ref)


def test_dispatch_apply_basic_and_windowed():
    print("\n[dispatch_apply] basic + windowed")
    feat_dim, chunk_size, scf, cmvn_window = 8, 32, 4, 8
    num_frags = (chunk_size + cmvn_window) // scf
    ldi = feat_dim
    ldo = feat_dim
    stridei = chunk_size * ldi
    strideo = chunk_size * ldo
    lds = feat_dim * num_frags * 2
    data = torch.randn(chunk_size, feat_dim, device=DEVICE)
    out = torch.zeros_like(data)
    lane_cfg = {"channel": 0, "num_chunk_frames": chunk_size, "current_frame": 0}
    ref_stats = _ref_compute(data.cpu().numpy(), lane_cfg, feat_dim, chunk_size, scf, num_frags)
    stats = torch.from_numpy(ref_stats).to(DEVICE)
    lanes = _make_lanes([lane_cfg])
    MOD.batched_apply_cmvn_npu(
        lanes, data.reshape(1, chunk_size, feat_dim), ldi, stridei,
        stats.view(1, lds), lds, out.reshape(1, chunk_size, feat_dim),
        ldo, strideo, cmvn_window, feat_dim, chunk_size, scf, num_frags, 1, 1)
    ref = torch.from_numpy(_ref_apply(data.cpu().numpy(), ref_stats, lane_cfg, feat_dim, chunk_size, scf, cmvn_window, num_frags))
    _check("dispatch apply basic", out, ref)


def test_dispatch_apply_multi_lane():
    print("\n[dispatch_apply] multi lane")
    feat_dim, chunk_size, scf, cmvn_window, num_lanes = 6, 12, 3, 9, 3
    num_frags = (chunk_size + cmvn_window) // scf
    ldi = feat_dim
    ldo = feat_dim
    stridei = chunk_size * ldi
    strideo = chunk_size * ldo
    lds = feat_dim * num_frags * 2
    data = torch.randn(num_lanes, chunk_size, feat_dim, device=DEVICE)
    out = torch.zeros_like(data)
    stats = torch.zeros(num_lanes, lds, device=DEVICE)
    lane_cfgs = [
        {"channel": 0, "num_chunk_frames": chunk_size, "current_frame": 0},
        {"channel": 1, "num_chunk_frames": chunk_size, "current_frame": 0},
        {"channel": 2, "num_chunk_frames": chunk_size, "current_frame": 0},
    ]
    for i, cfg in enumerate(lane_cfgs):
        stats[i] = torch.from_numpy(_ref_compute(data[i].cpu().numpy(), cfg, feat_dim, chunk_size, scf, num_frags)).to(DEVICE)
    lanes = _make_lanes(lane_cfgs)
    MOD.batched_apply_cmvn_npu(
        lanes, data, ldi, stridei, stats, lds,
        out, ldo, strideo, cmvn_window, feat_dim, chunk_size, scf,
        num_frags, num_lanes, num_lanes)
    for i, cfg in enumerate(lane_cfgs):
        ref = torch.from_numpy(_ref_apply(data[i].cpu().numpy(), stats[i].cpu().numpy(), cfg, feat_dim, chunk_size, scf, cmvn_window, num_frags))
        _check(f"dispatch apply lane={i}", out[i], ref)


def test_dispatch_e2e_pipeline():
    print("\n[dispatch_e2e] compute -> apply")
    feat_dim, chunk_size, scf, cmvn_window, num_lanes = 10, 24, 4, 12, 2
    num_frags = (chunk_size + cmvn_window) // scf
    ldi = feat_dim
    ldo = feat_dim
    stridei = chunk_size * ldi
    strideo = chunk_size * ldo
    lds = feat_dim * num_frags * 2
    data = torch.randn(num_lanes, chunk_size, feat_dim, device=DEVICE)
    out = torch.zeros_like(data)
    stats = torch.zeros(num_lanes, lds, device=DEVICE)
    lane_cfgs = [
        {"channel": 0, "num_chunk_frames": 24, "current_frame": 0},
        {"channel": 1, "num_chunk_frames": 19, "current_frame": 0},
    ]
    lanes = _make_lanes(lane_cfgs)
    MOD.batched_compute_cmvn_stats_npu(
        lanes, data, ldi, stridei, stats, lds,
        feat_dim, chunk_size, scf, cmvn_window, num_frags, num_lanes, num_lanes)
    MOD.batched_apply_cmvn_npu(
        lanes, data, ldi, stridei, stats, lds,
        out, ldo, strideo, cmvn_window, feat_dim, chunk_size, scf,
        num_frags, num_lanes, num_lanes)
    for i, cfg in enumerate(lane_cfgs):
        ref_stats = _ref_compute(data[i].cpu().numpy(), cfg, feat_dim, chunk_size, scf, num_frags)
        ref = torch.from_numpy(_ref_apply(data[i].cpu().numpy(), ref_stats, cfg, feat_dim, chunk_size, scf, cmvn_window, num_frags))
        _check(f"dispatch e2e lane={i}", out[i, :cfg['num_chunk_frames']], ref[:cfg["num_chunk_frames"]])


if __name__ == "__main__":
    if torch.npu.device_count() == 0:
        print("ERROR: NPU not available.")
        sys.exit(1)

    test_dispatch_compute_single_lane()
    test_dispatch_compute_multi_lane()
    test_dispatch_compute_partial_and_start_frame()
    test_dispatch_apply_basic_and_windowed()
    test_dispatch_apply_multi_lane()
    test_dispatch_e2e_pipeline()
    print(f"\nResults: {PASS}/{PASS + FAIL} passed, {FAIL} failed")
    sys.exit(0 if FAIL == 0 else 1)
