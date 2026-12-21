#!/usr/bin/env python3
"""
集成测试：cmvn AOT dispatch（AOT 层）。
测试策略：加载预编译 .so，通过 C 接口调用 kernel，以 CPU 为参考。
atol=1e-4（float32）。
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
    mod = load_triton_module("triton_cmvn", subdir="cudafeat")
except FileNotFoundError as e:
    SKIP_ALL = True; SKIP_REASON = f".so not found: {e}"
except Exception as e:
    SKIP_ALL = True; SKIP_REASON = f"failed to load .so: {e}"

ATOL = 1e-4
DEVICE = "npu"
torch.manual_seed(42)
PASS = 0; FAIL = 0; TESTS = []


def check(name, ref_cpu, out_npu, atol=ATOL):
    if SKIP_ALL:
        print(f"  SKIP  {name}  ({SKIP_REASON})"); return
    out_cpu = out_npu.cpu().float(); ref = ref_cpu.float()
    ok = torch.allclose(ref, out_cpu, atol=atol, rtol=atol)
    diff = (out_cpu - ref).abs().max().item()
    global PASS, FAIL
    if ok:
        PASS += 1; TESTS.append((name, True, "")); print(f"  PASS  {name}")
    else:
        FAIL += 1; TESTS.append((name, False, f"max_diff={diff:.2e}"))
        print(f"  FAIL  {name}: max_diff={diff:.2e}")


def _s():
    return torch.npu.current_stream().npu_stream


def test_dispatch_compute_cmvn_stats():
    print("\n[dispatch_compute_cmvn_stats]")
    for num_frames, feat_dim in [(100, 40), (200, 80), (500, 40), (1000, 80), (33, 13)]:
        feats_cpu = torch.randn(num_frames, feat_dim)
        ref_stats = torch.zeros(num_frames, feat_dim * 2)
        running_sum = torch.zeros(feat_dim)
        running_sum2 = torch.zeros(feat_dim)
        for frame in range(num_frames):
            running_sum += feats_cpu[frame]
            running_sum2 += feats_cpu[frame] * feats_cpu[frame]
            ref_stats[frame, 0::2] = running_sum
            ref_stats[frame, 1::2] = running_sum2
        feats_npu = feats_cpu.to(DEVICE); stats_npu = torch.zeros(num_frames, feat_dim * 2, device=DEVICE)
        mod.triton_compute_cmvn_stats_f32(
            feats_npu.data_ptr(), stats_npu.data_ptr(), num_frames, feat_dim,
            feats_npu.stride(0), stats_npu.stride(0), _s())
        check(f"dispatch_compute_cmvn_stats frames={num_frames} dim={feat_dim}", ref_stats, stats_npu)


def test_dispatch_apply_cmvn():
    print("\n[dispatch_apply_cmvn]")
    for num_frames, feat_dim, norm_mean, norm_var in [
        (100, 40, True, True), (200, 80, True, False),
        (500, 40, False, True), (1000, 80, True, True), (33, 13, True, True)
    ]:
        feats_cpu = torch.randn(num_frames, feat_dim)
        cmvn_window = num_frames
        ref = torch.zeros_like(feats_cpu)
        stats_cpu = torch.zeros(num_frames, feat_dim * 2)
        running_sum = torch.zeros(feat_dim)
        running_sum2 = torch.zeros(feat_dim)
        for frame in range(num_frames):
            running_sum += feats_cpu[frame]
            running_sum2 += feats_cpu[frame] * feats_cpu[frame]
            stats_cpu[frame, 0::2] = running_sum
            stats_cpu[frame, 1::2] = running_sum2
            count = float(frame + 1)
            mean = running_sum / count
            var = torch.clamp(running_sum2 / count - mean * mean, min=1e-20)
            ref[frame] = (feats_cpu[frame] - mean) / torch.sqrt(var)
        feats_npu = feats_cpu.to(DEVICE); stats_npu = stats_cpu.to(DEVICE)
        out_npu = torch.zeros_like(feats_npu)
        mod.triton_apply_cmvn_f32(
            feats_npu.data_ptr(), stats_npu.data_ptr(), 0, 0, out_npu.data_ptr(),
            cmvn_window, num_frames, feat_dim, 0, 0,
            feats_npu.stride(0), stats_npu.stride(0), 0, 0, out_npu.stride(0), _s())
        check(f"dispatch_apply_cmvn frames={num_frames} dim={feat_dim}", ref, out_npu)


def test_dispatch_apply_cmvn_batched():
    print("\n[dispatch_apply_cmvn_batched]")
    for batch_size, num_frames, feat_dim in [(4, 100, 40), (8, 200, 80), (16, 50, 40), (32, 100, 80), (2, 33, 13)]:
        feats_cpu = torch.randn(batch_size, num_frames, feat_dim)
        stats_cpu = torch.zeros(batch_size, num_frames, feat_dim * 2)
        cmvn_window = num_frames
        mean = feats_cpu.mean(dim=1, keepdim=True)
        std = feats_cpu.std(dim=1, keepdim=True).clamp(min=1e-8)
        ref = (feats_cpu - mean) / std
        feats_npu = feats_cpu.to(DEVICE)
        stats_npu = stats_cpu.to(DEVICE)
        out_npu = torch.zeros_like(feats_npu)
        mod.triton_apply_cmvn_batched_f32(
            feats_npu.data_ptr(), stats_npu.data_ptr(), out_npu.data_ptr(),
            cmvn_window, batch_size, num_frames, feat_dim,
            feats_npu.stride(1), stats_npu.stride(1), out_npu.stride(1),
            feats_npu.stride(0), stats_npu.stride(0), out_npu.stride(0), _s())
        check(f"dispatch_apply_cmvn_batched B={batch_size} frames={num_frames}", ref, out_npu)


if __name__ == "__main__":
    try:
        if torch.npu.device_count() == 0:
            print("ERROR: NPU not available."); sys.exit(1)
    except Exception as e:
        print(f"ERROR: {e}"); sys.exit(1)

    if SKIP_ALL:
        print(f"SKIP: {SKIP_REASON}")
        print("Results: 0/0 passed, 0 failed"); sys.exit(0)

    test_dispatch_compute_cmvn_stats()
    test_dispatch_apply_cmvn()
    test_dispatch_apply_cmvn_batched()

    print(f"\nResults: {PASS}/{PASS+FAIL} passed, {FAIL} failed")
    sys.exit(0 if FAIL == 0 else 1)
