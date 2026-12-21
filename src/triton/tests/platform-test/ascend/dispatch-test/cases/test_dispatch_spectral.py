#!/usr/bin/env python3
"""
集成测试：spectral AOT dispatch（AOT 层）。
测试策略：加载预编译 .so，通过 C 接口调用 kernel，以 CPU 为参考。
atol=1e-4（float32）。
"""
import sys
import math
from pathlib import Path
import torch
import torch_npu  # noqa

ROOT = Path(__file__).parents[7]
sys.path.insert(0, str(ROOT / "src" / "triton"))

SKIP_ALL = False
SKIP_REASON = ""
try:
    from triton_aot_loader import load_triton_module
    mod = load_triton_module("triton_spectral", subdir="cudafeat")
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


def test_dispatch_apply_lifter_and_floor_energy():
    print("\n[dispatch_apply_lifter_and_floor_energy]")
    for num_frames, num_ceps, L in [(10, 8, 22.0), (20, 13, 22.0), (50, 20, 22.0), (100, 40, 22.0), (33, 15, 10.0)]:
        cepstrum_cpu = torch.randn(num_frames, num_ceps)
        lifter_cpu = torch.zeros(num_ceps)
        log_energy_cpu = torch.randn(num_frames).clamp(min=1e-3).log()
        for i in range(num_ceps):
            lifter_cpu[i] = 1.0 + (L / 2.0) * math.sin(math.pi * i / L)
        ref = cepstrum_cpu * lifter_cpu.unsqueeze(0)
        ref[:, 0] = torch.maximum(log_energy_cpu, torch.tensor(math.log(1e-10)))
        cepstrum_npu = cepstrum_cpu.to(DEVICE); lifter_npu = lifter_cpu.to(DEVICE); log_energy_npu = log_energy_cpu.to(DEVICE)
        mod.triton_apply_lifter_and_floor_energy_f32(
            cepstrum_npu.data_ptr(), lifter_npu.data_ptr(), log_energy_npu.data_ptr(),
            num_frames, num_ceps, L, 1e-10, cepstrum_npu.stride(0), _s())
        check(f"dispatch_apply_lifter_and_floor_energy frames={num_frames} ceps={num_ceps}", ref, cepstrum_npu)


def test_dispatch_power_spectrum():
    print("\n[dispatch_power_spectrum]")
    for num_frames, fft_size in [(10, 512), (20, 256), (50, 1024), (100, 512), (33, 128)]:
        fft_cpu = torch.randn(num_frames, fft_size + 1)
        n_out = fft_size // 2 + 1
        real = torch.zeros(num_frames, n_out)
        imag = torch.zeros_like(real)
        real[:, 0] = fft_cpu[:, 0]
        real[:, -1] = fft_cpu[:, fft_size]
        real[:, 1:-1] = fft_cpu[:, 2:fft_size:2]
        imag[:, 1:-1] = fft_cpu[:, 3:fft_size:2]
        ref = real ** 2 + imag ** 2
        fft_npu = fft_cpu.to(DEVICE); out_npu = torch.zeros(num_frames, n_out, device=DEVICE)
        mod.triton_power_spectrum_f32(fft_npu.data_ptr(), out_npu.data_ptr(), num_frames, fft_size, fft_npu.stride(0), out_npu.stride(0), _s())
        check(f"dispatch_power_spectrum frames={num_frames} fft={fft_size}", ref, out_npu)


def test_dispatch_mel_banks_compute():
    print("\n[dispatch_mel_banks_compute]")
    for num_frames, n_fft, n_mel in [(10, 257, 23), (20, 257, 40), (50, 513, 80), (100, 257, 23), (33, 129, 20)]:
        power_cpu = torch.randn(num_frames, n_fft).abs()
        mel_bank_cpu = torch.randn(n_mel, n_fft).abs()
        ref = torch.log(torch.mm(power_cpu, mel_bank_cpu.T).clamp(min=1e-10))
        power_npu = power_cpu.to(DEVICE)
        vecs_flat_npu = mel_bank_cpu.reshape(-1).to(DEVICE)
        offsets_npu = torch.zeros(n_mel, dtype=torch.int32, device=DEVICE)
        sizes_npu = torch.full((n_mel,), n_fft, dtype=torch.int32, device=DEVICE)
        vec_offsets_npu = torch.arange(0, n_mel * n_fft, n_fft, dtype=torch.int32, device=DEVICE)
        out_npu = torch.zeros(num_frames, n_mel, device=DEVICE)
        mod.triton_mel_banks_compute_f32(
            power_npu.data_ptr(), out_npu.data_ptr(), offsets_npu.data_ptr(),
            sizes_npu.data_ptr(), vecs_flat_npu.data_ptr(), vec_offsets_npu.data_ptr(),
            num_frames, n_mel, 1e-10, power_npu.stride(0), out_npu.stride(0), _s())
        check(f"dispatch_mel_banks_compute frames={num_frames}", ref, out_npu)


def test_dispatch_process_window():
    print("\n[dispatch_process_window]")
    for num_frames, frame_len, preemph in [(10, 400, 0.97), (20, 512, 0.97), (50, 400, 0.0), (100, 256, 0.97), (33, 800, 0.5)]:
        wave_cpu = torch.randn(num_frames, frame_len)
        tmp_cpu = torch.zeros_like(wave_cpu)
        window_cpu = torch.hann_window(frame_len)
        ref = wave_cpu.clone()
        if preemph != 0.0:
            orig = ref.clone()
            ref[:, 1:] = orig[:, 1:] - preemph * orig[:, :-1]
        ref = ref * window_cpu.unsqueeze(0)
        wave_npu = wave_cpu.to(DEVICE); tmp_npu = tmp_cpu.to(DEVICE)
        window_npu = window_cpu.to(DEVICE); log_energy_npu = torch.zeros(num_frames, device=DEVICE)
        mod.triton_process_window_f32(
            wave_npu.data_ptr(), tmp_npu.data_ptr(), window_npu.data_ptr(), log_energy_npu.data_ptr(),
            num_frames, frame_len, 0.0, 1e-10, preemph, tmp_npu.stride(0), wave_npu.stride(0), _s())
        check(f"dispatch_process_window frames={num_frames} len={frame_len}", ref, wave_npu)


def test_dispatch_extract_window():
    print("\n[dispatch_extract_window]")
    for sig_len, num_frames, frame_len, frame_shift in [(16000, 10, 400, 160), (8000, 20, 200, 80), (24000, 50, 400, 160), (48000, 100, 800, 320), (3300, 33, 100, 100)]:
        signal_cpu = torch.randn(sig_len)
        ref = torch.zeros(num_frames, frame_len)
        for i in range(num_frames):
            start = i * frame_shift; end = start + frame_len
            if end <= sig_len:
                ref[i] = signal_cpu[start:end]
            else:
                avail = sig_len - start
                if avail > 0:
                    ref[i, :avail] = signal_cpu[start:]
        signal_npu = signal_cpu.to(DEVICE); out_npu = torch.zeros(num_frames, frame_len, device=DEVICE)
        mod.triton_extract_window_f32(signal_npu.data_ptr(), out_npu.data_ptr(), num_frames, frame_shift, frame_len, frame_len, frame_len, 0, sig_len, out_npu.stride(0), _s())
        check(f"dispatch_extract_window sig={sig_len} frames={num_frames}", ref, out_npu)


def test_dispatch_dot_log():
    print("\n[dispatch_dot_log]")
    for num_frames, n in [(10, 23), (20, 40), (50, 80), (100, 23), (33, 20)]:
        a_cpu = torch.randn(num_frames, n).abs() + 1e-6
        ref = torch.log((a_cpu * a_cpu).sum(dim=1))
        a_npu = a_cpu.to(DEVICE)
        out_npu = torch.zeros(num_frames, device=DEVICE)
        mod.triton_dot_log_f32(a_npu.data_ptr(), out_npu.data_ptr(), num_frames, n, a_npu.stride(0), _s())
        check(f"dispatch_dot_log frames={num_frames} n={n}", ref, out_npu)


if __name__ == "__main__":
    try:
        if torch.npu.device_count() == 0:
            print("ERROR: NPU not available."); sys.exit(1)
    except Exception as e:
        print(f"ERROR: {e}"); sys.exit(1)

    if SKIP_ALL:
        print(f"SKIP: {SKIP_REASON}")
        print("Results: 0/0 passed, 0 failed"); sys.exit(0)

    test_dispatch_apply_lifter_and_floor_energy()
    test_dispatch_power_spectrum()
    test_dispatch_mel_banks_compute()
    test_dispatch_process_window()
    test_dispatch_extract_window()
    test_dispatch_dot_log()

    print(f"\nResults: {PASS}/{PASS+FAIL} passed, {FAIL} failed")
    sys.exit(0 if FAIL == 0 else 1)
