#!/usr/bin/env python3
"""
Dispatch integration tests for cudadecoder/batched_nnet3 AOT kernels.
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

ROOT = Path(__file__).parents[5]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parents[1]))

from aot_loader import compile_so, load_lib as _load_lib

CC_PATH = ROOT / "generated/cudadecoder/triton_batched_nnet3.cc"
DEVICE = "cuda"
ATOL = 1e-4
RTOL = 0.0

PASS = 0
FAIL = 0
FAILURES = []

LIB = None


def skip_no_cuda():
    if not torch.cuda.is_available():
        if HAS_PYTEST:
            pytest.skip("CUDA not available")
        print("SKIP: CUDA not available")
        raise SystemExit(0)


def load_lib():
    global LIB
    if LIB is None:
        LIB = _load_lib(compile_so(CC_PATH))
        LIB.triton_build_batch_with_context_f32.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 10 + [ctypes.c_void_p]
        LIB.triton_build_batch_with_context_context_flush_f32.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 9 + [ctypes.c_void_p]
        LIB.triton_save_context_from_batch_f32.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 9 + [ctypes.c_void_p]
    return LIB


def ptr(t):
    return ctypes.c_void_p(t.data_ptr())


def null():
    return ctypes.c_void_p(0)


def check(name, got, ref, atol=ATOL, rtol=RTOL):
    global PASS, FAIL, FAILURES
    got_np = got.detach().cpu().float().numpy()
    ref_np = ref.detach().cpu().float().numpy()
    max_diff = float(np.max(np.abs(got_np - ref_np)))
    ok = bool(np.allclose(got_np, ref_np, atol=atol, rtol=rtol))
    status = "PASS" if ok else "FAIL"
    print(f"  {status}  {name}  max_diff={max_diff:.2e}")
    if ok:
        PASS += 1
    else:
        FAIL += 1
        FAILURES.append(name)
    return ok


def pack_assignments(slot_cfgs, features, ivectors):
    flat = []
    for idx, cfg in enumerate(slot_cfgs):
        flat.extend([
            int(cfg["channel"]),
            int(cfg["n_frames_already_in_context"]),
            int(cfg["n_new_frames"]),
            int(features[idx].data_ptr()),
            int(ivectors[idx].data_ptr()) if ivectors[idx] is not None else 0,
            0,
        ])
    return torch.tensor(flat, dtype=torch.int64, device=DEVICE)


def ref_build(slot_cfgs, contexts, features, ivectors, max_frames, input_dim, ivector_dim, total_left):
    out = torch.zeros(len(slot_cfgs), max_frames, input_dim)
    out_ivectors = torch.zeros(len(slot_cfgs), ivector_dim)
    for b, cfg in enumerate(slot_cfgs):
        n_ctx = cfg["n_frames_already_in_context"]
        n_new = cfg["n_new_frames"]
        left_dup = total_left if n_ctx == 0 else 0
        n_frames = left_dup + n_ctx + n_new
        for iframe in range(n_frames):
            if iframe < left_dup:
                out[b, iframe] = features[b][0]
            elif iframe < left_dup + n_ctx:
                out[b, iframe] = contexts[cfg["channel"], iframe - left_dup]
            else:
                out[b, iframe] = features[b][iframe - left_dup - n_ctx]
        if ivectors[b] is not None:
            out_ivectors[b] = ivectors[b]
    return out, out_ivectors


def ref_flush(slot_cfgs, contexts, ivectors, max_frames, input_dim, ivector_dim, total_right):
    out = torch.zeros(len(slot_cfgs), max_frames, input_dim)
    out_ivectors = torch.zeros(len(slot_cfgs), ivector_dim)
    for b, cfg in enumerate(slot_cfgs):
        n_ctx = cfg["n_frames_already_in_context"]
        last = contexts[cfg["channel"], n_ctx - 1]
        for iframe in range(n_ctx + total_right):
            out[b, iframe] = contexts[cfg["channel"], iframe] if iframe < n_ctx else last
        out_ivectors[b] = ivectors[b]
    return out, out_ivectors


def ref_save(slot_cfgs, batch_with_context, num_channels, total_context, input_dim, total_left):
    out = torch.zeros(num_channels, total_context, input_dim)
    for b, cfg in enumerate(slot_cfgs):
        n_ctx = cfg["n_frames_already_in_context"]
        n_new = cfg["n_new_frames"]
        total_frames = n_ctx + n_new + (total_left if n_ctx == 0 else 0)
        n_to_copy = min(total_frames, total_context)
        copy_from = total_frames - n_to_copy
        out[cfg["channel"], :n_to_copy] = batch_with_context[b, copy_from:copy_from + n_to_copy]
    return out


def run_build_case(name, slot_cfgs, num_channels, total_context, max_frames, input_dim, ivector_dim, total_left):
    skip_no_cuda()
    torch.manual_seed(abs(hash(name)) % 10000)
    lib = load_lib()
    contexts = torch.randn(num_channels, total_context, input_dim, device=DEVICE)
    features = [torch.randn(cfg["n_new_frames"], input_dim, device=DEVICE) for cfg in slot_cfgs]
    ivectors = [torch.randn(ivector_dim, device=DEVICE) for _ in slot_cfgs]
    assign = pack_assignments(slot_cfgs, features, ivectors)
    out = torch.zeros(len(slot_cfgs), max_frames, input_dim, device=DEVICE)
    out_ivectors = torch.zeros(len(slot_cfgs), ivector_dim, device=DEVICE)
    lib.triton_build_batch_with_context_f32(
        ptr(assign), ptr(contexts), ptr(out), ptr(out_ivectors),
        ctypes.c_int(len(slot_cfgs)), ctypes.c_int(input_dim), ctypes.c_int(ivector_dim),
        ctypes.c_int(total_left), ctypes.c_int(total_context * input_dim), ctypes.c_int(input_dim),
        ctypes.c_int(max_frames * input_dim), ctypes.c_int(input_dim),
        ctypes.c_int(input_dim), ctypes.c_int(ivector_dim), null())
    torch.cuda.synchronize()
    ref_out, ref_ivectors = ref_build(
        slot_cfgs, contexts.cpu(), [t.cpu() for t in features], [t.cpu() for t in ivectors],
        max_frames, input_dim, ivector_dim, total_left)
    assert check(name, out.cpu(), ref_out)
    assert check(name + " ivectors", out_ivectors.cpu(), ref_ivectors)


def run_flush_case(name, slot_cfgs, num_channels, total_context, max_frames, input_dim, ivector_dim, total_right):
    skip_no_cuda()
    torch.manual_seed(abs(hash(name)) % 10000)
    lib = load_lib()
    contexts = torch.randn(num_channels, total_context, input_dim, device=DEVICE)
    features = [torch.empty(1, input_dim, device=DEVICE) for _ in slot_cfgs]
    ivectors = [torch.randn(ivector_dim, device=DEVICE) for _ in slot_cfgs]
    assign = pack_assignments(slot_cfgs, features, ivectors)
    out = torch.zeros(len(slot_cfgs), max_frames, input_dim, device=DEVICE)
    out_ivectors = torch.zeros(len(slot_cfgs), ivector_dim, device=DEVICE)
    lib.triton_build_batch_with_context_context_flush_f32(
        ptr(assign), ptr(contexts), ptr(out), ptr(out_ivectors),
        ctypes.c_int(len(slot_cfgs)), ctypes.c_int(input_dim), ctypes.c_int(ivector_dim),
        ctypes.c_int(total_right), ctypes.c_int(total_context * input_dim), ctypes.c_int(input_dim),
        ctypes.c_int(max_frames * input_dim), ctypes.c_int(input_dim),
        ctypes.c_int(ivector_dim), null())
    torch.cuda.synchronize()
    ref_out, ref_ivectors = ref_flush(
        slot_cfgs, contexts.cpu(), [t.cpu() for t in ivectors],
        max_frames, input_dim, ivector_dim, total_right)
    assert check(name, out.cpu(), ref_out)
    assert check(name + " ivectors", out_ivectors.cpu(), ref_ivectors)


def run_save_case(name, slot_cfgs, num_channels, total_context, max_frames, input_dim, total_left, total_right):
    skip_no_cuda()
    torch.manual_seed(abs(hash(name)) % 10000)
    lib = load_lib()
    batch_with_context = torch.randn(len(slot_cfgs), max_frames, input_dim, device=DEVICE)
    contexts = torch.zeros(num_channels, total_context, input_dim, device=DEVICE)
    features = [torch.empty(max(1, cfg["n_new_frames"]), input_dim, device=DEVICE) for cfg in slot_cfgs]
    ivectors = [None for _ in slot_cfgs]
    assign = pack_assignments(slot_cfgs, features, ivectors)
    lib.triton_save_context_from_batch_f32(
        ptr(assign), ptr(contexts), ptr(batch_with_context),
        ctypes.c_int(len(slot_cfgs)), ctypes.c_int(input_dim), ctypes.c_int(total_left),
        ctypes.c_int(total_right), ctypes.c_int(total_context),
        ctypes.c_int(total_context * input_dim), ctypes.c_int(input_dim),
        ctypes.c_int(max_frames * input_dim), ctypes.c_int(input_dim), null())
    torch.cuda.synchronize()
    ref = ref_save(slot_cfgs, batch_with_context.cpu(), num_channels, total_context, input_dim, total_left)
    assert check(name, contexts.cpu(), ref)


def test_build_batch_with_context():
    run_build_case(
        "dispatch build basic",
        [{"channel": 0, "n_frames_already_in_context": 0, "n_new_frames": 5},
         {"channel": 1, "n_frames_already_in_context": 3, "n_new_frames": 4}],
        2, 7, 16, 32, 20, 4)
    run_build_case(
        "dispatch build wide",
        [{"channel": 0, "n_frames_already_in_context": 2, "n_new_frames": 8}],
        1, 10, 20, 256, 32, 4)
    run_build_case(
        "dispatch build multi",
        [{"channel": 0, "n_frames_already_in_context": 0, "n_new_frames": 3},
         {"channel": 1, "n_frames_already_in_context": 5, "n_new_frames": 2},
         {"channel": 2, "n_frames_already_in_context": 1, "n_new_frames": 7}],
        3, 9, 18, 48, 24, 2)
    run_build_case(
        "dispatch build single",
        [{"channel": 1, "n_frames_already_in_context": 0, "n_new_frames": 6}],
        2, 8, 16, 64, 16, 3)
    run_build_case(
        "dispatch build no-left-dup",
        [{"channel": 0, "n_frames_already_in_context": 4, "n_new_frames": 4}],
        1, 8, 16, 96, 12, 4)


def test_build_batch_with_context_context_flush():
    run_flush_case(
        "dispatch flush basic",
        [{"channel": 0, "n_frames_already_in_context": 5, "n_new_frames": 0},
         {"channel": 1, "n_frames_already_in_context": 3, "n_new_frames": 0}],
        2, 8, 16, 32, 20, 3)
    run_flush_case(
        "dispatch flush single-frame",
        [{"channel": 0, "n_frames_already_in_context": 1, "n_new_frames": 0}],
        1, 8, 12, 64, 16, 4)
    run_flush_case(
        "dispatch flush large",
        [{"channel": 0, "n_frames_already_in_context": 8, "n_new_frames": 0}],
        1, 12, 20, 128, 32, 5)
    run_flush_case(
        "dispatch flush multi",
        [{"channel": 0, "n_frames_already_in_context": 2, "n_new_frames": 0},
         {"channel": 1, "n_frames_already_in_context": 6, "n_new_frames": 0},
         {"channel": 2, "n_frames_already_in_context": 4, "n_new_frames": 0}],
        3, 10, 18, 40, 24, 3)
    run_flush_case(
        "dispatch flush wide",
        [{"channel": 1, "n_frames_already_in_context": 7, "n_new_frames": 0}],
        2, 12, 20, 256, 48, 2)


def test_save_context_from_batch():
    run_save_case(
        "dispatch save basic",
        [{"channel": 0, "n_frames_already_in_context": 0, "n_new_frames": 5},
         {"channel": 1, "n_frames_already_in_context": 3, "n_new_frames": 4}],
        2, 7, 16, 32, 4, 3)
    run_save_case(
        "dispatch save clipped",
        [{"channel": 0, "n_frames_already_in_context": 6, "n_new_frames": 6}],
        1, 8, 18, 64, 4, 4)
    run_save_case(
        "dispatch save first",
        [{"channel": 0, "n_frames_already_in_context": 0, "n_new_frames": 3}],
        1, 6, 12, 48, 2, 4)
    run_save_case(
        "dispatch save multi",
        [{"channel": 0, "n_frames_already_in_context": 0, "n_new_frames": 4},
         {"channel": 1, "n_frames_already_in_context": 2, "n_new_frames": 5},
         {"channel": 2, "n_frames_already_in_context": 4, "n_new_frames": 1}],
        3, 7, 16, 40, 3, 4)
    run_save_case(
        "dispatch save wide",
        [{"channel": 0, "n_frames_already_in_context": 5, "n_new_frames": 2}],
        1, 9, 18, 256, 4, 5)


def main():
    if not torch.cuda.is_available():
        print("SKIP: CUDA not available")
        return 0
    test_build_batch_with_context()
    test_build_batch_with_context_context_flush()
    test_save_context_from_batch()
    print(f"\nResults: {PASS}/{PASS + FAIL} passed, {FAIL}/{PASS + FAIL} failed")
    if FAIL:
        print("Failed tests:")
        for name in FAILURES:
            print(name)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
