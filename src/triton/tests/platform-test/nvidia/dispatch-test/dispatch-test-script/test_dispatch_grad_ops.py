#!/usr/bin/env python3
"""
Dispatch layer integration tests for Triton grad_ops kernels (A4).

Validates the EXACT calling convention used by the C++ dispatch code in
cu-kernels.h for the 2 grad_ops kernels:

  cuda_diff_group_pnorm       → triton_diff_group_pnorm_f32
  cuda_diff_normalize_per_row → triton_diff_normalize_per_row_f32

Strategy:
  1. Compile triton_grad_ops.cc into a shared library
  2. Call each C function with the IDENTICAL argument layout as the
     dispatch code in cu-kernels.h
  3. Compare against a pure-Python CPU reference implementation

Dispatch conventions replicated from cu-kernels.h:

  diff_group_pnorm:
    triton_diff_group_pnorm_f32(id, iv, ov, od,
                                 id_dim.rows, id_dim.cols,
                                 id_dim.stride, iv_stride, ov_stride, od_stride,
                                 group_size, power, nullptr)

  diff_normalize_per_row:
    const int32_t in_place = (id == od) ? 1 : 0;
    triton_diff_normalize_per_row_f32(id, iv, od,
                                      iv_dim.rows, iv_dim.cols,
                                      id_stride, iv_dim.stride, od_stride,
                                      target_rms, (int32_t)add_log_stddev,
                                      in_place, nullptr)

Run:
  cd "$KALDI_ROOT"/src/triton
  python tests/dispatch-test/dispatch-test-script/test_dispatch_grad_ops.py
"""

import sys
import ctypes
import math
from pathlib import Path

import torch

ROOT      = Path(__file__).parents[5]
GENERATED = ROOT / "generated" / "cudamatrix"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parents[1]))
from aot_loader import compile_so, load_lib

CC_PATH = ROOT / "generated/cudamatrix/triton_grad_ops.cc"

ATOL = 1e-4
RTOL = 1e-3

PASS = 0
FAIL = 0
FAILURES = []


# ---------------------------------------------------------------------------
# Load library and declare signatures
# ---------------------------------------------------------------------------

def _setup_lib(lib):
    VP = ctypes.c_void_p
    I  = ctypes.c_int
    F  = ctypes.c_float

    # triton_diff_group_pnorm_f32(id, iv, ov, od,
    #                              rows, cols,
    #                              id_stride, iv_stride, ov_stride, od_stride,
    #                              group_size, power, stream)
    lib.triton_diff_group_pnorm_f32.restype  = None
    lib.triton_diff_group_pnorm_f32.argtypes = [
        VP, VP, VP, VP,    # id, iv, ov, od
        I, I,              # rows, cols
        I, I, I, I,        # id_stride, iv_stride, ov_stride, od_stride
        I, F,              # group_size, power
        VP,                # stream
    ]

    # triton_diff_normalize_per_row_f32(id, iv, od,
    #                                   rows, cols,
    #                                   id_stride, iv_stride, od_stride,
    #                                   target_rms, add_log_stddev, in_place, stream)
    lib.triton_diff_normalize_per_row_f32.restype  = None
    lib.triton_diff_normalize_per_row_f32.argtypes = [
        VP, VP, VP,        # id, iv, od
        I, I,              # rows, cols
        I, I, I,           # id_stride, iv_stride, od_stride
        F, I, I,           # target_rms, add_log_stddev, in_place
        VP,                # stream
    ]

    return lib


LIB = _setup_lib(load_lib(compile_so(CC_PATH)))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def gptr(t):
    return ctypes.c_void_p(t.data_ptr())


def check(name, ref, got, atol=ATOL, rtol=RTOL):
    global PASS, FAIL
    ok = torch.allclose(ref.cpu().float(), got.cpu().float(),
                        atol=atol, rtol=rtol)
    if ok:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        d   = (ref.cpu().float() - got.cpu().float()).abs()
        msg = f"max_diff={d.max():.4e}  mean_diff={d.mean():.4e}"
        FAIL += 1
        FAILURES.append(f"{name}: {msg}")
        print(f"  FAIL  {name}: {msg}")


# ---------------------------------------------------------------------------
# CPU reference implementations
# ---------------------------------------------------------------------------

def ref_diff_group_pnorm(iv, ov, od, group_size, power):
    rows, cols = iv.shape
    id_ref = torch.zeros_like(iv, device="cpu")
    iv_cpu = iv.cpu().float()
    ov_cpu = ov.cpu().float()
    od_cpu = od.cpu().float()
    for i in range(rows):
        for j in range(cols):
            src_j   = j // group_size
            iv_ij   = iv_cpu[i, j].item()
            ov_ij   = ov_cpu[i, src_j].item()
            od_ij   = od_cpu[i, src_j].item()
            abs_iv  = abs(iv_ij)
            sign_iv = 1.0 if iv_ij >= 0 else -1.0
            if math.isinf(power):
                ans = 0.0 if ov_ij <= 0 else sign_iv * (1.0 if abs_iv == ov_ij else 0.0)
            elif power == 2.0:
                ans = 0.0 if ov_ij <= 0 else iv_ij / ov_ij
            elif power == 1.0:
                ans = 0.0 if iv_ij == 0.0 else sign_iv
            else:
                if ov_ij <= 0:
                    ans = 0.0
                else:
                    ans = sign_iv * (abs_iv ** (power - 1)) * (ov_ij ** (1 - power))
            id_ref[i, j] = ans * od_ij
    return id_ref


def ref_diff_normalize_per_row(id_in, iv, od, target_rms=1.0,
                                add_log_stddev=False, in_place=False):
    K_SQ_FLOOR = 1.3552527156068805425e-20
    K_INV_FLOOR = 8589934592.0
    rows, cols = iv.shape
    id_out = id_in.cpu().float().clone()
    iv_cpu = iv.cpu().float()
    od_cpu = od.cpu().float()
    for i in range(rows):
        dot_products = float((iv_cpu[i, :cols] * od_cpu[i, :cols]).sum())
        in_norm = float((iv_cpu[i, :cols] ** 2).sum())
        if add_log_stddev:
            log_stddev_deriv = od_cpu[i, cols].item() / max(in_norm, cols * K_SQ_FLOOR)
        inv_d_scaled = 1.0 / (cols * target_rms ** 2)
        normed   = in_norm * inv_d_scaled
        inv_norm = 1.0 / math.sqrt(max(normed, K_SQ_FLOOR))
        f = 0.0 if inv_norm == K_INV_FLOOR else inv_norm
        dot_scaled = dot_products * f * f * f * inv_d_scaled
        for j in range(cols):
            val = id_out[i, j].item()
            if add_log_stddev:
                val += log_stddev_deriv * iv_cpu[i, j].item()
            if in_place:
                val = val * f
            else:
                val = val + f * od_cpu[i, j].item()
            val -= dot_scaled * iv_cpu[i, j].item()
            id_out[i, j] = val
    return id_out


def make_group_pnorm_ov(iv, group_size, power):
    rows, cols = iv.shape
    num_groups = cols // group_size
    ov = torch.zeros(rows, num_groups, device=iv.device, dtype=iv.dtype)
    if math.isinf(power):
        for g in range(num_groups):
            ov[:, g] = iv[:, g*group_size:(g+1)*group_size].abs().max(dim=1).values
    elif power == 1.0:
        for g in range(num_groups):
            ov[:, g] = iv[:, g*group_size:(g+1)*group_size].abs().sum(dim=1)
    else:
        for g in range(num_groups):
            chunk = iv[:, g*group_size:(g+1)*group_size]
            ov[:, g] = chunk.abs().pow(power).sum(dim=1).pow(1.0 / power)
    return ov


# ---------------------------------------------------------------------------
# Test: diff_group_pnorm
# ---------------------------------------------------------------------------

def test_diff_group_pnorm(lib):
    """
    cu-kernels.h dispatch (float overload):
        triton_diff_group_pnorm_f32(id, iv, ov, od,
                                     id_dim.rows, id_dim.cols,
                                     id_dim.stride, iv_stride, ov_stride, od_stride,
                                     group_size, power, nullptr)
    """
    print("\n[cuda_diff_group_pnorm → triton_diff_group_pnorm_f32]")

    def run(rows, cols, group_size, power, seed, label):
        torch.manual_seed(seed)
        iv = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        ov = make_group_pnorm_ov(iv, group_size, power)
        od = torch.randn(rows, ov.shape[1], device="cuda", dtype=torch.float32)
        id_out = torch.zeros_like(iv)

        lib.triton_diff_group_pnorm_f32(
            gptr(id_out), gptr(iv), gptr(ov), gptr(od),
            rows, cols,
            id_out.stride(0), iv.stride(0), ov.stride(0), od.stride(0),
            group_size, ctypes.c_float(power),
            None,
        )
        torch.cuda.synchronize()
        ref = ref_diff_group_pnorm(iv, ov, od, group_size, power)
        check(label, ref, id_out)

    # T1: power=2, basic
    run(4, 12, 4, 2.0, seed=101, label="T1_power2_4x12_gs4")
    # T2: power=1
    run(4, 12, 4, 1.0, seed=102, label="T2_power1_4x12_gs4")
    # T3: power=inf
    run(4, 12, 4, float('inf'), seed=103, label="T3_power_inf_4x12_gs4")
    # T4: power=3 (general)
    run(8, 16, 4, 3.0, seed=104, label="T4_power3_8x16_gs4")
    # T5: larger matrix
    run(32, 64, 8, 2.0, seed=105, label="T5_power2_32x64_gs8")

    # T6: zero ov row (ov=0 guard)
    torch.manual_seed(106)
    rows, cols, group_size = 4, 12, 4
    iv = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
    iv[1, :] = 0.0
    ov = make_group_pnorm_ov(iv, group_size, 2.0)
    od = torch.randn(rows, ov.shape[1], device="cuda", dtype=torch.float32)
    id_out = torch.zeros_like(iv)
    lib.triton_diff_group_pnorm_f32(
        gptr(id_out), gptr(iv), gptr(ov), gptr(od),
        rows, cols,
        id_out.stride(0), iv.stride(0), ov.stride(0), od.stride(0),
        group_size, ctypes.c_float(2.0),
        None,
    )
    torch.cuda.synchronize()
    ref = ref_diff_group_pnorm(iv, ov, od, group_size, 2.0)
    check("T6_zero_ov_row", ref, id_out)


# ---------------------------------------------------------------------------
# Test: diff_normalize_per_row
# ---------------------------------------------------------------------------

def test_diff_normalize_per_row(lib):
    """
    cu-kernels.h dispatch (float overload):
        const int32_t in_place = (id == od) ? 1 : 0;
        triton_diff_normalize_per_row_f32(id, iv, od,
                                          iv_dim.rows, iv_dim.cols,
                                          id_stride, iv_dim.stride, od_stride,
                                          target_rms, (int32_t)add_log_stddev,
                                          in_place, nullptr)
    """
    print("\n[cuda_diff_normalize_per_row → triton_diff_normalize_per_row_f32]")

    def run(rows, cols, target_rms, add_log_stddev, in_place_flag, seed, label):
        torch.manual_seed(seed)
        iv = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        if add_log_stddev:
            od = torch.randn(rows, cols + 1, device="cuda", dtype=torch.float32)
        else:
            od = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        id_init = torch.randn(rows, cols, device="cuda", dtype=torch.float32)

        if in_place_flag:
            # in-place: id and od share buffer (we replicate the in_place=1 path)
            # Use od's first cols columns as id
            id_buf = od[:, :cols].clone()
            id_out = id_buf.clone()
            lib.triton_diff_normalize_per_row_f32(
                gptr(id_out), gptr(iv), gptr(id_out),  # id == od
                rows, cols,
                id_out.stride(0), iv.stride(0), id_out.stride(0),
                ctypes.c_float(target_rms),
                int(add_log_stddev), 1,  # in_place=1
                None,
            )
            torch.cuda.synchronize()
            ref = ref_diff_normalize_per_row(id_buf, iv, id_buf,
                                              target_rms=target_rms,
                                              add_log_stddev=False,
                                              in_place=True)
        else:
            id_out = id_init.clone()
            lib.triton_diff_normalize_per_row_f32(
                gptr(id_out), gptr(iv), gptr(od),
                rows, cols,
                id_out.stride(0), iv.stride(0), od.stride(0),
                ctypes.c_float(target_rms),
                int(add_log_stddev), 0,  # in_place=0
                None,
            )
            torch.cuda.synchronize()
            ref = ref_diff_normalize_per_row(id_init, iv, od,
                                              target_rms=target_rms,
                                              add_log_stddev=add_log_stddev,
                                              in_place=False)
        check(label, ref, id_out)

    # T1: basic, add_log_stddev=False, in_place=False
    run(8, 32, 1.0, False, False, seed=201, label="T1_basic_8x32")
    # T2: add_log_stddev=True
    run(8, 32, 1.0, True, False, seed=202, label="T2_log_stddev_8x32")
    # T3: in_place=True
    run(8, 32, 1.0, False, True, seed=203, label="T3_in_place_8x32")
    # T4: target_rms=0.5
    run(8, 32, 0.5, False, False, seed=204, label="T4_rms0p5_8x32")
    # T5: larger matrix
    run(32, 128, 1.0, False, False, seed=205, label="T5_basic_32x128")
    # T6: add_log_stddev=True, target_rms=0.8
    run(16, 64, 0.8, True, False, seed=206, label="T6_log_stddev_rms0p8_16x64")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available.")
        sys.exit(1)
    print(f"Device: {torch.cuda.get_device_name(0)}")

    test_diff_group_pnorm(LIB)
    test_diff_normalize_per_row(LIB)

    total = PASS + FAIL
    print(f"\n{'='*60}")
    print(f"Results: {PASS}/{total} PASS, {FAIL}/{total} FAIL")
    if FAIL:
        print("FAILED tests:")
        for f in FAILURES:
            print(f"  - {f}")
        sys.exit(1)
    else:
        print("All tests PASSED.")


if __name__ == "__main__":
    main()
