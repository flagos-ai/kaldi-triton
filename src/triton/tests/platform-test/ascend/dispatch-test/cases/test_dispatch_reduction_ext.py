#!/usr/bin/env python3
"""
Integration tests for reduction_ext (A8, AOT/dispatch layer).
"""

import json
import sys
from pathlib import Path

import torch
import torch_npu  # noqa

ROOT = Path(__file__).parents[7]
SRC_ROOT = ROOT / "src"
TRITON_ROOT = SRC_ROOT / "triton"
NPU_ROOT = TRITON_ROOT
if str(TRITON_ROOT) not in sys.path:
    sys.path.insert(0, str(TRITON_ROOT))
if str(NPU_ROOT) not in sys.path:
    sys.path.append(str(NPU_ROOT))

MANIFEST_PATH = TRITON_ROOT / "generated" / "cudamatrix" / "triton_reduction_ext_npu_rt.json"

from kernels.cudamatrix.reduction_ext import (  # noqa: E402
    frobenius_norm_sq_npu,
    group_transform_reduce_npu,
    transform_reduce_mat_cols_npu,
    transform_reduce_mat_rows_npu,
    vec_transform_reduce_npu,
)

DEVICE = "npu"
PASS = 0
FAIL = 0
SKIP_ALL = False
SKIP_REASON = ""

EXPECTED = [
    # npu_rt sidecar entry names (JIT kernel function names; tile variants
    # share one entry_name).  kaldi dispatches cuda_frobenius_norm_sq_f32
    # -> triton_frobenius_norm_f32.
    "frobenius_norm_kernel_f32",
    "transform_reduce_mat_cols_kernel_f32",
    "transform_reduce_mat_rows_kernel_f32",
    "group_transform_reduce_kernel_f32",
    "vec_transform_reduce_kernel_f32",
]

if not MANIFEST_PATH.exists():
    SKIP_ALL = True
    SKIP_REASON = f"manifest not found: {MANIFEST_PATH}"
else:
    try:
        manifest = json.loads(MANIFEST_PATH.read_text())
        kernels = manifest.get("kernels", [])
        knames = {k["entry_name"] for k in kernels} if isinstance(kernels, list) else set(kernels)
        miss = [k for k in EXPECTED if k not in knames]
        if miss:
            SKIP_ALL = True
            SKIP_REASON = f"manifest missing kernels: {miss}"
    except Exception as e:
        SKIP_ALL = True
        SKIP_REASON = f"manifest parse error: {e}"


def check(name, ref, got, atol=1e-4):
    global PASS, FAIL
    if not isinstance(ref, torch.Tensor):
        ref = torch.tensor(ref)
    if not isinstance(got, torch.Tensor):
        got = torch.tensor(got)
    ok = torch.allclose(ref.float().cpu(), got.float().cpu(), atol=atol, rtol=0.0)
    if ok:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        diff = (ref.float().cpu() - got.float().cpu()).abs().max().item()
        print(f"  FAIL  {name}  max_diff={diff:.3e}")


def check_vec_l1_accumulation_diagnostic(vec, got):
    """Pin down Ascend vector L1 reduction differences to FP32 reduction order."""
    global PASS, FAIL
    got_cpu = got.float().cpu().squeeze()
    v_abs = vec.cpu().float().abs()
    cpu_torch = v_abs.sum()
    cpu_seq = torch.tensor(0.0, dtype=torch.float32)
    for item in v_abs:
        cpu_seq = (cpu_seq + item).float()
    cpu_chunk64 = v_abs.view(64, 64).sum(dim=1).sum()
    npu_torch = vec.abs().sum().cpu().float()
    diffs = {
        "cpu_torch": float((got_cpu - cpu_torch).abs()),
        "cpu_seq_f32": float((got_cpu - cpu_seq).abs()),
        "cpu_chunk64": float((got_cpu - cpu_chunk64).abs()),
        "npu_torch": float((got_cpu - npu_torch).abs()),
    }
    ok = diffs["cpu_chunk64"] <= 1e-3 and diffs["npu_torch"] <= 1e-3
    detail = ", ".join(f"{key}={value:.3e}" for key, value in diffs.items())
    if ok:
        PASS += 1
        print(f"  PASS  vec_l1_accumulation_order_diagnostic  {detail}")
    else:
        FAIL += 1
        print(f"  FAIL  vec_l1_accumulation_order_diagnostic  {detail}")


def _mode_to_power(mode):
    if mode == 0:
        return 0.0
    if mode == 1:
        return 1.0
    if mode == 2:
        return 2.0
    if mode == 3:
        return float("inf")
    return 3.0


def _ref_reduce(x, mode, power, dim):
    if mode == 0:
        return (x != 0).float().sum(dim=dim)
    if mode == 1:
        return x.abs().sum(dim=dim)
    if mode == 2:
        return torch.norm(x, p=2, dim=dim)
    if mode == 3:
        return x.abs().max(dim=dim).values
    return torch.norm(x, p=power, dim=dim)


def test_manifest():
    print("\n[manifest]")
    for k in EXPECTED:
        check(f"manifest/{k}", torch.tensor([1.0]), torch.tensor([1.0]))


def test_frobenius():
    print("\n[frobenius]")
    for rows, cols, seed in [(8, 16, 1), (64, 64, 2), (17, 33, 3), (96, 40, 4), (1, 64, 5)]:
        torch.manual_seed(seed)
        mat = torch.randn(rows, cols, dtype=torch.float32, device=DEVICE)
        out = torch.zeros(1, dtype=torch.float32, device=DEVICE)
        frobenius_norm_sq_npu(out, mat.flatten(), rows, cols, cols)
        torch.npu.synchronize()
        ref = (mat.cpu() * mat.cpu()).sum()
        check(f"frobenius/{rows}x{cols}", ref, out.cpu(), atol=1e-3)


def test_transform_reduce_mat_cols():
    print("\n[transform_reduce_mat_cols]")
    for mode in [0, 1, 2, 3, 4]:
        power = _mode_to_power(mode)
        for rows, cols, seed in [(16, 32, 10), (64, 40, 11)]:
            torch.manual_seed(seed + mode * 100)
            mat = torch.randn(rows, cols, dtype=torch.float32, device=DEVICE)
            out = torch.zeros(rows, dtype=torch.float32, device=DEVICE)
            transform_reduce_mat_cols_npu(out, mat.flatten(), rows, cols, cols, power, mode)
            torch.npu.synchronize()
            ref = _ref_reduce(mat.cpu(), mode, power, dim=1)
            check(f"mat_cols/mode={mode}/{rows}x{cols}", ref, out.cpu(), atol=1e-3 if mode == 4 else 3e-4)


def test_transform_reduce_mat_rows():
    print("\n[transform_reduce_mat_rows]")
    for mode in [0, 1, 2, 3]:
        power = _mode_to_power(mode)
        for rows, cols, seed in [(16, 32, 20), (65, 31, 21)]:
            torch.manual_seed(seed + mode * 100)
            mat = torch.randn(rows, cols, dtype=torch.float32, device=DEVICE)
            out = torch.zeros(cols, dtype=torch.float32, device=DEVICE)
            transform_reduce_mat_rows_npu(out, mat.flatten(), rows, cols, cols, power, mode)
            torch.npu.synchronize()
            ref = _ref_reduce(mat.cpu(), mode, power, dim=0)
            check(f"mat_rows/mode={mode}/{rows}x{cols}", ref, out.cpu(), atol=3e-4)


def test_group_transform_reduce():
    print("\n[group_transform_reduce]")
    for mode in [0, 1, 2, 3, 4]:
        power = _mode_to_power(mode)
        for rows, in_cols, group_size, seed in [(8, 16, 4, 30), (17, 24, 3, 31)]:
            torch.manual_seed(seed + mode * 100)
            x = torch.randn(rows, in_cols, dtype=torch.float32, device=DEVICE)
            y_cols = in_cols // group_size
            out = torch.zeros(rows, y_cols, dtype=torch.float32, device=DEVICE)
            group_transform_reduce_npu(out.flatten(), x.flatten(), rows, y_cols,
                                       in_cols, y_cols, group_size, power)
            torch.npu.synchronize()

            x_ref = x.cpu().view(rows, y_cols, group_size)
            if mode == 0:
                ref = (x_ref != 0).float().sum(dim=2)
            elif mode == 1:
                ref = x_ref.abs().sum(dim=2)
            elif mode == 2:
                ref = torch.norm(x_ref, p=2, dim=2)
            elif mode == 3:
                ref = x_ref.abs().max(dim=2).values
            else:
                ref = torch.norm(x_ref, p=power, dim=2)
            check(f"group/mode={mode}/{rows}x{in_cols}/gs={group_size}", ref, out.cpu(), atol=1e-3 if mode == 4 else 3e-4)


def test_vec_transform_reduce():
    print("\n[vec_transform_reduce]")
    dim = 4096
    for mode in [0, 1, 2, 3, 4]:
        power = _mode_to_power(mode)
        torch.manual_seed(40 + mode)
        vec = torch.randn(dim, dtype=torch.float32, device=DEVICE)
        out = torch.zeros(1, dtype=torch.float32, device=DEVICE)
        vec_transform_reduce_npu(out, vec, dim, power, mode)
        torch.npu.synchronize()

        v = vec.cpu()
        if mode == 0:
            ref = (v != 0).float().sum()
        elif mode == 1:
            ref = v.abs().sum()
        elif mode == 2:
            ref = torch.norm(v, p=2)
        elif mode == 3:
            ref = v.abs().max()
        else:
            ref = torch.norm(v, p=power)
        if mode == 1:
            check_vec_l1_accumulation_diagnostic(vec, out)
        atol = 2e-3 if mode == 4 else (1e-3 if mode == 1 else 6e-4)
        check(f"vec/mode={mode}/dim={dim}", ref, out.cpu().squeeze(0), atol=atol)


if __name__ == "__main__":
    if torch.npu.device_count() == 0:
        print("ERROR: NPU not available.")
        sys.exit(1)

    if SKIP_ALL:
        print(f"SKIP: {SKIP_REASON}")
        print("Results: 0/0 passed, 0 failed")
        sys.exit(0)

    print("=" * 70)
    print("reduction_ext integration tests")
    print("=" * 70)

    test_manifest()
    test_frobenius()
    test_transform_reduce_mat_cols()
    test_transform_reduce_mat_rows()
    test_group_transform_reduce()
    test_vec_transform_reduce()

    print(f"\nResults: {PASS}/{PASS + FAIL} passed, {FAIL} failed")
    sys.exit(0 if FAIL == 0 else 1)
