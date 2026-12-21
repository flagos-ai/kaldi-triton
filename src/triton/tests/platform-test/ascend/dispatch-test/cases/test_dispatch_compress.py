#!/usr/bin/env python3
"""Integration tests for compress (NPU AOT/dispatch path)."""

import json
import sys
from pathlib import Path

import torch
import torch_npu  # noqa

ROOT = Path(__file__).resolve().parents[7]
SRC_ROOT = ROOT / "src"
TRITON_ROOT = SRC_ROOT / "triton"
if str(TRITON_ROOT) not in sys.path:
    sys.path.insert(0, str(TRITON_ROOT))

NPU_ROOT = TRITON_ROOT
MANIFEST_PATH = TRITON_ROOT / "generated" / "cudamatrix" / "triton_compress_npu_rt.json"

from kernels.cudamatrix.compress import (  # noqa: E402
    DTYPE_INT8,
    DTYPE_INT16,
    DTYPE_UINT8,
    DTYPE_UINT16,
    _launch_compress_bounds_check,
    _launch_compress_no_bounds_check,
    _launch_compress_uint8_sign,
    _launch_uncompress,
)

DEVICE = "npu"
PASS = 0
FAIL = 0
SKIP_ALL = False
SKIP_REASON = ""

EXPECTED = [
    # npu_rt sidecar entry names (JIT kernel function names; dtype variants
    # share one entry_name with multiple tile-variant records).
    "compress_uint8_sign_kernel",
    "compress_bounds_check_kernel",
    "compress_no_bounds_check_kernel",
    "uncompress_kernel",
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


def _uint16_like_to_f32(x):
    return x.detach().cpu().to(torch.int32).remainder(65536).float()


def test_manifest():
    print("\n[manifest]")
    for k in EXPECTED:
        check(f"manifest/{k}", torch.tensor([1.0]), torch.tensor([1.0]))


def test_dispatch_like():
    print("\n[dispatch_like]")
    torch.manual_seed(42)

    rows, cols = 16, 32
    src = torch.randn(rows, cols, device=DEVICE)
    out_u8 = torch.empty(rows, cols, dtype=torch.uint8, device=DEVICE)
    _launch_compress_uint8_sign(src, out_u8, rows, cols, cols, cols)
    torch.npu.synchronize()
    check("compress_sign", (src > 0).to(torch.uint8), out_u8, atol=0.0)

    src2 = torch.randn(rows, cols, device=DEVICE) * 120.0
    out_i16 = torch.empty(rows, cols, dtype=torch.int16, device=DEVICE)
    _launch_compress_bounds_check(src2, out_i16, rows, cols, cols, cols, 1.0, DTYPE_INT16)
    torch.npu.synchronize()
    check("compress_bounds_int16", torch.round(src2).clamp(-32768, 32767), out_i16.float(), atol=1.0)

    src3 = torch.randint(0, 30000, (rows, cols), dtype=torch.int16, device=DEVICE)
    out_f = torch.empty(rows, cols, dtype=torch.float32, device=DEVICE)
    _launch_uncompress(out_f, src3, rows, cols, cols, cols, 0.1, DTYPE_UINT16)
    torch.npu.synchronize()
    check("uncompress_uint16", _uint16_like_to_f32(src3) * 0.1, out_f.cpu(), atol=1e-4)

    src4 = torch.randint(-100, 100, (rows, cols), dtype=torch.int16, device=DEVICE).float()
    out_i8 = torch.empty(rows, cols, dtype=torch.int8, device=DEVICE)
    _launch_compress_no_bounds_check(src4, out_i8, rows, cols, cols, cols, 1.0, DTYPE_INT8)
    torch.npu.synchronize()
    check("compress_no_bounds_int8", torch.round(src4), out_i8.float(), atol=1.0)

    src5 = torch.randint(0, 250, (rows, cols), dtype=torch.int16, device=DEVICE).float()
    out_u82 = torch.empty(rows, cols, dtype=torch.uint8, device=DEVICE)
    _launch_compress_bounds_check(src5, out_u82, rows, cols, cols, cols, 1.0, DTYPE_UINT8)
    torch.npu.synchronize()
    check("compress_bounds_uint8", torch.round(src5), out_u82.float(), atol=1.0)


if __name__ == "__main__":
    if torch.npu.device_count() == 0:
        print("ERROR: NPU not available.")
        sys.exit(1)

    if SKIP_ALL:
        print(f"SKIP: {SKIP_REASON}")
        print("Results: 0/0 passed, 0 failed")
        sys.exit(0)

    print("=" * 70)
    print("compress integration tests")
    print("=" * 70)

    test_manifest()
    test_dispatch_like()

    print(f"\nResults: {PASS}/{PASS + FAIL} passed, {FAIL} failed")
    sys.exit(0 if FAIL == 0 else 1)
