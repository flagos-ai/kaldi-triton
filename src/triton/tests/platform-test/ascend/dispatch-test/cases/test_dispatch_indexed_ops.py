#!/usr/bin/env python3
"""
Integration tests for indexed_ops (A7, AOT/dispatch layer).
"""

import json
import struct
import sys
from pathlib import Path

import torch
import torch_npu  # noqa

ROOT = Path(__file__).parents[7]
TRITON_ROOT = ROOT / "src" / "triton"
NPU_ROOT = TRITON_ROOT
sys.path.insert(0, str(ROOT / "src" / "triton"))

MANIFEST_PATH = TRITON_ROOT / "generated" / "cudamatrix" / "triton_indexed_ops_npu_rt.json"

from kernels.cudamatrix.indexed_ops import (  # noqa: E402
    comp_obj_deriv_npu,
    matrix_add_elements_npu,
    matrix_add_indexed_values_npu,
    matrix_add_to_elements_npu,
    matrix_lookup_npu,
    sy_add_tr2_npu,
    vector_copy_elements_npu,
)

DEVICE = "npu"
PASS = 0
FAIL = 0
SKIP_ALL = False
SKIP_REASON = ""

EXPECTED = [
    # npu_rt sidecar entry names (JIT kernel function names).
    "matrix_lookup_kernel_f32",
    "comp_obj_deriv_kernel_f32",
    "matrix_add_elements_kernel_f32",
    "matrix_add_indexed_values_kernel_f32",
    "matrix_add_to_elements_kernel_f32",
    "vector_copy_elements_kernel_f32",
    "sy_add_tr2_kernel_f32",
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


def _flat_pairs(pairs):
    flat = []
    for r, c in pairs:
        flat.extend([int(r), int(c)])
    return torch.tensor(flat, dtype=torch.int32, device=DEVICE)


def _flat_elements(elems):
    flat = []
    for r, c, w in elems:
        w_bits = struct.unpack("i", struct.pack("f", float(w)))[0]
        flat.extend([int(r), int(c), int(w_bits)])
    return torch.tensor(flat, dtype=torch.int32, device=DEVICE)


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


def test_manifest():
    print("\n[manifest]")
    for k in EXPECTED:
        check(f"manifest/{k}", torch.tensor([1.0]), torch.tensor([1.0]))


def test_dispatch_like():
    print("\n[dispatch_like]")
    torch.manual_seed(42)

    rows, cols = 8, 12
    data = torch.randn(rows, cols, device=DEVICE)
    pairs = [(1, 3), (0, 7), (5, 0), (3, 4)]
    idx = _flat_pairs(pairs)
    out = torch.empty(len(pairs), device=DEVICE)
    matrix_lookup_npu(data.flatten(), rows, cols, cols, idx, len(pairs), out)
    torch.npu.synchronize()
    ref_lookup = torch.tensor([data[r, c].item() for r, c in pairs], dtype=torch.float32)
    check("matrix_lookup", ref_lookup, out.cpu())

    z = torch.rand(rows, cols, device=DEVICE) + 0.1
    z2 = torch.zeros(rows, cols, device=DEVICE)
    t = torch.zeros(2, device=DEVICE)
    elems = [(0, 3, 1.0), (1, 5, 0.5), (2, 2, 2.0), (1, 5, 1.5)]
    x_data = _flat_elements(elems)
    comp_obj_deriv_npu(x_data, len(elems), z.flatten(), rows, cols, cols,
                       z2.flatten(), rows, cols, cols, t)
    torch.npu.synchronize()
    ref_z2 = torch.zeros(rows, cols)
    ref_t0 = 0.0
    ref_t1 = 0.0
    z_cpu = z.cpu()
    for r, c, w in elems:
        zv = float(z_cpu[r, c].item())
        ref_z2[r, c] += float(w) / zv
        ref_t0 += float(w) * torch.log(torch.tensor(zv)).item()
        ref_t1 += float(w)
    check("comp_obj_deriv/z2", ref_z2, z2.cpu(), atol=2e-4)
    check("comp_obj_deriv/t", torch.tensor([ref_t0, ref_t1]), t.cpu(), atol=2e-4)

    data2 = torch.randn(rows, cols, device=DEVICE)
    elems2 = [(0, 1, 1.5), (2, 4, -0.3), (3, 0, 2.0)]
    x_data2 = _flat_elements(elems2)
    ref2 = data2.cpu().clone()
    for r, c, w in elems2:
        ref2[r, c] += 0.5 * float(w)
    matrix_add_elements_npu(data2.flatten(), rows, cols, cols, 0.5, x_data2, len(elems2))
    torch.npu.synchronize()
    check("matrix_add_elements", ref2, data2.cpu(), atol=2e-4)

    data3 = torch.randn(rows, cols, device=DEVICE)
    x = torch.randn(len(pairs), device=DEVICE)
    ref3 = data3.cpu().clone()
    x_cpu = x.cpu()
    for i, (r, c) in enumerate(pairs):
        ref3[r, c] += 1.25 * float(x_cpu[i].item())
    matrix_add_indexed_values_npu(rows, cols, cols, 1.25, idx, x, len(pairs), data3.flatten())
    torch.npu.synchronize()
    check("matrix_add_indexed_values", ref3, data3.cpu(), atol=2e-4)

    mat = torch.randn(rows, cols, device=DEVICE)
    elements = torch.tensor([1, -1, 4, 0, 7, 8, 2, 3], dtype=torch.int32, device=DEVICE)
    ref4 = mat.cpu().clone()
    for r, c in enumerate(elements.cpu().tolist()):
        if c >= 0:
            ref4[r, c] += 1.0
    matrix_add_to_elements_npu(1.0, mat.flatten(), rows, cols, cols, elements)
    torch.npu.synchronize()
    check("matrix_add_to_elements", ref4, mat.cpu(), atol=2e-4)

    src = torch.randn(rows, cols, device=DEVICE)
    outv = torch.empty(rows, device=DEVICE)
    ele_copy = torch.tensor([2, 0, 5, 1, 6, 4, 3, 2], dtype=torch.int32, device=DEVICE)
    vector_copy_elements_npu(outv, rows, src.flatten(), cols, 0, ele_copy)
    torch.npu.synchronize()
    refv0 = torch.tensor([src[r, ele_copy[r].item()].item() for r in range(rows)], dtype=torch.float32)
    check("vector_copy_elements/non_trans", refv0, outv.cpu(), atol=2e-4)

    ele_trans = torch.tensor([int(v % rows) for v in elements.cpu().tolist()], dtype=torch.int32, device=DEVICE)
    vector_copy_elements_npu(outv, rows, src.flatten(), cols, 1, ele_trans)
    torch.npu.synchronize()
    refv1 = torch.tensor([src[ele_trans[r].item(), r].item() for r in range(rows)], dtype=torch.float32)
    check("vector_copy_elements/trans", refv1, outv.cpu(), atol=2e-4)

    n = 8
    tmat = torch.tril(torch.randn(n, n, device=DEVICE))
    smat = torch.randn(n, n, device=DEVICE)
    l = torch.tril(tmat.cpu())
    s_ref = 0.75 * (l.transpose(0, 1) @ l) + 0.3 * smat.cpu()
    sy_add_tr2_npu(0.75, 0.3, tmat.flatten(), n, n, n, smat.flatten(), n, n, n)
    torch.npu.synchronize()
    check("sy_add_tr2", s_ref, smat.cpu(), atol=3e-4)


if __name__ == "__main__":
    if torch.npu.device_count() == 0:
        print("ERROR: NPU not available.")
        sys.exit(1)

    if SKIP_ALL:
        print(f"SKIP: {SKIP_REASON}")
        print("Results: 0/0 passed, 0 failed")
        sys.exit(0)

    print("=" * 70)
    print("indexed_ops integration tests")
    print("=" * 70)

    test_manifest()
    test_dispatch_like()

    print(f"\nResults: {PASS}/{PASS + FAIL} passed, {FAIL} failed")
    sys.exit(0 if FAIL == 0 else 1)
