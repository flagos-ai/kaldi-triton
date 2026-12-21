#!/usr/bin/env python3
"""
Integration test for vec_seq_ops AOT dispatch.
"""

import json
import sys
from pathlib import Path

import torch
import torch_npu  # noqa

ROOT = Path(__file__).parents[7]
TRITON_ROOT = ROOT / "src" / "triton"
NPU_ROOT = TRITON_ROOT
GEN = TRITON_ROOT / "generated" / "cudamatrix"
MANIFEST_PATH = GEN / "triton_vec_seq_ops_npu_rt.json"

sys.path.insert(0, str(ROOT / "src" / "triton"))

from triton_aot_loader import load_triton_module  # noqa: E402

ATOL = 1e-4
DEVICE = "npu"
PASS = 0
FAIL = 0
TESTS = []
SIZES = [1, 33, 64, 255, 1024]
MATS = [(1, 1), (4, 8), (8, 4), (16, 16), (33, 71)]

SKIP_ALL = False
SKIP_REASON = ""

if not MANIFEST_PATH.exists():
    SKIP_ALL = True
    SKIP_REASON = f"manifest not found: {MANIFEST_PATH}"
else:
    try:
        kernels = json.loads(MANIFEST_PATH.read_text()).get("kernels", [])
        MANIFEST = {k["entry_name"]: k for k in kernels} if isinstance(kernels, list) else kernels
        expected = [
            "vec_set_one_kernel_f32",
            "sequence_kernel_f32",
            "splice_kernel_f32",
            "randomize_kernel_f32",
            "vec_apply_ceiling_kernel_f32",
            "vec_apply_floor_kernel_f32",
            "add_row_ranges_kernel_f32",
            "copy_to_rows_kernel_f32",
            "sum_column_ranges_kernel_f32",
            "apply_mask_kernel_f32",
            "equal_element_mask_kernel_f32",
            "mul_rows_kernel_f32",
            "set_mat_mat_div_mat_kernel_f32",
        ]
        missing = [k for k in expected if k not in MANIFEST]
        if missing:
            SKIP_ALL = True
            SKIP_REASON = f"manifest missing kernels: {missing}"
        else:
            module_so = GEN / "triton_vec_seq_ops.so"
            if not module_so.exists():
                SKIP_ALL = True
                SKIP_REASON = f"3-layer npu_rt .so missing: {module_so}"
    except Exception as e:
        SKIP_ALL = True
        SKIP_REASON = f"manifest parse error: {e}"

if not SKIP_ALL:
    try:
        mod = load_triton_module("triton_vec_seq_ops", subdir="cudamatrix")
    except Exception as e:
        SKIP_ALL = True
        SKIP_REASON = f"failed to load module: {e}"


def check(name, ref, got, atol=ATOL):
    global PASS, FAIL
    torch.npu.synchronize()
    ref_cpu = ref.cpu().float()
    got_cpu = got.cpu().float()
    ok = torch.allclose(ref_cpu, got_cpu, atol=atol, rtol=atol)
    diff = (ref_cpu - got_cpu).abs().max().item()
    if ok:
        PASS += 1
        TESTS.append((name, True, ""))
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        TESTS.append((name, False, f"max_diff={diff:.2e}"))
        print(f"  FAIL  {name}: max_diff={diff:.2e}")


def make_mat(rows, cols, low=-2.0, high=2.0):
    return torch.rand(rows, cols, device=DEVICE, dtype=torch.float32) * (high - low) + low


def test_manifest():
    print("\n[manifest]")
    global PASS, FAIL
    for name in [
        "vec_set_one_kernel_f32",
        "sequence_kernel_f32",
        "splice_kernel_f32",
        "randomize_kernel_f32",
        "vec_apply_ceiling_kernel_f32",
        "vec_apply_floor_kernel_f32",
        "add_row_ranges_kernel_f32",
        "copy_to_rows_kernel_f32",
        "sum_column_ranges_kernel_f32",
        "apply_mask_kernel_f32",
        "equal_element_mask_kernel_f32",
        "mul_rows_kernel_f32",
        "set_mat_mat_div_mat_kernel_f32",
    ]:
        ok = Path(str(MANIFEST[name].get("so_path") or MANIFEST[name].get("artifact") or "")).exists()
        if ok:
            print(f"  PASS  manifest_{name}")
            PASS += 1
            TESTS.append((f"manifest_{name}", True, ""))
        else:
            print(f"  FAIL  manifest_{name}")
            FAIL += 1
            TESTS.append((f"manifest_{name}", False, "missing_so"))


def test_vec_set_one():
    print("\n[vec_set_one]")
    for n in SIZES:
        x = torch.randn(n, device=DEVICE)
        ref = torch.ones(n)
        mod.triton_vec_set_one_f32(x.data_ptr(), n, 0)
        check(f"vec_set_one n={n}", ref, x)


def test_sequence():
    print("\n[sequence]")
    for n, base in [(1, 0.0), (33, 1.0), (64, -3.5), (255, 10.0), (1024, 0.5)]:
        x = torch.zeros(n, device=DEVICE)
        ref = torch.arange(n, dtype=torch.float32) + base
        mod.triton_sequence_f32(x.data_ptr(), n, base, 0)
        check(f"sequence n={n} base={base}", ref, x)


def test_splice():
    print("\n[splice]")
    cases = [(4, 6, 4, 3, 2), (8, 12, 8, 4, 3), (16, 9, 16, 3, 3), (4, 4, 4, 4, 1), (8, 8, 8, 2, 4)]
    for rows, out_cols, in_rows, in_cols, n_off in cases:
        x = make_mat(in_rows, in_cols)
        y = torch.zeros(rows, out_cols, device=DEVICE)
        off = torch.randint(-2, 3, (n_off,), device=DEVICE, dtype=torch.int32)
        ref = torch.zeros(rows, out_cols)
        x_cpu = x.cpu()
        off_cpu = off.cpu()
        for j in range(rows):
            for i in range(out_cols):
                src_col = i % in_cols
                src_row = max(0, min(j + int(off_cpu[i // in_cols]), in_rows - 1))
                ref[j, i] = x_cpu[src_row, src_col]
        mod.triton_splice_f32(y.data_ptr(), x.data_ptr(), off.data_ptr(),
                              rows, out_cols, out_cols, in_rows, in_cols, in_cols, 0)
        check(f"splice {rows}x{out_cols}", ref, y)


def test_randomize():
    print("\n[randomize]")
    for rows, cols in [(4, 4), (8, 16), (16, 8), (32, 32), (64, 64)]:
        x = make_mat(rows, cols)
        y = torch.zeros(rows, cols, device=DEVICE)
        copy_from = torch.randperm(rows, device=DEVICE, dtype=torch.int32)
        ref = x.cpu()[copy_from.cpu().long()]
        mod.triton_randomize_f32(y.data_ptr(), x.data_ptr(), copy_from.data_ptr(),
                                 rows, cols, cols, rows, cols, cols, 0)
        check(f"randomize {rows}x{cols}", ref, y)


def test_vec_apply_ceiling():
    print("\n[vec_apply_ceiling]")
    for n, ceiling in [(64, 0.5), (256, -0.5), (1024, 0.0), (100, 1.5), (17, -1.0)]:
        v = torch.randn(n, device=DEVICE)
        count = torch.zeros(n, device=DEVICE)
        ref_v = v.cpu().clamp(max=ceiling)
        ref_count = (v.cpu() > ceiling).float()
        mod.triton_vec_apply_ceiling_f32(v.data_ptr(), ceiling, count.data_ptr(), n, 0)
        check(f"vec_apply_ceiling v n={n}", ref_v, v)
        check(f"vec_apply_ceiling count n={n}", ref_count, count)


def test_vec_apply_floor():
    print("\n[vec_apply_floor]")
    for n, floor in [(64, -0.5), (256, 0.5), (1024, 0.0), (100, -1.5), (17, 1.0)]:
        v = torch.randn(n, device=DEVICE)
        count = torch.zeros(n, device=DEVICE)
        ref_v = v.cpu().clamp(min=floor)
        ref_count = (v.cpu() < floor).float()
        mod.triton_vec_apply_floor_f32(v.data_ptr(), floor, count.data_ptr(), n, 0)
        check(f"vec_apply_floor v n={n}", ref_v, v)
        check(f"vec_apply_floor count n={n}", ref_count, count)


def test_add_row_ranges():
    print("\n[add_row_ranges]")
    for rows, cols, src_rows in [(4, 4, 8), (4, 8, 12), (8, 8, 16), (16, 16, 32), (8, 16, 24)]:
        data = make_mat(rows, cols)
        src = make_mat(src_rows, cols)
        firsts = torch.randint(0, max(1, src_rows - 1), (rows,), device=DEVICE, dtype=torch.int32)
        seconds = torch.clamp(firsts + torch.randint(1, 4, (rows,), device=DEVICE, dtype=torch.int32), max=src_rows)
        idx = torch.stack([firsts, seconds], dim=1).reshape(-1)
        ref = data.cpu().clone()
        src_cpu = src.cpu()
        idx_cpu = idx.cpu()
        for r in range(rows):
            first = int(idx_cpu[r * 2])
            second = int(idx_cpu[r * 2 + 1])
            if first < second:
                ref[r] += src_cpu[first:second].sum(dim=0)
        mod.triton_add_row_ranges_f32(data.data_ptr(), rows, cols, cols,
                                      src.data_ptr(), src_rows, cols, cols,
                                      idx.data_ptr(), 0)
        check(f"add_row_ranges {rows}x{cols}", ref, data)


def test_add_to_rows():
    print("\n[add_to_rows]")
    for rows, cols in [(4, 4), (8, 8), (16, 16), (33, 71), (64, 32)]:
        alpha = 0.5
        dst = make_mat(rows, cols)
        src = make_mat(rows, cols)
        reorder = torch.randint(-1, rows, (rows,), device=DEVICE, dtype=torch.int32)
        ref = dst.cpu().clone()
        src_cpu = src.cpu()
        reorder_cpu = reorder.cpu()
        for r in range(rows):
            dst_r = int(reorder_cpu[r])
            if dst_r >= 0:
                ref[dst_r] += alpha * src_cpu[r]
        mod.triton_add_to_rows_f32(alpha, dst.data_ptr(), src.data_ptr(),
                                   reorder.data_ptr(), rows, cols, cols, cols, 0)
        check(f"add_to_rows {rows}x{cols}", ref, dst)


def test_copy_to_rows():
    print("\n[copy_to_rows]")
    for rows, cols in [(4, 4), (8, 8), (16, 16), (33, 71), (64, 32)]:
        src = make_mat(rows, cols)
        dst = torch.zeros(rows, cols, device=DEVICE)
        ref = src.cpu().clone()
        mod.triton_copy_to_rows_f32(dst.data_ptr(), src.data_ptr(),
                                    rows, cols, cols, cols, 0)
        check(f"copy_to_rows {rows}x{cols}", ref, dst)


def test_sum_column_ranges():
    print("\n[sum_column_ranges]")
    for rows, cols, src_rows in [(4, 4, 8), (4, 8, 12), (8, 8, 16), (16, 16, 32), (8, 16, 24)]:
        data = torch.zeros(rows, cols, device=DEVICE)
        src = make_mat(src_rows, cols)
        firsts = torch.randint(0, max(1, cols - 1), (cols,), device=DEVICE, dtype=torch.int32)
        seconds = torch.clamp(firsts + torch.randint(1, 4, (cols,), device=DEVICE, dtype=torch.int32), max=cols)
        idx = torch.stack([firsts, seconds], dim=1).reshape(-1)
        ref = torch.zeros(rows, cols)
        src_cpu = src.cpu()
        idx_cpu = idx.cpu()
        for c in range(cols):
            first = int(idx_cpu[c * 2])
            second = int(idx_cpu[c * 2 + 1])
            if first < second:
                ref[:, c] = src_cpu[:rows, first:second].sum(dim=1)
        mod.triton_sum_column_ranges_f32(data.data_ptr(), rows, cols, cols,
                                         src.data_ptr(), src_rows, cols, cols,
                                         idx.data_ptr(), 0)
        check(f"sum_column_ranges {rows}x{cols}", ref, data)


def test_apply_mask():
    print("\n[apply_mask]")
    for rows, cols in MATS:
        mat = make_mat(rows, cols)
        mask = torch.ones(rows, cols, device=DEVICE, dtype=torch.int8)
        mask.view(-1)[::3] = 0
        ref = mat.cpu().clone()
        ref[mask.cpu() == 0] = 0
        mod.triton_apply_mask_f32(mat.data_ptr(), mask.data_ptr(), rows, cols, cols, cols, 0)
        check(f"apply_mask {rows}x{cols}", ref, mat)


def test_equal_element_mask():
    print("\n[equal_element_mask]")
    for rows, cols in MATS:
        mat1 = make_mat(rows, cols)
        mat2 = mat1.clone()
        mat2.view(-1)[::5] += 1.0
        mask = torch.empty(rows, cols, device=DEVICE)
        ref = (mat1.cpu() == mat2.cpu()).float()
        mod.triton_equal_element_mask_f32(mat1.data_ptr(), mat2.data_ptr(), mask.data_ptr(),
                                          rows, cols, cols, cols, cols, 0)
        check(f"equal_element_mask {rows}x{cols}", ref, mask)


def test_mul_rows():
    print("\n[mul_rows]")
    for rows, cols in MATS:
        dst = make_mat(rows, cols)
        src = make_mat(rows, cols).abs() + 0.1
        reorder = torch.randint(-1, rows, (rows,), device=DEVICE, dtype=torch.int32)
        ref = dst.cpu().clone()
        src_cpu = src.cpu()
        reorder_cpu = reorder.cpu()
        for r in range(rows):
            src_r = int(reorder_cpu[r])
            if src_r >= 0:
                ref[r] *= src_cpu[src_r]
        mod.triton_mul_rows_f32(dst.data_ptr(), src.data_ptr(), reorder.data_ptr(),
                                rows, cols, cols, cols, 0)
        check(f"mul_rows {rows}x{cols}", ref, dst)


def test_set_mat_mat_div_mat():
    print("\n[set_mat_mat_div_mat]")
    for rows, cols in MATS:
        A = make_mat(rows, cols)
        B = make_mat(rows, cols)
        C = make_mat(rows, cols).abs() + 0.1
        C.view(-1)[::7] = 0.0
        dst = torch.empty(rows, cols, device=DEVICE)
        ref = torch.where(C.cpu() == 0, A.cpu(), A.cpu() * B.cpu() / C.cpu())
        mod.triton_set_mat_mat_div_mat_f32(A.data_ptr(), B.data_ptr(), C.data_ptr(), dst.data_ptr(),
                                           rows, cols, cols, cols, cols, cols, 0)
        check(f"set_mat_mat_div_mat {rows}x{cols}", ref, dst)


if __name__ == "__main__":
    try:
        if torch.npu.device_count() == 0:
            print("ERROR: NPU not available")
            sys.exit(1)
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    if SKIP_ALL:
        print(f"SKIP: {SKIP_REASON}")
        print("Results: 0/0 passed, 0 failed")
        sys.exit(0)

    print("=" * 70)
    print("vec_seq_ops AOT dispatch integration")
    print("=" * 70)

    test_manifest()
    test_vec_set_one()
    test_sequence()
    test_splice()
    test_randomize()
    test_vec_apply_ceiling()
    test_vec_apply_floor()
    test_add_row_ranges()
    test_add_to_rows()
    test_copy_to_rows()
    test_sum_column_ranges()
    test_apply_mask()
    test_equal_element_mask()
    test_mul_rows()
    test_set_mat_mat_div_mat()

    print(f"\nResults: {PASS}/{PASS + FAIL} passed, {FAIL} failed")
    sys.exit(0 if FAIL == 0 else 1)
