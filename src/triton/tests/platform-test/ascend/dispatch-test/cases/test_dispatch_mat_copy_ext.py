#!/usr/bin/env python3
"""Integration tests for mat_copy_ext via the new Ascend AOT extension path."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

ROOT = Path(__file__).parents[7]
sys.path.insert(0, str(ROOT / "src" / "triton"))

from kernels.cudamatrix import mat_copy_ext as mat_copy_ext_ops  # noqa: E402

ATOL = 1e-4
DEVICE = "npu"
torch.manual_seed(42)
PASS = 0
FAIL = 0
GENERATED = ROOT / "src" / "triton" / "generated" / "cudamatrix"
MANIFEST_PATH = GENERATED / "triton_mat_copy_ext_npu_rt.json"
COMPILE_SCRIPT = ROOT / "src" / "triton" / "aot" / "ascend" / "compile_npu_rt.py"
COMPILE_ARGS = ["--only", "mat_copy_ext"]
EXPECTED_KERNELS = {
    # npu_rt sidecar entry names (JIT kernel function names).
    "copy_from_mat_kernel_f32",
    "copy_from_mat_trans_kernel_f32",
    "add_mat_trans_kernel_f32",
    "add_mat_blocks_kernel_f32",
    "add_mat_blocks_trans_kernel_f32",
    "add_mat_repeated_kernel_f32",
    "mat_copy_range_clamped_kernel_f32",
    "add_mat_blockmat_kernel_f32",
    "add_mat_blockmat_trans_kernel_f32",
    "block_add_mat_mat_kernel_f32",
}


def _ensure_module():
    # Build the 3-layer npu_rt artifact (the shipping path on this branch).
    # The former bridge compiler (compile_mat_copy_ext.py) would overwrite
    # triton_mat_copy_ext.so with a 4-layer bridge image and leave the tree
    # in a mixed state for later cases (e.g. npu_rt_ops_native).
    proc = subprocess.run(
        [sys.executable, str(COMPILE_SCRIPT), *COMPILE_ARGS],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        env=os.environ.copy(),
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr or proc.stdout or f"compile failed: {proc.returncode}")
    payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    kernels = payload.get("kernels", [])
    if isinstance(kernels, list):  # 3-layer npu_rt sidecar
        kernels = {k["entry_name"]: k for k in kernels}
    missing = sorted(EXPECTED_KERNELS - set(kernels))
    if missing:
        raise RuntimeError(f"manifest missing kernels: {missing}")
    return mat_copy_ext_ops


LIB = _ensure_module()


def check(name, ref_cpu, out_npu, atol=ATOL):
    out_cpu = out_npu.cpu().float()
    ref = ref_cpu.cpu().float()
    ok = torch.allclose(ref, out_cpu, atol=atol, rtol=atol)
    diff = (out_cpu - ref).abs().max().item()
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}: max_diff={diff:.2e}")


def p(t):
    return t.data_ptr()


def test_copy_from_mat(mod):
    print("\n[dispatch_copy_from_mat]")
    for rows, cols in [(1, 1), (4, 8), (16, 32), (33, 17)]:
        src = torch.randn(rows, cols, device=DEVICE)
        dst = torch.zeros(rows, cols, device=DEVICE)
        mod.copy_from_mat_generic(dst, src, rows, cols, dst.stride(0), src.stride(0))
        check(f"copy_from_mat {rows}x{cols}", src, dst)


def test_copy_from_mat_trans(mod):
    print("\n[dispatch_copy_from_mat_trans]")
    for rows, cols in [(1, 1), (4, 8), (16, 32), (33, 17)]:
        src = torch.randn(rows, cols, device=DEVICE)
        dst = torch.zeros(cols, rows, device=DEVICE)
        mod.copy_from_mat_trans_generic(dst, src, rows, cols, dst.stride(0), src.stride(0))
        check(f"copy_from_mat_trans {rows}x{cols}", src.t().contiguous(), dst)


def test_add_mat_trans(mod):
    print("\n[dispatch_add_mat_trans]")
    for rows, cols in [(1, 1), (4, 8), (16, 32), (33, 17)]:
        for alpha in [1.0, -0.5]:
            src = torch.randn(cols, rows, device=DEVICE)
            dst = torch.randn(rows, cols, device=DEVICE)
            ref = dst.cpu().clone() + alpha * src.cpu().t()
            mod.add_mat_trans_generic(dst, src, rows, cols, dst.stride(0), src.stride(0), alpha)
            check(f"add_mat_trans {rows}x{cols} alpha={alpha}", ref, dst)


def test_add_mat_blocks(mod):
    print("\n[dispatch_add_mat_blocks]")
    for rows, cols, nr, nc in [(4, 4, 2, 2), (3, 5, 3, 2), (8, 8, 1, 4)]:
        src = torch.randn(rows * nr, cols * nc, device=DEVICE)
        dst = torch.zeros(rows, cols, device=DEVICE)
        ref = torch.zeros(rows, cols)
        for rb in range(nr):
            for cb in range(nc):
                ref += src.cpu()[rb * rows:(rb + 1) * rows, cb * cols:(cb + 1) * cols]
        mod.add_mat_blocks_generic(dst, src, rows, cols, dst.stride(0), src.stride(0), nr, nc, 1.0)
        check(f"add_mat_blocks {rows}x{cols} blocks={nr}x{nc}", ref, dst)


def test_add_mat_blocks_trans(mod):
    print("\n[dispatch_add_mat_blocks_trans]")
    for rows, cols, nr, nc in [(4, 4, 2, 2), (3, 5, 3, 2), (6, 4, 2, 3)]:
        src = torch.randn(cols * nr, rows * nc, device=DEVICE)
        dst = torch.zeros(rows, cols, device=DEVICE)
        ref = torch.zeros(rows, cols)
        for rb in range(nr):
            for cb in range(nc):
                ref += src.cpu()[rb * cols:(rb + 1) * cols, cb * rows:(cb + 1) * rows].t()
        mod.add_mat_blocks_trans_generic(dst, src, rows, cols, dst.stride(0), src.stride(0), nr, nc, 1.0)
        check(f"add_mat_blocks_trans {rows}x{cols} blocks={nr}x{nc}", ref, dst)


def test_add_mat_repeated(mod):
    print("\n[dispatch_add_mat_repeated]")
    for dst_r, dst_c, src_r, src_c in [(4, 6, 2, 3), (8, 8, 2, 4), (6, 9, 3, 3)]:
        for alpha in [1.0, -2.0]:
            src = torch.randn(src_r, src_c, device=DEVICE)
            dst = torch.zeros(dst_r, dst_c, device=DEVICE)
            ref = torch.zeros(dst_r, dst_c)
            for i in range(dst_r):
                for j in range(dst_c):
                    ref[i, j] = src.cpu()[i % src_r, j % src_c] * alpha
            mod.add_mat_repeated_generic(dst, src, dst_r, dst_c, dst.stride(0), src_r, src_c, src.stride(0), alpha)
            check(f"add_mat_repeated {dst_r}x{dst_c} src={src_r}x{src_c} alpha={alpha}", ref, dst)


def test_mat_copy_range_clamped(mod):
    print("\n[dispatch_mat_copy_range_clamped]")
    src = torch.randn(10, 8, device=DEVICE)
    src_cpu = src.cpu()
    for row_start, row_end, clamp_low, clamp_high in [
        (0, 5, 0, 9), (2, 7, 0, 9), (-2, 5, 0, 9), (7, 12, 0, 9), (3, 8, 3, 7)
    ]:
        dst_rows = row_end - row_start
        dst = torch.zeros(dst_rows, 8, device=DEVICE)
        ref = torch.zeros(dst_rows, 8)
        for i in range(dst_rows):
            r = max(clamp_low, min(clamp_high, row_start + i))
            ref[i] = src_cpu[r]
        mod.mat_copy_range_clamped_generic(dst, src, row_start, row_end, 8,
                                           dst.stride(0), src.stride(0), clamp_low, clamp_high)
        check(f"mat_copy_range_clamped [{row_start},{row_end})", ref, dst)


def test_add_mat_blockmat(mod):
    print("\n[dispatch_add_mat_blockmat]")
    for rows, b_rows, b_cols, row_offset in [(4, 3, 2, 1), (8, 4, 3, 2)]:
        A = torch.randn(rows, row_offset + b_rows, device=DEVICE)
        B = torch.randn(b_rows, b_cols, device=DEVICE)
        data = torch.randn(rows, row_offset + b_cols, device=DEVICE)
        ref = data.cpu().clone()
        ref[:, row_offset:row_offset + b_cols] += A.cpu()[:, row_offset:row_offset + b_rows].matmul(B.cpu())
        mod.add_mat_blockmat_generic(data, A, B, rows, row_offset, row_offset, b_rows, b_cols, 1.0, 1.0)
        check(f"add_mat_blockmat {rows}x{row_offset + b_cols}", ref, data)


def test_add_mat_blockmat_trans(mod):
    print("\n[dispatch_add_mat_blockmat_trans]")
    for rows, b_rows, b_cols, row_offset in [(4, 3, 2, 1), (8, 4, 3, 2)]:
        A = torch.randn(rows, row_offset + b_cols, device=DEVICE)
        B = torch.randn(b_rows, b_cols, device=DEVICE)
        data = torch.randn(rows, row_offset + b_rows, device=DEVICE)
        ref = data.cpu().clone()
        ref[:, row_offset:row_offset + b_rows] += A.cpu()[:, row_offset:row_offset + b_cols].matmul(B.cpu().t())
        mod.add_mat_blockmat_trans_generic(data, A, B, rows, row_offset, row_offset, b_rows, b_cols, 1.0, 1.0)
        check(f"add_mat_blockmat_trans {rows}x{row_offset + b_rows}", ref, data)


def test_block_add_mat_mat(mod):
    print("\n[dispatch_block_add_mat_mat]")
    for b_rows, b_cols, row_offset, col_offset in [(3, 2, 1, 2), (4, 3, 2, 1)]:
        C_cols = 5
        C = torch.randn(row_offset + b_rows, C_cols, device=DEVICE)
        D = torch.randn(C_cols, col_offset + b_cols, device=DEVICE)
        B = torch.randn(b_rows, b_cols, device=DEVICE)
        ref = 1.25 * C.cpu()[row_offset:row_offset + b_rows].matmul(D.cpu()[:, col_offset:col_offset + b_cols]) + 0.5 * B.cpu()
        mod.block_add_mat_mat_generic(B, C, D, b_rows, b_cols, row_offset, col_offset, C_cols, 1.25, 0.5)
        check(f"block_add_mat_mat {b_rows}x{b_cols}", ref, B)


def test_batch_copy_mats(mod):
    print("\n[dispatch_batch_copy_mats]")
    shapes = [(4, 8), (4, 8), (2, 3), (5, 7)]
    srcs = [torch.randn(r, c, device=DEVICE) for r, c in shapes]
    dsts = [torch.zeros(r, c, device=DEVICE) for r, c in shapes]
    num_rows = [r for r, _ in shapes]
    num_cols = [c for _, c in shapes]
    ldi = [s.stride(0) for s in srcs]
    ldo = [d.stride(0) for d in dsts]
    mod.batch_copy_mats_generic(len(shapes), num_rows, num_cols, srcs, ldi, dsts, ldo)
    for idx, ((rows, cols), src, dst) in enumerate(zip(shapes, srcs, dsts)):
        check(f"batch_copy_mats #{idx} {rows}x{cols}", src.cpu(), dst)


if __name__ == "__main__":
    if torch.npu.device_count() == 0:
        print("ERROR: NPU not available")
        sys.exit(1)

    lib = LIB
    test_copy_from_mat(lib)
    test_copy_from_mat_trans(lib)
    test_add_mat_trans(lib)
    test_add_mat_blocks(lib)
    test_add_mat_blocks_trans(lib)
    test_add_mat_repeated(lib)
    test_mat_copy_range_clamped(lib)
    test_add_mat_blockmat(lib)
    test_add_mat_blockmat_trans(lib)
    test_block_add_mat_mat(lib)
    test_batch_copy_mats(lib)

    print(f"\nResults: {PASS}/{PASS + FAIL} passed, {FAIL} failed")
    sys.exit(0 if FAIL == 0 else 1)
