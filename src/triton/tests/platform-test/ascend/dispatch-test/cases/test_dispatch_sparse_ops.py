#!/usr/bin/env python3
"""
集成测试：sparse_ops AOT dispatch（AOT 层）。
测试策略：加载预编译 .so，通过 Python extension 调用 C 接口，以 CPU 为参考。
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch_npu  # noqa

import os

os.environ.setdefault("TRITON_ALL_BLOCKS_PARALLEL", "1")

ROOT = Path(__file__).parents[7]
TRITON_ROOT = ROOT / "src" / "triton"
GEN = TRITON_ROOT / "generated" / "cudamatrix"
MANIFEST_PATH = GEN / "triton_sparse_ops_npu_rt.json"
sys.path.insert(0, str(TRITON_ROOT))

SKIP_ALL = False
SKIP_REASON = ""
try:
    payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    # 3-layer npu_rt sidecar: npubins are embedded in triton_sparse_ops.so
    # (no bridge artifacts.primary contract); the .so itself is the artifact.
    so_path = MANIFEST_PATH.parent / "triton_sparse_ops.so"
    if not so_path.exists():
        raise FileNotFoundError(f"3-layer npu_rt .so not found: {so_path}")
    from triton_aot_loader import load_triton_module

    mod = load_triton_module("triton_sparse_ops", subdir="cudamatrix")
except FileNotFoundError as e:
    SKIP_ALL = True
    SKIP_REASON = f".so not found: {e}"
except Exception as e:
    SKIP_ALL = True
    SKIP_REASON = f"failed to load .so: {e}"

DEVICE = "npu"
ATOL = 1e-4
PASS = 0
FAIL = 0
TESTS = []


def check(name, ref_cpu, out_npu, atol=ATOL):
    if SKIP_ALL:
        print(f"  SKIP  {name}  ({SKIP_REASON})")
        return
    out_cpu = out_npu.cpu().float()
    ref = ref_cpu.cpu().float() if isinstance(ref_cpu, torch.Tensor) else torch.tensor(ref_cpu).float()
    ok = torch.allclose(ref, out_cpu, atol=atol, rtol=atol)
    diff = (out_cpu - ref).abs().max().item()
    global PASS, FAIL
    if ok:
        PASS += 1
        TESTS.append((name, True, ""))
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        TESTS.append((name, False, f"max_diff={diff:.2e}"))
        print(f"  FAIL  {name}: max_diff={diff:.2e}")


def dense_to_csr(mat_np, device=DEVICE):
    rows, cols = mat_np.shape
    row_ptr = [0]
    col_idx = []
    val = []
    for r in range(rows):
        for c in range(cols):
            if mat_np[r, c] != 0.0:
                col_idx.append(c)
                val.append(mat_np[r, c])
        row_ptr.append(len(col_idx))
    return (
        torch.tensor(row_ptr, dtype=torch.int32, device=device),
        torch.tensor(col_idx, dtype=torch.int32, device=device),
        torch.tensor(val, dtype=torch.float32, device=device),
    )


def make_sparse(rows, cols, density=0.3, seed=None, device=DEVICE):
    if seed is not None:
        np.random.seed(seed)
    mask = (np.random.rand(rows, cols) < density).astype(np.float32)
    vals = np.random.randn(rows, cols).astype(np.float32) * mask
    rp, ci, sv = dense_to_csr(vals, device=device)
    dense = torch.tensor(vals, dtype=torch.float32, device=device)
    return dense, rp, ci, sv


def csr_to_dense(row_ptr_cpu, col_idx_cpu, val_cpu, num_rows, num_cols):
    mat = np.zeros((num_rows, num_cols), dtype=np.float32)
    for i in range(num_rows):
        for k in range(int(row_ptr_cpu[i]), int(row_ptr_cpu[i + 1])):
            mat[i, int(col_idx_cpu[k])] = float(val_cpu[k])
    return mat


def compute_out_row_ptr(row_indexes, in_row_ptr_cpu, device=DEVICE):
    out_ptr = [0]
    for idx in row_indexes:
        out_ptr.append(out_ptr[-1] + int(in_row_ptr_cpu[idx + 1] - in_row_ptr_cpu[idx]))
    return torch.tensor(out_ptr, dtype=torch.int32, device=device)


def _s():
    return 0


def test_copy_from_smat():
    print("\n[copy_from_smat]")
    for rows, cols, density, seed in [(8, 8, 0.4, 1), (16, 6, 0.3, 2), (4, 32, 0.25, 3), (8, 8, 0.5, 4), (1, 20, 0.5, 5)]:
        smat, rp, ci, sv = make_sparse(rows, cols, density=density, seed=seed)
        mat = torch.zeros(rows, cols, dtype=torch.float32, device=DEVICE)
        mod.triton_copy_from_smat_f32(mat.data_ptr(), rows, cols, mat.stride(0), rp.data_ptr(), ci.data_ptr(), sv.data_ptr(), _s())
        check(f"copy_from_smat/{rows}x{cols}", smat, mat)


def test_copy_from_smat_trans():
    print("\n[copy_from_smat_trans]")
    for smat_rows, smat_cols, density, seed in [(8, 8, 0.4, 10), (4, 10, 0.3, 11), (16, 6, 0.2, 12), (6, 8, 0.4, 13), (1, 12, 0.5, 14)]:
        smat, rp, ci, sv = make_sparse(smat_rows, smat_cols, density=density, seed=seed)
        mat = torch.zeros(smat_cols, smat_rows, dtype=torch.float32, device=DEVICE)
        mod.triton_copy_from_smat_trans_f32(mat.data_ptr(), smat_rows, smat_cols, mat.stride(0), rp.data_ptr(), ci.data_ptr(), sv.data_ptr(), _s())
        check(f"copy_from_smat_trans/{smat_rows}x{smat_cols}", smat.T.contiguous(), mat)


def test_add_smat():
    print("\n[add_smat]")
    for rows, cols, density, alpha, seed in [(8, 8, 0.4, 1.0, 20), (8, 8, 0.3, 2.5, 21), (10, 6, 0.4, -1.0, 22), (6, 10, 0.5, 0.0, 23), (8, 8, 0.4, 1.0, 24)]:
        smat, rp, ci, sv = make_sparse(rows, cols, density=density, seed=seed)
        base = torch.randn(rows, cols, dtype=torch.float32, device=DEVICE)
        mat = base.clone()
        mod.triton_add_smat_f32(mat.data_ptr(), rows, cols, mat.stride(0), alpha, rp.data_ptr(), ci.data_ptr(), sv.data_ptr(), _s())
        check(f"add_smat/{rows}x{cols}_alpha={alpha}", base + alpha * smat, mat)


def test_add_smat_trans():
    print("\n[add_smat_trans]")
    for smat_rows, smat_cols, density, alpha, seed in [(8, 8, 0.4, 1.0, 30), (4, 10, 0.3, 0.5, 31), (16, 6, 0.2, -2.0, 32), (4, 4, 0.0, 1.0, 33), (6, 8, 0.4, 1.0, 34)]:
        smat, rp, ci, sv = make_sparse(smat_rows, smat_cols, density=density, seed=seed)
        base = torch.randn(smat_cols, smat_rows, dtype=torch.float32, device=DEVICE)
        mat = base.clone()
        mod.triton_add_smat_trans_f32(mat.data_ptr(), smat_rows, smat_cols, mat.stride(0), alpha, rp.data_ptr(), ci.data_ptr(), sv.data_ptr(), _s())
        check(f"add_smat_trans/{smat_rows}x{smat_cols}_alpha={alpha}", base + alpha * smat.T.contiguous(), mat)


def test_trace_mat_smat():
    print("\n[trace_mat_smat]")
    for smat_rows, mat_rows, density, seed in [(8, 8, 0.4, 40), (4, 10, 0.3, 41), (10, 4, 0.3, 42), (1, 6, 0.5, 43), (12, 8, 0.2, 44)]:
        smat, rp, ci, sv = make_sparse(smat_rows, mat_rows, density=density, seed=seed)
        mat = torch.randn(mat_rows, smat_rows, dtype=torch.float32, device=DEVICE)
        tvec = torch.zeros(int(sv.numel()), dtype=torch.float32, device=DEVICE)
        mod.triton_trace_mat_smat_f32(mat.data_ptr(), smat_rows, mat_rows, mat.stride(0), rp.data_ptr(), ci.data_ptr(), sv.data_ptr(), tvec.data_ptr(), _s())
        ref = (mat.cpu() * smat.cpu().T).sum().item()
        check(f"trace_mat_smat/{smat_rows}x{mat_rows}", torch.tensor([ref]), torch.tensor([tvec.sum().item()]))


def test_trace_mat_smat_trans():
    print("\n[trace_mat_smat_trans]")
    for smat_rows, mat_cols, density, seed in [(8, 8, 0.4, 50), (10, 4, 0.3, 51), (6, 6, 0.3, 52), (4, 8, 0.0, 53), (6, 12, 0.25, 54)]:
        smat, rp, ci, sv = make_sparse(smat_rows, mat_cols, density=density, seed=seed)
        mat = torch.randn(smat_rows, mat_cols, dtype=torch.float32, device=DEVICE)
        tvec = torch.zeros(int(sv.numel()), dtype=torch.float32, device=DEVICE)
        mod.triton_trace_mat_smat_trans_f32(mat.data_ptr(), smat_rows, mat_cols, mat.stride(0), rp.data_ptr(), ci.data_ptr(), sv.data_ptr(), tvec.data_ptr(), _s())
        ref = (mat.cpu() * smat.cpu()).sum().item()
        check(f"trace_mat_smat_trans/{smat_rows}x{mat_cols}", torch.tensor([ref]), torch.tensor([tvec.sum().item()]))


def test_select_rows():
    print("\n[select_rows]")
    for rows, cols, row_indexes, seed in [(10, 8, [1, 3, 5, 7], 60), (6, 6, [4], 61), (5, 8, list(range(5)), 62), (8, 10, [0, 2, 6], 63), (4, 6, [0, 2], 64)]:
        np.random.seed(seed)
        in_mat = (np.random.rand(rows, cols) < 0.4).astype(np.float32) * np.random.randn(rows, cols).astype(np.float32)
        in_rp, in_ci, in_sv = dense_to_csr(in_mat)
        row_idx_t = torch.tensor(row_indexes, dtype=torch.int32, device=DEVICE)
        out_rp = compute_out_row_ptr(row_indexes, in_rp.cpu().numpy())
        out_nnz = int(out_rp[-1].item())
        out_ci = torch.empty(max(out_nnz, 1), dtype=torch.int32, device=DEVICE)
        out_sv = torch.empty(max(out_nnz, 1), dtype=torch.float32, device=DEVICE)
        mod.triton_select_rows_f32(out_rp.data_ptr(), out_ci.data_ptr(), out_sv.data_ptr(), row_idx_t.data_ptr(), len(row_indexes), in_rp.data_ptr(), in_ci.data_ptr(), in_sv.data_ptr(), _s())
        out_mat = csr_to_dense(out_rp.cpu().numpy(), out_ci.cpu().numpy(), out_sv.cpu().numpy(), len(row_indexes), cols)
        check(f"select_rows/{rows}x{cols}", torch.tensor(in_mat[row_indexes, :]), torch.tensor(out_mat))


if __name__ == "__main__":
    try:
        if torch.npu.device_count() == 0:
            print("ERROR: NPU not available.")
            sys.exit(1)
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    if SKIP_ALL:
        print(f"SKIP: {SKIP_REASON}")
        print("Results: 0/0 passed, 0 failed")
        sys.exit(0)

    print("=" * 70)
    print("sparse_ops AOT dispatch tests")
    print("=" * 70)

    test_copy_from_smat()
    test_copy_from_smat_trans()
    test_add_smat()
    test_add_smat_trans()
    test_trace_mat_smat()
    test_trace_mat_smat_trans()
    test_select_rows()

    print(f"\nResults: {PASS}/{PASS + FAIL} passed, {FAIL} failed")
    sys.exit(0 if FAIL == 0 else 1)
