#!/usr/bin/env python3
"""
Dispatch layer integration tests for Triton indexed_ops kernels.

Validates the EXACT calling convention used by the C++ dispatch code:
  - cu-kernels.h: cuda_matrix_lookup (float), cuda_comp_obj_deriv (float),
                  cuda_matrix_add_elements (float),
                  cuda_matrix_add_indexed_values (float),
                  cuda_matrix_add_to_elements (float),
                  cuda_vector_copy_elements (float),
                  cuda_sy_add_tr2 (float)

Strategy:
  1. Compile triton_indexed_ops.cc into a shared library
  2. Call each C function with the IDENTICAL pre-init logic as the dispatch code
  3. Compare against PyTorch CUDA (proxy for original CUDA dispatch path)

Struct flattening (matching Dispatch casts):
  Int32Pair* → const int32_t* (stride-2)
  MatrixElement<float>* → const int32_t* (stride-3, weight field as float bits)

Run:
  cd "$KALDI_ROOT"/src/triton
  python tests/dispatch-test/dispatch-test-script/test_dispatch_indexed_ops.py
"""

import struct
import sys
import ctypes
import numpy as np
from pathlib import Path

import torch

ROOT = Path(__file__).parents[5]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parents[1]))
from aot_loader import compile_so, load_lib

CC_PATH = ROOT / "generated/cudamatrix/triton_indexed_ops.cc"

ATOL  = 1e-4
RTOL  = 1e-3
ATOL_LOG = 1e-3   # slightly looser for log/atomic accumulation

PASS     = 0
FAIL     = 0
FAILURES = []


def check(name, got, ref, atol=ATOL):
    global PASS, FAIL
    got_t = got if isinstance(got, torch.Tensor) else torch.tensor([got])
    ref_t = ref if isinstance(ref, torch.Tensor) else torch.tensor([ref])
    if torch.allclose(got_t.float(), ref_t.float(), atol=atol, rtol=RTOL):
        print(f"  PASS  {name}")
        PASS += 1
    else:
        diff = (got_t.float() - ref_t.float()).abs().max().item()
        print(f"  FAIL  {name}  max_diff={diff:.2e}")
        FAIL += 1
        FAILURES.append(name)


LIB = load_lib(compile_so(CC_PATH))


def ptr(t):
    return ctypes.c_void_p(t.data_ptr())


def setup_lib(lib):
    F = ctypes.c_float
    P = ctypes.c_void_p
    I = ctypes.c_int
    I32 = ctypes.c_int32

    # matrix_lookup_f32(data, rows, cols, stride, indices_data, indices_size, output, stream)
    lib.triton_matrix_lookup_f32.argtypes = [P, I, I, I, P, I, P, P]
    lib.triton_matrix_lookup_f32.restype  = None

    # comp_obj_deriv_f32(x_data, s, z, z_rows, z_cols, z_stride,
    #                    z2, z2_rows, z2_cols, z2_stride, t, stream)
    lib.triton_comp_obj_deriv_f32.argtypes = [P, I, P, I, I, I, P, I, I, I, P, P]
    lib.triton_comp_obj_deriv_f32.restype  = None

    # matrix_add_elements_f32(data, rows, cols, stride, alpha, x_data, num_elements, stream)
    lib.triton_matrix_add_elements_f32.argtypes = [P, I, I, I, F, P, I, P]
    lib.triton_matrix_add_elements_f32.restype  = None

    # matrix_add_indexed_values_f32(rows, cols, stride, alpha, indices_data, x, s, data, stream)
    lib.triton_matrix_add_indexed_values_f32.argtypes = [I, I, I, F, P, P, I, P, P]
    lib.triton_matrix_add_indexed_values_f32.restype  = None

    # matrix_add_to_elements_f32(alpha, mat, rows, cols, stride, elements, stream)
    lib.triton_matrix_add_to_elements_f32.argtypes = [F, P, I, I, I, P, P]
    lib.triton_matrix_add_to_elements_f32.restype  = None

    # vector_copy_elements_f32(data, dim, src_mat, mat_stride, transpose, elements, stream)
    lib.triton_vector_copy_elements_f32.argtypes = [P, I, P, I, I32, P, P]
    lib.triton_vector_copy_elements_f32.restype  = None

    # sy_add_tr2_f32(alpha, beta, T, T_rows, T_cols, T_stride,
    #                S, S_rows, S_cols, S_stride, stream)
    lib.triton_sy_add_tr2_f32.argtypes = [F, F, P, I, I, I, P, I, I, I, P]
    lib.triton_sy_add_tr2_f32.restype  = None


setup_lib(LIB)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_indices_flat(pairs, device="cuda"):
    """Build stride-2 int32 flat tensor from list of (first, second) pairs."""
    if len(pairs) == 0:
        return torch.empty(0, dtype=torch.int32, device=device)
    flat = []
    for r, c in pairs:
        flat.extend([r, c])
    return torch.tensor(flat, dtype=torch.int32, device=device)


def make_mat_elements_flat(elements, device="cuda"):
    """Build stride-3 int32 flat tensor from (row, col, weight) tuples.
    Weight field stored as float32 bits reinterpreted as int32 (bitcast).
    """
    if len(elements) == 0:
        return torch.empty(0, dtype=torch.int32, device=device)
    flat = []
    for r, c, w in elements:
        w_bits = struct.unpack('i', struct.pack('f', float(w)))[0]
        flat.extend([int(r), int(c), w_bits])
    return torch.tensor(flat, dtype=torch.int32, device=device)


# ---------------------------------------------------------------------------
# 1. matrix_lookup
# ---------------------------------------------------------------------------

def test_matrix_lookup(lib):
    print("=== [dispatch] matrix_lookup ===")

    for (rows, cols, seed, n_indices) in [
        (6, 8,  1, 5),
        (10, 12, 2, 8),
        (4,  4,  3, 1),
        (20, 20, 4, 50),
        (8,  16, 5, 12),
    ]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        data = torch.randn(rows, cols, dtype=torch.float32, device="cuda")
        pairs = [(int(np.random.randint(rows)), int(np.random.randint(cols)))
                 for _ in range(n_indices)]
        indices_flat = make_indices_flat(pairs)
        output = torch.empty(n_indices, dtype=torch.float32, device="cuda")

        lib.triton_matrix_lookup_f32(
            ptr(data.flatten()), rows, cols, cols,
            ptr(indices_flat), n_indices,
            ptr(output), None)
        torch.cuda.synchronize()

        ref = torch.tensor([data[r, c].item() for r, c in pairs], device="cuda")
        check(f"matrix_lookup/r{rows}c{cols}n{n_indices}_seed{seed}",
              output.cpu(), ref.cpu())


# ---------------------------------------------------------------------------
# 2. comp_obj_deriv
# ---------------------------------------------------------------------------

def test_comp_obj_deriv(lib):
    print("=== [dispatch] comp_obj_deriv ===")

    cases = [
        # (z_rows, z_cols, n_elems, seed)
        (5,  8,  5, 10),
        (4,  6,  5, 11),
        (3,  5,  1, 12),
        (8,  10, 20, 13),
        (3,  4,  3, 14),
    ]

    def ref_comp(elements, z):
        """Returns (z2, tot_objf, tot_weight)."""
        z2 = torch.zeros_like(z)
        tot_objf = 0.0
        tot_wt   = 0.0
        for (row, col, w) in elements:
            prob = z[row, col].item()
            z2[row, col] += w / prob
            tot_objf += w * np.log(prob)
            tot_wt   += w
        return z2, tot_objf, tot_wt

    for (z_rows, z_cols, n_elems, seed) in cases:
        torch.manual_seed(seed)
        np.random.seed(seed)
        z = torch.rand(z_rows, z_cols, dtype=torch.float32, device="cuda") + 0.1
        z2 = torch.zeros_like(z)
        t  = torch.zeros(2, dtype=torch.float32, device="cuda")

        elems = [(int(np.random.randint(z_rows)), int(np.random.randint(z_cols)),
                  float(np.random.rand() + 0.1))
                 for _ in range(n_elems)]
        x_data = make_mat_elements_flat(elems)

        lib.triton_comp_obj_deriv_f32(
            ptr(x_data), n_elems,
            ptr(z.flatten()), z_rows, z_cols, z_cols,
            ptr(z2.flatten()), z_rows, z_cols, z_cols,
            ptr(t), None)
        torch.cuda.synchronize()

        ref_z2, ref_objf, ref_wt = ref_comp(elems, z.cpu())
        tag = f"comp_obj_deriv/r{z_rows}c{z_cols}n{n_elems}_seed{seed}"
        check(f"{tag}_z2",   z2.cpu(),          ref_z2.cpu(),           atol=ATOL_LOG)
        check(f"{tag}_t0",   t[:1].cpu(),        torch.tensor([ref_objf]), atol=ATOL_LOG)
        check(f"{tag}_t1",   t[1:].cpu(),        torch.tensor([ref_wt]),   atol=ATOL_LOG)


# ---------------------------------------------------------------------------
# 3. matrix_add_elements
# ---------------------------------------------------------------------------

def test_matrix_add_elements(lib):
    print("=== [dispatch] matrix_add_elements ===")

    cases = [
        (6, 8, 2.0, 5, 20),
        (5, 5, 0.0, 3, 21),
        (4, 6, -1.5, 5, 22),
        (4, 4, 1.0, 5, 23),   # includes collisions
        (6, 8, 0.5, 5, 24),
    ]

    for (rows, cols, alpha, n_elems, seed) in cases:
        torch.manual_seed(seed)
        np.random.seed(seed)
        data = torch.randn(rows, cols, dtype=torch.float32, device="cuda")
        elems = [(int(np.random.randint(rows)), int(np.random.randint(cols)),
                  float(np.random.randn()))
                 for _ in range(n_elems)]
        x_data = make_mat_elements_flat(elems)
        out = data.clone()

        lib.triton_matrix_add_elements_f32(
            ptr(out.flatten()), rows, cols, cols, alpha,
            ptr(x_data), n_elems, None)
        torch.cuda.synchronize()

        ref = data.clone().cpu()
        for (r, c, w) in elems:
            ref[r, c] += alpha * w

        check(f"matrix_add_elements/r{rows}c{cols}a{alpha}_seed{seed}",
              out.cpu(), ref)


# ---------------------------------------------------------------------------
# 4. matrix_add_indexed_values
# ---------------------------------------------------------------------------

def test_matrix_add_indexed_values(lib):
    print("=== [dispatch] matrix_add_indexed_values ===")

    cases = [
        (6,  8,  1.5, 5, 30),
        (5,  5, -1.0, 5, 31),
        (4,  4,  1.0, 5, 32),
        (6,  8,  2.0, 5, 33),
        (20, 20, 0.5, 50, 34),
    ]

    for (rows, cols, alpha, s, seed) in cases:
        torch.manual_seed(seed)
        np.random.seed(seed)
        data = torch.randn(rows, cols, dtype=torch.float32, device="cuda")
        pairs = [(int(np.random.randint(rows)), int(np.random.randint(cols)))
                 for _ in range(s)]
        x_vals = torch.randn(s, dtype=torch.float32, device="cuda")
        indices_flat = make_indices_flat(pairs)
        out = data.clone()

        lib.triton_matrix_add_indexed_values_f32(
            rows, cols, cols, alpha,
            ptr(indices_flat), ptr(x_vals), s,
            ptr(out.flatten()), None)
        torch.cuda.synchronize()

        ref = data.clone().cpu()
        for (r, c), xv in zip(pairs, x_vals.cpu().tolist()):
            ref[r, c] += alpha * xv

        check(f"matrix_add_indexed_values/r{rows}c{cols}s{s}_seed{seed}",
              out.cpu(), ref)


# ---------------------------------------------------------------------------
# 5. matrix_add_to_elements
# ---------------------------------------------------------------------------

def test_matrix_add_to_elements(lib):
    print("=== [dispatch] matrix_add_to_elements ===")

    cases = [
        # (rows, cols, alpha, seed, include_neg1)
        (6,  8, 2.0,  40, False),
        (8, 10, 1.0,  41, True),
        (5,  8, 3.0,  42, True),   # all -1
        (6,  6, -0.5, 43, True),
        (6,  8, 1.5,  44, True),
    ]

    def make_elems(rows, cols, seed, include_neg1):
        np.random.seed(seed)
        arr = np.random.randint(0, cols, rows).astype(np.int32)
        if include_neg1:
            mask = np.random.rand(rows) < 0.4
            arr[mask] = -1
        return arr

    for (rows, cols, alpha, seed, inc_neg) in cases:
        torch.manual_seed(seed)
        data = torch.randn(rows, cols, dtype=torch.float32, device="cuda")
        elems_np = make_elems(rows, cols, seed, inc_neg)
        elems_t  = torch.tensor(elems_np, dtype=torch.int32, device="cuda")
        out = data.clone()

        lib.triton_matrix_add_to_elements_f32(
            alpha, ptr(out.flatten()), rows, cols, cols,
            ptr(elems_t), None)
        torch.cuda.synchronize()

        ref = data.clone().cpu()
        for row in range(rows):
            c = int(elems_np[row])
            if c >= 0:
                ref[row, c] += alpha

        check(f"matrix_add_to_elements/r{rows}c{cols}_seed{seed}",
              out.cpu(), ref)


# ---------------------------------------------------------------------------
# 6. vector_copy_elements
# ---------------------------------------------------------------------------

def test_vector_copy_elements(lib):
    print("=== [dispatch] vector_copy_elements ===")

    cases = [
        # (dim, mat_rows, mat_cols, transpose, seed)
        (8,  8, 12, 0, 50),
        (8, 12,  8, 1, 51),
        (20, 20, 30, 0, 52),
        (15, 30, 15, 1, 53),
        (6,   6, 12, 0, 54),
    ]

    for (dim, mat_rows, mat_cols, transpose, seed) in cases:
        torch.manual_seed(seed)
        np.random.seed(seed)
        src_mat = torch.randn(mat_rows, mat_cols, dtype=torch.float32, device="cuda")
        if transpose == 0:
            elems = torch.tensor(np.random.randint(0, mat_cols, dim),
                                 dtype=torch.int32, device="cuda")
        else:
            elems = torch.tensor(np.random.randint(0, mat_rows, dim),
                                 dtype=torch.int32, device="cuda")
        data = torch.empty(dim, dtype=torch.float32, device="cuda")

        lib.triton_vector_copy_elements_f32(
            ptr(data), dim, ptr(src_mat.flatten()), mat_cols,
            ctypes.c_int32(transpose), ptr(elems), None)
        torch.cuda.synchronize()

        if transpose == 0:
            ref = torch.tensor([src_mat[i, elems[i].item()].item() for i in range(dim)],
                               device="cuda")
        else:
            ref = torch.tensor([src_mat[elems[i].item(), i].item() for i in range(dim)],
                               device="cuda")

        check(f"vector_copy_elements/dim{dim}_t{transpose}_seed{seed}",
              data.cpu(), ref.cpu())


# ---------------------------------------------------------------------------
# 7. sy_add_tr2
# ---------------------------------------------------------------------------

def test_sy_add_tr2(lib):
    print("=== [dispatch] sy_add_tr2 ===")

    def ref_sy_add_tr2(alpha, beta, T, S_init):
        S = S_init.clone()
        n = T.shape[0]
        for i in range(n):
            for j in range(i + 1):
                s = sum(T[k, i].item() * T[k, j].item() for k in range(i, n))
                S[i, j] = alpha * s + beta * S[i, j].item()
                if j != i:
                    S[j, i] = alpha * s + beta * S[j, i].item()
        return S

    cases = [
        # (n, alpha, beta, seed)
        (5, 1.0, 0.0, 60),
        (5, 0.5, 0.5, 61),
        (6, 1.0, 1.0, 62),
        (1, 1.0, 0.5, 63),
        (4, 1.0, 0.0, 64),
    ]

    for (n, alpha, beta, seed) in cases:
        torch.manual_seed(seed)
        T = torch.tril(torch.randn(n, n, dtype=torch.float32, device="cuda"))
        S = torch.randn(n, n, dtype=torch.float32, device="cuda")
        out_S = S.clone()

        lib.triton_sy_add_tr2_f32(
            alpha, beta,
            ptr(T.flatten()), n, n, n,
            ptr(out_S.flatten()), n, n, n,
            None)
        torch.cuda.synchronize()

        ref = ref_sy_add_tr2(alpha, beta, T.cpu(), S.cpu())
        check(f"sy_add_tr2/n{n}_a{alpha}_b{beta}_seed{seed}",
              out_S.cpu(), ref.cpu(), atol=1e-3)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available. Dispatch tests require a GPU.")
        sys.exit(1)

    print("=" * 60)
    print("indexed_ops dispatch integration tests")
    print("=" * 60)

    test_matrix_lookup(LIB)
    test_comp_obj_deriv(LIB)
    test_matrix_add_elements(LIB)
    test_matrix_add_indexed_values(LIB)
    test_matrix_add_to_elements(LIB)
    test_vector_copy_elements(LIB)
    test_sy_add_tr2(LIB)

    print("\n" + "=" * 60)
    print(f"Results: {PASS} PASS  {FAIL} FAIL  (total {PASS + FAIL})")
    print("=" * 60)

    if FAIL > 0:
        print("\nFailed tests:")
        for name in FAILURES:
            print(f"  FAIL  {name}")
        sys.exit(1)
    else:
        print("All tests PASSED.")


if __name__ == "__main__":
    main()
