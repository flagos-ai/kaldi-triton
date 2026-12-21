"""CUDA baseline generation and Triton replay for add_diag_vec_mat."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from operators.add_diag_vec_mat import (
    DEFAULT_CASE_SPECS,
    ensure_cuda,
    make_case_tensors,
    run_operator,
)
from baseline_compare._shared import prepare_replay_context


def replay_triton_against_baseline(
    bundle_dir: str | Path,
    atol: float = 1e-4,
    rtol: float = 1e-4,
    backend: str = "triton",
    runtime_device: str | None = None,
) -> dict[str, Any]:
    from core.baseline_bundle import load_bundle

    metadata, tensors = load_bundle(bundle_dir)
    device = prepare_replay_context(backend, runtime_device)

    case_results = []
    total_passed = 0
    total_failed = 0

    for case in metadata["cases"]:
        prefix = f"case::{case['id']}"
        mat = _reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::mat"]).to(device),
            rows=int(case["rows"]),
            cols=int(case["cols"]),
            stride=int(case["stride"]),
        )
        vec = torch.from_numpy(tensors[f"{prefix}::vec"]).to(device)
        mat2 = _reconstruct_mat2(
            torch.from_numpy(tensors[f"{prefix}::mat2"]).to(device),
            rows=int(case["rows"]),
            cols=int(case["cols"]),
            row_stride=int(case["mat2_row_stride"]),
            col_stride=int(case["mat2_col_stride"]),
            transposed=bool(case["transposed"]),
        )
        expected = torch.from_numpy(tensors[f"{prefix}::expected"])

        got = run_operator(
            backend,
            alpha=float(case["alpha"]),
            mat=mat,
            rows=int(case["rows"]),
            cols=int(case["cols"]),
            mat_stride=int(case["stride"]),
            vec=vec,
            mat2=mat2,
            mat2_row_stride=int(case["mat2_row_stride"]),
            mat2_col_stride=int(case["mat2_col_stride"]),
            beta=float(case["beta"]),
        )
        got = got.cpu()
        passed = torch.allclose(got.float(), expected.float(), atol=atol, rtol=rtol)
        max_diff = float((got.float() - expected.float()).abs().max().item())
        case_results.append(
            {
                "id": case["id"],
                "description": case["description"],
                "passed": passed,
                "max_diff": max_diff,
                "rows": case["rows"],
                "cols": case["cols"],
                "alpha": case["alpha"],
                "beta": case["beta"],
                "input_keys": ["mat", "vec", "mat2"],
                "expected_key": "expected",
                "note": (
                    f"rows={case['rows']}; cols={case['cols']}; alpha={float(case['alpha']):.3f}; "
                    f"beta={float(case['beta']):.3f}"
                ),
            }
        )
        if passed:
            total_passed += 1
        else:
            total_failed += 1

    return {
        "module": "add_diag_vec_mat",
        "baseline_backend": metadata["backend"],
        "case_results": case_results,
        "passed_count": total_passed,
        "failed_count": total_failed,
        "case_count": len(case_results),
        "status": "passed" if total_failed == 0 else "failed",
    }


def _make_case_tensors(spec: CaseSpec) -> dict[str, Any]:
    stride = spec.stride or spec.cols
    mat_storage = torch.randn(spec.rows * stride, device="cuda", dtype=torch.float32)
    mat = torch.as_strided(mat_storage, (spec.rows, spec.cols), (stride, 1))
    vec = torch.randn(spec.rows, device="cuda", dtype=torch.float32)

    if spec.transposed:
        mat2 = torch.randn(spec.cols * spec.rows, device="cuda", dtype=torch.float32)
        mat2_row_stride = 1
        mat2_col_stride = spec.rows
    else:
        mat2_storage = torch.randn(spec.rows * stride, device="cuda", dtype=torch.float32)
        mat2 = torch.as_strided(mat2_storage, (spec.rows, spec.cols), (stride, 1))
        mat2_row_stride = stride
        mat2_col_stride = 1

    return {
        "mat": mat,
        "vec": vec,
        "mat2": mat2,
        "mat2_row_stride": mat2_row_stride,
        "mat2_col_stride": mat2_col_stride,
    }


def _reconstruct_strided_matrix(logical_tensor: torch.Tensor, rows: int, cols: int, stride: int) -> torch.Tensor:
    if stride == cols:
        return logical_tensor.contiguous()
    storage = torch.zeros(rows * stride, device=logical_tensor.device, dtype=logical_tensor.dtype)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(logical_tensor)
    return view


def _reconstruct_mat2(
    logical_tensor: torch.Tensor,
    rows: int,
    cols: int,
    row_stride: int,
    col_stride: int,
    transposed: bool,
) -> torch.Tensor:
    if transposed:
        if logical_tensor.dim() == 1:
            return logical_tensor.contiguous()
        storage = torch.zeros(cols * rows, device=logical_tensor.device, dtype=logical_tensor.dtype)
        view = torch.as_strided(storage, (rows, cols), (row_stride, col_stride))
        view.copy_(logical_tensor)
        return storage
    if row_stride == cols and col_stride == 1:
        return logical_tensor.contiguous()
    storage = torch.zeros(rows * row_stride, device=logical_tensor.device, dtype=logical_tensor.dtype)
    view = torch.as_strided(storage, (rows, cols), (row_stride, col_stride))
    view.copy_(logical_tensor)
    return view
