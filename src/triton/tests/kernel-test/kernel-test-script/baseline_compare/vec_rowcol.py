"""CUDA baseline generation and Triton replay for vec_rowcol."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from core.baseline_runtime import ensure_backend_available, tensor_device
from operators.vec_rowcol import (
    DEFAULT_CASE_SPECS,
    ensure_cuda,
    make_case_tensors,
    mathematical_reference,
    reconstruct_strided_matrix,
    run_operator,
)


def replay_triton_against_baseline(
    bundle_dir: str | Path,
    backend: str = "triton",
    runtime_device: str | None = None,
) -> dict[str, Any]:
    metadata, tensors = load_bundle(bundle_dir)
    prepare_replay_context(backend, runtime_device)
    ensure_backend_available(backend, runtime_device)
    device = tensor_device(backend, runtime_device)

    case_results = []
    total_passed = 0
    total_failed = 0

    for case in metadata["cases"]:
        prefix = f"case::{case['id']}"
        logical_mat = torch.from_numpy(tensors[f"{prefix}::mat"])
        logical_vec = torch.from_numpy(tensors[f"{prefix}::vec"])
        logical_mat2 = (
            torch.from_numpy(tensors[f"{prefix}::mat2"])
            if f"{prefix}::mat2" in tensors
            else None
        )
        mat = reconstruct_strided_matrix(
            logical_mat.to(device),
            rows=int(case["rows"]),
            cols=int(case["cols"]),
            stride=int(case["mat_stride"]),
        )
        vec = logical_vec.to(device)
        mat2 = None
        if case.get("mat2_stride") is not None and f"{prefix}::mat2" in tensors:
            mat2 = reconstruct_strided_matrix(
                torch.from_numpy(tensors[f"{prefix}::mat2"]).to(device),
                rows=int(case["rows"]),
                cols=int(case["cols"]),
                stride=int(case["mat2_stride"]),
            )
        expected = torch.from_numpy(tensors[f"{prefix}::expected"])
        reference = mathematical_reference(
            op=str(case["op"]),
            mat=logical_mat,
            vec=logical_vec,
            alpha=float(case["alpha"]),
            beta=float(case["beta"]),
            mat2=logical_mat2,
        )

        got = run_operator(
            backend,
            op=str(case["op"]),
            mat=mat,
            rows=int(case["rows"]),
            cols=int(case["cols"]),
            mat_stride=int(case["mat_stride"]),
            vec=vec,
            alpha=float(case["alpha"]),
            beta=float(case["beta"]),
            mat2=mat2,
            mat2_stride=int(case["mat2_stride"]) if case.get("mat2_stride") is not None else None,
        ).cpu()

        atol = float(case.get("atol", 1e-4))
        rtol = float(case.get("rtol", 1e-4))
        output_passed = torch.allclose(got.float(), expected.float(), atol=atol, rtol=rtol)
        reference_passed = torch.allclose(expected.float(), reference.float(), atol=atol, rtol=rtol)
        passed = output_passed and reference_passed
        output_max_diff = float((got.float() - expected.float()).abs().max().item())
        reference_max_diff = float((expected.float() - reference.float()).abs().max().item())
        max_diff = max(output_max_diff, reference_max_diff)
        input_keys = ["mat", "vec"] if mat2 is None else ["mat", "vec", "mat2"]
        note_parts = [f"op={case['op']}", f"rows={case['rows']}", f"cols={case['cols']}"]
        if float(case["alpha"]) != 1.0 or float(case["beta"]) != 1.0 or case["op"] in {"add_vec_to_cols", "add_vec_to_rows", "add_mat_diag_vec"}:
            note_parts.append(f"alpha={float(case['alpha']):.3f}")
            note_parts.append(f"beta={float(case['beta']):.3f}")
        note_parts.append(f"atol={atol:.1e}")
        note_parts.append(f"rtol={rtol:.1e}")
        note_parts.append(f"baseline_reference={'pass' if reference_passed else 'fail'}")
        case_results.append(
            {
                "id": case["id"],
                "description": case["description"],
                "passed": passed,
                "max_diff": max_diff,
                "input_keys": input_keys,
                "expected_key": "expected",
                "note": "; ".join(note_parts),
            }
        )
        if passed:
            total_passed += 1
        else:
            total_failed += 1

    return {
        "module": "vec_rowcol",
        "baseline_backend": metadata["backend"],
        "case_results": case_results,
        "passed_count": total_passed,
        "failed_count": total_failed,
        "case_count": len(case_results),
        "status": "passed" if total_failed == 0 else "failed",
    }
