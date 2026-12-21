"""CUDA baseline generation and Triton replay for reduction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from core.baseline_runtime import ensure_backend_available, tensor_device
from operators.reduction import (
    DEFAULT_CASE_SPECS,
    ensure_cuda,
    make_case_tensors,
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
        mat = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::mat"]).to(device),
            rows=int(case["rows"]),
            cols=int(case["cols"]),
            stride=int(case["mat_stride"]),
        )
        result_init = None
        if case.get("has_result_init") and f"{prefix}::result_init" in tensors:
            result_init = torch.from_numpy(tensors[f"{prefix}::result_init"]).to(device)
        expected = torch.from_numpy(tensors[f"{prefix}::expected"])

        got = run_operator(
            backend,
            op=str(case["op"]),
            mat=mat,
            rows=int(case["rows"]),
            cols=int(case["cols"]),
            mat_stride=int(case["mat_stride"]),
            alpha=float(case["alpha"]),
            beta=float(case["beta"]),
            result_init=result_init,
        ).cpu()

        atol = float(case.get("atol", 1e-4))
        rtol = float(case.get("rtol", 1e-4))
        passed = torch.allclose(got.float(), expected.float(), atol=atol, rtol=rtol)
        max_diff = float((got.float() - expected.float()).abs().max().item())
        input_keys = ["mat"] if result_init is None else ["mat", "result_init"]
        note_parts = [f"op={case['op']}", f"rows={case['rows']}", f"cols={case['cols']}"]
        if case["op"] in {"add_row_sum_mat", "add_col_sum_mat"}:
            note_parts.append(f"alpha={float(case['alpha']):.3f}")
            note_parts.append(f"beta={float(case['beta']):.3f}")
        note_parts.append(f"atol={atol:.1e}")
        note_parts.append(f"rtol={rtol:.1e}")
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
        "module": "reduction",
        "baseline_backend": metadata["backend"],
        "case_results": case_results,
        "passed_count": total_passed,
        "failed_count": total_failed,
        "case_count": len(case_results),
        "status": "passed" if total_failed == 0 else "failed",
    }
