"""CUDA baseline generation and Triton replay for activation_diff."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from operators.activation_diff import (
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

    case_results = []
    total_passed = 0
    total_failed = 0

    for case in metadata["cases"]:
        prefix = f"case::{case['id']}"
        rows = int(case["rows"])
        cols = int(case["cols"])
        mat_stride = int(case.get("mat_stride", cols))
        kwargs = {
            "op": str(case["op"]),
            "rows": rows,
            "cols": cols,
            "mat_stride": mat_stride,
            "group_size": int(case.get("group_size", 1)),
            "power": float(case.get("power", 2.0)),
        }
        input_keys = list(case.get("input_keys", []))
        for key in input_keys:
            tensor = torch.from_numpy(tensors[f"{prefix}::{key}"]).to(replay_device())
            if key in {"e", "y", "x", "vec"} and tensor.ndim == 2 and tensor.shape[1] == cols:
                kwargs[key] = reconstruct_strided_matrix(tensor, rows=rows, cols=cols, stride=mat_stride)
            else:
                kwargs[key] = tensor

        expected = torch.from_numpy(tensors[f"{prefix}::expected"])
        got = invoke_operator(run_operator, backend, runtime_device, **kwargs).cpu()

        atol = float(case.get("atol", 1e-4))
        rtol = float(case.get("rtol", 1e-4))
        passed = torch.allclose(got.float(), expected.float(), atol=atol, rtol=rtol)
        max_diff = float((got.float() - expected.float()).abs().max().item())
        note_parts = [f"op={case['op']}", f"rows={rows}", f"cols={cols}"]
        if int(case.get("group_size", 1)) > 1:
            note_parts.append(f"group_size={int(case['group_size'])}")
        if case["op"] == "group_pnorm":
            note_parts.append(f"power={float(case['power']):.4f}")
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
        "module": "activation_diff",
        "baseline_backend": metadata["backend"],
        "case_results": case_results,
        "passed_count": total_passed,
        "failed_count": total_failed,
        "case_count": len(case_results),
        "status": "passed" if total_failed == 0 else "failed",
    }
