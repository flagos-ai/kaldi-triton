"""CUDA baseline generation and Triton replay for compress."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from operators.compress import (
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
        op = str(case["op"])
        params = dict(case.get("params", {}))
        restored = _restore_case_tensors(op, params, tensors, prefix)
        kwargs = _build_operator_kwargs(op, params, restored)
        expected = torch.from_numpy(tensors[f"{prefix}::expected"])
        got = invoke_operator(run_operator, backend, runtime_device, **kwargs).cpu()

        atol = float(case.get("atol", 1e-4))
        rtol = float(case.get("rtol", 1e-4))
        passed = torch.allclose(got.to(expected.dtype), expected, atol=atol, rtol=rtol)
        max_diff = float((got.to(expected.dtype) - expected).abs().max().item())

        note_parts = [f"op={op}"]
        if "dtype_code" in params:
            note_parts.append(f"dtype_code={int(params['dtype_code'])}")
        if "inv_scale" in params:
            note_parts.append(f"inv_scale={float(params['inv_scale']):.6g}")
        if "scale" in params:
            note_parts.append(f"scale={float(params['scale']):.6g}")
        note_parts.append(f"atol={atol:.1e}")
        note_parts.append(f"rtol={rtol:.1e}")

        case_results.append(
            {
                "id": case["id"],
                "description": case["description"],
                "passed": passed,
                "max_diff": max_diff,
                "input_keys": list(case.get("input_keys", [])),
                "expected_key": "expected",
                "note": "; ".join(note_parts),
            }
        )
        if passed:
            total_passed += 1
        else:
            total_failed += 1

    return {
        "module": "compress",
        "baseline_backend": metadata["backend"],
        "case_results": case_results,
        "passed_count": total_passed,
        "failed_count": total_failed,
        "case_count": len(case_results),
        "status": "passed" if total_failed == 0 else "failed",
    }


def _build_operator_kwargs(op: str, params: dict[str, Any], tensors: dict[str, torch.Tensor]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "op": op,
        "src": tensors["src"],
        "dest": tensors["dest"],
        "rows": int(params["rows"]),
        "cols": int(params["cols"]),
    }
    if op == "uncompress":
        kwargs["src_stride"] = int(params["src_stride"])
        kwargs["dest_stride"] = int(params["dest_stride"])
        kwargs["scale"] = float(params["scale"])
        kwargs["dtype_code"] = int(params["dtype_code"])
        return kwargs

    kwargs["src_stride"] = int(params["src_stride"])
    kwargs["dest_stride"] = int(params["dest_stride"])
    if op in {"compress_bounds_check", "compress_no_bounds_check"}:
        kwargs["inv_scale"] = float(params["inv_scale"])
        kwargs["dtype_code"] = int(params["dtype_code"])
    return kwargs


def _restore_case_tensors(op: str, params: dict[str, Any], tensors: dict[str, np.ndarray], prefix: str) -> dict[str, torch.Tensor]:
    rows = int(params["rows"])
    cols = int(params["cols"])
    restored: dict[str, torch.Tensor] = {}
    if op == "uncompress":
        restored["src"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::src"]).to(replay_device()),
            rows=rows,
            cols=cols,
            stride=int(params["src_stride"]),
        )
        restored["dest"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::dest"]).to(replay_device()),
            rows=rows,
            cols=cols,
            stride=int(params["dest_stride"]),
        )
        return restored

    restored["src"] = reconstruct_strided_matrix(
        torch.from_numpy(tensors[f"{prefix}::src"]).to(replay_device()),
        rows=rows,
        cols=cols,
        stride=int(params["src_stride"]),
    )
    restored["dest"] = reconstruct_strided_matrix(
        torch.from_numpy(tensors[f"{prefix}::dest"]).to(replay_device()),
        rows=rows,
        cols=cols,
        stride=int(params["dest_stride"]),
    )
    return restored
