"""CUDA baseline generation and Triton replay for reduction_ext."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from operators.reduction_ext import DEFAULT_CASE_SPECS, make_case_tensors, run_operator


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
        params = dict(case.get("params", {}))
        restored = _restore_case_tensors(case, tensors, prefix)
        kwargs = {
            "op": str(case["op"]),
            "rows": int(case.get("rows", params.get("rows", 0))),
            "cols": int(case.get("cols", params.get("cols", 0))),
            "power": float(case.get("power", params.get("power", 2.0))),
            "group_size": int(case.get("group_size", params.get("group_size", 0))),
            "mat_stride": params.get("mat_stride"),
            "src_stride": params.get("src_stride"),
            "y_stride": params.get("y_stride"),
            "dim": params.get("dim"),
            **restored,
        }
        expected = torch.from_numpy(tensors[f"{prefix}::expected"])
        got = invoke_operator(run_operator, backend, runtime_device, **kwargs).cpu()

        atol = float(case.get("atol", 1e-4))
        rtol = float(case.get("rtol", 1e-3))
        passed = torch.allclose(got.float(), expected.float(), atol=atol, rtol=rtol)
        max_diff = float((got.float() - expected.float()).abs().max().item())
        case_results.append(
            {
                "id": case["id"],
                "description": case["description"],
                "passed": passed,
                "max_diff": max_diff,
                "input_keys": list(case.get("input_keys", [])),
                "expected_key": "expected",
                "note": f"op={case['op']}; power={float(case.get('power', params.get('power', 2.0))):.3f}; atol={atol:.1e}; rtol={rtol:.1e}",
            }
        )
        if passed:
            total_passed += 1
        else:
            total_failed += 1

    return {
        "module": "reduction_ext",
        "baseline_backend": metadata["backend"],
        "case_results": case_results,
        "passed_count": total_passed,
        "failed_count": total_failed,
        "case_count": len(case_results),
        "status": "passed" if total_failed == 0 else "failed",
    }


def _restore_case_tensors(case: dict[str, Any], tensors: dict[str, np.ndarray], prefix: str) -> dict[str, torch.Tensor]:
    op = str(case["op"])
    params = dict(case.get("params", {}))
    if op == "frobenius_norm_sq":
        rows = int(params["rows"])
        cols = int(params["cols"])
        stride = int(params.get("mat_stride", cols))
        return {
            "mat": _restore_matrix(tensors[f"{prefix}::mat"], rows, cols, stride),
            "result": torch.from_numpy(tensors[f"{prefix}::result"]).to(replay_device()),
        }
    if op in {"transform_reduce_mat_cols", "transform_reduce_mat_rows"}:
        rows = int(params["rows"])
        cols = int(params["cols"])
        stride = int(params.get("mat_stride", cols))
        return {
            "mat": _restore_matrix(tensors[f"{prefix}::mat"], rows, cols, stride),
            "result": torch.from_numpy(tensors[f"{prefix}::result"]).to(replay_device()),
        }
    if op == "group_transform_reduce":
        rows = int(params["rows"])
        cols = int(params["cols"])
        src_stride = int(params.get("src_stride", cols))
        y_cols = cols // int(params["group_size"])
        y_stride = int(params.get("y_stride", y_cols))
        return {
            "x": _restore_matrix(tensors[f"{prefix}::x"], rows, cols, src_stride),
            "y": _restore_matrix(tensors[f"{prefix}::y"], rows, y_cols, y_stride),
        }
    if op == "vec_transform_reduce":
        return {
            "vec": torch.from_numpy(tensors[f"{prefix}::vec"]).to(replay_device()),
            "result": torch.from_numpy(tensors[f"{prefix}::result"]).to(replay_device()),
        }
    raise ValueError(f"Unsupported op: {op}")


def _restore_matrix(array: np.ndarray, rows: int, cols: int, stride: int) -> torch.Tensor:
    logical = torch.from_numpy(array).to(replay_device())
    if stride == cols:
        return logical.contiguous()
    storage = torch.zeros(rows * stride, device=replay_device(), dtype=logical.dtype)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(logical)
    return view
