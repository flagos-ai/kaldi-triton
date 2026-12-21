"""CUDA baseline generation and Triton replay for grad_ops."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from operators.grad_ops import DEFAULT_CASE_SPECS, ensure_cuda, make_case_tensors, run_operator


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
        restored = _restore_case_tensors(case, tensors, prefix)
        params = case.get("params", case)
        kwargs = {
            "op": str(case["op"]),
            "rows": int(params["rows"]),
            "cols": int(params["cols"]),
            "group_size": int(params.get("group_size", 0)),
            "power": float(params.get("power", 1.0)),
            "target_rms": float(params.get("target_rms", 1.0)),
            "add_log_stddev": bool(params.get("add_log_stddev", False)),
            "in_place": bool(params.get("in_place", False)),
            "iv_stride": int(params.get("iv_stride", restored["iv"].stride(0))),
            "od_stride": int(params.get("od_stride", restored["od"].stride(0))),
            "id_stride": int(params.get("id_stride", restored.get("id_init", restored["iv"]).stride(0))),
            "ov_stride": int(params.get("ov_stride", restored.get("ov", restored["iv"]).stride(0))),
            **restored,
        }
        expected = torch.from_numpy(tensors[f"{prefix}::expected"])
        got = invoke_operator(run_operator, backend, runtime_device, **kwargs).cpu()
        atol = float(case.get("atol", 1e-4))
        rtol = float(case.get("rtol", 1e-4))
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
                "note": f"op={case['op']}; rows={params['rows']}; cols={params['cols']}; atol={atol:.1e}; rtol={rtol:.1e}",
            }
        )
        if passed:
            total_passed += 1
        else:
            total_failed += 1

    return {
        "module": "grad_ops",
        "baseline_backend": metadata["backend"],
        "case_results": case_results,
        "passed_count": total_passed,
        "failed_count": total_failed,
        "case_count": len(case_results),
        "status": "passed" if total_failed == 0 else "failed",
    }


def _restore_case_tensors(case: dict[str, Any], tensors: dict[str, np.ndarray], prefix: str) -> dict[str, torch.Tensor]:
    op = str(case["op"])
    params = case.get("params", case)
    rows = int(params["rows"])
    cols = int(params["cols"])
    if op == "diff_group_pnorm":
        group_size = int(params["group_size"])
        iv = _restore_matrix(tensors[f"{prefix}::iv"], rows, cols, int(params["iv_stride"]))
        ov = _restore_matrix(tensors[f"{prefix}::ov"], rows, cols // group_size, int(params["ov_stride"]))
        od = _restore_matrix(tensors[f"{prefix}::od"], rows, cols // group_size, int(params["od_stride"]))
        return {"iv": iv, "ov": ov, "od": od}
    if op == "diff_normalize_per_row":
        id_init = _restore_matrix(tensors[f"{prefix}::id_init"], rows, cols, int(params["id_stride"]))
        iv = _restore_matrix(tensors[f"{prefix}::iv"], rows, cols, int(params["iv_stride"]))
        od_cols = cols + (1 if bool(params.get("add_log_stddev", False)) else 0)
        od = id_init if bool(params.get("in_place", False)) else _restore_matrix(tensors[f"{prefix}::od"], rows, od_cols, int(params["od_stride"]))
        return {"id_init": id_init, "iv": iv, "od": od}
    raise ValueError(f"Unsupported op: {op}")


def _restore_matrix(array: np.ndarray, rows: int, cols: int, stride: int) -> torch.Tensor:
    logical = torch.from_numpy(array).to(replay_device())
    if stride == cols:
        return logical.contiguous()
    storage = torch.zeros(rows * stride, device=replay_device(), dtype=logical.dtype)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(logical)
    return view
