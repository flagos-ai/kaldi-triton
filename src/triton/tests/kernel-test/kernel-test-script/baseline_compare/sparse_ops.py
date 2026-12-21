"""CUDA baseline generation and Triton replay for sparse_ops."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from operators.sparse_ops import DEFAULT_CASE_SPECS, make_case_tensors, run_operator


def replay_triton_against_baseline(
    bundle_dir: str | Path,
    backend: str = "triton",
    runtime_device: str | None = None,
) -> dict[str, Any]:
    metadata, tensors = load_bundle(bundle_dir)
    prepare_replay_context(backend, runtime_device)
    case_results = []
    passed = 0
    failed = 0

    for case in metadata["cases"]:
        prefix = f"case::{case['id']}"
        kwargs = dict(case.get("params", {}))
        for key in case.get("input_keys", []):
            kwargs[key] = torch.from_numpy(tensors[f"{prefix}::{key}"]).to(replay_device())
        if "mat" in kwargs:
            rows, cols = kwargs["mat"].shape
            stride = int(kwargs.get("stride", cols))
            kwargs["mat"] = _restore_matrix(kwargs["mat"], rows, cols, stride)

        expected = torch.from_numpy(tensors[f"{prefix}::expected"])
        got = invoke_operator(run_operator, backend, runtime_device, op=str(case["op"]), **kwargs).cpu()

        atol = float(case.get("atol", 1e-4))
        rtol = float(case.get("rtol", 1e-4))
        if str(case["op"]) == "trace_mat_smat":
            got_value = got.float().sum().reshape(1)
            expected_value = expected.float().sum().reshape(1)
            ok = torch.allclose(got_value, expected_value, atol=atol, rtol=rtol)
            max_diff = float((got_value - expected_value).abs().max().item())
        else:
            ok = torch.allclose(got.float(), expected.float(), atol=atol, rtol=rtol)
            max_diff = float((got.float() - expected.float()).abs().max().item())
        case_results.append(
            {
                "id": case["id"],
                "description": case["description"],
                "passed": ok,
                "max_diff": max_diff,
                "input_keys": list(case.get("input_keys", [])),
                "expected_key": "expected",
                "note": f"op={case['op']}; atol={atol:.1e}; rtol={rtol:.1e}",
            }
        )
        if ok:
            passed += 1
        else:
            failed += 1

    return {
        "module": "sparse_ops",
        "baseline_backend": metadata["backend"],
        "case_results": case_results,
        "passed_count": passed,
        "failed_count": failed,
        "case_count": len(case_results),
        "status": "passed" if failed == 0 else "failed",
    }


def _restore_matrix(logical: torch.Tensor, rows: int, cols: int, stride: int) -> torch.Tensor:
    if stride == cols:
        return logical.contiguous()
    storage = torch.zeros(rows * stride, device=logical.device, dtype=logical.dtype)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(logical)
    return view
