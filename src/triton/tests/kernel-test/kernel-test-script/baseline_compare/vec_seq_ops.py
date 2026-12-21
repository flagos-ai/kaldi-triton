"""CUDA baseline generation and Triton replay for vec_seq_ops."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from operators.vec_seq_ops import DEFAULT_CASE_SPECS, make_case_tensors, run_operator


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
        if "y" in kwargs:
            rows, cols = kwargs["y"].shape
            kwargs["y"] = _restore_matrix(kwargs["y"], rows, cols, int(kwargs.get("out_stride", cols)))
        if "x" in kwargs:
            rows, cols = kwargs["x"].shape
            kwargs["x"] = _restore_matrix(kwargs["x"], rows, cols, int(kwargs.get("in_stride", cols)))
        if "mat" in kwargs:
            rows, cols = kwargs["mat"].shape
            kwargs["mat"] = _restore_matrix(kwargs["mat"], rows, cols, int(kwargs.get("stride", cols)))
        if "data" in kwargs and kwargs["data"].ndim == 2:
            rows, cols = kwargs["data"].shape
            kwargs["data"] = _restore_matrix(kwargs["data"], rows, cols, int(kwargs.get("stride", cols)))
        if "src" in kwargs and kwargs["src"].ndim == 2:
            rows, cols = kwargs["src"].shape
            kwargs["src"] = _restore_matrix(kwargs["src"], rows, cols, int(kwargs.get("src_stride", cols)))

        expected = torch.from_numpy(tensors[f"{prefix}::expected"])
        got = invoke_operator(run_operator, backend, runtime_device, op=str(case["op"]), **kwargs).cpu()

        atol = float(case.get("atol", 1e-4))
        rtol = float(case.get("rtol", 1e-4))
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
        "module": "vec_seq_ops",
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
