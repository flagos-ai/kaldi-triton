"""CUDA baseline generation and Triton replay for mat_copy_ext."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from operators.mat_copy_ext import (
    DEFAULT_CASE_SPECS,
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
    passed = 0
    failed = 0

    for case in metadata["cases"]:
        prefix = f"case::{case['id']}"
        kwargs = dict(case.get("params", {}))
        for key in case.get("input_keys", []):
            tensor = torch.from_numpy(tensors[f"{prefix}::{key}"]).to(replay_device())
            kwargs[key] = tensor

        if "dst" in kwargs:
            rows = kwargs["dst"].shape[0]
            cols = kwargs["dst"].shape[1]
            stride = int(case["params"].get("dst_stride", cols))
            kwargs["dst"] = reconstruct_strided_matrix(kwargs["dst"], rows=rows, cols=cols, stride=stride)
        if "src" in kwargs:
            src = kwargs["src"]
            if src.ndim == 2:
                rows = src.shape[0]
                cols = src.shape[1]
                stride = int(case["params"].get("src_stride", cols))
                kwargs["src"] = reconstruct_strided_matrix(src, rows=rows, cols=cols, stride=stride)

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
        "module": "mat_copy_ext",
        "baseline_backend": metadata["backend"],
        "case_results": case_results,
        "passed_count": passed,
        "failed_count": failed,
        "case_count": len(case_results),
        "status": "passed" if failed == 0 else "failed",
    }
