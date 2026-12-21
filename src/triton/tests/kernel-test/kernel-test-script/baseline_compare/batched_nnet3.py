"""Reference baseline replay for batched_nnet3."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from core.baseline_bundle import load_bundle, save_bundle
from operators.batched_nnet3 import DEFAULT_CASE_SPECS, make_case_tensors, run_operator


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
        kwargs = _restore_case_kwargs(case, tensors, prefix)
        expected = torch.from_numpy(tensors[f"{prefix}::expected"])
        got = invoke_operator(run_operator, backend, runtime_device, **kwargs).cpu()

        atol = float(case.get("atol", 1e-4))
        rtol = float(case.get("rtol", 0.0))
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
                "note": (
                    f"op={case['op']}; batch={len(case['params']['slot_cfgs'])}; "
                    f"input_dim={int(case['params']['input_dim'])}; atol={atol:.1e}; rtol={rtol:.1e}"
                ),
            }
        )
        if passed:
            total_passed += 1
        else:
            total_failed += 1

    return {
        "module": "batched_nnet3",
        "baseline_backend": metadata["backend"],
        "case_results": case_results,
        "passed_count": total_passed,
        "failed_count": total_failed,
        "case_count": len(case_results),
        "status": "passed" if total_failed == 0 else "failed",
    }


def _restore_case_kwargs(case: dict[str, Any], tensors: dict[str, np.ndarray], prefix: str) -> dict[str, Any]:
    params = dict(case["params"])
    kwargs: dict[str, Any] = {"op": str(case["op"]), "params": params}
    for key in case.get("input_keys", []):
        kwargs[key] = torch.from_numpy(tensors[f"{prefix}::{key}"]).to(replay_device())
    return kwargs
