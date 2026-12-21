"""Reference baseline replay for cuda_decoder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from baseline_compare.cuda_decoder_native import replay_triton_against_baseline as replay_native_baseline
from core.baseline_bundle import load_bundle
from operators.cuda_decoder import run_operator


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

        atol = float(case.get("atol", 0.0))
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
                "note": f"op={case['op']}; atol={atol:.1e}; rtol={rtol:.1e}",
            }
        )
        if passed:
            total_passed += 1
        else:
            total_failed += 1

    native_baseline = _validate_native_bundle(bundle_dir, backend)
    if native_baseline.get("status") not in {"passed", "missing"}:
        total_failed += 1
    return {
        "module": "cuda_decoder",
        "baseline_backend": metadata["backend"],
        "case_results": case_results,
        "passed_count": total_passed,
        "failed_count": total_failed,
        "case_count": len(case_results),
        "status": "passed" if total_failed == 0 else "failed",
        "native_baseline": native_baseline,
    }


def _validate_native_bundle(bundle_dir: str | Path, backend: str) -> dict[str, Any]:
    """Validate the companion native tensor bundle on every platform replay."""

    native_dir = Path(bundle_dir).resolve().parent / "cuda_decoder_native_cuda"
    if not native_dir.exists():
        return {"status": "missing", "reason": str(native_dir)}
    return replay_native_baseline(native_dir, backend=backend)


def _restore_case_kwargs(case: dict[str, Any], tensors: dict[str, np.ndarray], prefix: str) -> dict[str, Any]:
    params = dict(case["params"])
    kwargs: dict[str, Any] = {"op": str(case["op"]), "params": params}
    for key in case.get("input_keys", []):
        kwargs[key] = torch.from_numpy(tensors[f"{prefix}::{key}"]).to(replay_device())
    return kwargs
