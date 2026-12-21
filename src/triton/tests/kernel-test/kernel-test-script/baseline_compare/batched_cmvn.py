"""CUDA baseline generation and Triton replay for batched_cmvn."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from operators.batched_cmvn import (
    DEFAULT_CASE_SPECS,
    make_case_tensors,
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
        kwargs = _restore_case_kwargs(case, tensors, prefix)
        expected = torch.from_numpy(tensors[f"{prefix}::expected"])
        got = invoke_operator(run_operator, backend, runtime_device, **kwargs).cpu()

        atol = float(case.get("atol", 1e-3))
        rtol = float(case.get("rtol", 1e-4))
        passed = torch.allclose(got.float(), expected.float(), atol=atol, rtol=rtol)
        max_diff = float((got.float() - expected.float()).abs().max().item())

        case_results.append(
            {
                "id": case["id"],
                "op": case["op"],
                "description": case["description"],
                "passed": passed,
                "max_diff": max_diff,
                "input_keys": list(kwargs.keys()),
                "expected_key": "expected",
                "note": (
                    f"op={case['op']}; feat_dim={case['params']['feat_dim']}; "
                    f"chunk_size={case['params']['chunk_size']}; atol={atol:.1e}; rtol={rtol:.1e}"
                ),
            }
        )
        if passed:
            total_passed += 1
        else:
            total_failed += 1

    return {
        "module": "batched_cmvn",
        "baseline_backend": metadata["backend"],
        "case_results": case_results,
        "passed_count": total_passed,
        "failed_count": total_failed,
        "case_count": len(case_results),
        "status": "passed" if total_failed == 0 else "failed",
    }


def _build_operator_kwargs(spec, tensors: dict[str, torch.Tensor]) -> dict[str, Any]:
    p = dict(spec.params)
    kwargs: dict[str, Any] = {
        "op": spec.op,
        "lanes": tensors["lanes"],
        "in_data": tensors["in_data"],
        "stats": tensors["stats"],
        "out": tensors["out"],
        "feat_dim": int(p["feat_dim"]),
        "chunk_size": int(p["chunk_size"]),
        "stats_coarsening_factor": int(p["stats_coarsening_factor"]),
        "cmvn_window": int(p["cmvn_window"]),
        "num_lanes": int(p["num_lanes"]),
        "num_fragments": int(p["num_fragments"]),
        "lds": int(p["lds"]),
        "ldi": int(p["ldi"]),
        "ldo": int(p["ldo"]),
        "stridei": int(p["stridei"]),
        "strideo": int(p["strideo"]),
    }
    return kwargs


def _restore_case_kwargs(case: dict[str, Any], tensors: dict[str, np.ndarray], prefix: str) -> dict[str, Any]:
    p = dict(case["params"])
    kwargs: dict[str, Any] = {
        "op": case["op"],
        "lanes": torch.from_numpy(tensors[f"{prefix}::lanes"]).to(replay_device()),
        "in_data": torch.from_numpy(tensors[f"{prefix}::in_data"]).to(replay_device()),
        "stats": torch.from_numpy(tensors[f"{prefix}::stats"]).to(replay_device()),
        "out": torch.from_numpy(tensors[f"{prefix}::out"]).to(replay_device()),
        "feat_dim": int(p["feat_dim"]),
        "chunk_size": int(p["chunk_size"]),
        "stats_coarsening_factor": int(p["stats_coarsening_factor"]),
        "cmvn_window": int(p["cmvn_window"]),
        "num_lanes": int(p["num_lanes"]),
        "num_fragments": int(p["num_fragments"]),
        "lds": int(p["lds"]),
        "ldi": int(p["ldi"]),
        "ldo": int(p["ldo"]),
        "stridei": int(p["stridei"]),
        "strideo": int(p["strideo"]),
    }
    return kwargs
