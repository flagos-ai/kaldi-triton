"""CUDA baseline generation and Triton replay for cmvn."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from operators.cmvn import (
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

        case_results.append(
            {
                "id": case["id"],
                "description": case["description"],
                "passed": passed,
                "max_diff": max_diff,
                "input_keys": list(case.get("input_keys", [])),
                "expected_key": "expected",
                "note": f"op={op}; atol={atol:.1e}; rtol={rtol:.1e}",
            }
        )
        if passed:
            total_passed += 1
        else:
            total_failed += 1

    return {
        "module": "cmvn",
        "baseline_backend": metadata["backend"],
        "case_results": case_results,
        "passed_count": total_passed,
        "failed_count": total_failed,
        "case_count": len(case_results),
        "status": "passed" if total_failed == 0 else "failed",
    }


def _build_operator_kwargs(op: str, params: dict[str, Any], tensors: dict[str, torch.Tensor]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"op": op}
    if op == "compute_cmvn_stats":
        kwargs.update(
            {
                "data": tensors["data"],
                "stats": tensors["stats"],
                "num_frames": int(params["num_frames"]),
                "feat_dim": int(params["feat_dim"]),
                "ldd": int(params["ldd"]),
                "lds": int(params["lds"]),
            }
        )
        return kwargs
    if op == "apply_cmvn":
        kwargs.update(
            {
                "feat_in": tensors["feat_in"],
                "stats": tensors["stats"],
                "feat_out": tensors["feat_out"],
                "global_stats": tensors["global_stats"],
                "speaker_stats": tensors["speaker_stats"],
                "num_frames": int(params["num_frames"]),
                "feat_dim": int(params["feat_dim"]),
                "ldd": int(params["ldd"]),
                "lds": int(params["lds"]),
                "ldo": int(params["ldo"]),
                "cmvn_window": int(params["cmvn_window"]),
            }
        )
        return kwargs
    if op == "apply_cmvn_batched":
        kwargs.update(
            {
                "in_data": tensors["in_data"],
                "stats": tensors["stats"],
                "out_data": tensors["out_data"],
                "num_lanes": int(params["num_lanes"]),
                "num_frames": int(params["num_frames"]),
                "feat_dim": int(params["feat_dim"]),
                "ldi": int(params["ldi"]),
                "lds": int(params["lds"]),
                "ldo": int(params["ldo"]),
                "cmvn_window": int(params["cmvn_window"]),
            }
        )
        return kwargs
    raise ValueError(f"Unsupported op: {op}")


def _restore_case_tensors(op: str, params: dict[str, Any], tensors: dict[str, np.ndarray], prefix: str) -> dict[str, torch.Tensor]:
    restored: dict[str, torch.Tensor] = {}
    if op == "compute_cmvn_stats":
        restored["data"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::data"]).to(replay_device()),
            rows=int(params["num_frames"]),
            cols=int(params["feat_dim"]),
            stride=int(params["ldd"]),
        )
        restored["stats"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::stats"]).to(replay_device()),
            rows=int(params["num_frames"]),
            cols=int(params["feat_dim"]) * 2,
            stride=int(params["lds"]),
        )
        return restored
    if op == "apply_cmvn":
        restored["feat_in"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::feat_in"]).to(replay_device()),
            rows=int(params["num_frames"]),
            cols=int(params["feat_dim"]),
            stride=int(params["ldd"]),
        )
        restored["stats"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::stats"]).to(replay_device()),
            rows=int(params["num_frames"]),
            cols=int(params["feat_dim"]) * 2,
            stride=int(params["lds"]),
        )
        restored["feat_out"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::feat_out"]).to(replay_device()),
            rows=int(params["num_frames"]),
            cols=int(params["feat_dim"]),
            stride=int(params["ldo"]),
        )
        restored["global_stats"] = torch.from_numpy(tensors[f"{prefix}::global_stats"]).to(replay_device())
        restored["speaker_stats"] = torch.from_numpy(tensors[f"{prefix}::speaker_stats"]).to(replay_device())
        return restored
    raise ValueError(f"Unsupported op: {op}")


def _output_key(op: str) -> str:
    if op == "compute_cmvn_stats":
        return "stats"
    if op == "apply_cmvn":
        return "feat_out"
    raise ValueError(f"Unsupported op: {op}")
