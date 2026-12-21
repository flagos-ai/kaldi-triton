"""CUDA baseline generation and Triton replay for training_ops."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from operators.training_ops import (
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

        note = f"op={op}; atol={atol:.1e}; rtol={rtol:.1e}"
        if op == "set_bias_params":
            note += f"; dim={int(params['dim'])}"
        elif op == "regularize_l1":
            note += f"; rows={int(params['rows'])}; cols={int(params['cols'])}"
        elif op == "find_row_max_id":
            note += f"; rows={int(params['rows'])}; cols={int(params['cols'])}; with_val={bool(params.get('with_val', True))}"

        case_results.append(
            {
                "id": case["id"],
                "description": case["description"],
                "passed": passed,
                "max_diff": max_diff,
                "input_keys": list(case.get("input_keys", [])),
                "expected_key": "expected",
                "note": note,
            }
        )
        if passed:
            total_passed += 1
        else:
            total_failed += 1

    return {
        "module": "training_ops",
        "baseline_backend": metadata["backend"],
        "case_results": case_results,
        "passed_count": total_passed,
        "failed_count": total_failed,
        "case_count": len(case_results),
        "status": "passed" if total_failed == 0 else "failed",
    }


def _build_operator_kwargs(op: str, params: dict[str, Any], tensors: dict[str, torch.Tensor]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"op": op}

    if op == "set_bias_params":
        kwargs.update(
            {
                "v": tensors["v"],
                "a": tensors["a"],
                "flag": tensors["flag"],
                "dim": int(params["dim"]),
                "param_1": float(params.get("param_1", 0.05)),
                "param_2": float(params.get("param_2", 2.0)),
                "param_3": float(params.get("param_3", 1000.0)),
            }
        )
        return kwargs

    if op == "regularize_l1":
        kwargs.update(
            {
                "wei": tensors["wei"],
                "grad": tensors["grad"],
                "rows": int(params["rows"]),
                "cols": int(params["cols"]),
                "stride": int(params.get("stride", params["cols"])),
                "grad_stride": int(params.get("grad_stride", params["cols"])),
                "l1": float(params.get("l1", 0.01)),
                "lr": float(params.get("lr", 0.001)),
            }
        )
        return kwargs

    if op == "find_row_max_id":
        kwargs.update(
            {
                "mat": tensors["mat"],
                "vec_id": tensors["vec_id"],
                "vec_val": tensors.get("vec_val"),
                "rows": int(params["rows"]),
                "cols": int(params["cols"]),
                "stride": int(params.get("stride", params["cols"])),
                "with_val": bool(params.get("with_val", True)),
            }
        )
        return kwargs

    raise ValueError(f"Unsupported op: {op}")


def _restore_case_tensors(op: str, params: dict[str, Any], tensors: dict[str, np.ndarray], prefix: str) -> dict[str, torch.Tensor]:
    restored: dict[str, torch.Tensor] = {}

    if op == "set_bias_params":
        restored["v"] = torch.from_numpy(tensors[f"{prefix}::v"]).to(replay_device())
        restored["a"] = torch.from_numpy(tensors[f"{prefix}::a"]).to(replay_device())
        restored["flag"] = torch.from_numpy(tensors[f"{prefix}::flag"]).to(replay_device())
        return restored

    if op == "regularize_l1":
        restored["wei"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::wei"]).to(replay_device()),
            rows=int(params["rows"]),
            cols=int(params["cols"]),
            stride=int(params.get("stride", params["cols"])),
        )
        restored["grad"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::grad"]).to(replay_device()),
            rows=int(params["rows"]),
            cols=int(params["cols"]),
            stride=int(params.get("grad_stride", params["cols"])),
        )
        return restored

    if op == "find_row_max_id":
        restored["mat"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::mat"]).to(replay_device()),
            rows=int(params["rows"]),
            cols=int(params["cols"]),
            stride=int(params.get("stride", params["cols"])),
        )
        restored["vec_id"] = torch.from_numpy(tensors[f"{prefix}::vec_id"]).to(replay_device())
        if bool(params.get("with_val", True)):
            restored["vec_val"] = torch.from_numpy(tensors[f"{prefix}::vec_val"]).to(replay_device())
        return restored

    raise ValueError(f"Unsupported op: {op}")
