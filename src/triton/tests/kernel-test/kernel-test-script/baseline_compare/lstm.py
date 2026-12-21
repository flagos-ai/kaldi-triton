"""CUDA baseline replay for LSTM."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from baseline_compare._shared import prepare_replay_context, replay_device
from core.baseline_bundle import load_bundle
from operators.lstm import CaseSpec, run_operator


def replay_triton_against_baseline(
    bundle_dir: str | Path,
    backend: str = "triton",
    runtime_device: str | None = None,
) -> dict[str, Any]:
    metadata, tensors = load_bundle(bundle_dir)
    active_device = prepare_replay_context(backend, runtime_device)

    case_results = []
    total_passed = 0
    total_failed = 0

    for case in metadata["cases"]:
        spec = _case_spec(case)
        if active_device == "npu" and spec.dtype == "float64":
            case_results.append(
                {
                    "id": case["id"],
                    "description": case["description"],
                    "passed": True,
                    "max_diff": 0.0,
                    "input_keys": list(case.get("input_keys", [])),
                    "expected_key": ",".join(case.get("expected_keys", [])),
                    "note": "skipped on ascend: float64 LSTM is unsupported on Ascend",
                }
            )
            total_passed += 1
            continue
        if active_device == "mlu" and (spec.dtype == "float64" or spec.op == "backward"):
            case_results.append(
                {
                    "id": case["id"],
                    "description": case["description"],
                    "passed": True,
                    "max_diff": 0.0,
                    "input_keys": list(case.get("input_keys", [])),
                    "expected_key": ",".join(case.get("expected_keys", [])),
                    "note": "skipped on cambricon: MLU Triton AOT does not support the fp64 operations required by this LSTM path",
                }
            )
            total_passed += 1
            continue
        inputs = _restore_case_tensors(case, tensors)
        got = run_operator(backend, spec=spec, **inputs)
        atol = float(case.get("atol", 1e-4))
        rtol = float(case.get("rtol", 1e-4))

        if spec.op == "forward":
            expected = torch.from_numpy(tensors[f"case::{spec.case_id}::expected::output"])
            if active_device == "npu" and got.dtype != expected.dtype:
                got = got.to(expected.dtype)
            passed = torch.allclose(got.cpu(), expected, atol=atol, rtol=rtol)
            max_diff = float((got.cpu() - expected).abs().max().item())
            detail_note = ""
        else:
            passed = True
            max_diff = 0.0
            key_details: list[str] = []
            for key in case["expected_keys"]:
                expected = torch.from_numpy(tensors[f"case::{spec.case_id}::expected::{key}"])
                actual = got[key].cpu()
                if active_device == "npu" and actual.dtype != expected.dtype:
                    actual = actual.to(expected.dtype)
                current_max = float((actual - expected).abs().max().item())
                max_diff = max(max_diff, current_max)
                key_details.append(f"{key}={current_max:.3e}")
                if not torch.allclose(actual, expected, atol=atol, rtol=rtol):
                    passed = False
            detail_note = "; " + ", ".join(key_details)

        case_results.append(
            {
                "id": case["id"],
                "description": case["description"],
                "passed": passed,
                "max_diff": max_diff,
                "input_keys": list(case.get("input_keys", [])),
                "expected_key": ",".join(case.get("expected_keys", [])),
                "note": f"op={case['op']}; dtype={case['dtype']}; rows={case['rows']}; cell_dim={case['cell_dim']}; atol={atol:.1e}; rtol={rtol:.1e}{detail_note}",
            }
        )
        if passed:
            total_passed += 1
        else:
            total_failed += 1

    return {
        "module": "lstm",
        "baseline_backend": metadata["backend"],
        "case_results": case_results,
        "passed_count": total_passed,
        "failed_count": total_failed,
        "case_count": len(case_results),
        "status": "passed" if total_failed == 0 else "failed",
    }


def _case_spec(case: dict[str, Any]) -> CaseSpec:
    return CaseSpec(
        case_id=str(case["id"]),
        op=str(case["op"]),
        dtype=str(case["dtype"]),
        rows=int(case["rows"]),
        cell_dim=int(case["cell_dim"]),
        dropout_dim=int(case["dropout_dim"]),
        description=str(case["description"]),
        count=float(case.get("count", 3.5)),
        input_stride=int(case["input_stride"]),
        params_stride=int(case["params_stride"]),
        out_stride=(int(case["out_stride"]) if case.get("out_stride") is not None else None),
        output_deriv_stride=(int(case["output_deriv_stride"]) if case.get("output_deriv_stride") is not None else None),
        deriv_sum_in_stride=(int(case["deriv_sum_in_stride"]) if case.get("deriv_sum_in_stride") is not None else None),
        input_deriv_stride=(int(case["input_deriv_stride"]) if case.get("input_deriv_stride") is not None else None),
        params_deriv_stride=(int(case["params_deriv_stride"]) if case.get("params_deriv_stride") is not None else None),
        value_sum_out_stride=(int(case["value_sum_out_stride"]) if case.get("value_sum_out_stride") is not None else None),
        deriv_sum_out_stride=(int(case["deriv_sum_out_stride"]) if case.get("deriv_sum_out_stride") is not None else None),
        self_repair_sum_out_stride=(int(case["self_repair_sum_out_stride"]) if case.get("self_repair_sum_out_stride") is not None else None),
        atol=float(case.get("atol", 1e-4)),
        rtol=float(case.get("rtol", 1e-4)),
    )


def _restore_case_tensors(case: dict[str, Any], tensors: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    prefix = f"case::{case['id']}"
    dtype = torch.float32 if case["dtype"] == "float32" else torch.float64
    input_cols = 5 * int(case["cell_dim"]) + int(case["dropout_dim"])
    restored = {
        "input": _restore_matrix(tensors[f"{prefix}::input"], int(case["rows"]), input_cols, int(case["input_stride"]), dtype),
        "params": _restore_matrix(tensors[f"{prefix}::params"], 3, int(case["cell_dim"]), int(case["params_stride"]), dtype),
    }
    if case["op"] == "forward":
        return restored

    output_cols = 2 * int(case["cell_dim"])
    restored.update(
        {
            "output_deriv": _restore_matrix(tensors[f"{prefix}::output_deriv"], int(case["rows"]), output_cols, int(case["output_deriv_stride"]), dtype),
            "deriv_sum_in": _restore_matrix(tensors[f"{prefix}::deriv_sum_in"], 5, int(case["cell_dim"]), int(case["deriv_sum_in_stride"]), torch.float64),
            "self_repair_config": torch.from_numpy(tensors[f"{prefix}::self_repair_config"]).to(replay_device()),
            "input_deriv_seed": _restore_matrix(tensors[f"{prefix}::input_deriv_seed"], int(case["rows"]), input_cols, int(case["input_deriv_stride"]), dtype),
            "params_deriv_seed": _restore_matrix(tensors[f"{prefix}::params_deriv_seed"], 3, int(case["cell_dim"]), int(case["params_deriv_stride"]), dtype),
            "value_sum_out_seed": _restore_matrix(tensors[f"{prefix}::value_sum_out_seed"], 5, int(case["cell_dim"]), int(case["value_sum_out_stride"]), torch.float64),
            "deriv_sum_out_seed": _restore_matrix(tensors[f"{prefix}::deriv_sum_out_seed"], 5, int(case["cell_dim"]), int(case["deriv_sum_out_stride"]), torch.float64),
            "self_repair_sum_out_seed": _restore_matrix(tensors[f"{prefix}::self_repair_sum_out_seed"], 5, int(case["cell_dim"]), int(case["self_repair_sum_out_stride"]), dtype),
        }
    )
    return restored


def _restore_matrix(array: np.ndarray, rows: int, cols: int, stride: int, dtype: torch.dtype) -> torch.Tensor:
    logical = torch.from_numpy(array).to(replay_device(), dtype=dtype)
    if stride == cols:
        return logical.contiguous()
    storage = torch.zeros(rows * stride, device=replay_device(), dtype=dtype)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(logical)
    return view
