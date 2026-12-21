"""CUDA baseline generation and Triton replay for indexed_ops."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from operators.indexed_ops import DEFAULT_CASE_SPECS, ensure_cuda, make_case_tensors, run_operator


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
        kwargs = _build_operator_kwargs_from_case(case, restored)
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
                "note": (
                    f"op={case['op']}; rows={kwargs['rows']}; cols={kwargs['cols']}; "
                    f"atol={atol:.1e}; rtol={rtol:.1e}"
                ),
            }
        )
        if passed:
            total_passed += 1
        else:
            total_failed += 1

    return {
        "module": "indexed_ops",
        "baseline_backend": metadata["backend"],
        "case_results": case_results,
        "passed_count": total_passed,
        "failed_count": total_failed,
        "case_count": len(case_results),
        "status": "passed" if total_failed == 0 else "failed",
    }


def _build_operator_kwargs(spec: Any, tensors: dict[str, torch.Tensor]) -> dict[str, Any]:
    op = spec.op
    p = spec.params
    rows = int(p.get("rows", p.get("dim", 0)))
    cols = int(p.get("cols", p.get("dim", 0)))
    kwargs: dict[str, Any] = {"op": op, "rows": rows, "cols": cols}
    if op == "matrix_lookup":
        kwargs.update({"data": tensors["data"], "indices": tensors["indices"], "output": tensors["output"], "stride": int(p["stride"])})
    elif op == "comp_obj_deriv":
        kwargs.update({"x_data": tensors["x_data"], "z": tensors["z"], "z2": tensors["z2"], "t": tensors["t"], "z_stride": int(p["z_stride"]), "z2_stride": int(p["z2_stride"])})
    elif op == "matrix_add_elements":
        kwargs.update({"data": tensors["data"], "x_data": tensors["x_data"], "stride": int(p["stride"]), "alpha": float(p["alpha"])})
    elif op == "matrix_add_indexed_values":
        kwargs.update({"data": tensors["data"], "indices": tensors["indices"], "x": tensors["x"], "stride": int(p["stride"]), "alpha": float(p["alpha"])})
    elif op == "matrix_add_to_elements":
        kwargs.update({"mat": tensors["mat"], "elements": tensors["elements"], "stride": int(p["stride"]), "alpha": float(p["alpha"])})
    elif op == "vector_copy_elements":
        kwargs.update({"data": tensors["data"], "src_mat": tensors["src_mat"], "elements": tensors["elements"], "stride": int(p["stride"]), "transpose": int(p.get("transpose", 0))})
    elif op == "sy_add_tr2":
        kwargs.update({
            "T": tensors["T"],
            "S": tensors["S"],
            "stride": int(p["T_stride"]),
            "T_stride": int(p["T_stride"]),
            "S_stride": int(p["S_stride"]),
            "alpha": float(p["alpha"]),
            "beta": float(p["beta"]),
        })
    else:
        raise ValueError(f"Unsupported op: {op}")
    return kwargs


def _build_operator_kwargs_from_case(case: dict[str, Any], tensors: dict[str, torch.Tensor]) -> dict[str, Any]:
    op = str(case["op"])
    params = dict(case.get("params", {}))
    rows = int(case.get("rows") or params.get("rows", params.get("dim", 0)))
    cols = int(case.get("cols") or params.get("cols", params.get("dim", 0)))
    kwargs: dict[str, Any] = {"op": op, "rows": rows, "cols": cols}
    if op == "matrix_lookup":
        kwargs.update(
            {
                "data": tensors["data"],
                "indices": tensors["indices"],
                "output": tensors["output"],
                "stride": int(case.get("stride") or params["stride"]),
            }
        )
    elif op == "comp_obj_deriv":
        kwargs.update(
            {
                "x_data": tensors["x_data"],
                "z": tensors["z"],
                "z2": tensors["z2"],
                "t": tensors["t"],
                "z_stride": int(case.get("z_stride") or params["z_stride"]),
                "z2_stride": int(case.get("z2_stride") or params["z2_stride"]),
            }
        )
    elif op == "matrix_add_elements":
        kwargs.update(
            {
                "data": tensors["data"],
                "x_data": tensors["x_data"],
                "stride": int(case.get("stride") or params["stride"]),
                "alpha": float(case.get("alpha") or params["alpha"]),
            }
        )
    elif op == "matrix_add_indexed_values":
        kwargs.update(
            {
                "data": tensors["data"],
                "indices": tensors["indices"],
                "x": tensors["x"],
                "stride": int(case.get("stride") or params["stride"]),
                "alpha": float(case.get("alpha") or params["alpha"]),
            }
        )
    elif op == "matrix_add_to_elements":
        kwargs.update(
            {
                "mat": tensors["mat"],
                "elements": tensors["elements"],
                "stride": int(case.get("stride") or params["stride"]),
                "alpha": float(case.get("alpha") or params["alpha"]),
            }
        )
    elif op == "vector_copy_elements":
        kwargs.update(
            {
                "data": tensors["data"],
                "src_mat": tensors["src_mat"],
                "elements": tensors["elements"],
                "stride": int(case.get("stride") or params["stride"]),
                "transpose": int(case.get("transpose") or params.get("transpose", 0)),
                "dim": int(case.get("dim") or params.get("dim", rows)),
            }
        )
    elif op == "sy_add_tr2":
        kwargs.update({
            "T": tensors["T"],
            "S": tensors["S"],
            "stride": int(case.get("stride") or params.get("T_stride", rows)),
            "T_stride": int(case.get("T_stride") or params["T_stride"]),
            "S_stride": int(case.get("S_stride") or params["S_stride"]),
            "alpha": float(case.get("alpha") or params["alpha"]),
            "beta": float(case.get("beta") or params["beta"]),
        })
    else:
        raise ValueError(f"Unsupported op: {op}")
    return kwargs


def _restore_case_tensors(case: dict[str, Any], tensors: dict[str, np.ndarray], prefix: str) -> dict[str, torch.Tensor]:
    op = str(case["op"])
    params = dict(case.get("params", {}))
    rows = int(case.get("rows") or params.get("rows", params.get("dim", 0)))
    cols = int(case.get("cols") or params.get("cols", params.get("dim", 0)))
    stride = int(case.get("stride") or params.get("stride", cols) or cols)
    if op == "matrix_lookup":
        return {
            "data": _restore_matrix(tensors[f"{prefix}::data"], rows, cols, stride),
            "indices": torch.from_numpy(tensors[f"{prefix}::indices"]).to(replay_device()),
            "output": torch.from_numpy(tensors[f"{prefix}::output"]).to(replay_device()),
        }
    if op == "comp_obj_deriv":
        z_stride = int(case.get("z_stride") or params["z_stride"])
        z2_stride = int(case.get("z2_stride") or params["z2_stride"])
        return {
            "x_data": torch.from_numpy(tensors[f"{prefix}::x_data"]).to(replay_device()),
            "z": _restore_matrix(tensors[f"{prefix}::z"], rows, cols, z_stride),
            "z2": _restore_matrix(tensors[f"{prefix}::z2"], rows, cols, z2_stride),
            "t": torch.from_numpy(tensors[f"{prefix}::t"]).to(replay_device()),
        }
    if op == "matrix_add_elements":
        return {
            "data": _restore_matrix(tensors[f"{prefix}::data"], rows, cols, stride),
            "x_data": torch.from_numpy(tensors[f"{prefix}::x_data"]).to(replay_device()),
        }
    if op == "matrix_add_indexed_values":
        return {
            "data": _restore_matrix(tensors[f"{prefix}::data"], rows, cols, stride),
            "indices": torch.from_numpy(tensors[f"{prefix}::indices"]).to(replay_device()),
            "x": torch.from_numpy(tensors[f"{prefix}::x"]).to(replay_device()),
        }
    if op == "matrix_add_to_elements":
        return {
            "mat": _restore_matrix(tensors[f"{prefix}::mat"], rows, cols, stride),
            "elements": torch.from_numpy(tensors[f"{prefix}::elements"]).to(replay_device()),
        }
    if op == "vector_copy_elements":
        return {
            "data": torch.from_numpy(tensors[f"{prefix}::data"]).to(replay_device()),
            "src_mat": _restore_matrix(tensors[f"{prefix}::src_mat"], rows, cols, stride),
            "elements": torch.from_numpy(tensors[f"{prefix}::elements"]).to(replay_device()),
        }
    if op == "sy_add_tr2":
        return {
            "T": _restore_matrix(tensors[f"{prefix}::T"], rows, cols, int(case.get("T_stride") or params["T_stride"])),
            "S": _restore_matrix(tensors[f"{prefix}::S"], rows, cols, int(case.get("S_stride") or params["S_stride"])),
        }
    raise ValueError(f"Unsupported op: {op}")


def _restore_matrix(array: np.ndarray, rows: int, cols: int, stride: int) -> torch.Tensor:
    logical = torch.from_numpy(array).to(replay_device())
    if stride == cols:
        return logical.contiguous()
    storage = torch.zeros(rows * stride, device=replay_device(), dtype=logical.dtype)
    view = torch.as_strided(storage, (rows, cols), (stride, 1))
    view.copy_(logical)
    return view
