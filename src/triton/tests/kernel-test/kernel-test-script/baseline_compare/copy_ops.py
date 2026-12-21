"""CUDA baseline generation and Triton replay for copy_ops."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from operators.copy_ops import (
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

        note_parts = [f"op={op}"]
        if op in {"copy_low_upp", "copy_upp_low"}:
            note_parts.append(f"dim={int(params['dim'])}")
        elif op == "set_zero_above_diag":
            note_parts.append(f"rows={int(params['rows'])}")
            note_parts.append(f"cols={int(params['cols'])}")
        elif op in {"copy_from_sp", "copy_from_tp", "copy_from_tp_trans"}:
            note_parts.append(f"dim={int(params['dim'])}")
        elif op == "copy_rows_from_vec":
            note_parts.append(f"rows={int(params['rows'])}")
            note_parts.append(f"cols={int(params['cols'])}")
        elif op in {"copy_col_from_mat_fd", "copy_col_from_mat_df", "copy_col_from_mat_df_f64"}:
            note_parts.append(f"rows={int(params['rows'])}")
            note_parts.append(f"cols={int(params['cols'])}")
            note_parts.append(f"col={int(params['col'])}")
            note_parts.append(f"output_dtype={params.get('output_dtype', 'float32')}")
        elif op in {"copy_cols", "add_cols"}:
            note_parts.append(f"rows={int(params['rows'])}")
            note_parts.append(f"src_cols={int(params['src_cols'])}")
            note_parts.append(f"dst_cols={int(params['dst_cols'])}")
        elif op in {"copy_rows", "add_rows"}:
            note_parts.append(f"src_rows={int(params['src_rows'])}")
            note_parts.append(f"dst_rows={int(params['dst_rows'])}")
            note_parts.append(f"cols={int(params['cols'])}")
        if "alpha" in params:
            note_parts.append(f"alpha={float(params['alpha']):.3f}")
        note_parts.append(f"atol={atol:.1e}")
        note_parts.append(f"rtol={rtol:.1e}")

        case_results.append(
            {
                "id": case["id"],
                "description": case["description"],
                "passed": passed,
                "max_diff": max_diff,
                "input_keys": list(case.get("input_keys", [])),
                "expected_key": "expected",
                "note": "; ".join(note_parts),
            }
        )
        if passed:
            total_passed += 1
        else:
            total_failed += 1

    return {
        "module": "copy_ops",
        "baseline_backend": metadata["backend"],
        "case_results": case_results,
        "passed_count": total_passed,
        "failed_count": total_failed,
        "case_count": len(case_results),
        "status": "passed" if total_failed == 0 else "failed",
    }


def _build_operator_kwargs(op: str, params: dict[str, Any], tensors: dict[str, torch.Tensor]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"op": op}

    if op in {"copy_low_upp", "copy_upp_low"}:
        kwargs.update(
            {
                "mat": tensors["mat"],
                "dim": int(params["dim"]),
                "rows": int(params["dim"]),
                "cols": int(params["dim"]),
                "stride": int(params.get("stride", params["dim"])),
            }
        )
        return kwargs

    if op == "set_zero_above_diag":
        kwargs.update(
            {
                "mat": tensors["mat"],
                "rows": int(params["rows"]),
                "cols": int(params["cols"]),
                "stride": int(params.get("stride", params["cols"])),
            }
        )
        return kwargs

    if op == "copy_from_sp":
        kwargs.update(
            {
                "packed": tensors["packed"],
                "y": tensors["y"],
                "dim": int(params["dim"]),
                "rows": int(params["dim"]),
                "cols": int(params["dim"]),
                "stride": int(params.get("stride", params["dim"])),
            }
        )
        return kwargs

    if op in {"take_lower", "take_upper", "take_mean"}:
        kwargs.update(
            {
                "x": tensors["x"],
                "y": tensors["y"],
                "dim": int(params["dim"]),
                "rows": int(params["dim"]),
                "cols": int(params["dim"]),
                "stride": int(params.get("stride", params["dim"])),
            }
        )
        return kwargs

    if op in {"copy_from_tp", "copy_from_tp_trans"}:
        kwargs.update(
            {
                "A": tensors["A"],
                "B": tensors["B"],
                "dim": int(params["dim"]),
                "rows": int(params["dim"]),
                "cols": int(params["dim"]),
                "stride": int(params.get("stride", params["dim"])),
            }
        )
        return kwargs

    if op == "copy_rows_from_vec":
        kwargs.update(
            {
                "mat": tensors["mat"],
                "vec": tensors["vec"],
                "rows": int(params["rows"]),
                "cols": int(params["cols"]),
                "stride": int(params.get("stride", params["cols"])),
            }
        )
        return kwargs

    if op == "copy_col_from_mat_fd":
        kwargs.update(
            {
                "mat": tensors["mat"],
                "v": tensors["v"],
                "rows": int(params["rows"]),
                "cols": int(params["cols"]),
                "stride": int(params.get("stride", params["cols"])),
                "col": int(params["col"]),
                "output_dtype": str(params.get("output_dtype", "float32")),
            }
        )
        return kwargs

    if op == "copy_col_from_mat_df":
        kwargs.update(
            {
                "mat": tensors["mat"],
                "v": tensors["v"],
                "rows": int(params["rows"]),
                "cols": int(params["cols"]),
                "stride": int(params.get("stride", params["cols"])),
                "col": int(params["col"]),
                "output_dtype": str(params.get("output_dtype", "float32")),
            }
        )
        return kwargs

    if op == "copy_col_from_mat_df_f64":
        kwargs.update(
            {
                "mat": tensors["mat"],
                "v": tensors["v"],
                "rows": int(params["rows"]),
                "cols": int(params["cols"]),
                "stride": int(params.get("stride", params["cols"])),
                "col": int(params["col"]),
                "output_dtype": str(params.get("output_dtype", "float64")),
            }
        )
        return kwargs

    if op in {"copy_cols", "add_cols"}:
        kwargs.update(
            {
                "src": tensors["src"],
                "dst": tensors["dst"],
                "reorder": tensors["reorder"],
                "rows": int(params["rows"]),
                "dst_cols": int(params["dst_cols"]),
                "dst_stride": int(params.get("dst_stride", params["dst_cols"])),
                "src_stride": int(params.get("src_stride", params["src_cols"])),
                "alpha": float(params.get("alpha", 1.0)),
            }
        )
        return kwargs

    if op in {"copy_rows", "add_rows"}:
        kwargs.update(
            {
                "src": tensors["src"],
                "dst": tensors["dst"],
                "reorder": tensors["reorder"],
                "dst_rows": int(params["dst_rows"]),
                "cols": int(params["cols"]),
                "dst_stride": int(params.get("dst_stride", params["cols"])),
                "src_stride": int(params.get("src_stride", params["cols"])),
                "alpha": float(params.get("alpha", 1.0)),
            }
        )
        return kwargs

    raise ValueError(f"Unsupported op: {op}")


def _restore_case_tensors(op: str, params: dict[str, Any], tensors: dict[str, np.ndarray], prefix: str) -> dict[str, torch.Tensor]:
    restored: dict[str, torch.Tensor] = {}

    if op in {"copy_low_upp", "copy_upp_low"}:
        dim = int(params["dim"])
        stride = int(params.get("stride", dim))
        restored["mat"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::mat"]).to(replay_device()),
            rows=dim,
            cols=dim,
            stride=stride,
        )
        return restored

    if op == "set_zero_above_diag":
        rows = int(params["rows"])
        cols = int(params["cols"])
        stride = int(params.get("stride", cols))
        restored["mat"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::mat"]).to(replay_device()),
            rows=rows,
            cols=cols,
            stride=stride,
        )
        return restored

    if op == "copy_from_sp":
        dim = int(params["dim"])
        stride = int(params.get("stride", dim))
        restored["packed"] = torch.from_numpy(tensors[f"{prefix}::packed"]).to(replay_device())
        restored["y"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::y"]).to(replay_device()),
            rows=dim,
            cols=dim,
            stride=stride,
        )
        return restored

    if op in {"take_lower", "take_upper", "take_mean"}:
        restored["x"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::x"]).to(replay_device()),
            rows=int(params["dim"]),
            cols=int(params["dim"]),
            stride=int(params.get("stride", params["dim"])),
        )
        restored["y"] = torch.from_numpy(tensors[f"{prefix}::y"]).to(replay_device())
        return restored

    if op in {"copy_from_tp", "copy_from_tp_trans"}:
        dim = int(params["dim"])
        stride = int(params.get("stride", dim))
        restored["B"] = torch.from_numpy(tensors[f"{prefix}::B"]).to(replay_device())
        restored["A"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::A"]).to(replay_device()),
            rows=dim,
            cols=dim,
            stride=stride,
        )
        return restored

    if op == "copy_rows_from_vec":
        restored["mat"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::mat"]).to(replay_device()),
            rows=int(params["rows"]),
            cols=int(params["cols"]),
            stride=int(params.get("stride", params["cols"])),
        )
        restored["vec"] = torch.from_numpy(tensors[f"{prefix}::vec"]).to(replay_device())
        return restored

    if op in {"copy_col_from_mat_fd", "copy_col_from_mat_df", "copy_col_from_mat_df_f64"}:
        restored["mat"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::mat"]).to(replay_device()),
            rows=int(params["rows"]),
            cols=int(params["cols"]),
            stride=int(params.get("stride", params["cols"])),
        )
        restored["v"] = torch.from_numpy(tensors[f"{prefix}::v"]).to(replay_device())
        return restored

    if op in {"copy_cols", "add_cols"}:
        restored["src"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::src"]).to(replay_device()),
            rows=int(params["rows"]),
            cols=int(params["src_cols"]),
            stride=int(params.get("src_stride", params["src_cols"])),
        )
        restored["dst"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::dst"]).to(replay_device()),
            rows=int(params["rows"]),
            cols=int(params["dst_cols"]),
            stride=int(params.get("dst_stride", params["dst_cols"])),
        )
        restored["reorder"] = torch.from_numpy(tensors[f"{prefix}::reorder"]).to(replay_device())
        return restored

    if op in {"copy_rows", "add_rows"}:
        restored["src"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::src"]).to(replay_device()),
            rows=int(params["src_rows"]),
            cols=int(params["cols"]),
            stride=int(params.get("src_stride", params["cols"])),
        )
        restored["dst"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::dst"]).to(replay_device()),
            rows=int(params["dst_rows"]),
            cols=int(params["cols"]),
            stride=int(params.get("dst_stride", params["cols"])),
        )
        restored["reorder"] = torch.from_numpy(tensors[f"{prefix}::reorder"]).to(replay_device())
        return restored

    raise ValueError(f"Unsupported op: {op}")


def _output_key(op: str) -> str:
    if op in {"copy_low_upp", "copy_upp_low", "set_zero_above_diag", "copy_rows_from_vec"}:
        return "mat"
    if op in {"copy_from_sp", "take_lower", "take_upper", "take_mean"}:
        return "y"
    if op in {"copy_from_tp", "copy_from_tp_trans"}:
        return "A"
    if op in {"copy_col_from_mat_fd", "copy_col_from_mat_df", "copy_col_from_mat_df_f64"}:
        return "v"
    if op in {"copy_cols", "add_cols", "copy_rows", "add_rows"}:
        return "dst"
    raise ValueError(f"Unsupported op: {op}")
