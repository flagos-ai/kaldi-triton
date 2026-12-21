"""CUDA baseline generation and Triton replay for chain_hmm."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from operators.chain_hmm import (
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
        if op in {"chain_hmm_forward", "chain_hmm_backward"}:
            note_parts.append(f"S={int(params['num_sequences'])}")
            note_parts.append(f"H={int(params['num_hmm_states'])}")
            note_parts.append(f"P={int(params['num_pdf'])}")
        else:
            note_parts.append(f"rows={int(params['rows'])}")
            note_parts.append(f"cols={int(params['cols'])}")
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
        "module": "chain_hmm",
        "baseline_backend": metadata["backend"],
        "case_results": case_results,
        "passed_count": total_passed,
        "failed_count": total_failed,
        "case_count": len(case_results),
        "status": "passed" if total_failed == 0 else "failed",
    }


def _build_operator_kwargs(op: str, params: dict[str, Any], tensors: dict[str, torch.Tensor]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"op": op}
    if op == "chain_hmm_forward":
        kwargs.update(
            {
                "bt_pairs": tensors["bt_pairs"],
                "bt_hmm_state": tensors["bt_hmm_state"],
                "bt_pdf_id": tensors["bt_pdf_id"],
                "bt_prob": tensors["bt_prob"],
                "probs": tensors["probs"],
                "prev_alpha": tensors["prev_alpha"],
                "this_alpha": tensors["this_alpha"],
                "num_sequences": int(params["num_sequences"]),
                "num_hmm_states": int(params["num_hmm_states"]),
                "num_pdf": int(params["num_pdf"]),
                "prob_stride": int(params["prob_stride"]),
            }
        )
        return kwargs
    if op == "chain_hmm_backward":
        kwargs.update(
            {
                "ft_pairs": tensors["ft_pairs"],
                "ft_hmm_state": tensors["ft_hmm_state"],
                "ft_pdf_id": tensors["ft_pdf_id"],
                "ft_prob": tensors["ft_prob"],
                "probs": tensors["probs"],
                "prev_alpha": tensors["prev_alpha"],
                "next_beta": tensors["next_beta"],
                "this_beta": tensors["this_beta"],
                "log_prob_deriv": tensors["log_prob_deriv"],
                "num_sequences": int(params["num_sequences"]),
                "num_hmm_states": int(params["num_hmm_states"]),
                "num_pdf": int(params["num_pdf"]),
                "prob_stride": int(params["prob_stride"]),
                "deriv_stride": int(params.get("deriv_stride", params["num_sequences"])),
            }
        )
        return kwargs
    if op == "penalize_out_of_range":
        kwargs.update(
            {
                "in_data": tensors["in_data"],
                "out_deriv": tensors["out_deriv"],
                "rows": int(params["rows"]),
                "cols": int(params["cols"]),
                "in_stride": int(params.get("in_stride", params["cols"])),
                "out_stride": int(params.get("out_stride", params["cols"])),
                "limit": float(params.get("limit", 1.5)),
                "scale": float(params.get("scale", 0.2)),
            }
        )
        return kwargs
    raise ValueError(f"Unsupported op: {op}")


def _restore_case_tensors(op: str, params: dict[str, Any], tensors: dict[str, np.ndarray], prefix: str) -> dict[str, torch.Tensor]:
    restored: dict[str, torch.Tensor] = {}
    if op in {"chain_hmm_forward", "chain_hmm_backward"}:
        for key in ("bt_pairs", "bt_hmm_state", "bt_pdf_id", "bt_prob", "ft_pairs", "ft_hmm_state", "ft_pdf_id", "ft_prob"):
            if f"{prefix}::{key}" in tensors:
                restored[key] = torch.from_numpy(tensors[f"{prefix}::{key}"]).to(replay_device())
        restored["probs"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::probs"]).to(replay_device()),
            rows=int(params["num_pdf"]),
            cols=int(params["num_sequences"]),
            stride=int(params["prob_stride"]),
        )
        restored["prev_alpha"] = torch.from_numpy(tensors[f"{prefix}::prev_alpha"]).to(replay_device())
        restored["this_alpha"] = torch.from_numpy(tensors[f"{prefix}::this_alpha"]).to(replay_device())
        if op == "chain_hmm_backward":
            restored["next_beta"] = torch.from_numpy(tensors[f"{prefix}::next_beta"]).to(replay_device())
            restored["this_beta"] = torch.from_numpy(tensors[f"{prefix}::this_beta"]).to(replay_device())
            restored["log_prob_deriv"] = reconstruct_strided_matrix(
                torch.from_numpy(tensors[f"{prefix}::log_prob_deriv"]).to(replay_device()),
                rows=int(params["num_pdf"]),
                cols=int(params["num_sequences"]),
                stride=int(params.get("deriv_stride", params["num_sequences"])),
            )
        return restored
    if op == "penalize_out_of_range":
        restored["in_data"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::in_data"]).to(replay_device()),
            rows=int(params["rows"]),
            cols=int(params["cols"]),
            stride=int(params.get("in_stride", params["cols"])),
        )
        restored["out_deriv"] = reconstruct_strided_matrix(
            torch.from_numpy(tensors[f"{prefix}::out_deriv"]).to(replay_device()),
            rows=int(params["rows"]),
            cols=int(params["cols"]),
            stride=int(params.get("out_stride", params["cols"])),
        )
        return restored
    raise ValueError(f"Unsupported op: {op}")


def _output_key(op: str) -> str:
    if op == "chain_hmm_forward":
        return "this_alpha"
    if op == "chain_hmm_backward":
        return "this_beta+log_prob_deriv"
    if op == "penalize_out_of_range":
        return "out_deriv"
    raise ValueError(f"Unsupported op: {op}")

