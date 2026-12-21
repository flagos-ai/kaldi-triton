"""CUDA baseline generation and Triton replay for softmax_norm."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from core.baseline_runtime import ensure_backend_available, tensor_device
from operators.softmax_norm import (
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
    ensure_backend_available(backend, runtime_device)
    device = tensor_device(backend, runtime_device)

    case_results = []
    total_passed = 0
    total_failed = 0

    for case in metadata["cases"]:
        prefix = f"case::{case['id']}"
        kwargs = {
            "op": str(case["op"]),
            "rows": int(case["rows"]),
            "cols": int(case["cols"]),
            "target_rms": float(case.get("target_rms", 1.0)),
            "add_log_stddev": bool(case.get("add_log_stddev", False)),
        }
        input_keys = list(case.get("input_keys", []))
        if "input" in input_keys:
            kwargs["input"] = reconstruct_strided_matrix(
                torch.from_numpy(tensors[f"{prefix}::input"]).to(device),
                rows=int(case["rows"]),
                cols=int(case["cols"]),
                stride=int(case["input_stride"]),
            )
            kwargs["input_stride"] = int(case["input_stride"])
        if "value" in input_keys:
            kwargs["value"] = reconstruct_strided_matrix(
                torch.from_numpy(tensors[f"{prefix}::value"]).to(device),
                rows=int(case["rows"]),
                cols=int(case["cols"]),
                stride=int(case["input_stride"]),
            )
            kwargs["value_stride"] = int(case["input_stride"])
            kwargs["diff"] = reconstruct_strided_matrix(
                torch.from_numpy(tensors[f"{prefix}::diff"]).to(device),
                rows=int(case["rows"]),
                cols=int(case["cols"]),
                stride=int(case["input_stride"]),
            )
            kwargs["diff_stride"] = int(case["input_stride"])
        if "out_value" in input_keys:
            kwargs["out_value"] = reconstruct_strided_matrix(
                torch.from_numpy(tensors[f"{prefix}::out_value"]).to(device),
                rows=int(case["rows"]),
                cols=int(case["cols"]),
                stride=int(case["input_stride"]),
            )
            kwargs["out_value_stride"] = int(case["input_stride"])
            kwargs["out_deriv"] = reconstruct_strided_matrix(
                torch.from_numpy(tensors[f"{prefix}::out_deriv"]).to(device),
                rows=int(case["rows"]),
                cols=int(case["cols"]),
                stride=int(case["input_stride"]),
            )
            kwargs["out_deriv_stride"] = int(case["input_stride"])

        expected = torch.from_numpy(tensors[f"{prefix}::expected"])
        got = run_operator(backend, **kwargs).cpu()

        atol = float(case.get("atol", 1e-4))
        rtol = float(case.get("rtol", 1e-3))
        passed = torch.allclose(got.float(), expected.float(), atol=atol, rtol=rtol)
        max_diff = float((got.float() - expected.float()).abs().max().item())
        note_parts = [f"op={case['op']}", f"rows={case['rows']}", f"cols={case['cols']}"]
        if case["op"] == "normalize_per_row":
            note_parts.append(f"target_rms={float(case['target_rms']):.4f}")
            note_parts.append(f"add_log_stddev={int(bool(case['add_log_stddev']))}")
        note_parts.append(f"atol={atol:.1e}")
        note_parts.append(f"rtol={rtol:.1e}")
        case_results.append(
            {
                "id": case["id"],
                "description": case["description"],
                "passed": passed,
                "max_diff": max_diff,
                "input_keys": input_keys,
                "expected_key": "expected",
                "note": "; ".join(note_parts),
            }
        )
        if passed:
            total_passed += 1
        else:
            total_failed += 1

    return {
        "module": "softmax_norm",
        "baseline_backend": metadata["backend"],
        "case_results": case_results,
        "passed_count": total_passed,
        "failed_count": total_failed,
        "case_count": len(case_results),
        "status": "passed" if total_failed == 0 else "failed",
    }
