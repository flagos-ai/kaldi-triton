"""CUDA baseline generation and Triton replay for trace_and_diag."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from core.baseline_runtime import ensure_backend_available, tensor_device
from operators.trace_and_diag import (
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
            "alpha": float(case.get("alpha", 1.0)),
            "beta": float(case.get("beta", 0.0)),
            "value": float(case.get("value", 0.0)),
        }
        input_keys = list(case.get("input_keys", []))
        if "a" in input_keys:
            kwargs["a"] = reconstruct_strided_matrix(
                torch.from_numpy(tensors[f"{prefix}::a"]).to(device),
                rows=int(case["rows"]),
                cols=int(case["cols"]),
                stride=int(case["a_stride"]),
            )
            kwargs["a_stride"] = int(case["a_stride"])
        if "b" in input_keys:
            b_tensor = torch.from_numpy(tensors[f"{prefix}::b"]).to(device)
            if b_tensor.ndim == 2:
                kwargs["b"] = reconstruct_strided_matrix(
                    b_tensor,
                    rows=int(case.get("b_rows", case["rows"])),
                    cols=int(case.get("b_cols", case["cols"])),
                    stride=int(case["b_stride"]),
                )
                kwargs["b_stride"] = int(case["b_stride"])
            else:
                kwargs["b"] = b_tensor
        if "m" in input_keys:
            kwargs["m"] = reconstruct_strided_matrix(
                torch.from_numpy(tensors[f"{prefix}::m"]).to(device),
                rows=int(case["rows"]),
                cols=int(case["cols"]),
                stride=int(case["m_stride"]),
            )
            kwargs["m_stride"] = int(case["m_stride"])
        if "n" in input_keys:
            kwargs["n"] = reconstruct_strided_matrix(
                torch.from_numpy(tensors[f"{prefix}::n"]).to(device),
                rows=int(case.get("n_rows", case["rows"])),
                cols=int(case.get("n_cols", case["cols"])),
                stride=int(case["n_stride"]),
            )
            kwargs["n_stride"] = int(case["n_stride"])
        if "v_init" in input_keys:
            kwargs["v_init"] = torch.from_numpy(tensors[f"{prefix}::v_init"]).to(device)
        if "mat" in input_keys:
            kwargs["mat"] = reconstruct_strided_matrix(
                torch.from_numpy(tensors[f"{prefix}::mat"]).to(device),
                rows=int(case["rows"]),
                cols=int(case["cols"]),
                stride=int(case["mat_stride"]),
            )
            kwargs["mat_stride"] = int(case["mat_stride"])
        if "packed" in input_keys:
            kwargs["packed"] = torch.from_numpy(tensors[f"{prefix}::packed"]).to(device)

        expected = torch.from_numpy(tensors[f"{prefix}::expected"])
        got = run_operator(backend, **kwargs).cpu()

        atol = float(case.get("atol", 1e-4))
        rtol = float(case.get("rtol", 1e-4))
        passed = torch.allclose(got.float(), expected.float(), atol=atol, rtol=rtol)
        max_diff = float((got.float() - expected.float()).abs().max().item())
        note_parts = [f"op={case['op']}"]
        if case["op"] in {"trace_mat_mat", "trace_mat_mat_trans", "set_diag"}:
            note_parts.append(f"rows={case['rows']}")
            note_parts.append(f"cols={case['cols']}")
        else:
            note_parts.append(f"dim={case['rows']}" if case["op"].endswith("packed") or case["op"] == "vec_copy_diag_from_packed" else f"rows={case['rows']}; cols={case['cols']}")
        if case["op"].startswith("add_diag_mat_mat"):
            note_parts.append(f"alpha={float(case['alpha']):.3f}")
            note_parts.append(f"beta={float(case['beta']):.3f}")
        if case["op"] in {"set_diag", "set_diag_packed", "add_diag_packed", "scale_diag_packed"}:
            note_parts.append(f"value={float(case['value']):.3f}")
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
        "module": "trace_diag",
        "baseline_backend": metadata["backend"],
        "case_results": case_results,
        "passed_count": total_passed,
        "failed_count": total_failed,
        "case_count": len(case_results),
        "status": "passed" if total_failed == 0 else "failed",
    }
