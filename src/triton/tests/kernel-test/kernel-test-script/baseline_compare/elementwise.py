"""CUDA baseline generation and Triton replay for elementwise."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare._shared import invoke_operator, prepare_replay_context, replay_device
from operators.elementwise import (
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
        mat_tensor = torch.from_numpy(tensors[f"{prefix}::mat"]).to(replay_device())
        if str(case["op"]) in {"vec_apply_exp", "vec_apply_log"}:
            # Vector kernels use a flat pointer ABI; their case metadata keeps
            # rows=1/cols=n only for workload reporting and must not be
            # reconstructed as a 2-D strided matrix.
            mat = mat_tensor.reshape(-1)
        else:
            mat = reconstruct_strided_matrix(
                mat_tensor,
                rows=int(case["rows"]),
                cols=int(case["cols"]),
                stride=int(case["mat_stride"]),
            )
        src = None
        if case.get("src_stride") is not None and f"{prefix}::src" in tensors:
            src = reconstruct_strided_matrix(
                torch.from_numpy(tensors[f"{prefix}::src"]).to(replay_device()),
                rows=int(case["rows"]),
                cols=int(case["cols"]),
                stride=int(case["src_stride"]),
            )
        expected = torch.from_numpy(tensors[f"{prefix}::expected"])
        flag = None
        if str(case["op"]) == "vec_apply_log":
            # The native vector-log ABI reports non-positive inputs through a
            # one-element device flag.  The flag is an output side channel and
            # therefore is not part of the baseline tensor bundle.
            flag = torch.zeros(1, device=replay_device(), dtype=torch.float32)

        got = invoke_operator(run_operator, backend, runtime_device,
            op=str(case["op"]),
            mat=mat,
            rows=int(case["rows"]),
            cols=int(case["cols"]),
            mat_stride=int(case["mat_stride"]),
            src=src,
            src_stride=int(case["src_stride"]) if case.get("src_stride") is not None else None,
            scalar=float(case["scalar"]) if case.get("scalar") is not None else None,
            power=float(case["power"]) if case.get("power") is not None else None,
            include_sign=bool(case.get("include_sign", False)),
            lower_limit=(float(case["lower_limit"])
                         if case.get("lower_limit") is not None else None),
            upper_limit=(float(case["upper_limit"])
                         if case.get("upper_limit") is not None else None),
            epsilon=(float(case["epsilon"])
                     if case.get("epsilon") is not None else None),
            flag=flag,
        ).cpu()

        atol = float(case.get("atol", 1e-4))
        rtol = float(case.get("rtol", 1e-4))
        passed = torch.allclose(got.float(), expected.float(), atol=atol, rtol=rtol)
        max_diff = float((got.float() - expected.float()).abs().max().item())
        note_parts = [f"op={case['op']}", f"rows={case['rows']}", f"cols={case['cols']}"]
        if case.get("scalar") is not None:
            note_parts.append(f"scalar={float(case['scalar']):.3f}")
        if case.get("power") is not None:
            note_parts.append(f"power={float(case['power']):.3f}")
        if case.get("include_sign"):
            note_parts.append("include_sign=1")
        note_parts.append(f"atol={atol:.1e}")
        note_parts.append(f"rtol={rtol:.1e}")
        case_results.append(
            {
                "id": case["id"],
                "description": case["description"],
                "passed": passed,
                "max_diff": max_diff,
                "input_keys": ["mat", "src"] if src is not None else ["mat"],
                "expected_key": "expected",
                "note": "; ".join(note_parts),
            }
        )
        if passed:
            total_passed += 1
        else:
            total_failed += 1

    return {
        "module": "elementwise",
        "baseline_backend": metadata["backend"],
        "case_results": case_results,
        "passed_count": total_passed,
        "failed_count": total_failed,
        "case_count": len(case_results),
        "status": "passed" if total_failed == 0 else "failed",
    }
