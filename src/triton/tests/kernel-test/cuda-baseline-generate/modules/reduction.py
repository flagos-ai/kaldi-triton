"""CUDA baseline generation and Triton replay for reduction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from operators.reduction import (
    DEFAULT_CASE_SPECS,
    ensure_cuda,
    make_case_tensors,
    reconstruct_strided_matrix,
    run_operator,
)


def generate_cuda_baseline_bundle(output_dir: str | Path, seed: int = 20260415) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    output_dir = Path(output_dir).resolve()
    ensure_cuda()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    tensors: dict[str, np.ndarray] = {}
    cases_metadata = []

    for spec in DEFAULT_CASE_SPECS:
        case_tensors = make_case_tensors(spec)
        output = run_operator(
            "cuda",
            op=spec.op,
            mat=case_tensors["mat"],
            rows=spec.rows,
            cols=spec.cols,
            mat_stride=int(case_tensors["mat"].stride(0)),
            alpha=spec.alpha,
            beta=spec.beta,
            result_init=case_tensors.get("result_init"),
        )

        prefix = f"case::{spec.case_id}"
        tensors[f"{prefix}::mat"] = case_tensors["mat"].contiguous().cpu().numpy()
        if "result_init" in case_tensors:
            tensors[f"{prefix}::result_init"] = case_tensors["result_init"].cpu().numpy()
        tensors[f"{prefix}::expected"] = output.cpu().numpy()
        cases_metadata.append(
            {
                "id": spec.case_id,
                "op": spec.op,
                "description": spec.description,
                "rows": spec.rows,
                "cols": spec.cols,
                "mat_stride": int(case_tensors["mat"].stride(0)),
                "alpha": spec.alpha,
                "beta": spec.beta,
                "has_result_init": "result_init" in case_tensors,
                "atol": spec.atol,
                "rtol": spec.rtol,
            }
        )

    metadata = {
        "schema_version": "1.0",
        "module": "reduction",
        "backend": "cuda",
        "format": "metadata.json + tensors.npz",
        "seed": seed,
        "cases": cases_metadata,
    }
    save_bundle(output_dir, metadata, tensors)
    return metadata, tensors
