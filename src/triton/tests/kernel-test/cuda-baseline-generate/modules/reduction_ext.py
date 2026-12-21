"""CUDA baseline generation and Triton replay for reduction_ext."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from operators.reduction_ext import DEFAULT_CASE_SPECS, make_case_tensors, reconstruct_strided_matrix, run_operator


def generate_cuda_baseline_bundle(output_dir: str | Path, seed: int = 20260415) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    output_dir = Path(output_dir).resolve()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    tensors: dict[str, np.ndarray] = {}
    cases_metadata = []

    for spec in DEFAULT_CASE_SPECS:
        case_tensors = make_case_tensors(spec)
        kwargs = {"op": spec.op, "rows": spec.rows, "cols": spec.cols, "mode": spec.mode, "power": spec.power, "group_size": spec.group_size, **case_tensors}
        output = run_operator("cuda", **kwargs)

        prefix = f"case::{spec.case_id}"
        for key, tensor in case_tensors.items():
            tensors[f"{prefix}::{key}"] = tensor.contiguous().cpu().numpy()
        tensors[f"{prefix}::expected"] = output.cpu().numpy()
        cases_metadata.append(
            {
                "id": spec.case_id,
                "op": spec.op,
                "description": spec.description,
                "rows": spec.rows,
                "cols": spec.cols,
                "mode": spec.mode,
                "power": spec.power,
                "group_size": spec.group_size,
                "atol": spec.atol,
                "rtol": spec.rtol,
                "input_keys": list(case_tensors.keys()),
            }
        )

    metadata = {
        "schema_version": "1.0",
        "module": "reduction_ext",
        "backend": "cuda",
        "format": "metadata.json + tensors.npz",
        "seed": seed,
        "cases": cases_metadata,
    }
    save_bundle(output_dir, metadata, tensors)
    return metadata, tensors
