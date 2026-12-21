"""CUDA baseline generation and Triton replay for activation_diff."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from operators.activation_diff import (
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
        kwargs = {
            "op": spec.op,
            "rows": spec.rows,
            "cols": spec.cols,
            "mat_stride": int(spec.mat_stride or spec.cols),
            "group_size": spec.group_size,
            "power": spec.power,
        }
        kwargs.update(case_tensors)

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
                "mat_stride": int(spec.mat_stride or spec.cols),
                "group_size": spec.group_size,
                "power": spec.power,
                "preset": spec.preset,
                "atol": spec.atol,
                "rtol": spec.rtol,
                "input_keys": list(case_tensors.keys()),
            }
        )

    metadata = {
        "schema_version": "1.0",
        "module": "activation_diff",
        "backend": "cuda",
        "format": "metadata.json + tensors.npz",
        "seed": seed,
        "cases": cases_metadata,
    }
    save_bundle(output_dir, metadata, tensors)
    return metadata, tensors
