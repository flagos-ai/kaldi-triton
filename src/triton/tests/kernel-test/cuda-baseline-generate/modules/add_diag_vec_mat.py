"""CUDA baseline generation and Triton replay for add_diag_vec_mat."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from operators.add_diag_vec_mat import (
    DEFAULT_CASE_SPECS,
    ensure_cuda,
    make_case_tensors,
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
            alpha=spec.alpha,
            mat=case_tensors["mat"],
            rows=spec.rows,
            cols=spec.cols,
            mat_stride=int(case_tensors["mat"].stride(0)),
            vec=case_tensors["vec"],
            mat2=case_tensors["mat2"],
            mat2_row_stride=case_tensors["mat2_row_stride"],
            mat2_col_stride=case_tensors["mat2_col_stride"],
            beta=spec.beta,
        )
        prefix = f"case::{spec.case_id}"
        tensors[f"{prefix}::mat"] = case_tensors["mat"].contiguous().cpu().numpy()
        tensors[f"{prefix}::vec"] = case_tensors["vec"].cpu().numpy()
        tensors[f"{prefix}::mat2"] = case_tensors["mat2"].contiguous().cpu().numpy()
        tensors[f"{prefix}::expected"] = output.cpu().numpy()
        cases_metadata.append(
            {
                "id": spec.case_id,
                "description": spec.description,
                "rows": spec.rows,
                "cols": spec.cols,
                "alpha": spec.alpha,
                "beta": spec.beta,
                "stride": int(case_tensors["mat"].stride(0)),
                "transposed": spec.transposed,
                "mat2_row_stride": case_tensors["mat2_row_stride"],
                "mat2_col_stride": case_tensors["mat2_col_stride"],
                "preset": spec.preset,
            }
        )

    metadata = {
        "schema_version": "1.0",
        "module": "add_diag_vec_mat",
        "backend": "cuda",
        "format": "metadata.json + tensors.npz",
        "seed": seed,
        "cases": cases_metadata,
    }

    from core.baseline_bundle import save_bundle

    save_bundle(output_dir, metadata, tensors)
    return metadata, tensors
