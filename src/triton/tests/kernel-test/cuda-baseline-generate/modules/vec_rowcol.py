"""CUDA baseline generation and Triton replay for vec_rowcol."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from operators.vec_rowcol import (
    DEFAULT_CASE_SPECS,
    ensure_cuda,
    make_case_tensors,
    mathematical_reference,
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
            vec=case_tensors["vec"],
            alpha=spec.alpha,
            beta=spec.beta,
            mat2=case_tensors.get("mat2"),
            mat2_stride=int(case_tensors["mat2"].stride(0)) if "mat2" in case_tensors else None,
        )
        reference = mathematical_reference(
            op=spec.op,
            mat=case_tensors["mat"],
            vec=case_tensors["vec"],
            alpha=spec.alpha,
            beta=spec.beta,
            mat2=case_tensors.get("mat2"),
        )
        if not torch.allclose(output, reference, atol=spec.atol, rtol=spec.rtol):
            max_diff = float((output - reference).abs().max().item())
            raise RuntimeError(
                f"CUDA baseline failed mathematical reference for {spec.case_id}: "
                f"max_diff={max_diff:.6e}"
            )

        prefix = f"case::{spec.case_id}"
        tensors[f"{prefix}::mat"] = case_tensors["mat"].contiguous().cpu().numpy()
        tensors[f"{prefix}::vec"] = case_tensors["vec"].cpu().numpy()
        if "mat2" in case_tensors:
            tensors[f"{prefix}::mat2"] = case_tensors["mat2"].contiguous().cpu().numpy()
        tensors[f"{prefix}::expected"] = output.cpu().numpy()
        cases_metadata.append(
            {
                "id": spec.case_id,
                "op": spec.op,
                "description": spec.description,
                "rows": spec.rows,
                "cols": spec.cols,
                "mat_stride": int(case_tensors["mat"].stride(0)),
                "vec_dim": int(case_tensors["vec"].numel()),
                "vec_preset": spec.vec_preset,
                "alpha": spec.alpha,
                "beta": spec.beta,
                "mat2_stride": int(case_tensors["mat2"].stride(0)) if "mat2" in case_tensors else None,
                "atol": spec.atol,
                "rtol": spec.rtol,
            }
        )

    metadata = {
        "schema_version": "1.0",
        "module": "vec_rowcol",
        "backend": "cuda",
        "format": "metadata.json + tensors.npz",
        "seed": seed,
        "cases": cases_metadata,
    }
    save_bundle(output_dir, metadata, tensors)
    return metadata, tensors
