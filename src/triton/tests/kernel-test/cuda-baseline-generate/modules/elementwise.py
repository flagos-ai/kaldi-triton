"""CUDA baseline generation and Triton replay for elementwise."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from operators.elementwise import (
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
            src=case_tensors.get("src"),
            src_stride=int(case_tensors["src"].stride(0)) if "src" in case_tensors else None,
            scalar=spec.scalar,
            power=spec.power,
            include_sign=spec.include_sign,
            lower_limit=spec.lower_limit,
            upper_limit=spec.upper_limit,
            epsilon=spec.epsilon,
            flag=case_tensors.get("flag"),
        )
        prefix = f"case::{spec.case_id}"
        tensors[f"{prefix}::mat"] = case_tensors["mat"].contiguous().cpu().numpy()
        if "src" in case_tensors:
            tensors[f"{prefix}::src"] = case_tensors["src"].contiguous().cpu().numpy()
        tensors[f"{prefix}::expected"] = output.cpu().numpy()
        cases_metadata.append(
            {
                "id": spec.case_id,
                "op": spec.op,
                "description": spec.description,
                "rows": spec.rows,
                "cols": spec.cols,
                "mat_stride": int(case_tensors["mat"].stride(0)),
                "src_stride": int(case_tensors["src"].stride(0)) if "src" in case_tensors else None,
                "scalar": spec.scalar,
                "power": spec.power,
                "include_sign": spec.include_sign,
                "lower_limit": spec.lower_limit,
                "upper_limit": spec.upper_limit,
                "epsilon": spec.epsilon,
                "mat_preset": spec.mat_preset,
                "src_preset": spec.src_preset,
                "atol": spec.atol,
                "rtol": spec.rtol,
            }
        )

    metadata = {
        "schema_version": "1.0",
        "module": "elementwise",
        "backend": "cuda",
        "format": "metadata.json + tensors.npz",
        "seed": seed,
        "cases": cases_metadata,
    }
    save_bundle(output_dir, metadata, tensors)
    return metadata, tensors
