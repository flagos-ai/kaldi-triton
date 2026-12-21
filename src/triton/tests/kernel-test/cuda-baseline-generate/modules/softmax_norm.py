"""CUDA baseline generation and Triton replay for softmax_norm."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from operators.softmax_norm import (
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
            "target_rms": spec.target_rms,
            "add_log_stddev": spec.add_log_stddev,
        }
        if "input" in case_tensors:
            kwargs["input"] = case_tensors["input"]
            kwargs["input_stride"] = int(case_tensors["input"].stride(0))
        if "value" in case_tensors:
            kwargs["value"] = case_tensors["value"]
            kwargs["value_stride"] = int(case_tensors["value"].stride(0))
            kwargs["diff"] = case_tensors["diff"]
            kwargs["diff_stride"] = int(case_tensors["diff"].stride(0))
        if "out_value" in case_tensors:
            kwargs["out_value"] = case_tensors["out_value"]
            kwargs["out_value_stride"] = int(case_tensors["out_value"].stride(0))
            kwargs["out_deriv"] = case_tensors["out_deriv"]
            kwargs["out_deriv_stride"] = int(case_tensors["out_deriv"].stride(0))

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
                "input_stride": int(case_tensors.get("input", case_tensors.get("value", case_tensors.get("out_value"))).stride(0)),
                "target_rms": spec.target_rms,
                "add_log_stddev": spec.add_log_stddev,
                "preset": spec.preset,
                "atol": spec.atol,
                "rtol": spec.rtol,
                "input_keys": list(case_tensors.keys()),
            }
        )

    metadata = {
        "schema_version": "1.0",
        "module": "softmax_norm",
        "backend": "cuda",
        "format": "metadata.json + tensors.npz",
        "seed": seed,
        "cases": cases_metadata,
    }
    save_bundle(output_dir, metadata, tensors)
    return metadata, tensors
