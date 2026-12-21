"""CUDA baseline generation and Triton replay for trace_and_diag."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from operators.trace_and_diag import (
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
            "alpha": spec.alpha,
            "beta": spec.beta,
            "value": spec.value,
        }
        input_keys: list[str] = []
        for key, tensor in case_tensors.items():
            kwargs[key] = tensor
            input_keys.append(key)
        if "a" in case_tensors:
            kwargs["a_stride"] = int(case_tensors["a"].stride(0))
        if "b" in case_tensors and case_tensors["b"].ndim == 2:
            kwargs["b_stride"] = int(case_tensors["b"].stride(0))
        if "m" in case_tensors:
            kwargs["m_stride"] = int(case_tensors["m"].stride(0))
        if "n" in case_tensors:
            kwargs["n_stride"] = int(case_tensors["n"].stride(0))
        if "mat" in case_tensors:
            kwargs["mat_stride"] = int(case_tensors["mat"].stride(0))

        output = run_operator("cuda", **kwargs)

        prefix = f"case::{spec.case_id}"
        for key, tensor in case_tensors.items():
            tensors[f"{prefix}::{key}"] = tensor.contiguous().cpu().numpy()
        tensors[f"{prefix}::expected"] = output.cpu().numpy()

        case_meta = {
            "id": spec.case_id,
            "op": spec.op,
            "description": spec.description,
            "rows": spec.rows,
            "cols": spec.cols,
            "alpha": spec.alpha,
            "beta": spec.beta,
            "value": spec.value,
            "preset": spec.preset,
            "atol": spec.atol,
            "rtol": spec.rtol,
            "input_keys": input_keys,
        }
        if "a" in case_tensors:
            case_meta["a_stride"] = int(case_tensors["a"].stride(0))
        if "b" in case_tensors and case_tensors["b"].ndim == 2:
            case_meta["b_stride"] = int(case_tensors["b"].stride(0))
            case_meta["b_rows"] = int(case_tensors["b"].shape[0])
            case_meta["b_cols"] = int(case_tensors["b"].shape[1])
        if "m" in case_tensors:
            case_meta["m_stride"] = int(case_tensors["m"].stride(0))
        if "n" in case_tensors:
            case_meta["n_stride"] = int(case_tensors["n"].stride(0))
            case_meta["n_rows"] = int(case_tensors["n"].shape[0])
            case_meta["n_cols"] = int(case_tensors["n"].shape[1])
        if "mat" in case_tensors:
            case_meta["mat_stride"] = int(case_tensors["mat"].stride(0))
        cases_metadata.append(case_meta)

    metadata = {
        "schema_version": "1.0",
        "module": "trace_and_diag",
        "backend": "cuda",
        "format": "metadata.json + tensors.npz",
        "seed": seed,
        "cases": cases_metadata,
    }
    save_bundle(output_dir, metadata, tensors)
    return metadata, tensors
