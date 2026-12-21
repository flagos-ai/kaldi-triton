"""CUDA baseline generation and Triton replay for indexed_ops."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare.indexed_ops import _build_operator_kwargs
from operators.indexed_ops import DEFAULT_CASE_SPECS, ensure_cuda, make_case_tensors, run_operator


def generate_cuda_baseline_bundle(output_dir: str | Path, seed: int = 20260415) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    output_dir = Path(output_dir).resolve()
    ensure_cuda()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    tensors: dict[str, np.ndarray] = {}
    cases_metadata = []

    for spec in DEFAULT_CASE_SPECS:
        case_tensors = make_case_tensors(spec)
        kwargs = _build_operator_kwargs(spec, case_tensors)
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
                "rows": spec.params.get("rows"),
                "cols": spec.params.get("cols"),
                "stride": spec.params.get("stride"),
                "alpha": spec.params.get("alpha", 1.0),
                "beta": spec.params.get("beta", 0.0),
                "transpose": spec.params.get("transpose", 0),
                "params": dict(spec.params),
                "atol": spec.atol,
                "rtol": spec.rtol,
                "input_keys": list(case_tensors.keys()),
            }
        )

    metadata = {
        "schema_version": "1.0",
        "module": "indexed_ops",
        "backend": "cuda",
        "format": "metadata.json + tensors.npz",
        "seed": seed,
        "cases": cases_metadata,
    }
    save_bundle(output_dir, metadata, tensors)
    return metadata, tensors
