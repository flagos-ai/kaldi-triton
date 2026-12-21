"""Reference baseline generation for cuda_decoder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import save_bundle
from operators.cuda_decoder import DEFAULT_CASE_SPECS, make_case_tensors, run_operator


def generate_cuda_baseline_bundle(output_dir: str | Path, seed: int = 20260427) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    output_dir = Path(output_dir).resolve()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    tensors: dict[str, np.ndarray] = {}
    cases_metadata = []

    for spec in DEFAULT_CASE_SPECS:
        case_tensors = make_case_tensors(spec)
        kwargs = {"op": spec.op, "params": dict(spec.params), **case_tensors}
        output = run_operator("cuda", **kwargs)

        prefix = f"case::{spec.case_id}"
        for key, tensor in case_tensors.items():
            tensors[f"{prefix}::{key}"] = tensor.contiguous().cpu().numpy()
        tensors[f"{prefix}::expected"] = output.contiguous().cpu().numpy()
        cases_metadata.append(
            {
                "id": spec.case_id,
                "op": spec.op,
                "description": spec.description,
                "params": dict(spec.params),
                "input_keys": list(case_tensors.keys()),
                "atol": spec.atol,
                "rtol": spec.rtol,
            }
        )

    metadata = {
        "schema_version": "1.0",
        "module": "cuda_decoder",
        "backend": "cuda",
        "format": "metadata.json + tensors.npz",
        "seed": seed,
        "cases": cases_metadata,
    }
    save_bundle(output_dir, metadata, tensors)
    return metadata, tensors
