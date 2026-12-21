"""CUDA baseline generation for LSTM."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import save_bundle
from operators.lstm import DEFAULT_CASE_SPECS, ensure_cuda, make_case_tensors, run_operator


def generate_cuda_baseline_bundle(output_dir: str | Path, seed: int = 20260415) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    output_dir = Path(output_dir).resolve()
    ensure_cuda()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    tensors: dict[str, np.ndarray] = {}
    cases_metadata = []

    for spec in DEFAULT_CASE_SPECS:
        case_tensors = make_case_tensors(spec)
        result = run_operator("cuda", spec=spec, **case_tensors)
        prefix = f"case::{spec.case_id}"

        for key, tensor in case_tensors.items():
            tensors[f"{prefix}::{key}"] = tensor.contiguous().cpu().numpy()

        if spec.op == "forward":
            tensors[f"{prefix}::expected::output"] = result.cpu().numpy()
            expected_keys = ["output"]
        else:
            expected_keys = []
            for key, tensor in result.items():
                tensors[f"{prefix}::expected::{key}"] = tensor.cpu().numpy()
                expected_keys.append(key)

        case_meta = {
            "id": spec.case_id,
            "op": spec.op,
            "dtype": spec.dtype,
            "description": spec.description,
            "rows": spec.rows,
            "cell_dim": spec.cell_dim,
            "dropout_dim": spec.dropout_dim,
            "count": spec.count,
            "input_stride": int(spec.input_stride or (5 * spec.cell_dim + spec.dropout_dim)),
            "params_stride": int(spec.params_stride or spec.cell_dim),
            "atol": spec.atol,
            "rtol": spec.rtol,
            "input_keys": list(case_tensors.keys()),
            "expected_keys": expected_keys,
        }
        if spec.op == "forward":
            case_meta["out_stride"] = int(spec.out_stride or (2 * spec.cell_dim))
        else:
            case_meta.update(
                {
                    "output_deriv_stride": int(spec.output_deriv_stride or (2 * spec.cell_dim)),
                    "deriv_sum_in_stride": int(spec.deriv_sum_in_stride or spec.cell_dim),
                    "input_deriv_stride": int(spec.input_deriv_stride or (5 * spec.cell_dim + spec.dropout_dim)),
                    "params_deriv_stride": int(spec.params_deriv_stride or spec.cell_dim),
                    "value_sum_out_stride": int(spec.value_sum_out_stride or spec.cell_dim),
                    "deriv_sum_out_stride": int(spec.deriv_sum_out_stride or spec.cell_dim),
                    "self_repair_sum_out_stride": int(spec.self_repair_sum_out_stride or spec.cell_dim),
                }
            )
        cases_metadata.append(case_meta)

    metadata = {
        "schema_version": "1.0",
        "module": "lstm",
        "backend": "cuda",
        "format": "metadata.json + tensors.npz",
        "seed": seed,
        "cases": cases_metadata,
    }
    save_bundle(output_dir, metadata, tensors)
    return metadata, tensors
