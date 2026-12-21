"""CUDA baseline generation and Triton replay for batched_spectral."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from baseline_compare.batched_spectral import _build_operator_kwargs
from operators.batched_spectral import (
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
        # Some C ABI entrypoints mutate their input/scratch buffers in place
        # (e.g. process_window writes back to windows/tmp_windows). We store the
        # pre-call tensors in the bundle, and call baseline on cloned buffers.
        call_tensors = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in case_tensors.items()}
        kwargs = _build_operator_kwargs(spec, call_tensors)
        expected = run_operator("cuda", **kwargs)

        prefix = f"case::{spec.case_id}"
        for key, tensor in case_tensors.items():
            tensors[f"{prefix}::{key}"] = tensor.contiguous().cpu().numpy()
        tensors[f"{prefix}::expected"] = expected.cpu().numpy()

        cases_metadata.append(
            {
                "id": spec.case_id,
                "kind": spec.kind,
                "description": spec.description,
                "seed": spec.seed,
                "params": dict(spec.params),
                "atol": spec.atol,
                "rtol": spec.rtol,
            }
        )

    metadata = {
        "schema_version": "1.0",
        "module": "batched_spectral",
        "backend": "cuda",
        "format": "metadata.json + tensors.npz",
        "seed": seed,
        "cases": cases_metadata,
    }
    save_bundle(output_dir, metadata, tensors)
    return metadata, tensors
