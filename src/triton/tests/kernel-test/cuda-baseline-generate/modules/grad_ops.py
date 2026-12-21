"""CUDA baseline generation and Triton replay for grad_ops."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.baseline_bundle import load_bundle, save_bundle
from operators.grad_ops import DEFAULT_CASE_SPECS, ensure_cuda, make_case_tensors, run_operator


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
            "rows": int(spec.params["rows"]),
            "cols": int(spec.params["cols"]),
            "group_size": int(spec.params.get("group_size", 0)),
            "power": float(spec.params.get("power", 1.0)),
            "target_rms": float(spec.params.get("target_rms", 1.0)),
            "add_log_stddev": bool(spec.params.get("add_log_stddev", False)),
            "in_place": bool(spec.params.get("in_place", False)),
            "iv": case_tensors["iv"],
            "od": case_tensors["od"],
            "id_out": case_tensors.get("id_out"),
            "id_init": case_tensors.get("id_init"),
            "ov": case_tensors.get("ov"),
            "iv_stride": int(spec.params.get("iv_stride", case_tensors["iv"].stride(0))),
            "od_stride": int(spec.params.get("od_stride", case_tensors["od"].stride(0))),
            "id_stride": int(spec.params.get("id_stride", case_tensors.get("id_init", case_tensors["iv"]).stride(0))),
            "ov_stride": int(spec.params.get("ov_stride", case_tensors.get("ov", case_tensors["iv"]).stride(0))),
        }
        if kwargs["in_place"]:
            kwargs["od"] = case_tensors["id_init"]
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
                "rows": int(spec.params["rows"]),
                "cols": int(spec.params["cols"]),
                "group_size": int(spec.params.get("group_size", 0)),
                "power": float(spec.params.get("power", 1.0)),
                "target_rms": float(spec.params.get("target_rms", 1.0)),
                "add_log_stddev": bool(spec.params.get("add_log_stddev", False)),
                "in_place": bool(spec.params.get("in_place", False)),
                "iv_stride": int(spec.params.get("iv_stride", case_tensors["iv"].stride(0))),
                "od_stride": int(spec.params.get("od_stride", case_tensors["od"].stride(0))),
                "id_stride": int(spec.params.get("id_stride", case_tensors.get("id_init", case_tensors["iv"]).stride(0))),
                "ov_stride": int(spec.params.get("ov_stride", case_tensors.get("ov", case_tensors["iv"]).stride(0))),
                "atol": spec.atol,
                "rtol": spec.rtol,
                "input_keys": list(case_tensors.keys()),
            }
        )

    metadata = {
        "schema_version": "1.0",
        "module": "grad_ops",
        "backend": "cuda",
        "format": "metadata.json + tensors.npz",
        "seed": seed,
        "cases": cases_metadata,
    }
    save_bundle(output_dir, metadata, tensors)
    return metadata, tensors
