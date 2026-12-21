"""CUDA baseline generation for elementwise_binary.

This is an alias module that reuses the shared `elementwise` generation logic,
but preserves the standalone module name so platform manifests can refer to
`elementwise_binary` directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modules.elementwise import generate_cuda_baseline_bundle as _generate_elementwise_bundle
from core.baseline_bundle import save_bundle


def generate_cuda_baseline_bundle(output_dir: str | Path, seed: int = 20260415) -> tuple[dict[str, Any], dict[str, Any]]:
    metadata, tensors = _generate_elementwise_bundle(output_dir, seed=seed)
    metadata = dict(metadata)
    metadata["module"] = "elementwise_binary"
    save_bundle(output_dir, metadata, tensors)
    return metadata, tensors
