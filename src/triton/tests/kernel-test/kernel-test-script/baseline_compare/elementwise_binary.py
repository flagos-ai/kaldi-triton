"""Triton baseline replay for elementwise_binary.

This is an alias module that reuses the shared `elementwise` baseline logic,
but preserves the standalone module name so platform manifests can refer to
`elementwise_binary` directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from baseline_compare.elementwise import replay_triton_against_baseline as _replay_elementwise_bundle
from core.baseline_bundle import load_bundle


def replay_triton_against_baseline(
    bundle_dir: str | Path,
    backend: str = "triton",
    runtime_device: str | None = None,
) -> dict[str, Any]:
    metadata, _ = load_bundle(bundle_dir)
    result = _replay_elementwise_bundle(
        bundle_dir,
        backend=backend,
        runtime_device=runtime_device,
    )
    result = dict(result)
    result["module"] = metadata.get("module", "elementwise_binary")
    return result
